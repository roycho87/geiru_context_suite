"""Geiru Clip Combiner.

A node that just sits in the workflow: no inputs, no outputs, and ComfyUI's Run doesn't touch it. Load a folder of
clips (or single clips) from ComfyUI's output folder, switch clips on or off, drag them into order, preview how they
join, and press Combine to join them with ffmpeg and save the result in the output folder.

It does what Roy's Video Combiner v5 workflow does (overlap with a join frame, end to end, trim only odds, audio
crossfade at each join), with any number of clips. ffmpeg streams the video through a bit at a time, so even a long
chain uses very little RAM.

Only clips that have BOTH picture and sound are picked up (Video Helper Suite also saves a picture-only copy and a
png next to each render; those are skipped). Every path is checked to be inside ComfyUI's output folder.

The clip bar (tiles you can switch off, remove and drag) follows NikoDemon80's Video Oasis Viewer, as used in his
ComfyUI-H3-Motion-Context (GPL-3.0). The two-lane timeline with in / out brackets follows Nekodificador's NKD Timeline
and Video Viewer from ComfyUI-NKD-Preview-Tools (GPL-3.0).
"""
import json
import os
import re
import shutil
import subprocess
import threading

import folder_paths

WHO = "Geiru Clip Combiner"
ROUTE = "/geiru_clip_combiner"
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v")
UPLOADS = "clip_combiner_uploads"
CODECS = {"h264": "libx264", "h265": "libx265"}
PRESETS = ("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow")
PIX_FMTS = ("yuv420p", "yuv420p10le", "yuv444p")


# ---------------------------------------------------------------- only the output folder
def out_root():
    return os.path.realpath(folder_paths.get_output_directory())


def under_output(rel, must_be=None):
    """Full path of rel inside ComfyUI's output folder, or None. Anything that escapes it ('..', drive letters,
    links) is refused."""
    rel = str(rel or "").replace("\\", "/").strip("/")
    root = out_root()
    p = os.path.realpath(os.path.join(root, rel))
    if p != root and not p.startswith(root + os.sep):
        return None
    if must_be == "dir" and not os.path.isdir(p):
        return None
    if must_be == "file" and not os.path.isfile(p):
        return None
    return p


def rel_of(p):
    return os.path.relpath(p, out_root()).replace("\\", "/")


# ---------------------------------------------------------------- looking at clips
_probe_cache = {}


def probe(path):
    """{frames, fps, dur, w, h, audio} for a video file, or None if it can't be read."""
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    if key in _probe_cache:
        return _probe_cache[key]
    info = None
    try:
        import av
        with av.open(path) as c:
            v = next((s for s in c.streams if s.type == "video"), None)
            a = next((s for s in c.streams if s.type == "audio"), None)
            if v is not None:
                fps = float(v.average_rate or v.guessed_rate or 24)
                dur = float(v.duration * v.time_base) if v.duration else (float(c.duration) / 1e6 if c.duration else 0.0)
                frames = int(v.frames) if v.frames else int(round(dur * fps))
                info = {"frames": frames, "fps": round(fps, 4), "dur": round(frames / fps if fps else dur, 4),
                        "w": int(v.codec_context.width), "h": int(v.codec_context.height), "audio": a is not None}
    except Exception as e:
        print(f"[{WHO}] couldn't read {os.path.basename(path)}: {e}")
    _probe_cache[key] = info
    return info


MAX_FOLDERS = 5000


def list_folders():
    """Every folder inside output that holds videos, newest first (by its newest video), so a folder you just
    rendered into is at the top. Up to MAX_FOLDERS of them; the list in the panel can be searched."""
    root, found = out_root(), []
    for d, dirs, files in os.walk(root):
        depth = 0 if d == root else rel_of(d).count("/") + 1
        if depth >= 5:
            dirs[:] = []
        dirs[:] = sorted(x for x in dirs if not x.startswith("."))
        newest = 0.0
        for f in files:
            if f.lower().endswith(VIDEO_EXT):
                try:
                    newest = max(newest, os.path.getmtime(os.path.join(d, f)))
                except OSError:
                    pass
        if newest:
            found.append((newest, "" if d == root else rel_of(d)))
    found.sort(key=lambda x: -x[0])
    return [f for _, f in found[:MAX_FOLDERS]]


def list_clips(folder):
    d = under_output(folder, "dir")
    if d is None:
        raise ValueError("That folder isn't inside ComfyUI's output folder.")
    clips, skipped = [], 0
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if not f.lower().endswith(VIDEO_EXT) or not os.path.isfile(p):
            continue
        info = probe(p)
        if not info or not info["audio"] or info["frames"] < 1:
            skipped += 1                         # picture-only copies and unreadable files
            continue
        clips.append({"rel": rel_of(p), "name": f, **info})
    return clips, skipped


# ---------------------------------------------------------------- the join math (same as the v5 workflow)
def plan(frames, mode, overlap, head_join, tail_join):
    """Kept frame range [a, b) of every clip.
    overlap:  the next clip starts at its frame head_join; the clip before it loses (overlap - head_join) off its end.
    odds:     a join where an odd clip's END meets the next clip uses tail_join; a join where an odd clip's START
              meets the clip before it uses head_join. (v5's 'trim only odds' = head_join = overlap, tail_join = 0.)
    e2e:      nothing is cut."""
    n = len(frames)
    front, back = [0] * n, [0] * n
    O = max(0, int(overlap))
    for k in range(n - 1):
        if mode == "e2e":
            continue
        j = head_join if mode == "overlap" else (tail_join if k % 2 == 0 else head_join)
        j = max(0, min(O, int(j)))
        back[k] += O - j
        front[k + 1] += j
    out = []
    for i in range(n):
        a, b = front[i], frames[i] - back[i]
        if b - a < 1:
            raise ValueError(f"Clip {i + 1} is too short for these settings: {frames[i]} frames, "
                             f"{front[i]} cut off its start and {back[i]} off its end.")
        out.append((a, b))
    return out, front, back


def find_ffmpeg():
    p = shutil.which("ffmpeg")
    if p:
        return p
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def next_name(folder, stem="combined"):
    pat = re.compile(re.escape(stem) + r"_(\d{5})\.mp4$")
    nums = [int(m.group(1)) for f in os.listdir(folder) for m in [pat.match(f)] if m]
    return os.path.join(folder, f"{stem}_{(max(nums) if nums else 0) + 1:05d}.mp4")


def build_command(ffmpeg, paths, infos, mode, overlap, head_join, tail_join, blend_ms, codec, crf, preset, pix_fmt, out_path,
                  in_frame=None, out_frame=None):
    fps = infos[0]["fps"] or 24.0
    W, H = infos[0]["w"], infos[0]["h"]
    W, H = W - W % 2, H - H % 2
    keep, front, back = plan([i["frames"] for i in infos], mode, overlap, head_join, tail_join)
    n = len(paths)
    d = 0.0 if mode == "e2e" else max(0.0, float(blend_ms) / 1000.0)
    # the audio crossfade at join k needs d seconds of extra sound from one side: the end the earlier clip lost,
    # or else the start the later clip lost
    # Trim-only-odds, like the v5 workflow: where the blend uses the start the later clip lost (going into an odd clip),
    # it ends LEAD seconds before the picture cut, so it stays clear of the very edge of the clip. Still in sync.
    LEAD = 0.05
    ext_tail, ext_head, cut_tail, blend = [0.0] * n, [0.0] * n, [0.0] * n, [False] * max(0, n - 1)
    for k in range(n - 1):
        if d <= 0:
            continue
        if back[k] / fps >= d:
            ext_tail[k], blend[k] = d, True
        elif front[k + 1] / fps >= d:
            lead = LEAD if mode == "odds" and front[k + 1] / fps >= d + LEAD and (keep[k][1] - keep[k][0]) / fps > LEAD + d else 0.0
            ext_head[k + 1], cut_tail[k], blend[k] = d + lead, lead, True
    f = []
    for i, (a, b) in enumerate(keep):
        f.append(f"[{i}:v]fps={fps:g},trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS,"
                 f"scale={W}:{H},setsar=1,format={pix_fmt}[v{i}]")
        ta, tb = a / fps - ext_head[i], b / fps + ext_tail[i] - cut_tail[i]
        f.append(f"[{i}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad,"
                 f"atrim=start={ta:.6f}:end={tb:.6f},asetpts=PTS-STARTPTS[a{i}]")
    f.append("".join(f"[v{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]")
    cur = "a0"
    for k in range(n - 1):
        nxt = f"x{k}"
        if blend[k]:
            f.append(f"[{cur}][a{k + 1}]acrossfade=d={d:.6f}:c1=hsin:c2=hsin[{nxt}]")
        else:
            f.append(f"[{cur}][a{k + 1}]concat=n=2:v=0:a=1[{nxt}]")
        cur = nxt
    total = sum(b - a for a, b in keep)
    vout, aout = "v", cur
    A = max(0, min(total - 1, int(in_frame or 0)))
    B = max(A + 1, min(total, int(out_frame))) if out_frame else total
    if A > 0 or B < total:                       # the in / out brackets: keep only that stretch of the joined video
        f.append(f"[v]trim=start_frame={A}:end_frame={B},setpts=PTS-STARTPTS[vt]")
        f.append(f"[{cur}]atrim=start={A / fps:.6f}:end={B / fps:.6f},asetpts=PTS-STARTPTS[at]")
        vout, aout, total = "vt", "at", B - A
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error"]
    for p in paths:
        cmd += ["-i", p]
    cmd += ["-filter_complex", ";".join(f), "-map", f"[{vout}]", "-map", f"[{aout}]",
            "-c:v", CODECS[codec], "-crf", str(int(crf)), "-preset", preset, "-pix_fmt", pix_fmt]
    if codec == "h265":
        cmd += ["-tag:v", "hvc1"]
    cmd += ["-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out_path]
    return cmd, total, fps


def combine(b):
    rels = [str(r) for r in (b.get("clips") or [])]
    if len(rels) < 2:
        raise ValueError("Switch on at least two clips to combine.")
    paths = []
    for r in rels:
        p = under_output(r, "file")
        if p is None:
            raise ValueError(f"{r} isn't a file inside ComfyUI's output folder.")
        paths.append(p)
    infos = []
    for p in paths:
        i = probe(p)
        if not i or not i["audio"]:
            raise ValueError(f"{os.path.basename(p)} has no sound (or can't be read).")
        infos.append(i)
    mode = b.get("mode") if b.get("mode") in ("overlap", "e2e", "odds") else "overlap"
    codec = b.get("codec") if b.get("codec") in CODECS else "h264"
    preset = b.get("preset") if b.get("preset") in PRESETS else "medium"
    pix_fmt = b.get("pix_fmt") if b.get("pix_fmt") in PIX_FMTS else "yuv420p"
    crf = max(0, min(51, int(b.get("crf", 19))))
    save = under_output(str(b.get("save_folder") or "").strip() or "combinedvideo")
    if save is None:
        raise ValueError("The save folder has to be inside ComfyUI's output folder.")
    os.makedirs(save, exist_ok=True)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg wasn't found. Install ffmpeg (or the imageio-ffmpeg package that Video Helper Suite uses).")
    out_path = next_name(save)
    cmd, total, fps = build_command(ffmpeg, paths, infos, mode, b.get("overlap", 39), b.get("head_join", 22),
                                    b.get("tail_join", 22), b.get("blend_ms", 40), codec, crf, preset, pix_fmt, out_path,
                                    b.get("in_frame"), b.get("out_frame"))
    print(f"[{WHO}] combining {len(paths)} clips ({mode}) -> {rel_of(out_path)}: {total} frames, {total / fps:.2f}s")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.isfile(out_path):
        try:
            os.remove(out_path)
        except OSError:
            pass
        raise RuntimeError("ffmpeg failed: " + (r.stderr or "").strip()[-600:])
    return {"ok": True, "file": rel_of(out_path), "frames": total, "seconds": round(total / fps, 2)}


# ---------------------------------------------------------------- the node (it only holds its panel's settings)
class GeiruClipCombiner:
    CATEGORY = "Geiru Context Suite"
    DESCRIPTION = ("Joins clips from ComfyUI's output folder into one video, with ffmpeg (low RAM). No inputs or outputs: "
                   "it sits in the workflow and you use its buttons; ComfyUI's Run doesn't touch it. Overlap with head and "
                   "tail joins, end to end, or trim only odds, with an audio crossfade at each join. Only clips with both "
                   "picture and sound are picked up.")
    RETURN_TYPES = ()
    FUNCTION = "run"
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"state": ("STRING", {"default": "{}", "tooltip": "Set by the node's panel."})}}

    def run(self, state):
        return ()


# ---------------------------------------------------------------- routes for the buttons
_lock = threading.Lock()
try:
    import asyncio
    from aiohttp import web
    from server import PromptServer

    routes = PromptServer.instance.routes

    @routes.get(ROUTE + "/folders")
    async def _folders(request):
        try:
            return web.json_response({"ok": True, "folders": await asyncio.to_thread(list_folders)})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)})

    @routes.get(ROUTE + "/list")
    async def _list(request):
        try:
            clips, skipped = await asyncio.to_thread(list_clips, request.rel_url.query.get("folder", ""))
            return web.json_response({"ok": True, "clips": clips, "skipped": skipped})
        except Exception as e:
            return web.json_response({"ok": False, "error": str(e)})

    @routes.post(ROUTE + "/combine")
    async def _combine(request):
        try:
            b = await request.json()
        except Exception:
            b = {}
        if not _lock.acquire(blocking=False):
            return web.json_response({"ok": False, "error": "A combine is already running."})
        try:
            return web.json_response(await asyncio.to_thread(combine, b))
        except Exception as e:
            print(f"[{WHO}] combine failed: {e}")
            return web.json_response({"ok": False, "error": str(e)})
        finally:
            _lock.release()
except Exception as _e:
    print(f"[{WHO}] button routes not loaded: {_e}")


NODE_CLASS_MAPPINGS = {"GeiruClipCombiner": GeiruClipCombiner}
NODE_DISPLAY_NAME_MAPPINGS = {"GeiruClipCombiner": "Geiru Clip Combiner"}
