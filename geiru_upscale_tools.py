"""The tile, noise and overlap maths Geiru Upscale uses.

CREDIT
The chain upscale method is NikoDemon80's (H3 Motion Context, GPL-3.0). The tile solver, the shared noise field and the
joint stepping come from Comfyui-MMH3-UltimateUpscale by bbaudio-2025 (MIT, see THIRD_PARTY_LICENSES.md).
"""
import math

import torch

from .nodes import _frames_of

# INT8 fast kernels have crashed above roughly this many tokens in one forward.
TOKEN_CEILING = 74898

_MASK = (1 << 63) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def steps_for_frames(frames):
    """Latent steps that hold exactly `frames` frames from a clip's start,
    or None when that many frames does not end on a latent edge."""
    frames = int(frames)
    t = 0
    while _frames_of(t) < frames:
        t += 1
        if t > 4096:
            return None
    return t if _frames_of(t) == frames else None


def overlap_plan(who, overlap_frames, drop_last):
    """(overlap steps, held frames, held steps) for an overlap whose last
    drop_last frames are redrawn freely."""
    overlap, drop = int(overlap_frames), int(drop_last)
    ov_steps = steps_for_frames(overlap)
    if ov_steps is None or overlap < 1:
        raise ValueError(
            f"{who}: overlap_frames {overlap} is not a whole number of latents. "
            "Use the low-res chain's overlap (head_frames): 5, 22, 39, 56.")
    held = overlap - drop
    if drop < 0 or held < 1:
        raise ValueError(
            f"{who}: drop_last {drop} leaves nothing held out of a {overlap}-frame overlap.")
    held_steps = steps_for_frames(held)
    if held_steps is None:
        raise ValueError(
            f"{who}: overlap_frames {overlap} minus drop_last {drop} = {held} held frames, which "
            "doesn't end on a latent edge. Use the same values as Geiru Context (e.g. 39 and 17, "
            "or 22 and 0).")
    return ov_steps, held, held_steps


def previous_slice(who, prev_video, video, ov_steps, held_steps):
    """The previous clip's latents that this clip's first held_steps
    latents show: the first held_steps of its last ov_steps."""
    if tuple(prev_video.shape[:2]) != tuple(video.shape[:2]) or \
            tuple(prev_video.shape[3:]) != tuple(video.shape[3:]):
        raise ValueError(
            f"{who}: previous is shaped {tuple(prev_video.shape)} and this clip {tuple(video.shape)}. "
            "They must match apart from length. The usual cause is previous pointing at the low-res "
            "folder instead of the upscale folder, or a different scale.")
    total = int(prev_video.shape[2])
    start = total - ov_steps
    if start < 0 or start % 5:
        raise ValueError(
            f"{who}: the previous clip's last {ov_steps} latents start at block position "
            f"{start % 5 if start >= 0 else -1}, not 0, so they don't line up with the start of this "
            f"clip (previous clip is {_frames_of(total)} frames).")
    return prev_video[:, :, start:start + held_steps], start


def _streams(latent, who, name):
    """(video [1,C,T,H,W], audio, the container that came in)."""
    samples = latent["samples"]
    if isinstance(samples, (list, tuple)):
        parts = list(samples)
    elif getattr(samples, "is_nested", False):
        parts = list(samples.unbind())
    else:
        parts = [samples]
    parts = [p["samples"] if isinstance(p, dict) and "samples" in p else p for p in parts]
    vi = max(range(len(parts)), key=lambda i: parts[i].ndim)
    video = parts[vi]
    if video.ndim == 4:
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(f"{who}: {name} is not an H3 video latent, got {tuple(video.shape)}.")
    audio = None
    for i, p in enumerate(parts):
        if i != vi and p.ndim in (3, 4):
            audio = p.unsqueeze(0) if p.ndim == 3 else p
            break
    return video, audio


def _step_seed(chain_seed, absolute_step, salt=0):
    return (int(chain_seed) * 6364136223846793005
            + (int(absolute_step) + 1) * _GOLDEN + salt) & _MASK


def chain_video_noise(chain_seed, clip_index, overlap_steps, video):
    """One noise row per latent, seeded by its place on the chain's
    timeline, so the overlap gets the same noise in both clips."""
    b, c, t, h, w = (int(x) for x in video.shape)
    start = (int(clip_index) - 1) * (t - int(overlap_steps))
    rows = []
    for k in range(t):
        g = torch.Generator(device="cpu")
        g.manual_seed(_step_seed(chain_seed, start + k))
        rows.append(torch.randn((b, c, h, w), generator=g, dtype=torch.float32))
    return torch.stack(rows, dim=2), start


def chain_audio_noise(chain_seed, clip_index, audio):
    g = torch.Generator(device="cpu")
    g.manual_seed(_step_seed(chain_seed, clip_index, salt=0xA0D10))
    return torch.randn(tuple(audio.shape), generator=g, dtype=torch.float32)


def tokens_per_forward(tile_w_px, tile_h_px, video_steps):
    """H3 patches 2x2 latent cells (32px), once per latent."""
    return (int(tile_w_px) // 32) * (int(tile_h_px) // 32) * int(video_steps)


def solve_equal_tiles(total_px, count, overlap_px, granularity=32):
    """Tile size and overlap so `count` equal tiles cover total_px exactly."""
    g = int(granularity)
    if count <= 1:
        return -(-int(total_px) // g) * g, 0
    start = -(-((int(total_px) + (count - 1) * int(overlap_px)) // count) // g) * g
    upper = int(total_px) - g * (count - 1)
    if start > upper:
        raise ValueError("no room for %d tiles over %dpx" % (count, total_px))
    for s in range(start, upper + 1, g):
        num = count * s - int(total_px)
        if num % (count - 1) == 0:
            o = num // (count - 1)
            if o % g == 0 and 0 <= o <= s - g:
                return s, o
    raise ValueError("no equal-tile solution for %d tiles over %dpx" % (count, total_px))


def solve_grid(frame_w_px, frame_h_px, video_steps, overlap_px, budget, min_tile_px, max_side=9):
    """Fewest equal tiles that fit the budget; long side split first."""
    for total in range(1, max_side * max_side + 1):
        best = None
        for gr in range(1, max_side + 1):
            if total % gr:
                continue
            gc = total // gr
            if gc > max_side:
                continue
            try:
                tw, ow = solve_equal_tiles(frame_w_px, gc, overlap_px)
                th, oh = solve_equal_tiles(frame_h_px, gr, overlap_px)
            except ValueError:
                continue
            if tw < min_tile_px or th < min_tile_px:
                continue
            if tokens_per_forward(tw, th, video_steps) > budget:
                continue
            long_split = gr if frame_h_px >= frame_w_px else gc
            rank = (-long_split, abs(gr - gc))
            if best is None or rank < best[0]:
                best = (rank, gr, gc, tw, th, ow, oh)
        if best is not None:
            return best[1:]
    return None


def axis_tiles(size, tile, overlap):
    """Origins, lengths and per-seam overlaps along one axis (latent cells)."""
    if size <= tile:
        return [0], [size], [0]
    step = tile - overlap
    n = math.ceil((size - overlap) / step)
    if (n - 1) * step + tile < size:
        n += 1
    starts = [i * step for i in range(n)]
    lens = [min(tile, size - s) for s in starts]
    ovl = [0] * n
    for i in range(1, n):
        ovl[i] = max(0, starts[i - 1] + lens[i - 1] - starts[i])
    return starts, lens, ovl


def feather(tr, tc, ovh, ovw, top, left, bottom, right, device):
    """1 inside the tile, raised-cosine ramp to 0 on edges with a neighbour."""
    def ramp(n, rising):
        i = torch.arange(n, device=device, dtype=torch.float32)
        w = 0.5 * (1.0 - torch.cos(math.pi * i / n))
        return w if rising else torch.flip(w, (0,))

    m = torch.ones((tr, tc), device=device, dtype=torch.float32)
    if left and ovw > 0:
        m[:, :ovw] *= ramp(min(ovw, tc), True)[None, :]
    if right and ovw > 0:
        m[:, -ovw:] *= ramp(min(ovw, tc), False)[None, :]
    if top and ovh > 0:
        m[:ovh, :] *= ramp(min(ovh, tr), True)[:, None]
    if bottom and ovh > 0:
        m[-ovh:, :] *= ramp(min(ovh, tr), False)[:, None]
    return m


def clean_refs(cond):
    """Make reference block metadata agree with the latents they carry."""
    out = []
    for tensor, d in cond:
        nd = dict(d)
        refs = nd.get("minimax_refs")
        if refs:
            fixed = []
            for blk in refs:
                nb = dict(blk)
                lt = nb.get("latent")
                if lt is None:
                    if nb.get("kind") in ("image", "video", "video_audio"):
                        continue
                    fixed.append(nb)
                    continue
                nb["latent_h"] = int(lt.shape[3])
                nb["latent_w"] = int(lt.shape[4])
                if nb.get("kind") in ("video", "video_audio"):
                    nb["latent_t"] = int(lt.shape[2])
                fixed.append(nb)
            nd["minimax_refs"] = fixed
        out.append([tensor, nd])
    return out


def crop_keyframes(cond, src_h, src_w, r0, c0, tr, tc):
    """Cut every keyframe's picture down to this tile (resizing it first if
    it was made at a different size)."""
    out = []
    for tensor, d in cond:
        nd = dict(d)
        kfs = nd.get("minimax_keyframes")
        if kfs:
            cut = []
            for kf in kfs:
                nk = dict(kf)
                lt = kf.get("latent")
                if lt is not None:
                    if lt.shape[3] != src_h or lt.shape[4] != src_w:
                        b, c, t, h, w = lt.shape
                        lt = torch.nn.functional.interpolate(
                            lt.to(torch.float32).reshape(b * t, c, h, w),
                            size=(src_h, src_w), mode="bilinear",
                            align_corners=False).reshape(b, c, t, src_h, src_w)
                    nk["latent"] = lt[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous()
                cut.append(nk)
            nd["minimax_keyframes"] = cut
        out.append([tensor, nd])
    return out


def guider(model, cond):
    """The positive conditioning on its own: H3's distilled steps run without a negative."""
    import comfy.samplers
    g = comfy.samplers.CFGGuider(model)
    g.inner_set_conds({"positive": cond})
    return g
