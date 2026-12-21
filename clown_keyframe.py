"""Geiru Keystone (late lock is built in: front_late_lock and back_late_lock. The old Geiru Late Lock node is gone).

Geiru Keystone uses latents from a source clip (clip 1 by default, set with source_clip) in every shot. Every later
clip's latent 0 in a chain is filled with a latent from the previous clip's tail, which was made mid-clip and already
carries the drift; clip 1's latent 0 is the clean one. When the scene changes, a newer clip can be the source instead.
- keystone = the source clip's first latent (frame 0, a single frame on its own). It's locked into this shot's latent 0.
- capstone = the source clip's last single-frame latent (the first latent of its last 17-frame block, e.g. latent 55 of a
  57-latent clip = frame 187).
Placement options: keystone front (default), keystone front + back, capstone front + back, keystone front + capstone back,
capstone front.

Front: written into the shot's latent 0, locked. The chain's real latent 0 is always put back into the
output after sampling, so the saved latent and the video keep the real frame.
Back: not written into the shot. It's tacked onto the back of the video for each model call (locked) and cut off
again, so nothing in the shot is replaced. At the back it lands in a 4-frame latent slot.
Restore, the back and late lock all need the model: plug it through Keystone.

Late lock, a step count for each end: the back latent is tacked on after back_late_lock steps. For the first
front_late_lock steps the model sees the chain's own latent 0 (Geiru Context's held frame) in the front slot,
then the keystone (or capstone). So the shot picks up its motion from the real context first. 0 = from the first step.

Wire it after Geiru Context (and Geiru Anchoring), right before the sampler.
"""
import torch

import comfy.patcher_extension
import comfy.utils

from .nodes import _split, _carry_masks, _pack, _has_samples, _frames_of, NestedTensor


def _restore_wrapper(originals, who):
    """OUTER_SAMPLE wrapper: after sampling, put the latents Keystone replaced back into the output."""
    def wrapper(executor, *args, **kwargs):
        out = executor(*args, **kwargs)
        try:
            shapes = kwargs.get("latent_shapes", None)
            multi = shapes is not None and len(shapes) > 1
            parts = [p.clone() for p in comfy.utils.unpack_latents(out, shapes)] if multi else [out.clone()]
            v = parts[0]
            done = []
            for slot, t in originals.items():
                if v.ndim == 5 and slot < v.shape[2] and t.shape[1] == v.shape[1] and t.shape[3:] == v.shape[3:]:
                    v[:, :, slot:slot + 1] = t.to(device=v.device, dtype=v.dtype)
                    done.append(slot)
            parts[0] = v
            out = comfy.utils.pack_latents(parts)[0] if multi else parts[0]
            if done:
                print(f"[{who}] put the original latent(s) {done} back into the output")
        except Exception as e:  # never lose a finished render over this
            print(f"[{who}] couldn't restore the original latent ({e}); output left as sampled")
        return out
    return wrapper


def _tack_wrapper(lat, start, prev, who):
    """model_function_wrapper: from step `start` on, tack `lat` (one video latent, locked) onto the back of the video
    for each model call and cut it off the output again, so the sampler never sees it."""
    warned = {"shape": False}

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]

        def run(xx, cc):
            if prev is None:
                return apply_model(xx, t, **cc)
            return prev(apply_model, {"input": xx, "timestep": t, "c": cc, "cond_or_uncond": args.get("cond_or_uncond")})

        to = c.get("transformer_options", {}) or {}
        sigmas = to.get("sample_sigmas", None)
        step = 0
        if sigmas is not None:
            step = int(torch.argmin((sigmas.float().cpu() - float(t.flatten()[0])).abs()))
        shapes = c.get("latent_shapes", None)
        if step < start or shapes is None or len(shapes) < 2:
            return run(x, c)
        win = to.get("context_window", None)
        if win is not None and win.index_list[-1] != win.total_frames - 1:
            return run(x, c)                       # context windows: only the window holding the end
        parts = comfy.utils.unpack_latents(x, shapes)
        v = parts[0]
        if v.ndim != 5 or lat.shape[1] != v.shape[1] or lat.shape[3:] != v.shape[3:]:
            if not warned["shape"]:
                print(f"[{who}] back latent {tuple(lat.shape)} doesn't match the shot {tuple(v.shape)} - skipped")
                warned["shape"] = True
            return run(x, c)
        n = v.shape[2]
        d = lat.to(device=v.device, dtype=v.dtype).expand(v.shape[0], -1, -1, -1, -1)
        x2, shapes2 = comfy.utils.pack_latents([torch.cat([v, d], dim=2)] + list(parts[1:]))
        c2 = dict(c)
        c2["latent_shapes"] = shapes2
        dm = c.get("denoise_mask", None)
        if dm is None:
            dm = torch.ones((v.shape[0], 1, n) + tuple(v.shape[3:]), device=v.device, dtype=torch.float32)
        c2["denoise_mask"] = torch.cat([dm, torch.zeros_like(dm[:, :, :1])], dim=2)   # the extra latent is locked
        out = comfy.utils.unpack_latents(run(x2, c2), shapes2)
        out = [out[0][:, :, :n]] + list(out[1:])
        return comfy.utils.pack_latents(out)[0]

    wrapper._clown_back = True
    wrapper._prev = prev
    return wrapper


def _set_tack(model, lat, start, who):
    """Clone the model and tack `lat` onto the back from `start`, replacing an earlier Keystone tack-on."""
    m = model.clone()
    prev = m.model_options.get("model_function_wrapper", None)
    if getattr(prev, "_clown_back", False):
        prev = prev._prev
    m.set_model_unet_function_wrapper(_tack_wrapper(lat, int(start), prev, who))
    return m


def _front_wrapper(orig, until, prev, who):
    """model_function_wrapper: for the first `until` steps the model sees `orig` (the chain's own latent 0) in the
    keystone slot instead of the keystone. Only what the model reads is changed: the sampler's own latent keeps the
    keystone the whole way, so from step `until` + 1 on it's a normal Keystone run."""
    warned = {"shape": False}

    def wrapper(apply_model, args):
        x, t, c = args["input"], args["timestep"], args["c"]

        def run(xx):
            if prev is None:
                return apply_model(xx, t, **c)
            return prev(apply_model, {"input": xx, "timestep": t, "c": c, "cond_or_uncond": args.get("cond_or_uncond")})

        to = c.get("transformer_options", {}) or {}
        sigmas = to.get("sample_sigmas", None)
        if sigmas is None:
            return run(x)
        step = int(torch.argmin((sigmas.float().cpu() - float(t.flatten()[0])).abs()))
        if step >= until:
            return run(x)
        win = to.get("context_window", None)
        if win is not None and win.index_list[0] != 0:
            return run(x)                          # context windows: only the window that starts at latent 0
        shapes = c.get("latent_shapes", None)
        multi = shapes is not None and len(shapes) > 1
        parts = list(comfy.utils.unpack_latents(x, shapes)) if multi else [x]
        v = parts[0]
        if v.ndim != 5 or orig.shape[1] != v.shape[1] or orig.shape[3:] != v.shape[3:]:
            if not warned["shape"]:
                print(f"[{who}] the saved latent 0 {tuple(orig.shape)} doesn't match the shot {tuple(v.shape)} - "
                      "keystone locked from the first step")
                warned["shape"] = True
            return run(x)
        v = v.clone()
        v[:, :, 0:1] = orig.to(device=v.device, dtype=v.dtype).expand(v.shape[0], -1, -1, -1, -1)
        return run(comfy.utils.pack_latents([v] + parts[1:])[0] if multi else v)

    wrapper._geiru_front = True
    wrapper._prev = prev
    return wrapper


def _set_front(model, orig, until, who):
    """Clone the model and show it `orig` in the keystone slot until step `until` (replaces an earlier one)."""
    m = model.clone()
    prev = m.model_options.get("model_function_wrapper", None)
    if getattr(prev, "_geiru_front", False):
        prev = prev._prev
    lf = getattr(getattr(m, "model", None), "latent_format", None)
    lat = orig.float()
    if lf is not None:
        lat = lf.process_in(lat)                   # the sampler works on the model's own scale of the latent
    m.set_model_unet_function_wrapper(_front_wrapper(lat, int(until), prev, who))
    return m


def _add_restore(model, latent, who):
    originals = latent.get("clown_keyframe_originals") if isinstance(latent, dict) else None
    if model is None or not originals:
        return model
    m = model.clone()
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.OUTER_SAMPLE, "clown_keystone_restore",
                           _restore_wrapper(originals, who))
    return m


def _protection_off(latent):
    """True when Geiru Context's degradation_protection switch is off (no switch upstream = on, as before)."""
    return isinstance(latent, dict) and latent.get("geiru_protection", True) is False


def _load_source(folder, clip, who):
    """Load clip `clip` from a chain's latent folder (clip N is saved as <prefix>_0000N), so source_clip picks the
    latent by itself. Uses Motion Context's Load Latent when that pack is installed, else Geiru Load Latent."""
    cls = None
    try:
        import nodes as comfy_nodes
        cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3MotionContextLoadLatent")
    except Exception:
        cls = None
    if cls is None:
        from .geiru_latent_io import GeiruLoadLatent as cls
    inst = cls()
    out = getattr(inst, getattr(cls, "FUNCTION", "load"))(latent_path=folder, clip_index=int(clip))[0]
    print(f"[{who}] source clip {clip} loaded from {folder}")
    return out


def _frames_before(n_latents):
    return _frames_of(n_latents)

CATEGORY = "Geiru Context Suite"
PLACEMENTS = ["keystone front", "keystone front + back", "capstone front + back", "keystone front + capstone back",
              "capstone front"]


class H3ClownKeyframe:
    """Geiru Keystone: the source clip's (clip 1 by default) keystone / capstone grafted onto every shot."""

    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT", "MODEL")
    RETURN_NAMES = ("av_latent", "model")
    FUNCTION = "graft"
    DESCRIPTION = ("Copies the source clip's first latent (clip 1 by default: frame 0, the clean start of the chain, before "
                   "any drift) into the start of this shot and locks it, so every shot starts from a clean, detailed frame. Put "
                   "it after Geiru Context, right before the sampler. Feed the source clip from a Load Latent fixed on that clip "
                   "(outside the Chain group), and set source_clip to the same number. With Geiru Context in front and the "
                   "model plugged through, the real latent 0 is put back after sampling; otherwise trim the first frame of each "
                   "shot when you stitch. With shot_number plugged in, nothing happens on the source clip's shot or earlier.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "The shot's AV latent (after Geiru Context / Geiru Anchoring)."}),
                "enabled": ("BOOLEAN", {"default": True, "label_on": "on - graft the keystone / capstone", "label_off": "off - pass through"}),
                "placement": (PLACEMENTS, {"default": PLACEMENTS[0],
                                           "tooltip": "keystone = the source clip's first latent (frame 0). capstone = its last "
                                                      "single-frame latent (first latent of its last 17-frame block). front = this "
                                                      "shot's latent 0, back = this shot's last single-frame slot."}),
                "source_clip": ("INT", {"default": 1, "min": 1, "max": 99999,
                                        "tooltip": "The clip the keystone / capstone come from (clip 1 by default). Set the "
                                                   "Load Latent feeding Keystone to the same clip. Switch to a newer clip when "
                                                   "the scene changes. With shot_number plugged in, shots up to and including "
                                                   "this clip pass through."}),
            },
            "optional": {
                "keyframe": ("LATENT", {"lazy": True,
                                        "tooltip": "The source clip (a Load Latent fixed on the clip set in source_clip, clip 1 by "
                                                   "default): where the keystone (its first latent) and capstone (its last "
                                                   "single-frame latent) come from."}),
                "shot_number": ("INT", {"forceInput": True, "tooltip": "From Geiru Shot Counter. Skips the source clip's "
                                                                       "shot and earlier."}),
                "latent_folder": ("STRING", {"default": "h3_context",
                                             "tooltip": "The folder your chain saves its latents in (the Save Latent "
                                                        "filename folder, e.g. h3_context). When set, Keystone loads "
                                                        "source_clip from it itself, so source_clip is the only number "
                                                        "to change, and the source clip input isn't needed. Empty = use "
                                                        "the source clip input."}),
                "model": ("MODEL", {"tooltip": "Plug the model through here (model out -> guider) so the chain's real "
                                               "latent 0 is put back into the output after sampling. The back and "
                                               "late lock need it too."}),
                "front_late_lock": ("INT", {"default": 0, "min": 0, "max": 200,
                                            "tooltip": "Steps before the front latent (keystone or capstone) comes in. "
                                                       "Until then the model sees the chain's own latent 0 (the normal "
                                                       "context frame) there. 4 of 8 = steps 1-4 context frame, 5-8 "
                                                       "keystone. 0 = from the first step. Needs the model plugged in."}),
                "back_late_lock": ("INT", {"default": 4, "min": 0, "max": 200,
                                           "tooltip": "Steps before the back latent (keystone or capstone) is tacked on, "
                                                      "for placements with a back. 4 of 8 = steps 1-4 without, 5-8 with. "
                                                      "0 = from the first step. Needs the model plugged in."}),
            },
        }

    def check_lazy_status(self, enabled=True, shot_number=None, keyframe=None, source_clip=1, latent_folder="", **kw):
        if not bool(enabled):
            return []
        if shot_number is not None and int(shot_number) <= int(source_clip):
            return []
        if str(latent_folder or "").strip():
            return []                                   # loaded from the folder, the input isn't needed
        return ["keyframe"] if keyframe is None else []

    def graft(self, latent, enabled=True, keyframe=None, shot_number=None,
              placement="keystone front", model=None, source_clip=1, latent_folder="",
              front_late_lock=0, back_late_lock=0, **_old):
        # (a prompt saved before the late lock settings existed has neither: both from the first step, as it was)
        who = "Geiru Keystone"
        key_late = max(0, int(front_late_lock or 0))
        cap_late = max(0, int(back_late_lock or 0))
        if not bool(enabled):
            print(f"[{who}] off - latent passed through")
            return (latent, model)
        if _protection_off(latent):
            print(f"[{who}] degradation protection is off on Geiru Context - latent passed through")
            return (latent, model)
        src_n = int(source_clip)
        if shot_number is not None and int(shot_number) <= src_n:
            print(f"[{who}] shot {shot_number} is the source clip (clip {src_n}) or earlier - nothing to graft yet, "
                  "latent passed through")
            return (latent, model)
        if str(latent_folder or "").strip():
            keyframe = _load_source(str(latent_folder).strip(), src_n, who)
        if not _has_samples(keyframe):
            print(f"[{who}] no source clip latent - latent passed through")
            return (latent, model)
        samples = latent["samples"]
        packed = NestedTensor is not None and isinstance(samples, NestedTensor)
        parts = _split(samples)
        vi = max(range(len(parts)), key=lambda i: parts[i].ndim)
        video = parts[vi]
        if video.ndim != 5:
            raise ValueError(f"{who}: expected a 5-D video latent [B, C, T, H, W], got {tuple(video.shape)}.")
        ks = keyframe["samples"]
        if isinstance(ks, (list, tuple)):
            ks = [p for p in ks if p is not None]
        kparts = _split(ks)
        src = max(kparts, key=lambda p: p.ndim)
        if src.ndim != 5 or src.shape[1] != video.shape[1] or src.shape[3:] != video.shape[3:]:
            raise ValueError(f"{who}: source clip latent {tuple(src.shape)} doesn't match this shot {tuple(video.shape)} "
                             "(same model and resolution needed).")
        old_masks = _carry_masks(latent, list(parts), packed, vi)
        old_vmask = old_masks[vi]
        original_0 = video[:, :, 0:1].clone()   # the chain's own latent 0 (Geiru Context's held frame)
        held_0 = old_vmask.shape == video.shape and float(old_vmask[:, :, 0:1].max()) < 0.5
        video = video.clone()
        key_src = 0                                          # keystone: the source clip's first latent
        cap_src = 5 * ((int(src.shape[2]) - 1) // 5)         # capstone: its last single-frame latent
        back = 5 * ((int(video.shape[2]) - 1) // 5)          # this shot's last single-frame slot
        pick = {"keystone front": (key_src, None),
                "keystone front + back": (key_src, key_src),
                "capstone front + back": (cap_src, cap_src),
                "keystone front + capstone back": (key_src, cap_src),
                "capstone front": (cap_src, None)}.get(placement, (key_src, None))
        front_src, back_src = pick
        if back_src is not None and back <= 0:
            back_src = None
        if back_src is not None and latent.get("geiru_anchored"):
            back_src = None
            print(f"[{who}] Geiru Anchoring holds the end of this shot - nothing tacked onto the back (front still used)")
        slots = [(0, front_src)]
        back_lat = src[:, :, back_src:back_src + 1].clone() if back_src is not None else None
        for dst, s_i in slots:
            video[:, :, dst:dst + 1] = src[:, :, s_i:s_i + 1].to(device=video.device, dtype=video.dtype)
        parts[vi] = video
        masks = _carry_masks(latent, parts, packed, vi)
        vmask = masks[vi]
        vmask = torch.ones_like(video) if vmask.shape != video.shape else vmask.clone()
        for dst, _ in slots:
            vmask[:, :, dst:dst + 1] = 0.0                    # locked
        masks[vi] = vmask
        name = lambda i: "keystone" if i == key_src else "capstone"
        note = ", ".join(f"{name(s_i)} (clip {src_n} latent {s_i}) -> latent {dst} = frame {_frames_before(dst)}" for dst, s_i in slots)
        if back_lat is not None:
            note += f", {name(back_src)} (clip {src_n} latent {back_src}) tacked onto the back"
        out = _pack(latent, parts, masks, packed, who)
        out["clown_keyframe_slots"] = [int(dst) for dst, _ in slots]   # what was grafted (read by Geiru Keystone Attention)
        if back_lat is not None:
            out["clown_keyframe_back"] = back_lat                       # tacked on by the model patch, never written in
        if held_0:
            originals = dict(latent.get("clown_keyframe_originals") or {})   # keep what Context Noise stored
            originals[0] = original_0
            out["clown_keyframe_originals"] = originals                    # always put back after sampling
        print(f"[{who}] shot {shot_number}: {placement}: {note}")
        if held_0 and model is None:
            print(f"[{who}] plug the model through Keystone to put the real latent 0 back after sampling")
        m = model
        if back_lat is not None:
            if model is None:
                print(f"[{who}] the back needs the model plugged through Keystone")
            else:
                m = _set_tack(m, back_lat, cap_late, who)
                if cap_late > 0:
                    print(f"[{who}] back late lock: {name(back_src)} tacked onto the back from step {cap_late + 1}")
        if key_late > 0:
            if model is None:
                print(f"[{who}] front late lock needs the model plugged through Keystone - locked from the first step")
            elif not held_0:
                print(f"[{who}] front late lock: Geiru Context isn't holding latent 0 on this shot, so there is no "
                      "context frame to show - locked from the first step")
            else:
                m = _set_front(m, original_0, key_late, who)
                print(f"[{who}] front late lock: the chain's own latent 0 for steps 1-{key_late}, "
                      f"{name(front_src)} from step {key_late + 1}")
        return (out, _add_restore(m, out, who))


NODE_CLASS_MAPPINGS = {"H3ClownKeyframe": H3ClownKeyframe}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ClownKeyframe": "Geiru Keystone"}
