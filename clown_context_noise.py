"""Geiru Context Noise: ethanfel's (Lumifel's) context noise, as a node in the Geiru Context Suite.

The idea is ethanfel's. On the Banodoco Discord (Aug 2026) he described recalculating "how much of the sampler's current
noise to apply to the context every sampling steps, while fading that treatment to zero near the end of the context so
the join stays clean". His own nodes are in https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop (Drift-Control).
All credit to him for it; this node just does the same thing on Geiru Context's held frames, so it can sit next to
Geiru Keystone.

Instead of handing the held frames to H3 fully clean at every step, give them some of the sampler's current noise, more
at the start of the held context and fading to none at its end, so the frames right next to the new ones stay clean.

H3 already supports this through partial masks: a mask value m puts a held row at m x the current noise level (the
model is told so too), and the sampler mixes it with the clean latent by the same amount. So this node just sets the
held latents' mask values on a ramp. After sampling, the real held latents are put back, so the join lines up.

fade = ethanfel is his whole drift_control recipe, the same as in Geiru Hybrid Windows: the noise stays full across the
held frames, steps down over the last 4 latents (0.75, 0.5, 0.25, 0), and at every step is also scaled by the next noise
level / the current one. That scaling happens on the model, so that choice needs the model plugged through.

Wire it after Geiru Context (and before Geiru Keystone, which keeps latent 0 clean and locked), and plug the model
through so the real latents can be put back. Geiru Context's degradation_protection switch turns it on and off.
"""
import torch

from .nodes import _split, _carry_masks, _pack, NestedTensor
from .clown_keyframe import _add_restore

CATEGORY = "Geiru Context Suite"
WHO = "Geiru Context Noise"
FADES = ["linear", "ease", "ethanfel"]


def _weight(i, n, fade):
    """How much noise the i-th of n held latents gets: 1 at the start of the held context, 0 at the join."""
    if fade == "ethanfel":                            # his drift_control: full, then .75 / .5 / .25 / 0 over the last 4
        return min(1.0, (n - 1 - i) / 4.0)
    pos = i / max(1, n - 1)
    return (1.0 - pos) if fade == "linear" else (1.0 - pos) ** 2


def _matched_noise(model, latents):
    """ethanfel's matched_noise_ratio: at every step the noise on these held latents is scaled by next sigma / current
    sigma. Latents that are locked for a pass (mask 0) stay locked."""
    if model is None or not latents:
        return model
    import comfy.utils
    latents = sorted(int(t) for t in latents)
    m = model.clone()
    prev = m.model_options.get("denoise_mask_function")

    def fn(sigma, mask, extra_options):
        if prev is not None:
            mask = prev(sigma, mask, extra_options)
        sigmas = extra_options.get("sigmas")
        obj, shapes = extra_options.get("model"), None
        for _ in range(4):
            shapes = getattr(obj, "latent_shapes", None)
            if shapes or obj is None:
                break
            obj = getattr(obj, "inner_model", None)
        if sigmas is None:
            return mask
        multi = bool(shapes) and len(shapes) > 1
        if not multi and mask.ndim != 5:
            return mask
        sg, now = sigmas.float().cpu(), float(torch.as_tensor(sigma).flatten()[0])
        i = int(torch.argmin((sg - now).abs()))
        nxt = float(sg[i + 1]) if i + 1 < len(sg) else 0.0
        ratio = max(0.0, min(1.0, nxt / now)) if now > 0 else 0.0
        parts = [p.clone() for p in comfy.utils.unpack_latents(mask, shapes)] if multi else [mask.clone()]
        video = max(parts, key=lambda p: p.ndim)
        for t in latents:
            if t < video.shape[2]:
                video[:, :, t] *= ratio
        return comfy.utils.pack_latents(parts)[0] if multi else parts[0]

    m.model_options["denoise_mask_function"] = fn
    return m


def _context_latents(latent):
    """The video latents Geiru Context held from the last clip, as a set (empty on the first shot). None when Geiru
    Context isn't in front: then every locked frame counts as held, as before."""
    if not isinstance(latent, dict) or "geiru_held" not in latent:
        return None
    if not latent["geiru_held"]:
        return set()
    hm = latent.get("geiru_held_map")
    if isinstance(hm, dict):
        d0 = int(hm.get("dst", 0))
        return set(range(d0, d0 + int(hm.get("n", 0) or 0)))
    note = latent.get("geiru_held_latents")
    return None if note is None else set(int(i) for i in note)


def _ramp(latent, strength, skip_first, shape):
    samples = latent["samples"]
    packed = NestedTensor is not None and isinstance(samples, NestedTensor)
    parts = _split(samples)
    vi = max(range(len(parts)), key=lambda i: parts[i].ndim)
    video = parts[vi]
    if video.ndim != 5:
        raise ValueError(f"{WHO}: expected a 5-D video latent [B, C, T, H, W], got {tuple(video.shape)}.")
    masks = _carry_masks(latent, list(parts), packed, vi)
    vm = masks[vi]
    if vm.shape != video.shape:
        return latent, {}
    T = int(video.shape[2])
    held = [t for t in range(T) if float(vm[:, :, t:t + 1].max()) < 0.5]
    context = _context_latents(latent)
    if context is not None:                           # other locked frames (a masked video's kept frames) are left alone
        held = [t for t in held if t in context]
    if skip_first and held and held[0] == 0:
        held = held[1:]
    if not held:
        return latent, {}
    n = len(held)
    vm = vm.clone()
    originals = dict(latent.get("clown_keyframe_originals") or {})
    values = {}
    for i, t in enumerate(held):
        m = float(strength) * _weight(i, n, shape)    # most at the start of the held context, none at its end (the join)
        if m <= 0.0:
            continue
        vm[:, :, t:t + 1] = m
        values[t] = round(m, 3)
        originals.setdefault(t, video[:, :, t:t + 1].clone())
    masks[vi] = vm
    out = _pack(latent, parts, masks, packed, WHO)
    out["clown_keyframe_originals"] = originals
    return out, values


class H3ClownContextNoise:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT", "MODEL")
    RETURN_NAMES = ("av_latent", "model")
    FUNCTION = "noise"
    DESCRIPTION = ("Gives the held frames some of the sampler's current noise at every step instead of handing them over "
                   "fully clean: most at the start of the held context, fading to none at the join. The real held "
                   "latents are put back after sampling. Put it after Geiru Context, before Geiru Keystone, and plug the "
                   "model through.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "From Geiru Context."}),
                "enabled": ("BOOLEAN", {"default": True}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "How much of the current noise the first held latent gets (1 = the "
                                                  "same noise level as the new frames). Fades to 0 at the join."}),
                "fade": (FADES, {"default": "linear",
                                 "tooltip": "How the noise fades to clean at the join. linear = an even fade. ease = drops "
                                            "off faster near the start. ethanfel = his drift_control recipe: full on the "
                                            "held frames, stepping down over the last 4 latents, and scaled every step by "
                                            "the next noise level. ethanfel needs the model plugged through."}),
                "skip_first": ("BOOLEAN", {"default": True,
                                           "tooltip": "Leave latent 0 alone (for Geiru Keystone's clean frame 0)."}),
            },
            "optional": {
                "model": ("MODEL", {"tooltip": "Plug the model through so the real held latents are put back."}),
            },
        }

    def noise(self, latent, enabled=True, strength=1.0, fade="linear", skip_first=True, model=None):
        if not bool(enabled) or float(strength) <= 0:
            print(f"[{WHO}] off - latent passed through")
            return (latent, model)
        if isinstance(latent, dict) and latent.get("geiru_protection", True) is False:
            print(f"[{WHO}] degradation protection is off on Geiru Context - latent passed through")
            return (latent, model)
        out, values = _ramp(latent, strength, bool(skip_first), fade)
        if not values:
            print(f"[{WHO}] nothing held (first shot?) - latent passed through")
            return (latent, model)
        if fade == "ethanfel":
            if model is None:
                raise ValueError(f"{WHO}: fade is set to ethanfel, which works on the model at every step. Plug the model "
                                 "through this node, or pick linear or ease.")
            model = _matched_noise(model, values)
        print(f"[{WHO}] held latents get part of the current noise: {values} ({fade}, fading to clean at the join)"
              + ("" if model is not None else " - plug the model through to put the real ones back"))
        return (out, _add_restore(model, out, WHO))


NODE_CLASS_MAPPINGS = {"H3ClownContextNoise": H3ClownContextNoise}
NODE_DISPLAY_NAME_MAPPINGS = {"H3ClownContextNoise": "Geiru Context Noise"}
