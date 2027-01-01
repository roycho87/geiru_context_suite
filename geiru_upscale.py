"""Geiru Upscale, Geiru Decode, Geiru Protection Override and Geiru Upscale LoRA.

The upscale pass of a Geiru Context chain in a few nodes. Geiru Upscale reads the clip Geiru Save Latent saved (its
latent, sound, conditioning and protection settings), finds the previous upscaled clip by itself, upscales, redraws the
last steps, puts the join back and saves the upscaled latent.

CREDIT
- NikoDemon80 (H3 Motion Context): the chain upscale method, and clips that carry their own conditioning.
- bbaudio-2025 (Comfyui-MMH3-UltimateUpscale, MIT): the tiled, jointly stepped redraw.
- LBH-123-AI: the H3 latent upscaler model. It runs through ComfyUI's own support for it.
- ethanfel (Lumifel): context noise.
The tile, noise and overlap maths is in geiru_upscale_tools.py. The protection is Geiru Keystone's and Geiru Keystone
Attention's own code, called from here.

HOW THE STEPS COUNT
Every step number (use_on_steps, keystone_step, capstone_step) counts on the whole schedule, the way the low-res clip
counts them. With steps 8 and redraw_steps 2 only steps 7 and 8 run, so "step 8" is the last one, and a capstone that
comes in after 4 steps is there for both.
"""
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import torch

import comfy.model_management
import comfy.nested_tensor
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths
import latent_preview

from . import geiru_clip_record as clip_record
from .clown_keyframe import _set_front, _set_tack
from .geiru_latent_io import _write_safetensors
from .geiru_upscale_tools import (
    TOKEN_CEILING, _streams, axis_tiles, chain_audio_noise, chain_video_noise, clean_refs, crop_keyframes, feather,
    guider as _guider, overlap_plan, previous_slice, solve_grid, tokens_per_forward)
from .keystone_attention import GeiruKeystoneAttention
from .nodes import _frames_of

CATEGORY = "Geiru Context Suite"
UP = "Geiru Upscale"
DEC = "Geiru Decode"
FOLLOW = "follow latent notes"
CUSTOM = "custom protection settings"
LIGHTING = "31-33, 36-44, 47"
BLOCK_MODES = ["lighting blocks", "custom blocks"]
TAKE_FROM = ["context slice", "whole pie"]
FADES = ["linear", "ease", "ethanfel"]
TILE_OVERLAP, MIN_TILE = 128, 256
FPS = 24
NOTES_EVENT = "geiru_suite_upscale_notes"

# the protection settings, in Geiru Hybrid Windows' names, order and defaults
DEFAULTS = {
    "source_clip": 1, "keystone_swap": False, "keystone_step": 0, "keystone_attention": False, "balance": 10.0,
    "take_from": "context slice", "block_mode": "lighting blocks", "blocks": LIGHTING, "head_chunks": 0,
    "back_capstone": False, "capstone_step": 4, "context_noise": False, "context_noise_strength": 1.0,
    "context_noise_fade": "linear"}


# what is read from the saved notes (a wire on anything else, like the latent or the model, doesn't matter)
NOTE_SETTINGS = set(DEFAULTS) | {
    "head_frames", "drop_last", "drop_first", "first_shot", "degradation_protection", "enabled", "placement",
    "front_late_lock", "back_late_lock", "strength", "fade"}


def _nested(*parts):
    return comfy.nested_tensor.NestedTensor(tuple(parts))


# ===========================================================================
# steps
# ===========================================================================

def parse_steps(text):
    """"7-8" / "8" / "3, 4" -> a set of step numbers (from 1). Empty or "all" -> None, every step."""
    text = str(text or "").strip().lower()
    if text in ("", "all"):
        return None
    out = set()
    for piece in re.split(r"[,\s]+", re.sub(r"\s*-\s*", "-", text)):
        if not piece:
            continue
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", piece)
        if not m:
            raise ValueError(f"Geiru Upscale LoRA: use_on_steps {text!r} isn't a list of steps. Type 8, or 7-8, or "
                             "3, 4, or all.")
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        out.update(range(min(a, b), max(a, b) + 1))
    if not out or min(out) < 1:
        raise ValueError("Geiru Upscale LoRA: use_on_steps starts at step 1.")
    return out


def plan_segments(first, steps, loras, one_by_one):
    """[(start, end, indexes of the LoRAs on)]: steps start..end-1 (from 0) that can run in one sampler call.
    A new call starts whenever the LoRAs change; with tiles every step is its own call."""
    out = []
    for s in range(first, steps):
        on = tuple(i for i, l in enumerate(loras) if l["steps"] is None or s + 1 in l["steps"])
        if out and not one_by_one and out[-1][2] == on:
            out[-1] = (out[-1][0], s + 1, on)
        else:
            out.append((s, s + 1, on))
    return out


def segment_shift(loras, on):
    """The video shift the LoRAs in this stretch of steps ask for. 0 = none does, the model keeps its own."""
    want = {}
    for i in on:
        v = float(loras[i].get("shift") or 0.0)
        if v > 0:
            want.setdefault(v, loras[i]["name"])
    if len(want) > 1:
        raise ValueError(f"{UP}: two LoRAs on the same step ask for different shifts ("
                         + ", ".join(f"{n}: {v:g}" for v, n in want.items())
                         + "). A step has one shift. Give them the same one, or set one of them to 0.")
    return next(iter(want), 0.0)


def shifted_model(model, shift):
    """The model with this video shift. The sound keeps the shift it has."""
    from comfy_extras.nodes_minimax_h3 import MiniMaxH3SigmaShift
    audio = getattr(model.get_model_object("model_sampling"), "audio_shift", None)
    return MiniMaxH3SigmaShift.execute(model, float(shift), 3.0 if audio is None else float(audio)).args[0]


def _schedule(model, scheduler, steps):
    sigmas = comfy.samplers.calculate_sigmas(model.get_model_object("model_sampling"), scheduler, steps).cpu()
    if len(sigmas) - 1 < steps:
        raise ValueError(f"{UP}: the {scheduler} scheduler gave {len(sigmas) - 1} steps instead of {steps}. "
                         "Pick another scheduler.")
    return sigmas


def mix_sigmas(sigmas, first, segments, shifts, by_shift):
    """Every step starts at the noise level its own shift gives it, and ends where the next step starts, so the calls
    join up with no jump in noise. by_shift: shift -> the whole schedule with that shift."""
    out = sigmas.clone()
    for (a, b, _), shift in zip(segments, shifts):
        if shift:
            out[a:b] = by_shift[shift][a:b]
    for s in range(first, len(out) - 1):
        if not float(out[s + 1]) < float(out[s]):
            raise ValueError(f"{UP}: with these shifts step {s + 2} would start with more noise ({float(out[s + 1]):.2f}) "
                             f"than step {s + 1} ({float(out[s]):.2f}). Bring the shifts closer together, or use the "
                             "same shift on both steps.")
    return out


# ===========================================================================
# the saved clip and its notes
# ===========================================================================

def _under_output(path, who):
    root = os.path.realpath(folder_paths.get_output_directory())
    p = str(path or "").strip().strip('"').strip("'")
    full = os.path.realpath(p if os.path.isabs(p) else os.path.join(root, p))
    if os.path.commonpath([os.path.normcase(root), os.path.normcase(full)]) != os.path.normcase(root):
        raise ValueError(f"{who}: {p!r} is outside ComfyUI's output folder.")
    return full


def read_clip(path, conditioning=True):
    """(video, audio, conditioning or None, labels) of a clip Geiru Save Latent saved."""
    from safetensors import safe_open
    with safe_open(path, framework="pt", device="cpu") as f:
        labels = dict(f.metadata() or {})
        names = set(f.keys())
        if "video" not in names or "audio" not in names:
            raise ValueError(f"{UP}: {path} has no video and audio streams. Wire latent_path from Geiru Save Latent.")
        video, audio = f.get_tensor("video").clone(), f.get_tensor("audio").clone()
        cond = None
        if conditioning and clip_record.COND_LABEL in labels:
            tensors = {k: f.get_tensor(k).clone() for k in names if k.startswith(clip_record.COND_PREFIX)}
            cond = clip_record.unpack_conditioning(tensors, labels[clip_record.COND_LABEL])
    return video, audio, cond, labels


def clip_number(path):
    """The clip's number in its chain, from its file name. 0 = saved outside a chain."""
    name = os.path.basename(path)
    m = re.search(r"_(\d{5,})\.safetensors$", name) or re.search(r"_clip(\d{3,})\.safetensors$", name)
    return int(m.group(1)) if m else 0


def _same_order(settings, names):
    return {k: settings[k] for k in names if k in settings}


def read_notes(labels):
    """What the clip's notes say: ({overlap, drop, first}, protection settings, [things to print])."""
    said = []
    try:
        entries = json.loads(labels.get("geiru_context") or "[]")
        entries = [e for e in entries if isinstance(e, dict)]
    except ValueError:
        entries, said = [], ["its context notes are damaged"]

    def one(*kinds):
        found = [e for e in entries if str(e.get("node")) in kinds]
        if len(found) > 1 and any(e.get("settings") != found[0].get("settings") for e in found[1:]):
            said.append(f"more than one {found[0]['node']} in its workflow, using the first (node {found[0].get('id')})")
        if not found:
            return None
        lost = [w for w in found[0].get("wired") or [] if w in NOTE_SETTINGS]
        if lost:
            said.append(f"{found[0]['node']}: {', '.join(lost)} came through a wire and couldn't be read, so the default "
                        "is used")
        return dict(found[0].get("settings") or {})

    context = one("H3ClownContextExperimental", "GeiruContextExperimental", "GeiruContext")
    keystone = one("H3ClownKeyframe")
    noise = one("H3ClownContextNoise")
    attention = one("GeiruKeystoneAttention")
    hybrid = one("H3ClownHybridWindows")

    chain = {"overlap": 39, "drop": 17, "first": 1}
    if context is not None:
        chain = {"overlap": int(context.get("head_frames", 39)), "drop": int(context.get("drop_last", 17)),
                 "first": int(context.get("first_shot", 1))}
        if int(context.get("drop_first", 0) or 0):
            said.append("its drop_first is not used by the upscale")
    elif labels.get("pin_frames"):
        drop = int(float(labels.get("geiru_drop") or 0))
        chain["overlap"], chain["drop"] = int(float(labels["pin_frames"])) + drop, drop
        if int(float(labels["pin_frames"])) == 0:
            chain["overlap"], chain["drop"] = 39, 17
    else:
        said.append("no Geiru Context settings in it, using an overlap of 39 with drop_last 17")

    p = dict(DEFAULTS, front="keystone", back=None)
    if context is not None and context.get("degradation_protection", True) is False:
        said.append("degradation protection was off on this clip")
        return chain, p, said
    if keystone is None and hybrid is not None:
        p.update(_same_order(hybrid, DEFAULTS))
        p["back"] = "capstone" if p["back_capstone"] else None
        return chain, p, said
    if keystone is not None and keystone.get("enabled", True):
        place = str(keystone.get("placement") or "keystone front")
        front, back = {"keystone front + back": ("keystone", "keystone"),
                       "capstone front + back": ("capstone", "capstone"),
                       "keystone front + capstone back": ("keystone", "capstone"),
                       "capstone front": ("capstone", None)}.get(place, ("keystone", None))
        p.update(keystone_swap=True, front=front, back=back, back_capstone=back is not None,
                 source_clip=int(keystone.get("source_clip", 1)),
                 keystone_step=int(keystone.get("front_late_lock", 0) or 0),
                 capstone_step=int(keystone.get("back_late_lock", 0) or 0))
        if attention is not None:
            if attention.get("enabled", True):
                p["keystone_attention"] = True
                p.update(_same_order(attention, ("balance", "take_from", "block_mode", "blocks", "head_chunks")))
        elif str(labels.get("geiru_notes_version") or "1") == "1":
            p["keystone_attention"] = True
            said.append("saved before Keystone Attention was kept in the notes, so it runs at its default (balance 10)")
    if noise is not None and noise.get("enabled", True):
        p.update(context_noise=True, context_noise_strength=float(noise.get("strength", 1.0)),
                 context_noise_fade=str(noise.get("fade", "linear")))
    return chain, p, said


def custom_settings(override):
    p = dict(DEFAULTS, front="keystone", back=None)
    p.update({k: override[k] for k in DEFAULTS if k in override})
    if p["back_capstone"]:
        p["back"] = "capstone"
    return p


def describe(p):
    bits = []
    if p["keystone_swap"]:
        bits.append(f"{p['front']} from clip {p['source_clip']}"
                    + (f" after {p['keystone_step']} steps" if p["keystone_step"] else ""))
        if p["keystone_attention"]:
            bits.append(f"keystone attention x{float(p['balance']):g}")
    if p["back"]:
        bits.append(f"{p['back']} on the back after {p['capstone_step']} steps")
    if p["context_noise"]:
        bits.append(f"context noise {float(p['context_noise_strength']):g} {p['context_noise_fade']}")
    return ", ".join(bits) or "nothing on"


# ===========================================================================
# protection
# ===========================================================================

def noise_ramp(held_steps, strength, fade):
    """{latent: mask value} for the held latents after latent 0: most noise at the start, none at the join."""
    held = list(range(1, int(held_steps)))
    out = {}
    for i, t in enumerate(held):
        if fade == "ethanfel":
            k = len(held) - 1 - i
            w = 1.0 if k >= 4 else k / 4.0
        else:
            w = 1.0 - i / max(1, len(held) - 1)
            if fade == "ease":
                w *= w
        if float(strength) * w > 0:
            out[t] = float(strength) * w
    return out


def _ratio_model(model, values):
    """ethanfel's matched noise ratio: the noised held latents mix at next / current noise level, every step."""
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
        if sigmas is None or not shapes:
            return mask
        sg, s = sigmas.float().cpu(), float(torch.as_tensor(sigma).flatten()[0])
        i = int(torch.argmin((sg - s).abs()))
        nxt = float(sg[i + 1]) if i + 1 < len(sg) else 0.0
        r = max(0.0, min(1.0, nxt / s)) if s > 0 else 0.0
        parts = [p.clone() for p in comfy.utils.unpack_latents(mask, shapes)]
        for t, v in values.items():
            parts[0][:, :, t] = v * r
        return comfy.utils.pack_latents(parts)[0]

    m.model_options["denoise_mask_function"] = fn
    return m


def _stone(video, which):
    """The source clip's keystone (first latent) or capstone (its last single-frame latent)."""
    i = 0 if which == "keystone" else 5 * ((int(video.shape[2]) - 1) // 5)
    return video[:, :, i:i + 1].clone()


# ===========================================================================
# upscaling and sampling
# ===========================================================================

def upscale_latent(video, model_name, scale):
    """The whole clip through the H3 latent upscaler, with ComfyUI's own support for it. Snaps to 32 pixels."""
    h, w = int(video.shape[3]), int(video.shape[4])
    size = tuple(int(x * float(scale) / 2.0 + 0.5) * 2 for x in (h, w))
    if size == (h, w):
        return video
    try:
        from comfy.ldm.minimax.latent_upscaler import MiniMaxH3LatentUpscaler
        from comfy_extras.nodes_hunyuan import LatentUpscaleModelLoader
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3LatentUpscaleWithModel
    except ImportError as e:
        raise RuntimeError(f"{UP}: this ComfyUI can't run the H3 latent upscaler yet. Update ComfyUI. ({e})") from e
    model = LatentUpscaleModelLoader.execute(model_name).args[0]
    if not isinstance(getattr(model, "model", None), MiniMaxH3LatentUpscaler):
        raise ValueError(f"{UP}: {model_name} is not a MiniMax H3 latent upscaler.")
    out = MiniMaxH3LatentUpscaleWithModel.execute(model, {"samples": video}, size[1] * 16, size[0] * 16).args[0]
    out = out["samples"].to(device="cpu", dtype=torch.float32)
    del model
    comfy.model_management.soft_empty_cache()
    return out


def _load_loras(loras):
    files = {}
    for l in loras:
        path = folder_paths.get_full_path("loras", l["name"])
        if not path:
            raise ValueError(f"{UP}: the LoRA {l['name']} is not in models/loras.")
        if path not in files:
            files[path] = comfy.utils.load_torch_file(path, safe_load=True)
        l["file"] = files[path]


def _sample(model, cond, video, audio, vmask, vnoise, anoise, sampler, sigmas, seed):
    amask = torch.zeros_like(audio)                       # the sound is there to be heard, never changed
    guider = _guider(model, cond)
    callback = latent_preview.prepare_callback(guider.model_patcher, sigmas.shape[-1] - 1)
    out = guider.sample(_nested(vnoise, anoise), _nested(video, audio), sampler, sigmas,
                        denoise_mask=_nested(vmask, amask), callback=callback,
                        disable_pbar=not comfy.utils.PROGRESS_BAR_ENABLED, seed=seed)
    return out.unbind()[0].to(device="cpu", dtype=torch.float32)


def redraw(model, cond, video, audio, sampler_name, scheduler, steps, redraw_steps, seed, clip, ov_steps, loras,
           tiling, token_budget, held, orig_0, prot, back):
    """Sample the last redraw_steps of the schedule over the upscaled clip and return the new video latent.
    held: the clean latents locked at the start (with the keystone already in latent 0), or None."""
    _, c, t, h, w = (int(x) for x in video.shape)
    steps = int(steps)
    redraw_steps = max(1, min(int(redraw_steps), steps))
    first = steps - redraw_steps
    sigmas = _schedule(model, scheduler, steps)

    # tiles (one when tiling is off)
    whole = tokens_per_forward(w * 16, h * 16, t)
    if tiling:
        got = solve_grid(w * 16, h * 16, t, TILE_OVERLAP, int(token_budget), MIN_TILE)
        if got is None:
            raise ValueError(f"{UP}: no tiles fit {int(token_budget)} tokens on this clip. Raise token_budget.")
        gr, gc, tw, th, ow, oh = got
        rows, trows, rovl = axis_tiles(h, th // 16, oh // 16)
        cols, tcols, covl = axis_tiles(w, tw // 16, ow // 16)
        print(f"[{UP}] {gr}x{gc} tiles of {tw}x{th}, {tokens_per_forward(tw, th, t)} tokens each")
    else:
        rows, trows, rovl, cols, tcols, covl = [0], [h], [0], [0], [w], [0]
        print(f"[{UP}] whole frame, no tiles: {whole} tokens")
        if whole > TOKEN_CEILING:
            print(f"[{UP}] NOTE: INT8 models with fast kernels have crashed above about {TOKEN_CEILING} tokens. If "
                  "ComfyUI crashes or runs out of memory here, turn tiling on.")
    cond = clean_refs(cond)
    tiles = []
    for i, r0 in enumerate(rows):
        for j, c0 in enumerate(cols):
            tr, tc = trows[i], tcols[j]
            m = feather(tr, tc, rovl[i] or (rovl[-1]), covl[j] or (covl[-1]), top=i > 0, left=j > 0,
                        bottom=i < len(rows) - 1, right=j < len(cols) - 1, device="cpu")
            tiles.append((slice(r0, r0 + tr), slice(c0, c0 + tc), crop_keyframes(cond, h, w, r0, c0, tr, tc),
                          m[None, None, None]))

    segments = plan_segments(first, steps, loras, len(tiles) > 1)
    used = {i for s in segments for i in s[2]}
    shifts = [segment_shift(loras, on) for _, _, on in segments]
    if any(shifts):
        by_shift = {v: _schedule(shifted_model(model, v), scheduler, steps) for v in set(shifts) if v}
        sigmas = mix_sigmas(sigmas, first, segments, shifts, by_shift)
        for (a, b, _), v in zip(segments, shifts):
            for k in range(a, b):
                print(f"[{UP}] step {k + 1}: shift {f'{v:g}' if v else 'from the model'}, starts at "
                      f"{float(sigmas[k]):.3f} noise")
    for i, l in enumerate(loras):
        if i in used:
            on = [s + 1 for a, b, k in segments if i in k for s in range(a, b)]
            print(f"[{UP}] LoRA {l['name']} at {l['strength']:g} on step {', '.join(map(str, on))} of {steps}")
        else:
            print(f"[{UP}] LoRA {l['name']} is NOT used: its steps ({l['text']}) are not redrawn. Only steps "
                  f"{first + 1}-{steps} run. Raise redraw_steps or change use_on_steps.")
    _load_loras([loras[i] for i in sorted(used)])

    n_hold = 0 if held is None else int(held.shape[2])
    ramp = noise_ramp(n_hold, prot["context_noise_strength"], prot["context_noise_fade"]) \
        if prot is not None and n_hold and prot["context_noise"] else {}
    if ramp:
        print(f"[{UP}] context noise on the held latents: { {k: round(v, 3) for k, v in ramp.items()} }")
        if prot["context_noise_fade"] == "ethanfel":
            model = _ratio_model(model, ramp)
    locked = prot is not None and prot["keystone_swap"] and orig_0 is not None

    nv, _ = chain_video_noise(seed, clip, ov_steps, video)
    na = chain_audio_noise(seed, clip, audio)
    sampler = comfy.samplers.sampler_object(sampler_name)
    x = video.clone()
    if held is not None:
        x[:, :, :n_hold] = held
    lora_models = {}
    last_model = model
    for (a, b, on), shift in zip(segments, shifts):
        base = lora_models.get(on)
        if base is None:
            base = shifted_model(model, shift) if shift else model
            for i in on:
                base, _ = comfy.sd.load_lora_for_models(base, None, loras[i]["file"], loras[i]["strength"], 0)
            if locked and prot["keystone_attention"]:
                note = {"clown_keyframe_slots": [0], "geiru_held_latents": list(range(n_hold))}
                if back is not None:
                    note["clown_keyframe_back"] = back
                base = GeiruKeystoneAttention().patch(
                    base, note, float(prot["balance"]), prot["block_mode"], prot["blocks"], True, prot["take_from"],
                    int(prot["head_chunks"]))[0]
            lora_models[on] = base
        # A later call goes on from the half-finished picture, so its free latents get no new noise. The held latents
        # and the sound are clean in it, so they get theirs again: every step sees them as one long run would.
        noise = nv
        if a > first:
            noise = torch.zeros_like(nv)
            noise[:, :, :n_hold] = nv[:, :, :n_hold]
        acc = torch.zeros_like(x) if len(tiles) > 1 else None
        wsum = torch.zeros((1, 1, 1, h, w)) if len(tiles) > 1 else None
        for rs, cs, tcond, feath in tiles:
            comfy.model_management.throw_exception_if_processing_interrupted()
            m = base
            if locked and prot["keystone_step"] > a:
                m = _set_front(m, orig_0[:, :, :, rs, cs], prot["keystone_step"] - a, UP)
            if back is not None and prot["capstone_step"] < b:
                m = _set_tack(m, back[:, :, :, rs, cs], max(0, prot["capstone_step"] - a), UP)
            xt = x[:, :, :, rs, cs].contiguous()
            mask = torch.ones_like(xt)
            mask[:, :, :n_hold] = 0.0
            for k, v in ramp.items():
                mask[:, :, k] = v
            out = _sample(m, tcond, xt, audio, mask, noise[:, :, :, rs, cs].contiguous(), na, sampler,
                          sigmas[a:b + 1], int(seed))
            last_model = m
            if acc is None:
                acc = out
            else:
                acc[:, :, :, rs, cs] += out * feath
                wsum[:, :, :, rs, cs] += feath
        x = acc if wsum is None else acc / wsum.clamp(min=1e-8)
        if held is not None:
            x[:, :, :n_hold] = held
    for l in loras:
        l.pop("file", None)
    comfy.model_management.unload_model_and_clones(last_model, unload_additional_models=False)
    comfy.model_management.soft_empty_cache()
    return x


def _send_notes(override, p, clip):
    """Show the clip's protection settings in the greyed-out settings of Geiru Protection Override."""
    try:
        from server import PromptServer
        PromptServer.instance.send_sync(NOTES_EVENT, {
            "node": str(override.get("node_id")), "clip": int(clip), "values": {k: p[k] for k in DEFAULTS}})
    except Exception as e:                                # only a display, never stops the upscale
        logging.warning("[%s] couldn't show the notes: %s", UP, e)


class GeiruUpscale:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("upscaled_latent",)
    FUNCTION = "run"
    DESCRIPTION = ("Upscales a clip right after Geiru Save Latent saved it. Reads the clip's latent, sound, prompt, "
                   "references and protection settings from its file, continues from the previous upscaled clip by "
                   "itself, redraws the last steps and saves the upscaled latent. Send the output to Geiru Decode.")

    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("latent_upscale_models")
        best = [m for m in models if "minimax_h3_latent_upscaler_3d" in m.lower()]
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The H3 model, with any LoRAs you want on the whole redraw. The clip's "
                                               "own LoRAs are not loaded."}),
                "latent_path": ("STRING", {"forceInput": True, "tooltip": "From Geiru Save Latent."}),
                "upscaler_model": (models, {**({"default": best[0]} if best else {}),
                                            "tooltip": "The H3 latent upscaler, from models/latent_upscale_models."}),
                "scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 4.0, "step": 0.05,
                                    "tooltip": "How much bigger. Snaps to 32 pixels. Same for the whole chain."}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 200,
                                  "tooltip": "The length of the whole schedule. Only the last redraw_steps run."}),
                "redraw_steps": ("INT", {"default": 2, "min": 1, "max": 200,
                                         "tooltip": "How many steps at the end of the schedule are redrawn. More = "
                                                    "more new detail and more change."}),
                "sampler": (comfy.samplers.KSampler.SAMPLERS, {"default": "er_sde"}),
                "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "beta"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": False,
                                 "tooltip": "One seed for the whole chain."}),
                "protection": ("BOOLEAN", {"default": True, "label_on": "on", "label_off": "off",
                                           "tooltip": "Use the degradation protection the clip was made with (or Geiru "
                                                      "Protection Override's, when it's plugged in). Off = plain upscale."}),
                "tiling": ("BOOLEAN", {"default": False, "label_on": "on", "label_off": "off",
                                       "tooltip": "Off: the whole frame at once. On: in tiles, for less memory."}),
                "token_budget": ("INT", {"default": 70000, "min": 4096, "max": 1000000, "step": 1024,
                                         "tooltip": "The biggest tile, in tokens. Only used with tiling on."}),
                "upscale_folder": ("STRING", {"default": "h3_context_upscaled/clip",
                                              "tooltip": "Folder and name for the upscaled latents, in ComfyUI's output "
                                                         "folder. Use another one for every chain."}),
            },
            "optional": {
                "protection_override": ("GEIRU_PROTECTION", {
                    "tooltip": "From Geiru Protection Override. Not needed: without it the clip's own settings are used."}),
                "upscale_loras": ("GEIRU_UPSCALE_LORAS", {
                    "tooltip": "From Geiru Upscale LoRA, for LoRAs only on some of the steps."}),
            },
        }

    def run(self, model, latent_path, upscaler_model, scale, steps, redraw_steps, sampler, scheduler, seed, protection,
            tiling, token_budget, upscale_folder, protection_override=None, upscale_loras=None):
        path = _under_output(latent_path, UP)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{UP}: {path} was not found. Wire latent_path from Geiru Save Latent.")
        low, audio, cond, labels = read_clip(path)
        n = clip_number(path)
        if cond is None:
            raise ValueError(
                f"{UP}: {os.path.basename(path)} has no prompt and references saved in it, so it can't be redrawn. Make "
                "the clip with Geiru Reference To Video in the workflow, or wire its conditioning into Geiru Save Latent, "
                "and save it again.")
        chain, notes, said = read_notes(labels)
        name = f"clip {n}" if n else "this clip"
        for s in said:
            print(f"[{UP}] {name}: {s}")
        ov_steps, held_frames, held_steps = overlap_plan(UP, chain["overlap"], chain["drop"])
        follow = protection_override is None or protection_override.get("settings") != CUSTOM
        prot = notes if follow else custom_settings(protection_override)
        if protection_override is not None and follow:
            _send_notes(protection_override, notes, n)

        # where the upscaled clips are
        prefix = str(upscale_folder or "").strip() or "h3_context_upscaled/clip"
        folder, stem, counter, _, _ = folder_paths.get_save_image_path(prefix, folder_paths.get_output_directory())
        at = lambda i: os.path.join(folder, "%s_%05d.safetensors" % (stem, i))
        out_path = at(n) if n else os.path.join(folder, "%s_%05d_.safetensors" % (stem, counter))
        if os.path.normcase(os.path.realpath(out_path)) == os.path.normcase(path):
            raise ValueError(f"{UP}: upscale_folder is the folder of the low-res clips, so the clip would be "
                             "overwritten. Use another one.")

        print(f"[{UP}] {name}: {low.shape[4] * 16}x{low.shape[3] * 16}, {_frames_of(int(low.shape[2]))} frames")
        video = upscale_latent(low.float(), upscaler_model, scale)
        audio = audio.float()

        held = real = orig_0 = back = None
        if n > chain["first"]:
            if ov_steps * 2 >= int(video.shape[2]):
                raise ValueError(f"{UP}: {name} is too short for a {chain['overlap']} frame overlap.")
            if not os.path.isfile(at(n - 1)):
                print(f"[{UP}] NOTE: clip {n - 1} is not in {folder}, so clip {n} has nothing to continue from and will "
                      "not line up with it. Upscale the chain in order.")
            else:
                prev, _, _, prev_labels = read_clip(at(n - 1), conditioning=False)
                try:
                    came = json.loads(prev_labels.get("geiru_upscale") or "{}").get("source") or ""
                except ValueError:
                    came = ""
                if came and os.path.normcase(os.path.dirname(came)) != os.path.normcase(os.path.dirname(path)):
                    print(f"[{UP}] NOTE: the upscaled clip {n - 1} was made from another folder ({os.path.dirname(came)}). "
                          "If that's another video, use a new upscale_folder and start at clip 1.")
                piece, _ = previous_slice(UP, prev.float(), video, ov_steps, held_steps)
                real = piece.clone()
                held = piece.clone()
                print(f"[{UP}] {name}: frames 0-{held_frames - 1} held from the upscaled clip {n - 1}")

        use = bool(protection) and held is not None
        if use:
            print(f"[{UP}] protection, {'from the clip' if follow else 'custom'}: {describe(prot)}")
            prot = dict(prot)
            need = prot["keystone_swap"] or prot["back"]
            src = int(prot["source_clip"])
            source = None
            if need and n <= src:
                print(f"[{UP}] {name} is the source clip or earlier, no keystone")
            elif need and not os.path.isfile(at(src)):
                print(f"[{UP}] NOTE: the upscaled clip {src} is not in {folder}, so there is no keystone")
            elif need:
                source = read_clip(at(src), conditioning=False)[0].float()
                if source.shape[1] != video.shape[1] or source.shape[3:] != video.shape[3:]:
                    raise ValueError(f"{UP}: the upscaled clip {src} is another size than {name}. Upscale the chain again "
                                     "from clip 1, with one scale.")
            if source is None:
                prot.update(keystone_swap=False, back=None)
            if prot["keystone_swap"]:
                orig_0 = real[:, :, :1].clone()
                held[:, :, :1] = _stone(source, prot["front"])
            if prot["back"]:
                back = _stone(source, prot["back"])
        elif not protection:
            print(f"[{UP}] protection is off")

        loras = [dict(l, steps=parse_steps(l["text"])) for l in (upscale_loras or []) if l["strength"] != 0]
        x = redraw(model, cond, video, audio, sampler, scheduler, steps, redraw_steps, int(seed), max(1, n), ov_steps,
                   loras, bool(tiling), token_budget, held, orig_0, prot if use else None, back)
        if not bool(torch.isfinite(x).all()):
            print(f"[{UP}] NOTE: the result has broken values (NaN). The model's attention or LoRA setup is a likely cause.")
        if real is not None:
            x[:, :, :held_steps] = real                    # the keystone out, the previous clip's own frames back

        keep = {k: v for k, v in labels.items() if k not in ("format", clip_record.COND_LABEL)}
        keep["geiru_upscale"] = json.dumps({"source": path, "scale": float(scale), "seed": int(seed), "clip": n})
        os.makedirs(folder, exist_ok=True)
        _write_safetensors(out_path, {"video": x.contiguous(), "audio": audio.contiguous()}, keep)
        print(f"[{UP}] saved {out_path} ({x.shape[4] * 16}x{x.shape[3] * 16})")
        return ({"samples": _nested(x, audio)},)


# ===========================================================================
# Geiru Protection Override
# ===========================================================================

class GeiruProtectionOverride:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("GEIRU_PROTECTION",)
    RETURN_NAMES = ("protection_override",)
    FUNCTION = "give"
    DESCRIPTION = ("Optional. Geiru Upscale already uses the protection settings each clip was made with; plug this in to "
                   "see them while it upscales, or to use your own instead.")

    @classmethod
    def INPUT_TYPES(cls):
        d = DEFAULTS
        return {
            "required": {
                "settings": ([FOLLOW, CUSTOM], {"default": FOLLOW, "tooltip":
                    "follow latent notes: use what each clip was made with. The greyed-out settings show it while it "
                    "upscales.\ncustom protection settings: use the settings below for every clip."}),
                "source_clip": ("INT", {"default": d["source_clip"], "min": 1, "max": 99999,
                                        "tooltip": "The clip the keystone and capstone come from."}),
                "keystone_swap": ("BOOLEAN", {"default": d["keystone_swap"], "tooltip":
                    "The source clip's clean first frame goes in the first held slot while it redraws."}),
                "keystone_step": ("INT", {"default": d["keystone_step"], "min": 0, "max": 200, "tooltip":
                    "Steps before the keystone comes in, counted on the whole schedule. 0 = from the start."}),
                "keystone_attention": ("BOOLEAN", {"default": d["keystone_attention"], "tooltip":
                    "The keystone pulls harder than the held frames."}),
                "balance": ("FLOAT", {"default": d["balance"], "min": 0.0, "max": 100000.0, "step": 0.01, "round": 0.01,
                                      "tooltip": "How much harder. 1 = off."}),
                "take_from": (TAKE_FROM, {"default": d["take_from"]}),
                "block_mode": (BLOCK_MODES, {"default": d["block_mode"]}),
                "blocks": ("STRING", {"default": d["blocks"], "tooltip": "For custom blocks: 31-33, 36-44, 47"}),
                "head_chunks": ("INT", {"default": d["head_chunks"], "min": 0, "max": 64, "tooltip":
                    "Keystone attention in this many pieces. More = less memory. 0 = auto."}),
                "back_capstone": ("BOOLEAN", {"default": d["back_capstone"], "tooltip":
                    "The source clip's last clean frame goes on the back while it redraws (cut off again after)."}),
                "capstone_step": ("INT", {"default": d["capstone_step"], "min": 0, "max": 200, "tooltip":
                    "Steps before the capstone comes in, counted on the whole schedule. With steps 8 and redraw_steps 2 "
                    "only steps 7 and 8 run, so 4 means it's there for both."}),
                "context_noise": ("BOOLEAN", {"default": d["context_noise"], "tooltip":
                    "ethanfel's context noise on the held frames."}),
                "context_noise_strength": ("FLOAT", {"default": d["context_noise_strength"], "min": 0.0, "max": 1.0,
                                                     "step": 0.05}),
                "context_noise_fade": (FADES, {"default": d["context_noise_fade"]}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def give(self, settings, unique_id=None, **values):
        return ({"settings": settings, "node_id": unique_id, **values},)


# ===========================================================================
# Geiru Upscale LoRA
# ===========================================================================

class GeiruUpscaleLora:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("GEIRU_UPSCALE_LORAS",)
    RETURN_NAMES = ("upscale_loras",)
    FUNCTION = "add"
    OUTPUT_TOOLTIPS = ("Into Geiru Upscale's upscale_loras, or into the next Geiru Upscale LoRA.",)
    DESCRIPTION = ("A LoRA for the upscale only, on just the steps you pick. Plug it into upscale_loras on Geiru Upscale. "
                   "For more than one, plug them into each other.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_name": (folder_paths.get_filename_list("loras"), {"tooltip":
                    "The LoRA to use on the upscale only. The low-res clip doesn't get it, and the LoRAs the clip was "
                    "made with are not loaded by themselves. If you need a turbo LoRA for the redraw, add it here."}),
                "strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05, "tooltip":
                    "How strong the LoRA is on the steps it's used on. 1 = full strength, 0 = off."}),
                "use_on_steps": ("STRING", {"default": "7-8", "tooltip":
                    "Which steps this LoRA is used on. Type:\n"
                    "8 = only step 8\n"
                    "7-8 = steps 7 and 8\n"
                    "5, 7 = steps 5 and 7\n"
                    "all = every step that runs\n\n"
                    "Only the steps Geiru Upscale redraws count. They are the last ones: with steps 8 and redraw_steps 2, "
                    "that's 7 and 8. With redraw_steps 4 it's 5 to 8. A LoRA set to a step that isn't redrawn does "
                    "nothing (the console says so)."}),
            },
            "optional": {
                "upscale_loras": ("GEIRU_UPSCALE_LORAS", {"tooltip":
                    "To use more than one LoRA, plug another Geiru Upscale LoRA in here. Each one keeps its own strength, "
                    "steps and shift. Leave it empty on the first one."}),
                "video_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip":
                    "The video shift on the steps this LoRA is used on. Every other step keeps the model's own shift.\n"
                    "0 = don't change it (H3's own is 12).\n\n"
                    "Use the shift the LoRA's maker recommends. A lower shift also starts those steps with less noise, so "
                    "the redraw is lighter. Two LoRAs on the same step need the same shift, or 0 on one of them."}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, use_on_steps=""):
        try:
            if isinstance(use_on_steps, str):
                parse_steps(use_on_steps)
        except ValueError as e:
            return str(e)
        return True

    def add(self, lora_name, strength, use_on_steps, upscale_loras=None, video_shift=0.0):
        return (list(upscale_loras or []) + [{"name": lora_name, "strength": float(strength),
                                              "text": str(use_on_steps), "shift": float(video_shift or 0.0)}],)


# ===========================================================================
# Geiru Decode
# ===========================================================================

DECODES = ["normal decode", "stream decode", "normal decode + PNG", "stream decode + PNG"]
CRF, PRESET, AUDIO_KBPS = 12, "slow", 320


class _Writer:
    """Frames as they come -> an mp4, and PNG files when png_dir is set. H.264, crf 12, yuv420p, 24 fps."""

    def __init__(self, path, png_dir=None, metadata=None):
        self.path, self.png_dir, self.metadata = path, png_dir, metadata
        self.temp = path + ".partial"
        self.box = self.stream = None
        self.sound = None
        self.count = 0
        self.pool = ThreadPoolExecutor(4) if png_dir else None
        self.jobs = []

    def open(self, height, width, sample_rate=None):
        import av
        self.box = av.open(self.temp, mode="w", format="mp4", options={"movflags": "use_metadata_tags"})
        for k, v in (self.metadata or {}).items():
            self.box.metadata[k] = v
        s = self.box.add_stream("libx264", rate=Fraction(FPS, 1))
        s.width, s.height, s.pix_fmt = width, height, "yuv420p"
        s.options = {"crf": str(CRF), "preset": PRESET,
                     "x264-params": "colorprim=bt709:transfer=bt709:colormatrix=bt709"}
        try:
            s.codec_context.thread_type = "FRAME"
        except Exception:
            pass
        self.stream = s
        if sample_rate:
            self.sound = self.box.add_stream("aac", rate=int(sample_rate), layout="stereo")
            self.sound.bit_rate = AUDIO_KBPS * 1000

    def add(self, frames):
        """frames: float [T, H, W, 3] in 0..1, or uint8."""
        import av
        from av.video.reformatter import Colorspace
        for i in range(frames.shape[0]):
            comfy.model_management.throw_exception_if_processing_interrupted()
            f = frames[i]
            if f.dtype != torch.uint8:
                f = torch.nan_to_num(f.float()).mul(255.0).add(0.5).clamp(0, 255).to(torch.uint8)
            a = np.ascontiguousarray(f.cpu().numpy())
            v = av.VideoFrame.from_ndarray(a, format="rgb24").reformat(format="yuv420p", dst_colorspace=Colorspace.ITU709)
            v.pts, v.time_base = self.count, Fraction(1, FPS)
            self.box.mux(self.stream.encode(v))
            if self.pool is not None:
                self.jobs.append(self.pool.submit(self._png, a, os.path.join(self.png_dir, "%05d.png" % self.count)))
                while len(self.jobs) > 16:
                    self.jobs.pop(0).result()
            self.count += 1

    @staticmethod
    def _png(array, path):
        from PIL import Image
        Image.fromarray(array).save(path, compress_level=1)

    def finish(self, wave=None, sample_rate=None):
        import av
        self.box.mux(self.stream.encode(None))
        if self.sound is not None:
            a = av.AudioFrame.from_ndarray(np.ascontiguousarray(wave.T.astype(np.float32)).reshape(1, -1), format="flt",
                                           layout="stereo")
            a.sample_rate, a.pts = int(sample_rate), 0
            self.box.mux(self.sound.encode(a))
            self.box.mux(self.sound.encode(None))
        self.box.close()
        self.box = None
        for j in self.jobs:
            j.result()
        if self.pool is not None:
            self.pool.shutdown()
        os.replace(self.temp, self.path)

    def drop(self):
        try:
            if self.box is not None:
                self.box.close()
        except Exception:
            pass
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
        try:
            os.remove(self.temp)
        except OSError:
            pass


class _Stream:
    """Stands in for the buffer the H3 VAE writes finished frames into, and hands them straight to the writer."""

    def __init__(self, shape, writer):
        self.shape, self.writer = shape, writer

    def __getitem__(self, key):
        return self

    def copy_(self, part):
        self.writer.add(part[0].movedim(0, -1))
        return self


def decode_audio(audio_vae, audio, frames):
    """(sound [2, samples] as long as the picture, sample rate), decoded the way ComfyUI's VAE Decode Audio does."""
    from comfy_extras.nodes_audio import vae_decode_audio
    got = vae_decode_audio(audio_vae, {"samples": audio})
    wave, rate = got["waveform"][0].float().cpu(), int(got["sample_rate"])
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)
    want = int(round(frames / FPS * rate))
    wave = wave[:2, :want]
    if wave.shape[1] < want:
        wave = torch.nn.functional.pad(wave, (0, want - wave.shape[1]))
    return wave.numpy(), rate


class GeiruDecode:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("VIDEO",)
    RETURN_NAMES = ("video",)
    FUNCTION = "decode"
    OUTPUT_NODE = True
    DESCRIPTION = ("Decodes an H3 clip, picture and sound, and saves it as an mp4. PNG frames only when you pick them.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT", {"tooltip": "From Geiru Upscale, or any H3 sampler."}),
                "vae": ("VAE", {"tooltip": "The H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
                "decode": (DECODES, {"default": DECODES[0], "tooltip":
                    "normal decode: fastest, the whole clip sits in RAM.\nstream decode: low RAM, slower, frames go "
                    "straight into the mp4.\n+ PNG: also saves every frame as a PNG (about 1 GB a clip at 1.5x)."}),
                "video_name": ("STRING", {"default": "geiru_upscaled/clip",
                                          "tooltip": "Folder and name of the mp4, in ComfyUI's output folder."}),
                "png_folder": ("STRING", {"default": "geiru_upscaled_png", "tooltip":
                    "Where the PNG frames go, in ComfyUI's output folder. Every clip gets its own folder in it, with the "
                    "mp4's name."}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def decode(self, latent, vae, audio_vae, decode, video_name, png_folder, prompt=None, extra_pnginfo=None):
        from comfy_api.input_impl import VideoFromFile
        video, audio = _streams(latent, DEC, "latent")
        if audio is None:
            raise ValueError(f"{DEC}: this latent has no sound. It needs an H3 video and audio latent.")
        root = folder_paths.get_output_directory()
        folder, stem, counter, sub, _ = folder_paths.get_save_image_path(
            str(video_name or "").strip() or "geiru_upscaled/clip", root, int(video.shape[4]) * 16, int(video.shape[3]) * 16)
        file = f"{stem}_{counter:05}_.mp4"
        path = os.path.join(folder, file)
        png_dir = None
        if "PNG" in decode:
            png_dir = os.path.join(_under_output(str(png_folder or "").strip() or "geiru_upscaled_png", DEC),
                                   os.path.splitext(file)[0])
            os.makedirs(png_dir, exist_ok=True)
            for f in os.listdir(png_dir):                  # frames an earlier, longer take left under this name
                if re.fullmatch(r"\d{5}\.png", f):
                    os.remove(os.path.join(png_dir, f))

        meta = {}
        try:
            from comfy.cli_args import args
            if not args.disable_metadata:
                if prompt is not None:
                    meta["prompt"] = json.dumps(prompt)
                for k, v in (extra_pnginfo or {}).items():
                    meta[k] = json.dumps(v)
        except Exception:
            meta = {}

        stream = decode.startswith("stream")
        images = None
        if stream:
            inner = vae.first_stage_model
            if not (getattr(inner, "comfy_has_chunked_io", False) and hasattr(inner, "decode_output_shape")
                    and hasattr(vae, "prepare_decode")):
                raise ValueError(f"{DEC}: stream decode needs the H3 video VAE. Use normal decode for this one.")
            shape = inner.decode_output_shape(video.shape)
            frames, height, width = int(shape[2]), int(shape[3]), int(shape[4])
        else:
            images = vae.decode(video)
            if images.ndim == 5:
                images = images[0]
            frames, height, width = (int(x) for x in images.shape[:3])
        wave, rate = decode_audio(audio_vae, audio, frames)

        writer = _Writer(path, png_dir, meta)
        try:
            writer.open(height, width, rate)
            if stream:
                vae.prepare_decode(tuple(video.shape))
                with comfy.model_management.cuda_device_context(vae.device):
                    inner.decode(video.to(device=vae.device, dtype=vae.vae_dtype), output_buffer=_Stream(shape, writer))
            else:
                writer.add(images)
                del images
            if writer.count != frames:
                raise RuntimeError(f"{DEC}: {writer.count} frames came out instead of {frames}.")
            writer.finish(wave, rate)
        except BaseException:
            writer.drop()
            raise
        comfy.model_management.soft_empty_cache()
        print(f"[{DEC}] saved {path} ({width}x{height}, {frames} frames)" + (f", PNGs in {png_dir}" if png_dir else ""))
        return {"ui": {"images": [{"filename": file, "subfolder": sub, "type": "output"}], "animated": (True,)},
                "result": (VideoFromFile(path),)}


NODE_CLASS_MAPPINGS = {
    "GeiruUpscale": GeiruUpscale,
    "GeiruDecode": GeiruDecode,
    "GeiruProtectionOverride": GeiruProtectionOverride,
    "GeiruUpscaleLora": GeiruUpscaleLora,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "GeiruUpscale": "Geiru Upscale",
    "GeiruDecode": "Geiru Decode",
    "GeiruProtectionOverride": "Geiru Protection Override",
    "GeiruUpscaleLora": "Geiru Upscale LoRA",
}
