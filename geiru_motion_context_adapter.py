"""Geiru Motion Context Adapter.

Gives NikoDemon's H3 Motion Context chains, and his H3 Chain Upscale, the Geiru Context Suite's degradation
protection from one node: Keystone, Capstone (with its late start), Context Noise (ethanfel / Lumifel) and
Keystone Attention.

Low-res pass wiring:
    H3 Motion Context (hold = masked)  latent -> this node -> sampler
    model -> this node -> guider / sampler
Upscale: no wiring. On the low-res pass this node writes its settings into Motion Context's note on the latent
(under "upscale_guard"), Motion Context's Save Latent keeps that with the clip, and H3 Chain Upscale protects
each clip the way it was made. For a chain made without this node, Chain Upscale looks for one in the upscale
workflow (set to "MC and Upscale" or "Upscale Only"). Chain Upscale asks for the protection through the
h3mc_upscale_guard classmethod below.

Nothing here is new logic: it runs the suite's own Geiru Context Noise, Geiru Keystone and Geiru Keystone
Attention code on the frames Motion Context held. Motion Context says what it held in a note on its latent
(the "h3mc" key, added in H3 Motion Context 0.9): the hold mode, the held latents, and the chain folder
and clip number from its Load Latent. So there is no folder to type: source_clip is the only number.

Masked hold only. The held frames have to sit inside the latent with a noise mask of 0, which is Motion
Context's masked hold. On pinned hold, or when the held frames did not come through, this node stops the
workflow with an error that says what to fix, so a render never quietly comes out unprotected. This node never
changes Motion Context's settings.

The protection lives in this node's model, one pass at a time. Context Noise works by loosening the lock on the
held latents; the latent this node hands on keeps them fully locked, and this node's model puts the loosened
lock on only while a pass runs. So what a pass puts out is a normal clip: real held frames, locked.

A refine pass after the main pass is protected when it gets this node's model, and plain when it gets the model
from before this node. The wire is the switch:
    model out -> main pass and refine pass : both protected
    model out -> main pass only            : the refine pass runs plain, held frames locked
On a refine pass the clip's real latent 0 is back in place, so this node's model shows the keystone in latent 0
again for that pass (and the capstone, when it is on, is in from the pass's first step). The real frames are put
back afterwards, the same as on the main pass.

Two other packs work too, with the same node and no extra inputs. Neither leaves a note, so the held frames are read
from the lock itself (the latents locked at the start of the clip), and the source clip is found like this:
    seitanism's MultiRef : wired to H3 Start Masked Context, H3 Generated AV Masked Context or H3 Song Audio + Masked
                           Video Context. The wires are followed back from clip to clip to the source clip's sampler.
    ethanfel's Context Loop : wired to the Context Loop Context node's latent, with the scene on Hard AV or Soft AV.
                           The source clip is the one the loop saved to disk.
Anything else gets the same error as before.

geiru_protection off turns everything off. Settings that turn a part off: keystone_attention 1, context_noise 0,
capstone "off". The keystone is always in.
"""

import json
import os

import torch

WHO = "Geiru Motion Context Adapter"
NOTE_KEY = "h3mc"                  # Motion Context's note on the latent
OLD_NOTE_KEY = "geiru_mc"          # its name in the first test build of 0.9; read as a fallback only
GUARD_KEY = "upscale_guard"        # this node's record inside that note, for H3 Chain Upscale
MODES = ["off", "Motion Context", "MC and Upscale", "Upscale Only"]   # "off" = the Geiru Protection switch is off
SHOWN_MODES = MODES[1:]            # what the node lists
LOW_RES = ("Motion Context", "MC and Upscale")        # the modes that protect the low-res chain
UPSCALE = ("MC and Upscale", "Upscale Only")          # the modes that protect H3 Chain Upscale
# the settings in the order the node lists them (a saved workflow keeps their values in this order)
SETTINGS = ["geiru_protection", "degradation_protection", "source_clip", "keystone_attention", "block_mode", "blocks",
            "head_chunks", "context_noise", "context_noise_fade", "capstone"]
LIGHTING_BLOCKS = "31-33, 36-44, 47"
BLOCK_MODES = ["lighting blocks", "custom blocks"]
FADES = ["linear", "ease", "ethanfel"]                # the same as Geiru Context Noise
CAPSTONE = ["off"] + [str(i) for i in range(0, 51)]   # off, or the step it comes in
MC_NODE = "MiniMaxH3MotionContext"
MC_LOAD = "MiniMaxH3MotionContextLoadLatent"


# --- this suite's own code -----------------------------------------------------------------------------------------

def _suite(name):
    """A module of this suite, e.g. 'clown_keyframe' (Keystone), 'clown_context_noise', 'keystone_attention'."""
    if name == "nodes":
        from . import nodes as mod
    elif name == "clown_keyframe":
        from . import clown_keyframe as mod
    elif name == "clown_context_noise":
        from . import clown_context_noise as mod
    elif name == "keystone_attention":
        from . import keystone_attention as mod
    else:
        raise RuntimeError(f"{WHO}: no suite module named {name!r}")
    return mod


def _stop(text):
    raise RuntimeError(f"{WHO}: {text}")


def _video_of(latent):
    """The 5-D video stream of an AV latent dict."""
    nodes = _suite("nodes")
    parts = nodes._split(latent["samples"])
    return max(parts, key=lambda p: p.ndim)


def _ramp(held, strength, fade):
    """{latent index: mask value} for Context Noise: most noise at the start of the held context, none at the
    join. The same ramp Geiru Context Noise uses."""
    weight = _suite("clown_context_noise")._weight
    n = len(held)
    out = {}
    for i, t in enumerate(held):
        m = float(strength) * weight(i, n, fade)
        if m > 0.0:
            out[int(t)] = m
    return out


def _capstone_index(n_latents):
    """A clip's last single-frame latent: the first latent of its last 17-frame block."""
    return 5 * ((int(n_latents) - 1) // 5)


def _settings(geiru_protection, degradation_protection, source_clip, keystone_attention, block_mode, blocks,
              head_chunks, context_noise, context_noise_fade, capstone):
    mode = degradation_protection if geiru_protection else "off"
    if isinstance(mode, bool):                     # an on/off switch from an early build
        mode = "MC and Upscale" if mode else "off"
    if mode not in MODES:
        _stop(f"degradation_protection is {mode!r}; it has to be one of: {', '.join(MODES)}.")
    return {"mode": mode, "source_clip": int(source_clip), "keystone": True,
            "balance": max(1.0, float(keystone_attention)), "block_mode": block_mode, "blocks": blocks,
            "head_chunks": int(head_chunks), "noise": float(context_noise), "fade": context_noise_fade,
            "capstone": _capstone_step(capstone)}


def _capstone_step(value):
    """The capstone setting as a step number, -1 for off. A plain number is accepted too."""
    text = str(value).strip().lower()
    if text in ("off", "", "none", "false"):
        return -1
    try:
        return max(-1, int(float(text)))
    except ValueError:
        _stop(f"capstone is {value!r}; it has to be off or a step number.")


def _note_of(latent):
    """(key, note) of Motion Context's note on a latent, or (NOTE_KEY, None) when there is none."""
    if isinstance(latent, dict):
        for key in (NOTE_KEY, OLD_NOTE_KEY):
            if isinstance(latent.get(key), dict):
                return key, latent[key]
    return NOTE_KEY, None


def _with_record(latent, raw):
    """The latent with this node's record in Motion Context's note: which node made it and its settings by name.
    Written in every mode, off included, so H3 Chain Upscale knows how each clip was made."""
    if not isinstance(latent, dict):
        return latent
    key, note = _note_of(latent)
    out = dict(latent)
    note = dict(note or {})
    note[GUARD_KEY] = {"class": NODE_ID, "settings": dict(raw)}
    out[key] = note
    return out


# --- one pass at a time -------------------------------------------------------------------------------------------

def _relock(latent, d0, n):
    """(latent, loose). Context Noise loosens the lock on held latents by giving them a mask value above 0. This
    takes that back off the latent (held latents fully locked again) and returns what was there, {latent index:
    mask value}, for this node's model to put on while a pass runs."""
    nodes = _suite("nodes")
    old = latent.get("noise_mask") if isinstance(latent, dict) else None
    if old is None:
        return latent, {}
    nested = nodes.NestedTensor is not None and isinstance(old, nodes.NestedTensor)
    masks = list(nodes._split(old))
    vi = max(range(len(masks)), key=lambda i: masks[i].ndim)
    vm = masks[vi]
    if vm.ndim != 5:
        return latent, {}
    loose = {}
    for t in range(int(d0), min(int(d0) + int(n), int(vm.shape[2]))):
        val = float(vm[:, :, t:t + 1].max())
        if val > 0.0:
            loose[t] = val
    if not loose:
        return latent, {}
    vm = vm.clone()
    for t in loose:
        vm[:, :, t:t + 1] = 0.0
    masks[vi] = vm
    out = dict(latent)
    out["noise_mask"] = nodes.NestedTensor(tuple(masks)) if (nested or len(masks) > 1) else masks[0]
    return out, loose


def _gate(model, loose, keystone, back=None):
    """The model, set up to protect every sampling pass it is wired into.

    At the start of each pass:
    - if the keystone is not in latent 0 (a refine pass on the finished clip, where the real latent 0 is back),
      the keystone is shown there again for the pass. Latent 0 is locked, so it stays as shown, and Keystone's
      restore puts the real latent 0 back into the output afterwards.
    - the loosened lock for Context Noise is put on for the pass.
    Keystone Attention runs on every pass. The capstone comes in at its step on the main pass, and from the
    first step on a later pass (a refine pass is all late steps)."""
    if model is None or (not loose and keystone is None):
        return model
    import comfy.patcher_extension
    import comfy.utils
    kinds = comfy.patcher_extension.WrappersMP
    state = {"later": False}
    m = model.clone()

    def outer(executor, *args, **kwargs):
        args = list(args)
        shapes = kwargs.get("latent_shapes")
        multi = shapes is not None and len(shapes) > 1
        vi = next((i for i, sh in enumerate(shapes) if len(sh) == 5), 0) if multi else 0
        later = False
        if keystone is not None:
            try:
                if len(args) > 1 and args[1] is not None:
                    parts = list(comfy.utils.unpack_latents(args[1], shapes)) if multi else [args[1]]
                    v = parts[vi]
                    if v.ndim == 5 and v.shape[1] == keystone.shape[1] and v.shape[3:] == keystone.shape[3:]:
                        key = keystone.to(device=v.device, dtype=v.dtype)
                        if not torch.allclose(v[:1, :, 0:1].float(), key.float(), rtol=1e-4, atol=1e-4):
                            later = True
                            v = v.clone()
                            v[:, :, 0:1] = key
                            parts[vi] = v
                            args[1] = comfy.utils.pack_latents(parts)[0] if multi else v
            except Exception as e:
                later = False
                print(f"[{WHO}] could not show the keystone for this pass ({e}); it runs without the keystone")
        if loose:
            try:
                if len(args) > 4 and args[4] is not None:
                    parts = [p.clone() for p in comfy.utils.unpack_latents(args[4], shapes)] if multi \
                        else [args[4].clone()]
                    vm = parts[vi]
                    if vm.ndim == 5:
                        for t, val in loose.items():
                            if t < vm.shape[2]:
                                vm[:, :, t:t + 1] = val
                        args[4] = comfy.utils.pack_latents(parts)[0] if multi else vm
            except Exception as e:
                print(f"[{WHO}] could not set context noise up for this pass ({e}); it runs without context noise")
        if later:
            print(f"[{WHO}] a later pass on the finished clip (a refine pass): the keystone is shown in latent 0 "
                  "again and the protection runs for this pass too; the real frames are put back afterwards")
        state["later"] = later
        try:
            return executor(*args, **kwargs)
        finally:
            state["later"] = False

    m.add_wrapper_with_key(kinds.OUTER_SAMPLE, "geiru_mc_adapter_pass", outer)

    # the capstone: at its step on the main pass, from the first step on a later pass
    tack = m.model_options.get("model_function_wrapper", None)
    if back is not None and keystone is not None and getattr(tack, "_clown_back", False):
        try:
            early = _suite("clown_keyframe")._tack_wrapper(back, 0, tack._prev, WHO)

            def both(apply_model, args):
                return (early if state["later"] else tack)(apply_model, args)

            both._clown_back = True
            both._prev = tack._prev
            m.set_model_unet_function_wrapper(both)
        except Exception as e:
            print(f"[{WHO}] could not set the capstone up for later passes ({e})")
    return m


# --- what H3 Chain Upscale gets from this node --------------------------------------------------------------------

class GeiruProtection:
    """The adapter's settings, for H3 Chain Upscale. Chain Upscale asks: active, source_clip, key() and
    for_upscale(source clip's upscaled video, clip index)."""

    def __init__(self, settings):
        self.settings = dict(settings)
        self.active = settings["mode"] in UPSCALE
        self.source_clip = int(settings["source_clip"])

    def key(self):
        """What changes the picture, for Chain Upscale's record of how a clip was made."""
        s = self.settings
        return {"geiru_protection": 1, "source_clip": self.source_clip, "keystone": bool(s["keystone"]),
                "keystone_attention": round(float(s["balance"]), 4),
                "blocks": LIGHTING_BLOCKS if s["block_mode"] == "lighting blocks" else str(s["blocks"]),
                "context_noise": round(float(s["noise"]), 4), "context_noise_fade": s["fade"],
                "capstone": int(s["capstone"]) >= 0}

    def for_upscale(self, source_video, clip_index):
        return _UpscaleGuard(self.settings, source_video, clip_index)


class _UpscaleGuard:
    """Called by H3 Chain Upscale's tiled refine for one clip.

    start(model, held): the held head as the model should see it (keystone in latent 0) and the model with
    Keystone Attention. tile(model, mask, step, r0, c0, tr, tc): Context Noise's ramp in the mask on the first
    step (the one with real noise), and the capstone tacked onto the back, cut to the tile. Chain Upscale writes
    the real held latents back after every step and into the output, so nothing here ends up in the clip."""

    def __init__(self, settings, source_video, clip_index):
        self.s = settings
        self.src = source_video
        self.clip = int(clip_index)
        self.cap = None
        self.ramp = {}
        self._tack = {}

    def start(self, model, held):
        s, src = self.s, self.src
        if src.ndim != 5 or tuple(src.shape[1:2]) != tuple(held.shape[1:2]) \
                or tuple(src.shape[3:]) != tuple(held.shape[3:]):
            _stop(f"clip {s['source_clip']}'s upscale is {tuple(src.shape)}, clip {self.clip}'s held frames "
                  f"{tuple(held.shape)}. The source clip has to be upscaled at the same size.")
        k = int(held.shape[2])
        shown = held.clone()
        slots = []
        if s["keystone"]:
            shown[:, :, 0:1] = src[:1, :, 0:1].to(device=held.device, dtype=held.dtype)
            slots = [0]
        cap_i = _capstone_index(src.shape[2])
        if int(s["capstone"]) >= 0 and cap_i > 0:
            self.cap = src[:1, :, cap_i:cap_i + 1].clone()
        if float(s["noise"]) > 0.0 and k > 1:
            self.ramp = _ramp(list(range(1, k)), s["noise"], s["fade"])
            if self.ramp and s["fade"] == "ethanfel":
                model = _suite("clown_context_noise")._matched_noise(model, self.ramp)
        parts = []
        if slots:
            parts.append(f"keystone (clip {s['source_clip']} latent 0) shown in latent 0")
        if self.cap is not None:
            parts.append(f"capstone (clip {s['source_clip']} latent {cap_i}) tacked onto the back")
        if self.ramp:
            parts.append(f"context noise on held latents 1..{k - 1}, first step")
        if abs(float(s["balance"]) - 1.0) > 1e-6 and (slots or self.cap is not None):
            ka = _suite("keystone_attention")
            note = {"clown_keyframe_slots": slots, "geiru_held_latents": list(range(k))}
            if self.cap is not None:
                note["clown_keyframe_back"] = self.cap
            model = ka.GeiruKeystoneAttention().patch(model, note, float(s["balance"]), s["block_mode"], s["blocks"],
                                                      True, "context slice", int(s["head_chunks"]))[0]
            parts.append(f"keystone attention x{float(s['balance']):g}")
        print(f"[{WHO}] upscale, clip {self.clip}: " + ("; ".join(parts) if parts else "nothing to do"))
        return model, shown

    def tile(self, model, mask, step, r0, c0, tr, tc):
        if step == 0 and self.ramp:
            mask = mask.clone()
            for t, m in self.ramp.items():
                mask[:, :, t] = m
        if self.cap is not None:
            key = (id(model), r0, c0, tr, tc)
            if key not in self._tack:
                kf = _suite("clown_keyframe")
                self._tack[key] = kf._set_tack(model, self.cap[:, :, :, r0:r0 + tr, c0:c0 + tc].contiguous(), 0, WHO)
            model = self._tack[key]
        return model, mask


# --- the node ----------------------------------------------------------------------------------------------------

def _protect(latent, model, s, d0, n, src, shot):
    """(latent, model) with the protection on: the suite's Context Noise, Keystone, capstone and Keystone Attention on
    held latents d0 .. d0 + n - 1, with the keystone from the source clip's latent `src`."""
    nodes = _suite("nodes")
    video = _video_of(latent)
    src_video = _video_of(src)
    out = dict(latent)
    out["geiru_protection"] = True
    out["geiru_held_latents"] = nodes._held_list(latent, d0, n)     # what Keystone Attention counts as context
    m = model
    if s["noise"] > 0.0:
        cn = _suite("clown_context_noise")
        out, m = cn.H3ClownContextNoise().noise(out, True, s["noise"], s["fade"], True, m)
    kf = _suite("clown_keyframe")
    back = None
    if s["keystone"]:
        out, m = kf.H3ClownKeyframe().graft(out, True, keyframe=src, shot_number=int(shot),
                                            placement="keystone front", model=m, source_clip=s["source_clip"])
    if s["capstone"] >= 0:
        cap_i = _capstone_index(src_video.shape[2])
        if cap_i > 0 and _capstone_index(video.shape[2]) > 0:
            back = src_video[:1, :, cap_i:cap_i + 1].clone()
            out = dict(out)
            out["clown_keyframe_back"] = back                        # Keystone Attention counts it too
            m = kf._set_tack(m, back, s["capstone"], WHO)
            print(f"[{WHO}] capstone (clip {s['source_clip']} latent {cap_i}) tacked onto the back from step "
                  f"{s['capstone'] + 1}")
    if abs(s["balance"] - 1.0) > 1e-6:
        ka = _suite("keystone_attention")
        m = ka.GeiruKeystoneAttention().patch(m, out, s["balance"], s["block_mode"], s["blocks"], True,
                                              "context slice", s["head_chunks"])[0]
    # the latent goes on with the held frames fully locked; the model puts the loosened lock (Context Noise)
    # on while a pass runs, and shows the keystone again on a later pass (a refine pass) it is wired into
    keystone_ref = _video_of(out)[:1, :, 0:1].clone() if s["keystone"] else None
    out, loose = _relock(out, d0, n)
    m = _gate(m, loose, keystone_ref, back)
    print(f"[{WHO}] clip {shot}: protected (source clip {s['source_clip']}, held latents {d0}..{d0 + n - 1})")
    return out, m


# --- MultiRef and Context Loop --------------------------------------------------------------------------------------
# Neither pack leaves a note on its latent. The held frames are read from the lock itself, and the source clip is found
# through the workflow's wires. A few of these can only be known while the workflow runs (which start a switch picked,
# what a loop has saved), so this node hands the rest of its work to the helper node below, which gets them as inputs.

MULTIREF = {                                      # node: its previous clip input
    "MiniMaxH3StartMaskedContext": "live_starter_latent",
    "MiniMaxH3GeneratedAVMaskedContext": "source_latent",
    "MiniMaxH3SongMaskedAVContext": "source_latent",
}
CONTEXT_LOOP = "MiniMaxH3ChainContext"            # ethanfel's MiniMax H3 Context Loop Context
LOOP_LATENT, LOOP_CARRIED = 3, 2                  # its latent and is_continuation outputs


def _is_link(v):
    return isinstance(v, (list, tuple)) and len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], (int, float))


def _node(dyn, node_id):
    try:
        return dyn.get_node(str(node_id)) or {}
    except Exception:
        return {}


def _gives_latent(dyn, link):
    """True when a wire carries a latent (or anything, like a switch), so it is worth following back."""
    try:
        import nodes as comfy_nodes
        types = comfy_nodes.NODE_CLASS_MAPPINGS[_node(dyn, link[0]).get("class_type")].RETURN_TYPES
        kind = str(types[int(link[1])])
    except Exception:
        return False
    return "LATENT" in kind or "*" in kind


def _clip_before(dyn, link):
    """The MultiRef context node behind the sampler a wire comes from: the clip that was itself continued, or None."""
    queue, seen = [link], set()
    while queue:
        node_id = str(queue.pop(0)[0])
        if node_id in seen:
            continue
        seen.add(node_id)
        node = _node(dyn, node_id)
        if node.get("class_type") in MULTIREF:
            return node_id
        queue += [v for v in (node.get("inputs") or {}).values() if _is_link(v) and _gives_latent(dyn, v)]
    return None


def _multiref_clips(dyn, node_id, starter=True):
    """The finished latents of the clips before this one, clip 1 first, as wires. starter: whether the chain begins
    with a clip made in this workflow (H3 Start Masked Context can start from an existing video instead)."""
    clips = []
    while node_id is not None:
        node = _node(dyn, node_id)
        kind, inputs = node["class_type"], node.get("inputs") or {}
        link = inputs.get(MULTIREF[kind])
        if kind == "MiniMaxH3StartMaskedContext" and not starter:
            link = None
        if not _is_link(link):
            if kind == "MiniMaxH3SongMaskedAVContext" and _is_link(inputs.get("source_frames")):
                _stop("MultiRef's H3 Song Audio + Masked Video Context gets the previous clip as pictures "
                      "(source_frames). Wire the previous clip's latent into its source_latent instead, so clip 1 "
                      "can be found.")
            break
        clips.insert(0, list(link))
        node_id = _clip_before(dyn, link)
    return clips


def _start_node(dyn, node_id):
    """The H3 Start Masked Context this chain begins with, or None."""
    while node_id is not None:
        node = _node(dyn, node_id)
        if node["class_type"] == "MiniMaxH3StartMaskedContext":
            return node
        link = (node.get("inputs") or {}).get(MULTIREF[node["class_type"]])
        node_id = _clip_before(dyn, link) if _is_link(link) else None
    return None


def _other_pack(dyn, unique_id, latent, model, s):
    """What this node returns when it is wired straight to a MultiRef or Context Loop context node, else None."""
    if dyn is None or unique_id is None:
        return None
    inputs = _node(dyn, unique_id).get("inputs") or {}
    link = inputs.get("latent")
    if not _is_link(link):
        return None
    kind = _node(dyn, link[0]).get("class_type")
    give = {"settings": json.dumps(s), "model": inputs.get("model"), "latent": list(link)}
    if kind in MULTIREF and int(link[1]) == 0:
        want = s["source_clip"]
        clips = _multiref_clips(dyn, str(link[0]))
        give.update(pack="MultiRef", shot=len(clips) + 1)
        if want <= len(clips):
            give["source"] = clips[want - 1]
        start = _start_node(dyn, str(link[0]))
        if start is not None:
            clips = _multiref_clips(dyn, str(link[0]), starter=False)
            give.update(start_mode=(start.get("inputs") or {}).get("start_mode"), shot_existing=len(clips) + 1)
            if want <= len(clips):
                give["source_existing"] = clips[want - 1]
    elif kind == CONTEXT_LOOP and int(link[1]) == LOOP_LATENT:
        state = (_node(dyn, link[0]).get("inputs") or {}).get("state")
        if not _is_link(state):
            return None
        give.update(pack="Context Loop", shot=0, state=list(state), carried=[str(link[0]), LOOP_CARRIED])
    else:
        return None
    if model is None:
        _stop("wire the model through this node (model in, model out to the guider / sampler).")
    from comfy_execution.graph_utils import GraphBuilder
    graph = GraphBuilder()
    helper = graph.node(HELPER_ID, **{k: v for k, v in give.items() if v is not None})
    return {"result": (helper.out(0), helper.out(1)), "expand": graph.finalize()}


def _locked_start(latent):
    """(latent with a full-size mask, how many latents at its start are fully locked). MultiRef and Context Loop masks
    have one channel; the suite's nodes want the latent's own shape."""
    old = latent.get("noise_mask") if isinstance(latent, dict) else None
    if old is None:
        return latent, 0
    nodes = _suite("nodes")
    parts, masks = list(nodes._split(latent["samples"])), list(nodes._split(old))
    if len(parts) != len(masks):
        return latent, 0
    vi = max(range(len(parts)), key=lambda i: parts[i].ndim)
    video, vm = parts[vi], masks[vi]
    if video.ndim != 5 or vm.ndim != 5 or vm.shape[2] != video.shape[2]:
        return latent, 0
    n = 0
    while n < int(vm.shape[2]) and float(vm[:, :, n].max()) <= 1e-6:
        n += 1
    try:
        masks = [m if m.shape == p.shape else m.expand(p.shape).clone() for m, p in zip(masks, parts)]
    except Exception:
        masks[vi] = vm.expand(video.shape).clone()
    out = dict(latent)
    out["noise_mask"] = nodes.NestedTensor(tuple(masks)) if len(masks) > 1 else masks[0]
    return out, n


def _loop_clip(state, want):
    """Clip `want` as Context Loop saved it: its checkpoint's video latent."""
    import folder_paths
    saved = next((g for g in (state.get("segments") or []) if int(g.get("index", -1)) == want), None)
    path = str((saved or {}).get("checkpoint") or "")
    root = os.path.realpath(folder_paths.get_output_directory())
    full = os.path.realpath(os.path.join(root, path)) if path else ""
    if not full or not full.startswith(root + os.sep) or not os.path.isfile(full):
        _stop(f"could not find scene {want} in what Context Loop has saved for this run"
              + (f" ({path})" if path else "") + f". The keystone comes from it. Make scene {want} in this run first, or "
              "change source_clip.")
    from safetensors import safe_open
    with safe_open(full, framework="pt") as f:
        if "video" not in f.keys():
            _stop(f"scene {want}'s saved file has no video latent in it ({path}).")
        video = f.get_tensor("video")
    print(f"[{WHO}] source clip {want} loaded from {path}")
    return {"samples": video}


HELPER_ID = "GeiruMotionContextAdapterHelper"


class GeiruMotionContextAdapterHelper:
    """Not for the canvas: Geiru Motion Context Adapter adds it by itself while a MultiRef or Context Loop workflow runs."""

    CATEGORY = "Geiru Context Suite/internal"
    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "latent")
    FUNCTION = "run"
    DEV_ONLY = True
    DESCRIPTION = "Used by Geiru Motion Context Adapter by itself. Don't add it by hand."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"settings": ("STRING", {"default": "{}"}), "pack": ("STRING", {"default": ""}),
                         "shot": ("INT", {"default": 1, "min": 0, "max": 99999}),
                         "model": ("MODEL",), "latent": ("LATENT",)},
            "optional": {"source": ("LATENT", {"lazy": True}), "source_existing": ("LATENT", {"lazy": True}),
                         "start_mode": ("STRING", {"forceInput": True}),
                         "shot_existing": ("INT", {"default": 1, "min": 0, "max": 99999}),
                         "state": ("*",), "carried": ("BOOLEAN", {"forceInput": True})},
        }

    @classmethod
    def VALIDATE_INPUTS(cls, input_types):
        return True

    @staticmethod
    def _pick(start_mode):
        return "source_existing" if str(start_mode) == "existing_video" else "source"

    def check_lazy_status(self, start_mode=None, **kw):
        name = self._pick(start_mode)              # only the source this chain really starts from is ever made
        return [name] if name in kw and kw[name] is None else []

    def run(self, settings, pack, shot, model, latent, source=None, source_existing=None, start_mode=None,
            shot_existing=1, state=None, carried=None):
        s = json.loads(settings)
        want = int(s["source_clip"])
        latent, n = _locked_start(latent)
        if pack == "Context Loop":
            shot = int(state["index"])
            if not carried:
                print(f"[{WHO}] scene {shot} carries nothing from the scene before (scene 1, or a cut) - passed through")
                return (model, latent)
            if any("drift_control" in str(k) for k in latent):
                _stop(f"scene {shot} is on one of Context Loop's Drift-Control modes, which loosens the held frames "
                      "itself. Set the scene to Hard AV or Soft AV; context_noise_fade \"ethanfel\" here is the same recipe.")
            if n < 1:
                shots = (state.get("plan") or {}).get("shots") or []
                length = shots[shot - 1].get("context_length") if shot <= len(shots) else None
                if length is not None and str(length).strip() == "0":
                    print(f"[{WHO}] scene {shot} carries only sound - passed through")
                    return (model, latent)
                _stop(f"scene {shot} is on one of Context Loop's Guide modes, which doesn't hold any frames inside the "
                      "latent. Set the scene (or the whole plan) to Hard AV or Soft AV and run again.")
        else:
            if self._pick(start_mode) == "source_existing":
                shot, source = int(shot_existing), source_existing
            if n < 1:
                print(f"[{WHO}] clip {shot} holds nothing from a clip before it - passed through")
                return (model, latent)
        if int(shot) <= want:
            print(f"[{WHO}] clip {shot} is the source clip (clip {want}) or earlier - passed through")
            return (model, latent)
        if pack == "Context Loop":
            source = _loop_clip(state, want)
        if source is None:
            _stop(f"could not find clip {want}. Check that every clip's latent is wired to the next one.")
        video, src = _video_of(latent), _video_of(source)
        if src.ndim != 5 or src.shape[1] != video.shape[1] or src.shape[3:] != video.shape[3:]:
            _stop(f"clip {want} is {tuple(src.shape)}, this clip {tuple(video.shape)}. The source clip has to be the "
                  "same size.")
        print(f"[{WHO}] {pack}: {n} held latents found from the lock")
        out, m = _protect(latent, model, s, 0, n, source, int(shot))
        return (m, out)


class GeiruMotionContextAdapter:
    CATEGORY = "Geiru Context Suite"
    RETURN_TYPES = ("MODEL", "LATENT")
    RETURN_NAMES = ("model", "latent")
    OUTPUT_TOOLTIPS = (
        "Into the guider / sampler. Wire it into a refine pass as well to protect that pass too.",
        "Into the sampler's latent_image.",
    )
    FUNCTION = "adapt"
    # always runs, so a node set to protect the chain but not wired in stops the run instead of doing nothing
    OUTPUT_NODE = True
    # How H3 Motion Context Nexus (NikoDemon80) shows and runs this node as a plugin (Nexus plugin spec, version 1).
    # Nexus runs the node itself, so it is never placed in a Nexus workflow.
    NEXUS_PLUGIN = {
        "version": 1,
        "name": "Geiru protection",
        "icon": "M8 1.8l5 2v4c0 3.2-2.2 5.4-5 6.4-2.8-1-5-3.2-5-6.4v-4z",
        "order": ["degradation_protection", "source_clip", "keystone_attention", "head_chunks", "block_mode",
                  "blocks", "context_noise", "context_noise_fade", "capstone"],
        "always_on": ["geiru_protection"],
        "lock_when": {"blocks": {"block_mode": ["lighting blocks"]}},
        "touches": ["attention", "noise", "latent", "upscale_head"],
    }
    DESCRIPTION = ("Adds Geiru degradation protection (Keystone, Capstone, Context Noise, Keystone Attention) to an "
                   "H3 Motion Context chain. Wire Motion Context's latent output and the model through it, on the "
                   "way to the sampler. Motion Context has to be on masked hold; this node stops with an error if "
                   "it is not. H3 Chain Upscale protects each clip the way it was made (nothing to wire): set "
                   "degradation_protection to MC and Upscale. For a chain made without this node, put it in the "
                   "upscale workflow on Upscale Only. A refine pass after the main pass is protected too when "
                   "it gets this node's model, and runs plain when it gets the model from before this node. "
                   "Needs H3 Motion Context 0.9 or newer.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "geiru_protection": ("BOOLEAN", {"default": True,
                    "label_on": "on", "label_off": "off",
                    "tooltip": "Off: nothing is protected. The model and latent pass through, and H3 Chain "
                               "Upscale leaves the clip unprotected too."}),
                "degradation_protection": (SHOWN_MODES, {"default": "MC and Upscale",
                    "tooltip": "What gets protected.\n"
                               "Motion Context: the low-res chain (wire the model and Motion Context's latent "
                               "through this node).\n"
                               "MC and Upscale: the low-res chain and H3 Chain Upscale.\n"
                               "Upscale Only: only H3 Chain Upscale; the model and latent pass through.\n"
                               "For the upscale nothing is wired: each clip remembers this setting from when "
                               "it was made. A chain made without this node uses the one in the upscale "
                               "workflow."}),
                "source_clip": ("INT", {"default": 1, "min": 1, "max": 99999,
                    "tooltip": "The clip the keystone and capstone come from (clip 1 by default). Switch to a newer "
                               "clip when the scene changes. Clips up to and including it pass through. Loaded from "
                               "the chain's own folder; nothing to wire."}),
                "keystone_attention": ("FLOAT", {"default": 10.0, "min": 1.0, "max": 100000.0, "step": 0.01,
                                                 "round": 0.01,
                    "tooltip": "How much harder the keystone pulls than the carried frames, shared out between "
                               "those two only (context slice). 1 = off."}),
                "block_mode": (BLOCK_MODES, {"default": "lighting blocks",
                    "tooltip": "lighting blocks = the 13 blocks found to carry brightness (31-33, 36-44, 47). "
                               "custom blocks = type your own below."}),
                "blocks": ("STRING", {"default": LIGHTING_BLOCKS, "multiline": False,
                    "tooltip": "For custom blocks: which transformer blocks (0-49) keystone attention works in."}),
                "head_chunks": ("INT", {"default": 0, "min": 0, "max": 64,
                    "tooltip": "Keystone attention's memory use. 0 = auto. Out of memory? Try 8, then 14. Same "
                               "result either way."}),
                "context_noise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "How much of the current noise the first held latent gets, fading to none at the "
                               "join. 0 = off. ethanfel's (Lumifel's) context noise."}),
                "context_noise_fade": (FADES, {"default": "linear",
                    "tooltip": "How the context noise fades from the first held latent to none at the join. "
                               "linear = an even fade. ease = drops off faster, so the frames nearer the join "
                               "get less noise. ethanfel = his drift_control recipe: full on the held frames, "
                               "stepping down over the last 4 latents, and scaled every step by the next noise "
                               "level."}),
                "capstone": (CAPSTONE, {"default": "off",
                    "tooltip": "off, or the step the capstone (the source clip's last single-frame latent) comes "
                               "in at the back of the clip: 0 = from the start, 4 = after 4 steps (the usual "
                               "setting). It is never part of the saved clip. On the upscale it is in from the "
                               "start."}),
            },
            "optional": {
                "model": ("MODEL", {"lazy": True, "tooltip": "The model, on its way to the guider / sampler."}),
                "latent": ("LATENT", {"lazy": True, "tooltip": "H3 Motion Context's latent output."}),
            },
            "hidden": {"graph": "PROMPT", "unique_id": "UNIQUE_ID", "dyn": "DYNPROMPT"},
        }

    # The model and latent are only asked for when something in this run is wired to this node's outputs, so the
    # node never makes Motion Context (and the text encoder behind it) run for nothing.
    def check_lazy_status(self, graph=None, unique_id=None, **kw):
        wired = [n for n in ("model", "latent") if n in kw and kw[n] is None]
        if not wired:
            return []
        used = True
        try:
            me = str(unique_id)
            used = any(isinstance(v, (list, tuple)) and len(v) == 2 and str(v[0]) == me and int(v[1]) in (0, 1)
                       for node in (graph or {}).values() for v in (node.get("inputs") or {}).values())
            if not graph or me not in graph:        # no graph, or a copy of this node made by a loop
                used = True
        except Exception:
            used = True
        return wired if used else []

    @classmethod
    def h3mc_upscale_guard(cls, settings, recorded=None):
        """The badge H3 Chain Upscale looks for. Called once per clip with this node's settings by name as they
        are in the upscale run, and `recorded`: the settings this node saved with the clip during the low-res
        pass, or None for a clip made without it.

        The node in the upscale run decides: no node there, or one that does not protect the upscale (off or
        Motion Context), means no protection, whatever the clip saved. Its keystone, keystone attention, blocks,
        context noise and capstone settings are used as they are now, so they can be changed for the upscale
        without remaking the low-res clips. Two things come from the clip's saved settings:
          - source_clip: the clip keeps the keystone source it was made with (scene changes upscale in one run);
          - off: a clip made with protection fully off (usually a cut) is left unprotected.
        Returns the protection (GeiruProtection: active, source_clip, key(), for_upscale(source_video,
        clip_index)), or None. Names it does not know are ignored; a missing one gets the node's default."""
        if not isinstance(settings, dict):
            _stop("H3 Chain Upscale did not pass this node's settings by name.")
        s = _settings(**{n: settings.get(n, DEFAULTS[n]) for n in SETTINGS})
        if s["mode"] not in UPSCALE:
            return None
        if isinstance(recorded, dict):
            was = recorded.get("degradation_protection", DEFAULTS["degradation_protection"])
            if was is False or was == "off":
                return None
            try:
                s["source_clip"] = max(1, int(recorded.get("source_clip", s["source_clip"])))
            except (TypeError, ValueError):
                pass
        return GeiruProtection(s)

    @classmethod
    def for_chain_upscale(cls, node):
        """For the first test build of Motion Context 0.9 only, which passed the node as saved in the workflow.
        Can go once 0.9 is released."""
        values = node.get("widgets_values")
        if isinstance(values, (list, tuple)) and len(values) >= len(SETTINGS):
            values = dict(zip(SETTINGS, values))
        if not isinstance(values, dict):
            _stop("could not read this node's settings from the workflow. Open the workflow in ComfyUI, check the "
                  "node, and run again.")
        return cls.h3mc_upscale_guard(values)

    def adapt(self, geiru_protection=True, degradation_protection="MC and Upscale", source_clip=1,
              keystone_attention=10.0, block_mode="lighting blocks", blocks=LIGHTING_BLOCKS, head_chunks=0, context_noise=1.0,
              context_noise_fade="linear", capstone="off", model=None, latent=None, graph=None, unique_id=None, dyn=None):
        s = _settings(geiru_protection, degradation_protection, source_clip, keystone_attention, block_mode, blocks,
                      head_chunks, context_noise, context_noise_fade, capstone)
        # this node's settings by name, as they go into the clip's record for H3 Chain Upscale
        raw = {"geiru_protection": bool(geiru_protection), "degradation_protection": s["mode"],
               "source_clip": int(source_clip),
               "keystone_attention": float(keystone_attention), "block_mode": str(block_mode), "blocks": str(blocks),
               "head_chunks": int(head_chunks), "context_noise": float(context_noise),
               "context_noise_fade": str(context_noise_fade), "capstone": str(capstone)}
        if s["mode"] not in LOW_RES:
            if latent is not None or model is not None:
                print(f"[{WHO}] " + ("Geiru Protection is off" if s["mode"] == "off" else
                                     f"degradation protection is on \"{s['mode']}\"") + " - the model and latent pass through")
            return (model, _with_record(latent, raw))
        if latent is None:
            _stop(f"degradation protection is on \"{s['mode']}\", but the chain is not wired through this node. "
                  "Wire the model and H3 Motion Context's latent output through it on the way to the sampler, or "
                  "set degradation_protection to Upscale Only.")

        note = _note_of(latent)[1]
        if not isinstance(note, dict):
            other = _other_pack(dyn, unique_id, latent, model, s)
            if other is not None:
                return other
            _stop("this latent does not come from H3 Motion Context 0.9 or newer. Wire H3 Motion Context's "
                  "latent output into this node (and update Motion Context if it is older than 0.9).")
        if not note.get("context"):
            print(f"[{WHO}] no previous clip on this one (the first clip) - passed through")
            return (model, _with_record(latent, raw))
        if note.get("hold") != "masked":
            _stop(f"H3 Motion Context is on {note.get('hold')} hold. On the H3 Motion Context node, set \"hold\" "
                  "to \"masked\" and run again. Geiru protection only works on masked hold, because it works on "
                  "frames held inside the latent.")
        held = note.get("held")
        if not held or int(held[1]) < 1:
            _stop("H3 Motion Context held no frames. Wire the previous clip into its context_latent.")
        if model is None:
            _stop("wire the model through this node (model in, model out to the guider / sampler).")
        folder, shot = note.get("chain_folder"), note.get("shot")
        if not folder or shot is None:
            _stop("the previous clip has to come from H3 Motion Context's Load Latent (0.9 or newer), which says "
                  "where the chain is saved. Wire that Load Latent into Motion Context's context_latent.")
        if int(shot) <= s["source_clip"]:
            print(f"[{WHO}] clip {shot} is the source clip (clip {s['source_clip']}) or earlier - passed through")
            return (model, _with_record(latent, raw))

        nodes = _suite("nodes")
        d0, n = int(held[0]), int(held[1])
        video = _video_of(latent)
        masks = nodes._split(latent["noise_mask"]) if latent.get("noise_mask") is not None else None
        vmask = max(masks, key=lambda p: p.ndim) if masks else None
        if vmask is None or vmask.shape != video.shape or float(vmask[:, :, d0:d0 + n].max()) >= 0.5:
            _stop("the held frames did not come through locked. Wire H3 Motion Context's latent output straight "
                  "into this node, with its hold on masked.")

        src = self._load_source(str(folder), s["source_clip"], note.get("folder") or "output")
        src_video = _video_of(src)
        if src_video.ndim != 5 or src_video.shape[1] != video.shape[1] or src_video.shape[3:] != video.shape[3:]:
            _stop(f"clip {s['source_clip']} is {tuple(src_video.shape)}, this clip {tuple(video.shape)}. The source "
                  "clip has to be the same size.")

        out, m = _protect(latent, model, s, d0, n, src, int(shot))
        return (m, _with_record(out, raw))

    @staticmethod
    def _load_source(folder, clip, base):
        try:
            import nodes as comfy_nodes
            cls = comfy_nodes.NODE_CLASS_MAPPINGS.get(MC_LOAD)
        except Exception:
            cls = None
        if cls is None:
            _stop("H3 Motion Context is not installed, so the source clip cannot be loaded.")
        try:
            out = getattr(cls(), getattr(cls, "FUNCTION", "load"))(latent_path=folder, clip_index=int(clip),
                                                                    folder=base)[0]
        except Exception as e:
            _stop(f"could not load source clip {clip} from {folder}: {e}")
        print(f"[{WHO}] source clip {clip} loaded from {folder}")
        return out


NODE_ID = "GeiruMotionContextAdapter"      # this node's name in ComfyUI; what a clip's record names
DEFAULTS = {n: v[1]["default"] for n, v in GeiruMotionContextAdapter.INPUT_TYPES()["required"].items()}

NODE_CLASS_MAPPINGS = {NODE_ID: GeiruMotionContextAdapter, HELPER_ID: GeiruMotionContextAdapterHelper}
NODE_DISPLAY_NAME_MAPPINGS = {NODE_ID: "Geiru Motion Context Adapter",
                              HELPER_ID: "Geiru Motion Context Adapter Helper (internal)"}
