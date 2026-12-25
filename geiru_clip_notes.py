"""What Geiru Save Latent records about a clip, next to the latent itself.

Written the way NikoDemon80's H3 Motion Context writes them (same labels, his clip_record.py unchanged in
geiru_clip_record.py), so his Chain Upscale and Chain Prompt read clips saved here:
    prompt          the clip's prompt text
    conditioning    the Reference To Video conditioning (prompt + references), as cond.N tensors
    loras ...       the LoRAs on the sampler's model

Geiru's own notes go under separate labels other packs skip:
    geiru_prompt    Geiru Prompt's mode and, for context windows, every window's prompt
    geiru_media     Geiru Media Loader's links to this clip's reference files
    geiru_context   the settings of the Geiru context and protection nodes in the run (hold / drop, Keystone, Keystone
                    Attention, Context Noise, Hybrid Windows), whatever numbers they use. Geiru Upscale reads them.

With the Geiru Cutting Room nodes (Geiru Prompt, Geiru Media Loader, Geiru Reference To Video) in the workflow,
the prompt, conditioning and media links are picked up by themselves. A wired input always wins.
"""

import json

import folder_paths

from . import geiru_clip_record as clip_record

PROMPT_NODE = "GeiruPrompt"
LOADER_NODE = "GeiruMediaLoader"
REF2V_NODE = "GeiruReferenceToVideo"
MODES = ("windows", "motion")
GEIRU_PROMPT_LABEL = "geiru_prompt"
GEIRU_MEDIA_LABEL = "geiru_media"
GEIRU_CONTEXT_LABEL = "geiru_context"
_CONTEXT_CLASSES = ("H3ClownContext", "GeiruContext", "H3ClownKeyframe", "GeiruH3ContextTrim", "H3BlockTailAnchor",
                    "GeiruKeystoneAttention", "H3ClownHybridWindows")
GEIRU_NOTES_VERSION_LABEL = "geiru_notes_version"     # 2 = Keystone Attention is in the notes when it was used


def _json(text, fallback):
    try:
        value = json.loads(text or "")
    except Exception:
        return fallback
    return value if isinstance(value, type(fallback)) else fallback


def _is_link(value):
    return (isinstance(value, (list, tuple)) and len(value) == 2
            and isinstance(value[0], (str, int)) and isinstance(value[1], int))


def _find_nodes(graph, class_type):
    return [(str(k), v) for k, v in (graph or {}).items()
            if isinstance(v, dict) and v.get("class_type") == class_type]


def _prompt_state(graph):
    """Geiru Prompt's saved state, when the workflow has exactly one Geiru Prompt node."""
    found = _find_nodes(graph, PROMPT_NODE)
    if len(found) == 1:
        return _json((found[0][1].get("inputs") or {}).get("chain_state"), {})
    return {}


def _nearest(mapping, index):
    for i in range(int(index), 0, -1):
        value = (mapping or {}).get(str(i))
        if isinstance(value, str) and value.strip():
            return value
    return ""


def window_prompts(state, count):
    """One prompt per window; a window with none of its own uses the one before it."""
    prompts = ((state or {}).get("windows") or {}).get("prompts") or {}
    out = []
    for i in range(1, int(count) + 1):
        text = _nearest(prompts, i)
        if not text:
            later = [prompts[k] for k in sorted(prompts, key=lambda k: int(k) if str(k).isdigit() else 0)
                     if isinstance(prompts[k], str) and prompts[k].strip()]
            text = later[0] if later else ""
        out.append(text)
    return out


def motion_prompt(state):
    motion = (state or {}).get("motion") or {}
    chain = int(((state or {}).get("run") or {}).get("chain") or motion.get("view") or 1)
    return _nearest(motion.get("clips") or {}, chain), chain


def resolve_set(sets, index):
    """The media of clip or window `index`: its own list, else the nearest earlier one."""
    sets = sets or {}
    for i in range(int(index), 0, -1):
        if str(i) in sets and isinstance(sets[str(i)], list):
            return sets[str(i)]
    return []


def _inputs_key(node):
    return json.dumps((node or {}).get("inputs"), sort_keys=True, default=str)


def _upstream(graph, start_id):
    graph = graph or {}
    seen, queue = set(), [str(start_id)]
    while queue:
        node_id = queue.pop()
        node = graph.get(node_id)
        if not node or node_id in seen:
            continue
        seen.add(node_id)
        for value in (node.get("inputs") or {}).values():
            if _is_link(value):
                queue.append(str(value[0]))
    seen.discard(str(start_id))
    return seen


def _my_ref2v(graph, unique_id):
    """(node id, why not): the Geiru Reference To Video node this Save Latent belongs to."""
    ids = [k for k, _ in _find_nodes(graph, REF2V_NODE)]
    if not ids:
        return None, None
    up = _upstream(graph, unique_id)
    mine = [k for k in ids if k in up] or (ids if len(ids) == 1 else [])
    if len(mine) != 1:
        return None, "more than one Geiru Reference To Video in the workflow; wire conditioning to pick one"
    return mine[0], None


def _stored(graph, node_id, attribute):
    import nodes
    cls = nodes.NODE_CLASS_MAPPINGS.get(REF2V_NODE)
    stored = (getattr(cls, attribute, None) or {}).get(node_id)
    if not stored or stored[0] != _inputs_key(graph.get(node_id)):
        return None
    return stored[1]


def found_conditioning(graph, unique_id):
    """(conditioning, why not): what Geiru Reference To Video made for this clip in this run."""
    node_id, why = _my_ref2v(graph, unique_id)
    if node_id is None:
        return None, why
    cond = _stored(graph, node_id, "LAST_CONDITIONING")
    if cond is None:
        return None, "Geiru Reference To Video's conditioning from this run was not found; wire it to save it"
    return cond, None


def found_run(graph, unique_id):
    """The real numbers of this run (clip, window count, prompts) as Geiru Reference To Video had them, or {}.

    A clip index or a length can be wired from a math node, whose answer the browser does not know; Geiru Reference
    To Video does, so its numbers win over the ones the browser wrote into the workflow.
    """
    try:
        node_id, _ = _my_ref2v(graph, unique_id)
        facts = _stored(graph, node_id, "LAST_RUN") if node_id is not None else None
        return facts if isinstance(facts, dict) else {}
    except Exception:
        return {}


def _wired_value(graph, link, depth=8):
    """The value of a setting wired from a plain value node (Int, Float, Boolean, String, ...), else None."""
    for _ in range(depth):
        node = graph.get(str(link[0])) if isinstance(graph, dict) else None
        inputs = (node or {}).get("inputs") or {}
        if "value" not in inputs or len(inputs) > 2:
            return None
        v = inputs["value"]
        if _is_link(v):
            link = v
            continue
        return v if isinstance(v, (int, float, bool, str)) else None
    return None


def _context_settings(graph):
    out = []
    for node_id, node in (graph or {}).items():
        if not isinstance(node, dict):
            continue
        kind = str(node.get("class_type") or "")
        if not kind.startswith(_CONTEXT_CLASSES):
            continue
        settings, wired = {}, []
        for k, v in (node.get("inputs") or {}).items():
            if _is_link(v):
                v = _wired_value(graph, v)
                if v is None:
                    wired.append(k)
                    continue
            if isinstance(v, (int, float, bool, str)) and len(str(v)) < 200:
                settings[k] = v
        entry = {"node": kind, "id": str(node_id), "settings": settings}
        if wired:
            entry["wired"] = wired                    # came from another node, value not known here
        out.append(entry)
    return out


def gather(graph, unique_id, prompt=None, conditioning=None):
    """(labels, tensors, notes) to save with a clip. Never raises: a note that can't be made is left out and said."""
    labels, tensors, notes = {}, {}, []

    def attempt(name, fn):
        try:
            fn()
        except Exception as exc:  # the latent itself must always save
            print("[Geiru Save Latent] %s not saved: %s" % (name, exc))
            notes.append("%s not saved (see console)" % name)

    state = {}
    try:
        state = _prompt_state(graph)
    except Exception:
        state = {}
    mode = state.get("mode") if state.get("mode") in MODES else None
    real = found_run(graph, unique_id) if mode else {}
    if real.get("mode") != mode:
        real = {}

    def do_prompt():
        text = prompt
        if text is None and real.get("prompts"):
            text = real["prompts"][0]
        elif text is None and mode == "motion":
            text = motion_prompt(state)[0]
        elif text is None and mode == "windows":
            text = window_prompts(state, 1)[0]
        if text is not None and str(text).strip():
            labels["prompt"] = str(text)
            notes.append("prompt")

    def do_conditioning():
        cond = conditioning
        if cond is None:
            cond, why = found_conditioning(graph, unique_id)
            if why:
                notes.append("conditioning not saved (%s)" % why)
        if cond is not None:
            cond_tensors, structure = clip_record.pack_conditioning(cond)
            tensors.update(cond_tensors)
            labels[clip_record.COND_LABEL] = structure
            notes.append("conditioning")

    def do_loras():
        if not graph:
            return
        loras, problem = clip_record.lora_chain(graph, unique_id)
        if problem:
            labels[clip_record.LORAS_PROBLEM] = problem
        else:
            labels.update(clip_record.lora_labels(loras, lambda name: folder_paths.get_full_path("loras", name)))
            if loras:
                notes.append("%d LoRA(s)" % len(loras))

    def do_geiru():
        if mode:
            record = {"mode": mode}
            if mode == "motion":
                record["clip"] = real.get("chain") or motion_prompt(state)[1]
            else:
                run = dict(state.get("run") or {})
                run.update({k: real[k] for k in ("count", "length", "context", "overlap") if real.get(k) is not None})
                count = max(1, int(run.get("count") or 1))
                record.update({"windows": real.get("prompts") or window_prompts(state, count),
                               "length": run.get("length"), "context": run.get("context"),
                               "overlap": run.get("overlap")})
            labels[GEIRU_PROMPT_LABEL] = json.dumps(record)
        loaders = _find_nodes(graph, LOADER_NODE)
        if loaders:
            media = _json((loaders[0][1].get("inputs") or {}).get("media_state"), {})
            run = media.get("run") or {}
            m = run.get("mode") if run.get("mode") in MODES else (mode or "windows")
            sets = ((media.get(m) or {}).get("sets")) or {}
            if m == "motion":
                clip = max(1, int(real.get("chain") or run.get("chain") or 1))
                links = {"mode": m, "clip": clip, "items": resolve_set(sets, clip)}
            else:
                count = max(1, int(real.get("count") or run.get("count") or 1))
                links = {"mode": m, "windows": [resolve_set(sets, i) for i in range(1, count + 1)]}
            labels[GEIRU_MEDIA_LABEL] = json.dumps(links)
            notes.append("media links")
        context = _context_settings(graph)
        if context:
            labels[GEIRU_CONTEXT_LABEL] = json.dumps(context)
        labels[GEIRU_NOTES_VERSION_LABEL] = "2"

    attempt("prompt", do_prompt)
    attempt("conditioning", do_conditioning)
    attempt("LoRAs", do_loras)
    attempt("Geiru notes", do_geiru)
    return labels, tensors, notes
