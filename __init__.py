# Geiru Context Suite (was Clown Context Suite). Only the names you see changed: the internal node names (H3Clown...)
# are the same, so workflows saved with the old names still load.
from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .clown_chain import NODE_CLASS_MAPPINGS as _CHAIN_NODES, NODE_DISPLAY_NAME_MAPPINGS as _CHAIN_NAMES
from .clown_keyframe import NODE_CLASS_MAPPINGS as _KEY_NODES, NODE_DISPLAY_NAME_MAPPINGS as _KEY_NAMES
from .clown_context_noise import NODE_CLASS_MAPPINGS as _NOISE_NODES, NODE_DISPLAY_NAME_MAPPINGS as _NOISE_NAMES
from .keystone_attention import NODE_CLASS_MAPPINGS as _KA_NODES, NODE_DISPLAY_NAME_MAPPINGS as _KA_NAMES
try:
    from .clown_hybrid_windows import NODE_CLASS_MAPPINGS as _HW_NODES, NODE_DISPLAY_NAME_MAPPINGS as _HW_NAMES
    from .window_director import NODE_CLASS_MAPPINGS as _WD_NODES, NODE_DISPLAY_NAME_MAPPINGS as _WD_NAMES
    _HW_NODES, _HW_NAMES = {**_HW_NODES, **_WD_NODES}, {**_HW_NAMES, **_WD_NAMES}
except Exception as _e:  # an older ComfyUI (no MiniMax H3 context windows) shouldn't stop the rest of the pack loading
    print(f"[Geiru Context Suite] Geiru Hybrid Windows / Window Director not loaded (update ComfyUI): {_e}")
    _HW_NODES, _HW_NAMES = {}, {}

# Clown Chain stays an unchanged copy of nikodemon's Chain node; only its menu name and category are set here.
_CHAIN_NAMES = {k: "Geiru Chain" for k in _CHAIN_NAMES}
for _cls in _CHAIN_NODES.values():
    _cls.CATEGORY = "Geiru Context Suite"

# Geiru Save / Load Latent are copies of nikodemon's Motion Context Save / Load Latent (same file format).
from .geiru_latent_io import NODE_CLASS_MAPPINGS as _IO_NODES, NODE_DISPLAY_NAME_MAPPINGS as _IO_NAMES
from .geiru_context_trim import NODE_CLASS_MAPPINGS as _TRIM_NODES, NODE_DISPLAY_NAME_MAPPINGS as _TRIM_NAMES
_HW_NODES, _HW_NAMES = {**_HW_NODES, **_IO_NODES, **_TRIM_NODES}, {**_HW_NAMES, **_IO_NAMES, **_TRIM_NAMES}

NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **_CHAIN_NODES, **_KEY_NODES, **_NOISE_NODES, **_KA_NODES, **_HW_NODES}
NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **_CHAIN_NAMES, **_KEY_NAMES, **_NOISE_NAMES, **_KA_NAMES, **_HW_NAMES}

# Geiru Motion Context Adapter: the suite's degradation protection for NikoDemon's H3 Motion Context chains and
# H3 Chain Upscale. Loaded on its own, so a problem here can't stop the rest of the pack loading.
try:
    from .geiru_motion_context_adapter import NODE_CLASS_MAPPINGS as _MCA_NODES, NODE_DISPLAY_NAME_MAPPINGS as _MCA_NAMES
    NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **_MCA_NODES}
    NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **_MCA_NAMES}
except Exception as _e:
    print(f"[Geiru Context Suite] Geiru Motion Context Adapter not loaded: {_e}")

# Geiru Upscale, Geiru Decode, Geiru Protection Override and Geiru Upscale LoRA. Loaded on their own, so an older ComfyUI
# can't stop the rest of the pack loading.
try:
    from .geiru_upscale import NODE_CLASS_MAPPINGS as _UP_NODES, NODE_DISPLAY_NAME_MAPPINGS as _UP_NAMES
    NODE_CLASS_MAPPINGS = {**NODE_CLASS_MAPPINGS, **_UP_NODES}
    NODE_DISPLAY_NAME_MAPPINGS = {**NODE_DISPLAY_NAME_MAPPINGS, **_UP_NAMES}
except Exception as _e:
    print(f"[Geiru Context Suite] Geiru Upscale not loaded: {_e}")

# Geiru Clip Combiner moved to the Geiru Cutting Room (github.com/roycho87/geiru_cutting_room) in 1.1.50.

WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
