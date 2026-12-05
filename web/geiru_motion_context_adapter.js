// Geiru Motion Context Adapter:
// - pink title, black body (like Geiru Save / Load Latent).
// - settings that do nothing are greyed out (all of them when degradation_protection is off).
// It only touches its own node. It never changes H3 Motion Context's settings: on pinned hold the node stops the
// run with an error that says to set hold to masked.
import { app } from "../../scripts/app.js";

const ADAPTER = "GeiruMotionContextAdapter";
const LIGHTING = "31-33, 36-44, 47";
const ALL = ["source_clip", "keystone", "keystone_attention", "block_mode", "blocks", "head_chunks", "context_noise",
             "context_noise_fade", "capstone"];
const modeOf = (node) => {
    const v = node.widgets?.find((w) => w.name === "degradation_protection")?.value;
    return v === true ? "MC and Upscale" : (v === false || v == null ? "off" : v);
};

const get = (node, name) => node.widgets?.find((w) => w.name === name);

function syncAdapter(node) {
    const on = modeOf(node) !== "off";
    const dis = (n, d) => { const w = get(node, n); if (w) w.disabled = d; };
    for (const n of ALL) dis(n, !on);
    const ka = on && Number(get(node, "keystone_attention")?.value) !== 1;
    dis("block_mode", !ka);
    dis("head_chunks", !ka);
    const mode = get(node, "block_mode"), box = get(node, "blocks");
    if (mode && box) {
        if (mode.value === "lighting blocks") {
            if (box.value !== LIGHTING) node.__geiruCustomBlocks = box.value;
            box.value = LIGHTING;
        } else if (node.__geiruLighting && node.__geiruCustomBlocks != null) {
            box.value = node.__geiruCustomBlocks;
        }
        node.__geiruLighting = mode.value === "lighting blocks";
        box.disabled = !ka || mode.value === "lighting blocks";
    }
    dis("context_noise_fade", !on || Number(get(node, "context_noise")?.value) === 0);
    node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
    name: "clown.context.suite.motion_context_adapter",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== ADAPTER) return;

        const hook = (node) => {
            for (const name of ["degradation_protection", "block_mode", "keystone_attention", "context_noise"]) {
                const w = get(node, name);
                if (!w || w.__geiruHooked) continue;
                const prevCb = w.callback;
                w.callback = function () {
                    const out = prevCb?.apply(this, arguments);
                    syncAdapter(node);
                    return out;
                };
                w.__geiruHooked = true;
            }
        };

        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            this.color = "#c2407a";      // Geiru pink title
            this.bgcolor = "#000000";    // black body
            hook(this);
            syncAdapter(this);
            return r;
        };

        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = onConfigure?.apply(this, arguments);
            hook(this);
            syncAdapter(this);
            return r;
        };
    },
});
