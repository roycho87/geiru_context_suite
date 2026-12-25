// Geiru Upscale, Geiru Decode, Geiru Protection Override and Geiru Upscale LoRA:
// - pink titles, black bodies (a colour you set yourself is saved with the workflow and kept)
// - settings that do nothing are greyed out, the same way Geiru Hybrid Windows does it
// - Geiru Protection Override on "follow latent notes": everything below is greyed out, and while a clip upscales the
//   greyed-out settings show what that clip's notes say. Your own custom settings are kept and come back.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const PINK = "#c2407a", BLACK = "#000000";
const LIGHTING = "31-33, 36-44, 47";
const FOLLOW = "follow latent notes";
const LABELS = {
    GeiruUpscale: { protection_override: "optional", upscale_loras: "optional" },
    GeiruUpscaleLora: { upscale_loras: "optional" },
};
const NODES = new Set(["GeiruUpscale", "GeiruDecode", "GeiruProtectionOverride",
    "GeiruUpscaleLora"]);
const OVERRIDE = "GeiruProtectionOverride";

const get = (node, name) => node.widgets?.find((w) => w.name === name);
const grey = (node, name, off) => { const w = get(node, name); if (w) w.disabled = off; };
const settings = (node) => (node.widgets || []).filter((w) => w.name !== "settings");
const following = (node) => get(node, "settings")?.value === FOLLOW;
const read = (node) => Object.fromEntries(settings(node).map((w) => [w.name, w.value]));
const write = (node, values) => { for (const w of settings(node)) if (values && w.name in values) w.value = values[w.name]; };

// ComfyUI hides the value of a greyed-out setting. These stay readable: drawn as usual, only faded.
function readable(w) {
    const draw = w?.drawWidget;
    if (!draw || w.__geiruReadable) return;
    w.__geiruReadable = true;
    w.drawWidget = function (ctx, options) {
        if (!this.disabled) return draw.call(this, ctx, options);
        const linked = this.computedDisabled;                            // the flag ComfyUI draws by
        ctx.save();
        ctx.globalAlpha *= 0.8;                                          // on top of ComfyUI's own fade
        this.computedDisabled = false;
        try { return draw.call(this, ctx, options); } finally { this.computedDisabled = linked; ctx.restore(); }
    };
}

function syncOverride(node) {
    if (following(node)) {
        if (!node.__geiruCustom) node.__geiruCustom = read(node);       // your own settings, kept aside
        for (const w of settings(node)) w.disabled = true;
        node.setDirtyCanvas?.(true, true);
        return;
    }
    if (node.__geiruCustom) {
        write(node, node.__geiruCustom);
        node.__geiruCustom = null;
    }
    const on = (n) => get(node, n)?.value !== false;
    grey(node, "source_clip", !on("keystone_swap") && !on("back_capstone"));
    const key = on("keystone_swap");
    grey(node, "keystone_swap", false);
    grey(node, "keystone_step", !key);
    grey(node, "keystone_attention", !key);
    const ka = key && on("keystone_attention");
    for (const n of ["balance", "take_from", "block_mode", "head_chunks"]) grey(node, n, !ka);
    const mode = get(node, "block_mode"), box = get(node, "blocks");
    if (mode && box) {
        const lighting = mode.value === "lighting blocks";
        if (lighting) {
            if (box.value !== LIGHTING) node.properties.geiru_custom_blocks = box.value;
            box.value = LIGHTING;
        } else if (node.__geiruLighting && node.properties?.geiru_custom_blocks != null) {
            box.value = node.properties.geiru_custom_blocks;
        }
        node.__geiruLighting = lighting;
        box.disabled = !ka || lighting;
    }
    grey(node, "back_capstone", false);
    grey(node, "capstone_step", !on("back_capstone"));
    const cn = on("context_noise");
    grey(node, "context_noise", false);
    grey(node, "context_noise_strength", !cn);
    grey(node, "context_noise_fade", !cn);
    node.setDirtyCanvas?.(true, true);
}

const SYNC = {
    GeiruUpscale: (n) => { grey(n, "token_budget", !get(n, "tiling")?.value); n.setDirtyCanvas?.(true, true); },
    GeiruDecode: (n) => {
        grey(n, "png_folder", !String(get(n, "decode")?.value ?? "").includes("PNG"));
        n.setDirtyCanvas?.(true, true);
    },
    [OVERRIDE]: syncOverride,
};
const SWITCHES = {
    GeiruUpscale: ["tiling"],
    GeiruDecode: ["decode"],
    [OVERRIDE]: ["settings", "keystone_swap", "keystone_attention", "block_mode", "back_capstone", "context_noise"],
};

app.registerExtension({
    name: "geiru.context.suite.upscale",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        const kind = nodeData.name;
        if (!NODES.has(kind)) return;
        const label = (node) => {
            for (const i of node.inputs || []) {
                const note = LABELS[kind]?.[i.name];
                if (note) i.label = `${i.name} (${note})`;
            }
        };
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = created?.apply(this, arguments);
            this.color = PINK;
            this.bgcolor = BLACK;
            label(this);
            for (const w of this.widgets || []) readable(w);
            for (const name of SWITCHES[kind] || []) {
                const w = get(this, name);
                if (!w) continue;
                const before = w.callback;
                w.callback = (...args) => { const out = before?.apply(w, args); SYNC[kind](this); return out; };
            }
            if (kind === OVERRIDE) {
                // shown notes are only for looking at: what's queued stays your own settings, so nothing re-runs over them
                for (const w of settings(this)) {
                    w.serializeValue = () => (this.__geiruCustom && w.name in this.__geiruCustom ? this.__geiruCustom[w.name] : w.value);
                }
            }
            SYNC[kind]?.(this);
            const need = this.computeSize();
            this.setSize?.([Math.max(this.size[0], need[0]), Math.max(this.size[1], need[1])]);
            return r;
        };
        const configured = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = configured?.apply(this, arguments);
            if (kind === OVERRIDE) {
                // what's saved in the workflow is your own settings (ComfyUI can still have the shown notes in the widgets)
                this.__geiruCustom = null;
                const v = info?.widgets_values;
                if (Array.isArray(v) && v.length === this.widgets?.length) this.widgets.forEach((w, i) => { w.value = v[i]; });
            }
            label(this);
            SYNC[kind]?.(this);
            return r;
        };
        if (kind === OVERRIDE) {
            const serialized = nodeType.prototype.onSerialize;
            nodeType.prototype.onSerialize = function (data) {
                const r = serialized?.apply(this, arguments);
                if (this.__geiruCustom && Array.isArray(data?.widgets_values)) {
                    this.widgets.forEach((w, i) => { if (w.name in this.__geiruCustom) data.widgets_values[i] = this.__geiruCustom[w.name]; });
                }
                return r;
            };
        }
    },
    setup() {
        api.addEventListener("geiru_suite_upscale_notes", ({ detail }) => {
            let graph = app.rootGraph ?? app.graph, node = null;
            for (const id of String(detail?.node ?? "").split(":")) {     // "12:3" = node 3 in subgraph node 12
                node = graph?.getNodeById?.(Number(id)) ?? graph?.getNodeById?.(id);
                graph = node?.subgraph;
            }
            if ((node?.comfyClass ?? node?.type) !== OVERRIDE || !following(node)) return;
            if (!node.__geiruCustom) node.__geiruCustom = read(node);
            write(node, detail.values);
            node.setDirtyCanvas?.(true, true);
        });
    },
});
