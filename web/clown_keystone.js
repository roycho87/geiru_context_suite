// Geiru Keystone: show the keystone / capstone terms on the node (the saved input names stay the same), and put
// workflows saved with an older widget layout back on the right widgets.
//   oldest: enabled, keyframe_mask, first_shot (source clip), placement
//   then:   enabled, placement
//   then:   enabled, placement, source_clip (, latent_folder)
//   now:    enabled, placement, source_clip, latent_folder, front_late_lock, back_late_lock
// Late lock is built into the node. back_late_lock is greyed out when the placement has nothing on the back (it
// times the back latent, whichever one that is). front_late_lock times the front slot, so it is always usable.
// A workflow saved before the late lock settings existed loads with both at 0, so it runs the way it always did.
import { app } from "../../scripts/app.js";

const NO_BACK = new Set(["keystone front", "capstone front"]);

app.registerExtension({
    name: "clown.context.suite.keystone",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "H3ClownKeyframe") return;
        const refresh = (node) => {
            const inp = node.inputs?.find((i) => i.name === "keyframe");
            if (inp) inp.label = "source clip (keystone / capstone)";
            const W = (n) => node.widgets?.find((w) => w.name === n);
            const pl = W("placement"), back = W("back_late_lock"), front = W("front_late_lock");
            if (back) back.disabled = !!pl && NO_BACK.has(pl.value);
            if (front) front.disabled = false;
            node.setDirtyCanvas?.(true, true);
        };
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            const node = this;
            const pl = node.widgets?.find((w) => w.name === "placement");
            if (pl) {
                const cb = pl.callback;
                pl.callback = function () {
                    const res = cb?.apply(this, arguments);
                    refresh(node);
                    return res;
                };
            }
            setTimeout(() => refresh(node), 0);
            return r;
        };
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function (info) {
            const r = onConfigure?.apply(this, arguments);
            const v = info?.widgets_values;
            if (Array.isArray(v) && v.length >= 4 && typeof v[1] === "number") {
                const en = this.widgets?.find((w) => w.name === "enabled");
                const pl = this.widgets?.find((w) => w.name === "placement");
                const sc = this.widgets?.find((w) => w.name === "source_clip");
                if (en) en.value = v[0];
                if (pl && typeof v[3] === "string") pl.value = v[3];
                if (sc && typeof v[2] === "number") sc.value = Math.max(1, v[2]);
            }
            if (Array.isArray(v) && v.length <= 4) {
                for (const n of ["front_late_lock", "back_late_lock"]) {
                    const w = this.widgets?.find((x) => x.name === n);
                    if (w) w.value = 0;
                }
            }
            refresh(this);
            return r;
        };
    },
});
