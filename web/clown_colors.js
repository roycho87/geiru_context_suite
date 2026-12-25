// Every Geiru Context Suite node is pink, so they stand out in any workflow.
// A colour you set yourself on a node (right-click > Colors) is saved with the workflow and kept.
import { app } from "../../scripts/app.js";

const CLOWN_NODES = new Set([
    "H3ClownContextExperimental",
    "H3BlockTailAnchorExperimental",
    "H3ClownShotCounter",
    "H3ClownChain",
    "H3ClownKeyframe",
    "H3ClownContextNoise",
    "H3ClownHybridWindows",
    "GeiruH3ContextTrimExperimental",
    "GeiruSaveLatent",
    "GeiruLoadLatent",
]);
const TITLE_PINK = "#c2407a";
const BODY_PINK = "#6e2347";
// Geiru Save / Load Latent: pink title, black body
const BLACK_BODY = new Set(["GeiruSaveLatent", "GeiruLoadLatent"]);

// ComfyUI light theme (it lightens every node: LiteGraph.nodeLightness above 0): Geiru Chain's buttons turn light with
// dark text, like the other Geiru panels. Done here so Geiru Chain's own file stays a copy of NikoDemon80's code.
const LIGHT_CSS = `
.geiru-light .clownchain-chain{color:#2a2427;}
.geiru-light .clownchain-chain-row button{background:#fff;border-color:#d9b7c5;color:#2a2427;}
.geiru-light .clownchain-chain-row button:hover{background:#f3e9ee;}
.geiru-light .clownchain-chain-row button.on{background:#e8eef8;border-color:#6f8bbd;color:#1f3a66;}
`;
function watchTheme() {
    const s = document.createElement("style");
    s.textContent = LIGHT_CSS;
    document.head.appendChild(s);
    const check = () => {
        const v = Number(globalThis.LiteGraph?.nodeLightness);
        document.documentElement.classList.toggle("geiru-light", Number.isFinite(v) && v > 0);
    };
    check();
    // looks only when the page's theme colours or classes change, never on a timer
    let timer = 0;
    const moved = () => {
        if (timer) return;
        timer = setTimeout(() => { timer = 0; check(); setTimeout(check, 400); }, 30);
    };
    new MutationObserver(moved).observe(document.documentElement, { attributes: true, attributeFilter: ["style", "class"] });
    new MutationObserver(moved).observe(document.body, { attributes: true, attributeFilter: ["class"] });
    setTimeout(check, 1500);      // ComfyUI may still be putting its theme on while it starts
}

app.registerExtension({
    name: "clown.context.suite.colors",
    setup() { watchTheme(); },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!CLOWN_NODES.has(nodeData.name)) return;
        const onCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = onCreated?.apply(this, arguments);
            this.color = TITLE_PINK;
            this.bgcolor = BLACK_BODY.has(nodeData.name) ? "#000000" : BODY_PINK;
            return r;
        };
    },
});
