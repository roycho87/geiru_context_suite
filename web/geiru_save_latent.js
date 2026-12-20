// Geiru Save Latent: its optional inputs are marked "(optional with GCS)" on the node. With the Geiru nodes
// (Geiru Prompt, Geiru Media Loader, Geiru Reference To Video) in the workflow they are picked up by themselves.
import { app } from "../../scripts/app.js";

const NODE = "GeiruSaveLatent";
const OPTIONAL_WITH_GCS = ["prompt", "conditioning", "pin_frames"];

function label(node) {
  if ((node?.comfyClass ?? node?.type) !== NODE) return;
  for (const input of node.inputs ?? []) {
    if (OPTIONAL_WITH_GCS.includes(input.name)) input.label = `${input.name} (optional with GCS)`;
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "geiru.save_latent_labels",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = created?.apply(this, arguments);
      setTimeout(() => label(this), 0);
      return r;
    };
  },
  loadedGraphNode(node) { label(node); },
});
