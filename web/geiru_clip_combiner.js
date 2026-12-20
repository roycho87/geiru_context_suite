// Geiru Clip Combiner: a panel that sits in the workflow with no inputs or outputs. Load a folder of
// clips (or single clips) from ComfyUI's output folder, order them on the clip bar, preview the joins, and press
// Combine to join them with ffmpeg and save the result in the output folder.
// The clip bar (tiles to click, switch off, remove and drag into order) follows NikoDemon80's Video Oasis Viewer.
// The two-lane timeline (overlaps you can see, join lines you can drag, in / out brackets) follows Nekodificador's
// NKD Timeline and Video Viewer from ComfyUI-NKD-Preview-Tools (GPL-3.0).
// Buttons follow Geiru Window Director (whose buttons follow NikoDemon80's Motion Context Chain node).
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODE = "GeiruClipCombiner";
const ROUTE = "/geiru_clip_combiner";
const TITLE_PINK = "#c2407a";
const BODY_PINK = "#000000";   // black body, like Geiru Save / Load Latent
const LIGHT_BODY = "#6e2347";  // ComfyUI light theme: the suite's pink body colour (the theme shows it light pink)

// ComfyUI's light themes lighten every node (LiteGraph.nodeLightness above 0). Then the body takes the suite's colours
// and the panel turns light; a body colour the user picked is left alone.
function lightTheme() {
  const v = Number(globalThis.LiteGraph?.nodeLightness);
  const on = Number.isFinite(v) && v > 0;
  document.documentElement.classList.toggle("geiru-light", on);
  return on;
}
function themeCombiner(node) {
  const want = lightTheme() ? LIGHT_BODY : BODY_PINK;
  if ([BODY_PINK, LIGHT_BODY].includes(String(node.bgcolor || "").toLowerCase()) && node.bgcolor !== want) {
    node.bgcolor = want; node.setDirtyCanvas?.(true, true);
  }
}
const UPLOADS = "clip_combiner_uploads";
const MIN_W = 470;                                   // the node never gets narrower than its buttons need
const DEFAULT = { folder: "", clips: [], mode: "overlap", overlap: 39, blend_ms: 40, head_join: 22, tail_join: 22,
  save_folder: "combinedvideo", codec: "h264", crf: 19, preset: "medium", pix_fmt: "yuv420p", in_frame: 0, out_frame: 0 };

const CSS = `
.gcc{display:flex;flex-direction:column;gap:6px;color:#ddd;font:11px/1.3 sans-serif;width:100%;box-sizing:border-box;padding:0 0 4px;}
.gcc *{box-sizing:border-box;}
.gcc-credit{color:#8a8a8a;font-size:10px;}
.gcc-row{display:flex;gap:5px;align-items:center;min-width:0;}
.gcc-dd{position:relative;flex:1;min-width:0;}
.gcc-dd-b{width:100%;height:24px;background:#1c1c1c;color:#ddd;border:1px solid #3a3a3a;border-radius:4px;font:11px sans-serif;text-align:left;padding:0 18px 0 6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;cursor:pointer;position:relative;}
.gcc-dd-b::after{content:"▾";position:absolute;right:6px;top:4px;color:#888;}
.gcc-dd-pop{display:none;position:absolute;left:0;top:26px;z-index:30;width:100%;min-width:260px;background:#1d1d1d;border:1px solid #D4537E;border-radius:6px;padding:5px;flex-direction:column;gap:4px;box-shadow:0 6px 18px #000a;box-sizing:border-box;}
.gcc-dd-pop input{width:100%;box-sizing:border-box;}
.gcc-dd-list{max-height:220px;overflow-y:auto;}
.gcc-dd-i{padding:3px 6px;border-radius:3px;cursor:pointer;color:#ddd;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.gcc-dd-i:hover,.gcc-dd-i.k{background:#72243E;}
.gcc-dd-i.on{color:#ED93B1;}
.gcc-dd-none{color:#888;padding:3px 6px;}

.gcc > *{flex-shrink:0;}
.gcc-pn{background:#232323;border-radius:6px;padding:7px;}
.gcc-b{cursor:pointer;border:1px solid #4a4a4a;background:#353535;color:#ddd;border-radius:4px;height:24px;padding:0 8px;font:11px sans-serif;white-space:nowrap;}
.gcc-b:hover{background:#404040;}
.gcc-b:disabled{opacity:.45;cursor:default;}
.gcc-b.pk{background:#72243E;border-color:#993556;color:#fff;}
.gcc-b.pk:hover{background:#8a2c4b;}
.gcc select,.gcc input[type=text],.gcc input[type=number]{background:#1c1c1c;color:#ddd;border:1px solid #3a3a3a;border-radius:4px;height:24px;font:11px sans-serif;padding:0 5px;min-width:0;outline:none;}
.gcc select option{background:#222;}
.gcc-dim{color:#999;white-space:nowrap;}
.gcc-view{position:relative;background:#000;border-radius:6px;overflow:hidden;aspect-ratio:16/9;width:100%;}
.gcc-view video{width:100%;height:100%;object-fit:contain;display:block;}
.gcc-view .empty{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:#666;text-align:center;padding:10px;}
.gcc-pick{background:#1d1d1d;border:1px solid #D4537E;border-radius:6px;height:380px;display:flex;flex-direction:column;gap:5px;padding:7px;}
.gcc-pick .list{flex:1;overflow:auto;background:#161616;border-radius:4px;padding:4px;}
.gcc-pick label{display:flex;gap:6px;align-items:center;padding:2px 3px;cursor:pointer;}
.gcc-pick .list.thumbs{display:grid;grid-template-columns:repeat(auto-fill,minmax(60px,1fr));grid-auto-rows:max-content;gap:5px;align-content:start;overflow-y:scroll;}
.gcc-pick .list.thumbs::-webkit-scrollbar{width:10px;display:block;}
.gcc-pick .list.thumbs::-webkit-scrollbar-thumb{background:#72243E;border-radius:5px;}
.gcc-pick .list.thumbs::-webkit-scrollbar-track{background:#111;}
.gcc-th{position:relative;background:#000;border:2px solid #333;border-radius:5px;overflow:hidden;cursor:pointer;}
.gcc-th:hover{border-color:#777;}
.gcc-th.on{border-color:#D4537E;}
.gcc-th video{width:100%;height:auto;aspect-ratio:16/9;max-height:120px;object-fit:contain;display:block;background:#000;pointer-events:none;}
.gcc-th .nm{font-size:9px;color:#ccc;padding:1px 3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.gcc-th .fr{position:absolute;right:3px;top:3px;background:#000a;color:#ddd;font-size:9px;padding:0 3px;border-radius:3px;}
.gcc-th .no{position:absolute;left:3px;top:3px;min-width:16px;height:16px;line-height:16px;text-align:center;border-radius:8px;background:#D4537E;color:#fff;font:bold 10px sans-serif;display:none;}
.gcc-th.on .no{display:block;}
.gcc canvas.tl{width:100%;height:62px;display:block;border-radius:4px;background:#1c1c1c;cursor:pointer;touch-action:none;}
.gcc-b.on{border-color:#5DCAA5;color:#9FE1CB;}
.gcc-sep{width:1px;height:18px;background:#444;margin:0 1px;}
.gcc-seg{display:inline-flex;border:1px solid #4a4a4a;border-radius:4px;overflow:hidden;}
.gcc-seg span{padding:4px 9px;cursor:pointer;color:#bbb;white-space:nowrap;}
.gcc-seg span.on{background:#72243E;color:#fff;}
.gcc-grid{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:4px 6px;}
.gcc-w{display:flex;justify-content:space-between;align-items:center;background:#1c1c1c;border-radius:10px;height:20px;padding:0 4px 0 10px;min-width:0;}
.gcc-w>span{color:#999;white-space:nowrap;}
.gcc-w input,.gcc-w select{background:transparent !important;border:none !important;height:18px !important;text-align:right;width:52px;padding:0 !important;}
.gcc-w select{width:74px;text-align-last:right;}
.gcc-w.off{opacity:.35;pointer-events:none;}
.gcc-adv{cursor:pointer;color:#bbb;user-select:none;}
.gcc-barw{display:flex;gap:5px;overflow-x:auto;padding:2px 0 4px;min-height:68px;border:1px dashed transparent;border-radius:6px;}
.gcc-barw.drag{border-color:#D4537E;}
.gcc-tile{position:relative;flex:0 0 92px;height:60px;border-radius:5px;overflow:hidden;background:#000;border:2px solid #444;cursor:pointer;}
.gcc-tile.cur{border-color:#D4537E;}
.gcc-tile.off{opacity:.35;}
.gcc-tile.over{border-color:#fff;}
.gcc-tile video{width:100%;height:100%;object-fit:cover;pointer-events:none;display:block;}
.gcc-tile .n{position:absolute;left:0;right:0;bottom:0;background:rgba(0,0,0,.65);color:#eee;font-size:9px;padding:1px 3px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
.gcc-tile .k{position:absolute;top:1px;width:15px;height:15px;border-radius:3px;background:rgba(0,0,0,.7);color:#fff;font-size:10px;line-height:15px;text-align:center;}
.gcc-tile .x{right:1px;} .gcc-tile .o{left:1px;}
.gcc-tile .k:hover{background:#72243E;}
.gcc-plus{flex:0 0 44px;height:60px;border-radius:5px;border:2px dashed #555;color:#888;display:flex;align-items:center;justify-content:center;font-size:20px;cursor:pointer;}
.gcc-plus:hover{color:#fff;border-color:#D4537E;}
.gcc-msg{color:#999;min-height:13px;}
.gcc-bar{flex:1;height:5px;background:#1a1a1a;border-radius:3px;overflow:hidden;}
.gcc-bar div{height:5px;width:0;background:#D4537E;}
.gcc-bar.busy div{width:35%;animation:gccbusy 1.2s ease-in-out infinite;}
@keyframes gccbusy{0%{margin-left:-35%}100%{margin-left:100%}}

/* ComfyUI light theme: light panels and dark text, like the other Geiru nodes. Videos and the timeline stay dark. */
.geiru-light .gcc{color:#2a2427;}
.geiru-light .gcc-credit,.geiru-light .gcc-dim,.geiru-light .gcc-msg,.geiru-light .gcc-w>span,.geiru-light .gcc-dd-none{color:#6f666a;}
.geiru-light .gcc-pn,.geiru-light .gcc-pick{background:#fbf7f9;border-color:#d9b7c5;}
.geiru-light .gcc-pick .list{background:#fff;}
.geiru-light .gcc-pick .list.thumbs::-webkit-scrollbar-track{background:#ead9e0;}
.geiru-light .gcc-dd-b,.geiru-light .gcc select,.geiru-light .gcc input[type=text],.geiru-light .gcc input[type=number],.geiru-light .gcc-w{background:#fff;color:#2a2427;border-color:#d9b7c5;}
.geiru-light .gcc select option{background:#fff;color:#2a2427;}
.geiru-light .gcc-dd-pop{background:#fff;box-shadow:0 6px 18px #0003;}
.geiru-light .gcc-dd-i{color:#2a2427;}
.geiru-light .gcc-dd-i:hover,.geiru-light .gcc-dd-i.k{background:#f3e9ee;}
.geiru-light .gcc-dd-i.on{color:#b0346b;}
.geiru-light .gcc-b,.geiru-light .gcc-seg span{background:#fff;border-color:#d9b7c5;color:#2a2427;}
.geiru-light .gcc-b:hover{background:#f3e9ee;}
.geiru-light .gcc-b.pk,.geiru-light .gcc-seg span.on{background:#c2407a;border-color:#a8336a;color:#fff;}
.geiru-light .gcc-b.pk:hover{background:#a8336a;}
.geiru-light .gcc-b.on{border-color:#2a9d7d;color:#1f7a61;}
.geiru-light .gcc-seg{border-color:#d9b7c5;}
.geiru-light .gcc-adv{color:#4a4246;}
.geiru-light .gcc-sep{background:#d9b7c5;}
.geiru-light .gcc-th,.geiru-light .gcc-tile{border-color:#d9b7c5;}
.geiru-light .gcc-th .nm{background:#fff;color:#2a2427;}
.geiru-light .gcc-th.on,.geiru-light .gcc-tile.cur{border-color:#D4537E;}
.geiru-light .gcc-plus{border-color:#d9b7c5;color:#8d8388;}
.geiru-light .gcc-plus:hover{color:#b0346b;border-color:#D4537E;}
.geiru-light .gcc-bar{background:#ead9e0;}
`;
let cssOnce = false;
function injectCss() { if (cssOnce) return; cssOnce = true; const s = document.createElement("style"); s.textContent = CSS; document.head.appendChild(s); }
function swallow(e) { for (const t of ["pointerdown", "mousedown", "pointerup", "mouseup", "click", "dblclick", "contextmenu", "wheel", "keydown", "keyup"]) e.addEventListener(t, (ev) => ev.stopPropagation()); }
const W = (node, name) => node.widgets?.find((w) => w.name === name);
function hideWidget(w) { if (!w) return; w.hidden = true; w.computeSize = () => [0, -4]; w.type = "hidden"; }
const el = (tag, cls, txt) => { const e = document.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; };
const viewURL = (rel) => { const i = rel.lastIndexOf("/"); return api.apiURL(`/view?filename=${encodeURIComponent(i >= 0 ? rel.slice(i + 1) : rel)}&subfolder=${encodeURIComponent(i >= 0 ? rel.slice(0, i) : "")}&type=output`); };
const getJ = async (url) => (await api.fetchApi(url)).json();

function state(node) { try { return { ...DEFAULT, ...JSON.parse(W(node, "state")?.value || "{}") }; } catch { return { ...DEFAULT }; } }
function setState(node, patch) { const s = { ...state(node), ...patch }; const w = W(node, "state"); if (w) w.value = JSON.stringify(s); node.setDirtyCanvas?.(true, true); return s; }

// the same join math as the Python side
function plan(S) {
  const on = S.clips.filter((c) => c.on !== false), n = on.length, front = Array(n).fill(0), back = Array(n).fill(0), O = Math.max(0, S.overlap | 0);
  for (let k = 0; k < n - 1; k++) {
    if (S.mode === "e2e") continue;
    const j = Math.max(0, Math.min(O, (S.mode === "overlap" ? S.head_join : (k % 2 === 0 ? S.tail_join : S.head_join)) | 0));
    back[k] += O - j; front[k + 1] += j;
  }
  let bad = -1;
  const keep = on.map((c, i) => { const a = front[i], b = c.frames - back[i]; if (b - a < 1 && bad < 0) bad = i; return { c, a, b: Math.max(a + 1, b), fps: c.fps || 24 }; });
  let t = 0; for (const k of keep) { k.start = t; t += k.b - k.a; }
  const total = t, A = Math.max(0, Math.min(total - 1, S.in_frame | 0)), B = S.out_frame > A && S.out_frame < total ? S.out_frame | 0 : total;
  return { keep, bad, total, A: total ? A : 0, B };
}

function creditLine(cls, items) {                 // "Credits: name (what) · name (what)", each name opens that project's GitHub
  const d = el("div", cls); d.append("Credits: ");
  items.forEach(([name, what, url, tip], i) => {
    if (i) d.append(" · ");
    const a = el("a", null, name); a.href = url; a.target = "_blank"; a.rel = "noopener noreferrer"; a.title = tip + "\n" + url;
    a.style.cssText = "color:#ED93B1;text-decoration:underline;cursor:pointer;";
    d.append(a, ` (${what})`);
  });
  return d;
}
// a folder list you can search: type words from the folder's name (in any order) and the list shrinks to the matches.
// It sits on top of a hidden <select>, so the rest of the panel reads and sets folders the same way as before.
function searchSelect(sel, tip, onOpen) {   // onOpen: looks for new folders each time the list opens
  const dd = el("div", "gcc-dd"), b = el("button", "gcc-dd-b"), pop = el("div", "gcc-dd-pop"), q = el("input"), list = el("div", "gcc-dd-list");
  q.type = "text"; q.placeholder = "Search folders…"; b.title = tip || ""; pop.append(q, list); dd.append(b, pop);
  sel.style.display = "none"; sel.after(dd); dd.prepend(sel);
  let k = -1;
  const label = () => { const o = sel.options[sel.selectedIndex]; b.textContent = o ? o.textContent : "(no folders)"; };
  const fill = () => {
    const words = q.value.toLowerCase().split(/[\s/_-]+/).filter(Boolean);
    const opts = [...sel.options].filter((o) => { const n = o.textContent.toLowerCase(); return words.every((w) => n.includes(w)); });
    list.innerHTML = ""; k = opts.length ? 0 : -1;
    if (!opts.length) { list.append(el("div", "gcc-dd-none", "No folder matches.")); return; }
    opts.forEach((o, i) => { const r = el("div", "gcc-dd-i" + (o.value === sel.value ? " on" : "") + (i === 0 ? " k" : ""), o.textContent); r.title = o.textContent; r.dataset.v = o.value;
      r.onmousedown = (e) => e.preventDefault(); r.onclick = () => choose(o.value); list.append(r); });
  };
  const open = () => {
    pop.style.display = "flex"; q.value = ""; fill(); q.focus(); list.querySelector(".on")?.scrollIntoView({ block: "nearest" });
    if (onOpen) { q.placeholder = "Search folders… (looking for new ones)"; Promise.resolve(onOpen()).finally(() => { q.placeholder = "Search folders…"; if (pop.style.display === "flex") fill(); }); }
  };
  const close = () => { pop.style.display = "none"; };
  const choose = (v) => { close(); if (sel.value !== v) { sel.value = v; label(); sel.onchange?.(); } };
  b.onclick = (e) => { e.preventDefault(); pop.style.display === "flex" ? close() : open(); };
  q.oninput = fill;
  q.onkeydown = (e) => {
    e.stopPropagation();
    const rows = [...list.querySelectorAll(".gcc-dd-i")];
    if (e.key === "Escape") close();
    else if (e.key === "Enter") { if (rows[k]) choose(rows[k].dataset.v); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") { e.preventDefault(); if (!rows.length) return; rows[k]?.classList.remove("k"); k = (k + (e.key === "ArrowDown" ? 1 : -1) + rows.length) % rows.length; rows[k].classList.add("k"); rows[k].scrollIntoView({ block: "nearest" }); }
  };
  q.onblur = () => setTimeout(close, 150);
  sel._sync = label; label();
  return dd;
}
function build(node) {
  injectCss();
  const g = { cur: -1, playing: false, raf: null, pf: 0, adv: false, folders: [], loop: false, drag: null };
  node._gcc = g;
  const root = el("div", "gcc");
  const credit = creditLine("gcc-credit", [
    ["NikoDemon80", "clip bar", "https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context", "The clip bar follows the Video Oasis Viewer"],
    ["Nekodificador", "timeline", "https://github.com/Nekodificador/ComfyUI-NKD-Preview-Tools", "The timeline follows the NKD Timeline and Video Viewer"]]);

  // top row
  const top = el("div", "gcc-row");
  const selFolder = el("select"); selFolder.style.flex = "1"; selFolder.title = "Folders inside ComfyUI's output folder that hold videos.";
  const count = el("span", "gcc-dim", "");
  const bFolder = el("button", "gcc-b", "Load folder"); bFolder.title = "Put every clip in this folder that has picture and sound on the clip bar (replaces the bar).";
  const bClips = el("button", "gcc-b", "Load clips"); bClips.title = "Pick single clips from a folder (click the thumbnails, hover to play them) to add to the end of the clip bar.";
  const bClear = el("button", "gcc-b", "Clear"); bClear.title = "Take every clip off the clip bar and reset the in and out points. Nothing is deleted from disk.";
  top.append(selFolder, count, bFolder, bClips, bClear); searchSelect(selFolder, "Folders inside ComfyUI's output folder that hold videos, newest first. Click, then type to search. It looks for new folders each time you open it.", () => g.refreshFolders());

  // viewer (+ the clip picker that covers it)
  const view = el("div", "gcc-view");
  const vid = el("video"); vid.controls = false; vid.playsInline = true; vid.preload = "metadata";
  const empty = el("div", "empty", "Pick a folder and press Load folder, or drop clips on the bar below.");
  const pick = el("div", "gcc-pick"); pick.style.display = "none";
  const pTop = el("div", "gcc-row"); const pSel = el("select"); pSel.style.flex = "1";
  const pAdd = el("button", "gcc-b pk", "Add picked"), pCancel = el("button", "gcc-b", "Cancel");
  const pNone = el("button", "gcc-b", "Unpick all"); pNone.title = "Unpick every clip you picked here.";
  pTop.append(pSel, pAdd, pNone, pCancel); searchSelect(pSel, "Pick the folder to pick clips from. Click, then type to search. It looks for new folders each time you open it.", () => g.refreshFolders());
  const pList = el("div", "list"); pick.append(pTop, pList);
  view.append(vid, empty);

  // transport + timeline
  const tr = el("div", "gcc-row");
  const tbt = (t, tip) => { const b = el("button", "gcc-b", t); b.title = tip; b.style.padding = "0 6px"; return b; };
  const sep = () => el("span", "gcc-sep");
  const bHome = tbt("⏮", "Go to the in point"), bPrev = tbt("|◀", "Back one frame"), bPlay = tbt("▶", "Play / stop the preview of the joined video, here in the browser, between the in and out points. Stopping keeps your place. Nothing is encoded until you press Combine."),
        bNext = tbt("▶|", "Forward one frame"), bIn = tbt("[", "Set the in point at the playhead. Only the stretch between the brackets is saved."),
        bOut = tbt("]", "Set the out point at the playhead."), bAll = tbt("[ ]", "Clear the in and out points (save everything)."), bLoop = tbt("Loop", "Loop the preview");
  const info = el("span", "gcc-dim", ""); info.style.cssText = "flex:1;text-align:right;overflow:hidden;text-overflow:ellipsis;";
  const bSpeed = tbt("1×", "Preview speed: click to step through 1×, 1.5×, 2× and 3×. Only the preview here; the saved video is always normal speed.");
  bSpeed.style.minWidth = "34px";
  const SPEEDS = [1, 1.5, 2, 3];
  bSpeed.onclick = () => { g.speed = SPEEDS[(SPEEDS.indexOf(g.speed || 1) + 1) % SPEEDS.length]; bSpeed.textContent = g.speed + "×"; bSpeed.classList.toggle("on", g.speed !== 1);
    try { g.vid.defaultPlaybackRate = g.speed; g.vid.playbackRate = g.speed; } catch { } };
  tr.append(bHome, bPrev, bPlay, bNext, bSpeed, sep(), bIn, bOut, bAll, sep(), bLoop, info);
  const tl = el("canvas", "tl"); tl.width = 900; tl.height = 124;
  const tlHelp = el("div", "gcc-dim", "White lines = joins (drag one to change the join frame) · dark = trimmed off · yellow = in / out (drag)"); tlHelp.style.whiteSpace = "normal"; tlHelp.style.fontSize = "10px";

  // settings
  const seg = el("div", "gcc-seg");
  const modes = { overlap: el("span", null, "Overlap"), e2e: el("span", null, "End to end"), odds: el("span", null, "Trim only odds") };
  modes.overlap.title = "Each clip repeats the end of the clip before it. The next clip takes over at its head join frame.";
  modes.e2e.title = "Nothing is cut. The clips are just put one after another.";
  modes.odds.title = "Only clips 1, 3, 5… are trimmed; clips 2, 4, 6… stay whole. tail join = where the clip after an odd clip takes over, head join = where an odd clip takes over from the clip before it.";
  seg.append(modes.overlap, modes.e2e, modes.odds);
  const num = (key, min, max, tip) => { const i = el("input"); i.type = "number"; i.min = min; i.max = max; i.step = 1; i.onchange = () => { setState(node, { [key]: +i.value }); paint(node); };
    const r = el("div", "gcc-w"); const l = el("span", null, key.replace("_", " ")); r.title = tip; r.append(l, i); return { r, i }; };
  const nOv = num("overlap", 0, 340, "Frames each clip shares with the clip before it."), nBl = num("blend_ms", 0, 500, "Audio crossfade at each join, in milliseconds.");
  const nHead = num("head_join", 0, 340, "Frame inside the overlap where the later clip takes over (0 = at the very start of the overlap, same as overlap = at its end)."),
        nTail = num("tail_join", 0, 340, "Trim only odds: the join frame used where an odd clip's end meets the next clip.");
  const grid = el("div", "gcc-grid"); grid.append(nOv.r, nBl.r, nHead.r, nTail.r);
  const adv = el("div", "gcc-adv", "▸ Advanced (encode)");
  const advBox = el("div", "gcc-grid"); advBox.style.display = "none";
  const selW = (key, opts, tip) => { const s = el("select"); for (const o of opts) { const op = el("option", null, o); op.value = o; s.append(op); } s.onchange = () => setState(node, { [key]: s.value });
    const r = el("div", "gcc-w"); r.title = tip; r.append(el("span", null, key), s); return { r, i: s }; };
  const aCodec = selW("codec", ["h264", "h265"], "h264 plays everywhere. h265 makes smaller files."), aCrf = num("crf", 0, 51, "Quality: lower = better and bigger. 19 is what your combiner workflow uses."),
        aPreset = selW("preset", ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"], "Slower = smaller file at the same quality."),
        aPix = selW("pix_fmt", ["yuv420p", "yuv420p10le", "yuv444p"], "yuv420p plays everywhere.");
  advBox.append(aCodec.r, aCrf.r, aPreset.r, aPix.r);

  // combine row
  const cRow = el("div", "gcc-row");
  const cL = el("span", "gcc-dim", "save folder");
  const inSave = el("input"); inSave.type = "text"; inSave.style.flex = "1"; inSave.title = "A folder inside ComfyUI's output folder. Files are numbered combined_00001.mp4, combined_00002.mp4…";
  inSave.onchange = () => setState(node, { save_folder: inSave.value.trim() || "combinedvideo" });
  const bComb = el("button", "gcc-b pk", "Combine"); bComb.title = "Join the switched-on clips with ffmpeg and save the video in the save folder.";
  cRow.append(cL, inSave, bComb);
  const pr = el("div", "gcc-row"); const bar = el("div", "gcc-bar"); bar.append(el("div")); pr.append(bar);
  const msg = el("div", "gcc-msg", "");

  // clip bar
  const barw = el("div", "gcc-barw");

  const setPn = el("div", "gcc-pn"); setPn.style.cssText = "display:flex;flex-direction:column;gap:6px;";
  const segRow = el("div", "gcc-row"); segRow.append(seg);
  setPn.append(segRow, grid, adv, advBox, cRow, pr);
  root.append(credit, top, view, tr, tl, tlHelp, pick, barw, setPn, msg);
  swallow(root);
  Object.assign(g, { root, selFolder, pSel, count, vid, empty, pick, pList, tl, info, bLoop, bPlay, modes, nOv, nBl, nHead, nTail, aCodec, aCrf, aPreset, aPix, inSave, barw, msg, bComb, bar, advBox, adv });
  const say = (t) => { msg.textContent = t || ""; }; g.say = say;

  // ---- folders and loading
  const fillFolders = (sel, keep) => { sel.innerHTML = ""; for (const f of g.folders) { const o = el("option", null, f || "(output)"); o.value = f; sel.append(o); } if (keep != null && g.folders.includes(keep)) sel.value = keep; sel._sync?.(); };
  const refresh = async (tell) => {
    try { const r = await getJ(ROUTE + "/folders"); if (!r.ok) { say(r.error); return; }
      const before = new Set(g.folders || []); g.folders = r.folders;
      fillFolders(selFolder, state(node).folder); fillFolders(pSel, pSel.value || state(node).folder); await countFolder();
      if (pick.style.display === "flex") fillPick();           // the clip picker is open: show that folder's clips again too
      if (tell === true) { const fresh = r.folders.filter((f) => !before.has(f)).length;
        say(`${r.folders.length} folder${r.folders.length === 1 ? "" : "s"} with videos` + (fresh ? `, ${fresh} new.` : ", nothing new.")); } }
    catch (e) { say("Couldn't list folders: " + e.message); }
  };
  g.refresh = refresh;
  const countFolder = async () => { if (!g.folders.length) { count.textContent = "no videos in output"; return; }
    try { const r = await getJ(ROUTE + "/list?folder=" + encodeURIComponent(selFolder.value)); count.textContent = r.ok ? `${r.clips.length} with sound` : ""; } catch { count.textContent = ""; } };
  selFolder.onchange = () => { setState(node, { folder: selFolder.value }); countFolder(); };
  // each time a folder list opens: look again for folders (one look at a time)
  g.refreshFolders = () => g.lookFolders || (g.lookFolders = (async () => {
    try { const r = await getJ(ROUTE + "/folders"); if (r.ok) { g.folders = r.folders; fillFolders(selFolder, state(node).folder); fillFolders(pSel, pSel.value || state(node).folder); } }
    catch { } finally { g.lookFolders = null; }
  })());
  bClear.onclick = () => {
    const n = state(node).clips.length; if (!n) { say("The clip bar is already empty."); return; }
    stop(node); setState(node, { clips: [], in_frame: 0, out_frame: 0 }); g.cur = -1; g.pf = 0; g.vid._rel = null;
    rebuildBar(node); show(node, g.cur); paint(node); say(`Cleared ${n} clip${n === 1 ? "" : "s"} from the clip bar. Nothing was deleted from disk.`);
  };
  bFolder.onclick = async () => {
    if (!g.folders.length) { say("No folders with videos in ComfyUI's output folder yet."); return; }
    stop(node);
    try { const r = await getJ(ROUTE + "/list?folder=" + encodeURIComponent(selFolder.value));
      if (!r.ok) { say(r.error); return; }
      setState(node, { folder: selFolder.value, clips: r.clips.map((c) => ({ ...c, on: true })) }); g.cur = r.clips.length ? 0 : -1;
      say(`${r.clips.length} clips loaded` + (r.skipped ? ` · ${r.skipped} skipped (no sound)` : "")); rebuildBar(node); show(node, g.cur); }
    catch (e) { say("Couldn't load: " + e.message); }
  };
  // the clips as thumbnails: click to pick (numbered in the order you pick them), hover to play
  let picked = [];
  const pickCount = () => { pAdd.textContent = picked.length ? `Add ${picked.length} picked` : "Add picked";
    for (const t of pList.querySelectorAll(".gcc-th")) { const i = picked.indexOf(t._clip); t.classList.toggle("on", i >= 0); t.querySelector(".no").textContent = i >= 0 ? String(i + 1) : ""; } };
  pList.addEventListener("wheel", (e) => { if (pList.scrollHeight > pList.clientHeight) e.stopPropagation(); }, { passive: true });   // scroll the list, not the canvas
  pNone.onclick = () => { picked = []; pickCount(); };
  const fillPick = async () => { pList.innerHTML = ""; pList.classList.add("thumbs"); picked = []; pickCount();
    try { const r = await getJ(ROUTE + "/list?folder=" + encodeURIComponent(pSel.value)); if (!r.ok) { pList.textContent = r.error; return; }
      if (!r.clips.length) pList.textContent = "No clips with sound in this folder.";
      for (const c of r.clips) {
        const t = el("div", "gcc-th"), v = el("video"); t._clip = c; t.title = `${c.name} · ${c.frames} frames\nClick to pick, hover to play`;
        v.muted = true; v.loop = true; v.playsInline = true; v.preload = "metadata"; v.src = viewURL(c.rel) + "#t=0.1";
        if (c.w > 0 && c.h > 0) v.style.aspectRatio = `${c.w} / ${c.h}`;                 // the clip's own shape, so tall clips aren't a sliver
        v.addEventListener("loadedmetadata", () => { if (v.videoWidth && v.videoHeight) v.style.aspectRatio = `${v.videoWidth} / ${v.videoHeight}`; }, { once: true });
        t.append(v, el("span", "no", ""), el("span", "fr", c.frames + "f"), el("div", "nm", c.name));
        t.onmouseenter = () => { try { v.currentTime = 0; v.muted = false; v.play().catch(() => { v.muted = true; v.play().catch(() => { }); }); } catch { } };   // with sound (muted only if the browser refuses)
        t.onmouseleave = () => { try { v.pause(); v.muted = true; v.currentTime = 0.1; } catch { } };
        t.onclick = () => { const i = picked.indexOf(c); if (i >= 0) picked.splice(i, 1); else picked.push(c); pickCount(); };
        pList.append(t);
      } }
    catch (e) { pList.textContent = e.message; } };
  const openPick = () => { stop(node); pick.style.display = "flex"; fit(node); fillFolders(pSel, pSel.value || selFolder.value); fillPick(); };
  bClips.onclick = openPick; g.openPick = openPick; pSel.onchange = fillPick; pCancel.onclick = () => { stopThumbs(); pick.style.display = "none"; fit(node); };
  const stopThumbs = () => { for (const v of pList.querySelectorAll("video")) { try { v.pause(); v.removeAttribute("src"); v.load(); } catch { } } };   // free the previews when the panel closes
  pAdd.onclick = () => { const add = picked.map((c) => ({ ...c, on: true })); stopThumbs();
    if (add.length) { const S = state(node); setState(node, { clips: [...S.clips, ...add] }); if (g.cur < 0) g.cur = 0; rebuildBar(node); show(node, g.cur); say(`${add.length} clips added.`); }
    pick.style.display = "none"; fit(node); };

  // ---- drop clips from the computer: they are copied into output/clip_combiner_uploads
  barw.addEventListener("dragover", (e) => { if (e.dataTransfer?.types?.includes("Files")) { e.preventDefault(); e.stopPropagation(); barw.classList.add("drag"); } });
  barw.addEventListener("dragleave", () => barw.classList.remove("drag"));
  barw.addEventListener("drop", async (e) => {
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault(); e.stopPropagation(); barw.classList.remove("drag");
    const names = [];
    for (const f of e.dataTransfer.files) {
      if (!/\.(mp4|mov|mkv|webm|m4v)$/i.test(f.name)) continue;
      say("Copying " + f.name + " into output/" + UPLOADS + "…");
      const fd = new FormData(); fd.append("image", f, f.name); fd.append("type", "output"); fd.append("subfolder", UPLOADS); fd.append("overwrite", "true");
      try { const r = await api.fetchApi("/upload/image", { method: "POST", body: fd }); if (r.ok) names.push((await r.json()).name); } catch { }
    }
    if (!names.length) { say("Only video files can be dropped here."); return; }
    try { const r = await getJ(ROUTE + "/list?folder=" + encodeURIComponent(UPLOADS)); const add = (r.clips || []).filter((c) => names.includes(c.name)).map((c) => ({ ...c, on: true }));
      const S = state(node); setState(node, { clips: [...S.clips, ...add] }); if (g.cur < 0 && add.length) g.cur = 0; rebuildBar(node); show(node, g.cur);
      say(`${add.length} added` + (names.length > add.length ? ` · ${names.length - add.length} skipped (no sound)` : "")); refresh(); }
    catch (er) { say("Couldn't add: " + er.message); }
  });

  // ---- settings
  for (const [k, sp] of Object.entries(modes)) sp.onclick = () => { setState(node, { mode: k }); paint(node); };
  adv.onclick = () => { g.adv = !g.adv; advBox.style.display = g.adv ? "grid" : "none"; adv.textContent = (g.adv ? "▾" : "▸") + " Advanced (encode)"; fit(node); };
  bPlay.onclick = () => (g.playing ? stop(node) : play(node));
  bLoop.onclick = () => { g.loop = !g.loop; paint(node); };
  bHome.onclick = () => seek(node, plan(state(node)).A);
  bPrev.onclick = () => seek(node, g.pf - 1); bNext.onclick = () => seek(node, g.pf + 1);
  bIn.onclick = () => { const P = plan(state(node)); setState(node, { in_frame: Math.max(0, Math.min(P.B - 1, Math.round(g.pf))) }); paint(node); };
  bOut.onclick = () => { const P = plan(state(node)); const o = Math.max(P.A + 1, Math.min(P.total, Math.round(g.pf) + 1)); setState(node, { out_frame: o >= P.total ? 0 : o }); paint(node); };
  bAll.onclick = () => { setState(node, { in_frame: 0, out_frame: 0 }); paint(node); };
  // timeline: drag a bracket, drag a join line, or click to go there
  const txy = (e) => { const r = tl.getBoundingClientRect(); return [(e.clientX - r.left) / r.width * tl.width, (e.clientY - r.top) / r.height * tl.height]; };
  tl.addEventListener("pointerdown", (e) => {
    const S = state(node), P = plan(S); if (!P.total) return;
    tl.setPointerCapture(e.pointerId); stop(node);
    const [x, y] = txy(e), fx = (f) => f / P.total * tl.width;
    if (Math.abs(x - fx(P.A)) < 9 && P.A > 0 || x < 9 && P.A === 0) { g.drag = { kind: "in" }; return; }
    if (Math.abs(x - fx(P.B)) < 9) { g.drag = { kind: "out" }; return; }
    if (y > 24 && S.mode !== "e2e") for (let k = 1; k < P.keep.length; k++) if (Math.abs(x - fx(P.keep[k].start)) < 8) {
      const key = S.mode === "overlap" ? "head_join" : ((k - 1) % 2 === 0 ? "tail_join" : "head_join");
      g.drag = { kind: "join", key, x0: x, j0: S[key] | 0 }; return; }
    g.drag = { kind: "seek" }; seek(node, x / tl.width * P.total);
  });
  tl.addEventListener("pointermove", (e) => {
    const d = g.drag; if (!d) return;
    const S = state(node), P = plan(S), [x] = txy(e), f = Math.round(Math.max(0, Math.min(P.total, x / tl.width * P.total)));
    if (d.kind === "in") setState(node, { in_frame: Math.min(P.B - 1, f) });
    else if (d.kind === "out") setState(node, { out_frame: f >= P.total ? 0 : Math.max(P.A + 1, f) });
    else if (d.kind === "join") setState(node, { [d.key]: Math.max(0, Math.min(S.overlap | 0, d.j0 + Math.round((x - d.x0) / tl.width * P.total))) });
    else { seek(node, f); return; }
    paint(node);
  });
  tl.addEventListener("pointerup", () => { g.drag = null; });
  bComb.onclick = async () => {
    const S = state(node), on = S.clips.filter((c) => c.on !== false), P = plan(S);
    if (on.length < 2) { say("Switch on at least two clips to combine."); return; }
    if (P.bad >= 0) { say(`Clip ${P.bad + 1} is too short for these settings.`); return; }
    stop(node); bComb.disabled = true; bar.classList.add("busy"); say(`Combining ${on.length} clips…`);
    try { const r = await (await api.fetchApi(ROUTE + "/combine", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...S, clips: on.map((c) => c.rel), in_frame: P.A, out_frame: P.B < P.total ? P.B : 0 }) })).json();
      say(r.ok ? `Saved output/${r.file} · ${r.frames} frames · ${r.seconds}s` : r.error); if (r.ok) refresh(); }
    catch (e) { say("Combine failed: " + e.message); }
    bComb.disabled = false; bar.classList.remove("busy");
  };

  const dom = node.addDOMWidget("clip_combiner", "GEIRU_CLIP_COMBINER", root, { serialize: false, getMinHeight: () => contentHeight(root) ?? 560 });
  dom.computeSize = (width) => [Math.max(width, MIN_W), contentHeight(root) ?? 560];
  return g;
}

function contentHeight(root) {
  const kids = [...root.children].filter((k) => k.style.display !== "none");
  if (!root.isConnected || !root.offsetWidth || !kids.length) return null;
  const h = kids.reduce((a, k) => a + k.offsetHeight, 0);
  return h ? h + 6 * (kids.length - 1) + 10 : null;
}
function fitIfChanged(node) {          // a redraw only re-fits the height when the contents got taller or shorter, so dragging the corner isn't fought
  const g = node._gcc, h = contentHeight(g.root);
  if (h == null || h === g.fitH) return;
  g.fitH = h; fit(node);
}
function fit(node) {
  requestAnimationFrame(() => {
    const min = node.computeSize?.();
    if (!min || contentHeight(node._gcc.root) == null) return;
    if (Math.abs(node.size[1] - min[1]) > 2 || node.size[0] < MIN_W) { node.setSize([Math.max(node.size[0], MIN_W), min[1]]); node.setDirtyCanvas?.(true, true); }
  });
}

// ---- the clip bar
function rebuildBar(node) {
  const g = node._gcc, S = state(node); g.barw.innerHTML = "";
  S.clips.forEach((c, i) => {
    const t = el("div", "gcc-tile" + (c.on === false ? " off" : "") + (i === g.cur ? " cur" : "")); t.draggable = true; t.title = `${c.rel} · ${c.frames} frames`;
    const v = el("video"); v.muted = true; v.preload = "metadata"; v.src = viewURL(c.rel) + "#t=0.1";
    const o = el("div", "k o", c.on === false ? "○" : "●"); o.title = "Switch this clip on or off";
    const x = el("div", "k x", "×"); x.title = "Take off the clip bar (the file stays)";
    t.append(v, o, x, el("div", "n", `${i + 1} · ${c.name}`));
    t.onclick = () => { stop(node); g.cur = i; show(node, i); rebuildBar(node); };
    o.onclick = (e) => { e.stopPropagation(); const cl = state(node).clips; cl[i].on = cl[i].on === false; setState(node, { clips: cl }); rebuildBar(node); };
    x.onclick = (e) => { e.stopPropagation(); stop(node); const cl = state(node).clips; cl.splice(i, 1); setState(node, { clips: cl }); g.cur = Math.min(g.cur, cl.length - 1); rebuildBar(node); show(node, g.cur); };
    t.addEventListener("dragstart", (e) => { g.dragFrom = i; e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(i)); });
    t.addEventListener("dragover", (e) => { if (g.dragFrom != null) { e.preventDefault(); e.stopPropagation(); t.classList.add("over"); } });
    t.addEventListener("dragleave", () => t.classList.remove("over"));
    t.addEventListener("drop", (e) => { if (g.dragFrom == null) return; e.preventDefault(); e.stopPropagation(); const from = g.dragFrom; g.dragFrom = null;
      if (from === i) return; stop(node); const cl = state(node).clips, cur = cl[g.cur]; const [m] = cl.splice(from, 1); cl.splice(i, 0, m); setState(node, { clips: cl }); g.cur = cl.indexOf(cur); rebuildBar(node); });
    t.addEventListener("dragend", () => { g.dragFrom = null; });
    g.barw.append(t);
  });
  const plus = el("div", "gcc-plus", "+"); plus.title = "Load clips"; plus.onclick = () => g.openPick();
  g.barw.append(plus);
  paint(node);
}
function show(node, i, at) {
  const g = node._gcc, c = state(node).clips[i];
  g.empty.style.display = c ? "none" : "flex";
  if (!c) { g.vid.removeAttribute("src"); g.vid.load(); paint(node); return; }
  const url = viewURL(c.rel);
  const seek = () => { if (at != null) g.vid.currentTime = at; };
  if (g.vid._rel !== c.rel) { g.vid._rel = c.rel; g.vid.src = url; g.vid.addEventListener("loadedmetadata", seek, { once: true }); } else seek();
  paint(node);
}

// ---- preview: the kept part of every switched-on clip, one after another, between the in and out points
function locate(P, f) {                            // joined frame -> which kept clip, and the frame inside that clip's file
  f = Math.max(0, Math.min(P.total - 1, f));
  let i = P.keep.findIndex((k) => f < k.start + (k.b - k.a)); if (i < 0) i = P.keep.length - 1;
  const k = P.keep[i]; return { i, k, local: k.a + (f - k.start) };
}
function seek(node, f) {
  const g = node._gcc, S = state(node), P = plan(S); if (!P.total) return;
  stop(node); g.pf = Math.max(0, Math.min(P.total - 1, f));
  const L = locate(P, g.pf); g.cur = S.clips.indexOf(L.k.c);
  for (const [n, t] of [...g.barw.querySelectorAll(".gcc-tile")].entries()) t.classList.toggle("cur", n === g.cur);
  show(node, g.cur, (L.local + 0.01) / L.k.fps);
}
function stop(node) { const g = node._gcc; g.playing = false; cancelAnimationFrame(g.raf); try { g.vid.pause(); } catch { } paint(node); }
function play(node) {
  const g = node._gcc, S = state(node), P = plan(S);
  if (!P.keep.length) { g.say("Load some clips first."); return; }
  if (P.bad >= 0) { g.say(`Clip ${P.bad + 1} is too short for these settings.`); return; }
  g.playing = true; let i = 0;
  const start = (idx, local) => { i = idx; const k = P.keep[i]; g.cur = S.clips.indexOf(k.c); g.vid._rel = k.c.rel; g.vid.src = viewURL(k.c.rel);
    g.vid.addEventListener("loadedmetadata", () => { if (!g.playing) return; g.vid.currentTime = (local ?? k.a) / k.fps; g.vid.defaultPlaybackRate = g.vid.playbackRate = g.speed || 1; g.vid.play().catch(() => { }); }, { once: true });
    g.empty.style.display = "none";
    for (const [n, t] of [...g.barw.querySelectorAll(".gcc-tile")].entries()) t.classList.toggle("cur", n === g.cur); };
  const from = (f) => { const L = locate(P, f); start(L.i, L.local); };
  const step = () => {
    if (!g.playing) return;
    const k = P.keep[i];
    if (g.vid.readyState >= 2) {
      g.pf = k.start + Math.max(0, g.vid.currentTime * k.fps - k.a);
      const clipEnd = g.vid.currentTime >= k.b / k.fps - 0.5 / k.fps || g.vid.ended;
      if (g.pf >= P.B - 0.5 || (clipEnd && i + 1 >= P.keep.length)) { if (g.loop) from(P.A); else { stop(node); return; } }
      else if (clipEnd) start(i + 1);
    }
    paint(node); g.raf = requestAnimationFrame(step);
  };
  from(g.pf >= P.A && g.pf < P.B - 1 ? g.pf : P.A); g.raf = requestAnimationFrame(step);
}

function paint(node) {
  const g = node._gcc; if (!g) return;
  const S = state(node), P = plan(S), set = (i, v) => { if (document.activeElement !== i) i.value = v; };
  set(g.nOv.i, S.overlap); set(g.nBl.i, S.blend_ms); set(g.nHead.i, S.head_join); set(g.nTail.i, S.tail_join);
  set(g.aCodec.i, S.codec); set(g.aCrf.i, S.crf); set(g.aPreset.i, S.preset); set(g.aPix.i, S.pix_fmt); set(g.inSave, S.save_folder);
  for (const [k, sp] of Object.entries(g.modes)) sp.classList.toggle("on", S.mode === k);
  const e2e = S.mode === "e2e";
  g.nOv.r.classList.toggle("off", e2e); g.nBl.r.classList.toggle("off", e2e); g.nHead.r.classList.toggle("off", e2e); g.nTail.r.classList.toggle("off", e2e || S.mode === "overlap");
  g.bLoop.classList.toggle("on", g.loop); g.bPlay.textContent = g.playing ? "■" : "▶";
  { const w = Math.round((g.tl.clientWidth || 0) * 2); if (w > 100 && g.tl.width !== w) g.tl.width = w; }   // never stretched when the node is widened
  const c = g.tl.getContext("2d"), Wd = g.tl.width, H = g.tl.height, RH = 24, LH = (H - RH) / 2; c.clearRect(0, 0, Wd, H);
  const fx = (f) => f / (P.total || 1) * Wd, fps = P.keep[0]?.fps || 24, curClip = S.clips[g.cur];
  c.fillStyle = "#1a1a1a"; c.fillRect(0, 0, Wd, RH); c.fillStyle = "#111"; c.fillRect(0, RH, Wd, H - RH);
  if (!g.playing && !g.drag && curClip && g.vid.readyState >= 1) { const k = P.keep.find((q) => q.c === curClip); if (k) g.pf = k.start + Math.max(0, Math.min(k.b - k.a - 1, g.vid.currentTime * k.fps - k.a)); }
  P.keep.forEach((k, i) => {                       // each clip at its full length: odd clips on the top lane, even below, so overlaps show
    const y = RH + (i % 2) * LH + 3, h = LH - 6, x0 = fx(k.start - k.a), x1 = fx(k.start - k.a + k.c.frames), cur = k.c === curClip;
    c.fillStyle = i === P.bad ? "#7a2020" : cur ? "#8a2c4b" : "#3a1a2a"; c.strokeStyle = "#D4537E"; c.lineWidth = cur ? 3 : 1.5;
    c.beginPath(); c.roundRect ? c.roundRect(x0 + 1, y, Math.max(3, x1 - x0 - 2), h, 5) : c.rect(x0 + 1, y, x1 - x0 - 2, h); c.fill(); c.stroke();
    c.fillStyle = "rgba(0,0,0,.72)";               // trimmed off its start and its end
    if (k.a > 0) c.fillRect(x0 + 1, y, fx(k.start) - x0 - 1, h);
    if (k.b < k.c.frames) c.fillRect(fx(k.start + k.b - k.a), y, x1 - fx(k.start + k.b - k.a) - 1, h);
    c.fillStyle = "#F4C0D1"; c.font = "20px sans-serif"; if (fx(k.b - k.a) > 34) c.fillText(String(S.clips.indexOf(k.c) + 1), fx(k.start) + 8, y + h / 2 + 7);
  });
  c.fillStyle = "#fff"; for (let k = 1; k < P.keep.length; k++) c.fillRect(fx(P.keep[k].start) - 1.5, RH, 3, H - RH);
  c.fillStyle = "#888"; c.font = "16px sans-serif";
  const secs = P.total / fps, stp = secs > 240 ? 60 : secs > 90 ? 30 : secs > 40 ? 10 : secs > 12 ? 5 : 1;
  for (let t = 0; t < secs; t += stp) { const x = fx(t * fps); c.fillRect(x, RH - 7, 1, 7); c.fillText(t + "s", x + 4, 16); }
  if (P.total) {                                   // in / out: dim what is left out, yellow brackets
    c.fillStyle = "rgba(0,0,0,.6)"; c.fillRect(0, 0, fx(P.A), H); c.fillRect(fx(P.B), 0, Wd - fx(P.B), H);
    c.fillStyle = "#EF9F27"; c.fillRect(Math.max(0, fx(P.A) - 2), 0, 5, H); c.fillRect(Math.min(Wd - 5, fx(P.B) - 3), 0, 5, H);
    c.fillStyle = "#85B7EB"; c.fillRect(fx(g.pf) - 1.5, 0, 3, H);
  }
  const on = S.clips.filter((k) => k.on !== false).length, part = P.A > 0 || P.B < P.total;
  g.info.textContent = S.clips.length ? `f ${Math.round(g.pf)} · ${on} of ${S.clips.length} on · ${P.total} fr · ${secs.toFixed(2)}s` + (part ? ` · saving ${P.A}–${P.B}` : "") + (P.bad >= 0 ? ` · clip ${P.bad + 1} too short` : "") : "";
  fitIfChanged(node);
}

app.registerExtension({
  name: "geiru.clip_combiner",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onCreated?.apply(this, arguments);
      this.color = TITLE_PINK; this.bgcolor = BODY_PINK;
      themeCombiner(this);
      const me = this, themeTimer = setInterval(() => { if (me.graph) themeCombiner(me); }, 700);
      const gone = this.onRemoved;
      this.onRemoved = function () { clearInterval(themeTimer); return gone?.apply(this, arguments); };
      hideWidget(W(this, "state"));
      const g = build(this);
      this.setSize?.([MIN_W, 620]);
      g.vid.addEventListener("timeupdate", () => { if (!g.playing) paint(this); });
      g.refresh().then(() => { rebuildBar(this); g.cur = state(this).clips.length ? 0 : -1; show(this, g.cur); });
      return r;
    };
    const onResize = nodeType.prototype.onResize;
    nodeType.prototype.onResize = function (size) {
      if (size && this._gcc) { size[0] = Math.max(size[0], MIN_W); requestAnimationFrame(() => paint(this)); }
      return onResize?.apply(this, arguments);
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function () {
      const r = onConfigure?.apply(this, arguments);
      hideWidget(W(this, "state"));
      const g = this._gcc;
      if (g) { g.cur = state(this).clips.length ? 0 : -1; g.refresh().then(() => { rebuildBar(this); show(this, g.cur); }); }
      return r;
    };
  },
});
