# Geiru Context Suite

ComfyUI nodes for long MiniMax H3 videos without the quality slowly falling apart: chains of clips, or one long render in overlapping windows.

> Formerly the **Clown Context Suite** (renamed to avoid mix-ups with ClownsharkBatwing's [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) nodes). Old workflows still load.

## Credits

This suite builds on other people's work. All credit to them:

- **seitanism**: [ComfyUI-H3-Motion-Context-MultiRef](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef). Holding the previous shot's real latents, masked, at the start of the next one is his method; Geiru Context is built on it.
- **NikoDemon80**: [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context), the Chain node (copied in as [Geiru Chain](#geiru-chain)), the Save Latent and Load Latent nodes (copied in as [Geiru Save Latent and Geiru Load Latent](#geiru-save-latent-and-geiru-load-latent)), the sound trimming in [Geiru Context Trim](#geiru-context-trim) (all GPL-3.0), months of drift measurements, the idea behind Window Director, and the hooks in H3 Motion Context 0.9 that the Motion Context Adapter uses, and the Video Oasis Viewer that Geiru Clip Combiner's clip bar follows.
- **ethanfel (Lumifel)**: the context noise idea behind Geiru Context Noise ([ComfyUI-MiniMaxH3-Context-Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop)), and [ComfyUI-H3-Prompt-IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE).
- **drozbay**: native H3 latent-mask support and the masked-extension method everything here relies on ([MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments)).
- **kijai**: ComfyUI's MiniMax H3 support and the H3 context windows ([PR #17425](https://github.com/Comfy-Org/ComfyUI/pull/17425)) that Hybrid Windows is built on, and the memory fix idea from [PR #17993](https://github.com/Comfy-Org/ComfyUI/pull/17993).
- **JalenBrunson**: [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows), which Geiru Hybrid Windows works like.
- **ckinpdx**: Carry Attention in [ComfyUI-MMH3Tools](https://github.com/ckinpdx/ComfyUI-MMH3Tools), which led to Geiru Keystone Attention.
- **TrentHunter82**: [TrentNodes](https://github.com/TrentHunter82/TrentNodes). Its degrade node showed how much a clean frame 0 matters (the idea behind Keystone).
- **justinthevoid**: Window Director's **Replace selected** ([PR #6](https://github.com/roycho87/geiru_context_suite/pull/6)).
- **Nekodificador**: [ComfyUI-NKD-Preview-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Preview-Tools) (GPL-3.0). Geiru Clip Combiner's two-lane timeline follows his NKD Timeline and Video Viewer.
- **speedyrulz**: spying on his [fork](https://github.com/speedyrulz/geiru_context_suite) pointed out a bunch of mistakes I made with the default settings, and a good number of the fixes and improvements here came from it.
- Everyone on the Banodoco Discord and r/StableDiffusion who tested, argued and shared results.

## The problem, and the fix

Each chained H3 clip starts from the tail of the last one, so a little detail and colour is lost every clip and the loss stacks up.

Clip 1's first frame is the only frame from before any drift. **Geiru Keystone** pulls every shot back toward it, so the loss can't stack up. Start with the [Geiru Toneido Default](#example-workflows) workflow.

## Nodes

Most important first. Everything is under the **Geiru Context Suite** category.

| Node | What it does |
|---|---|
| **Geiru Context** | Holds the previous shot's last frames (and audio) at the start of this shot. Has the `degradation_protection` switch. |
| **Geiru Keystone** | Puts clip 1's first frame (the keystone) into every shot. |
| **Geiru Keystone Attention** | Makes the keystone pull harder than the carried frames on the lighting blocks, holding clip 1's brightness. |
| **Geiru Context Noise** | ethanfel's context noise on the held frames, so H3 doesn't copy them too exactly. |
| **Geiru Motion Context Adapter** | Adds the degradation protection to NikoDemon80's H3 Motion Context chains and Chain Upscale, from one node. |
| **Geiru Hybrid Windows** | One long render (a minute or more) in overlapping windows, with the keystone in every window. |
| **Geiru Window Director** | Optional, after Hybrid Windows: build the render one window at a time. |
| **Geiru Late Lock** | Picks the step Keystone's latents come in, so the shot picks its own pose first. |
| **Geiru Anchoring** | Holds a source's frames (and audio) at the end of this shot. |
| **Geiru Shot Counter** | The shot number. Can follow the Motion Context Chain node's count. |
| **Geiru Chain** | nikodemon's Motion Context Chain node, renamed. |
| **Geiru Save Latent** | Saves a clip's latent (video + audio) so the next clip can continue from it. A copy of nikodemon's Motion Context Save Latent. |
| **Geiru Load Latent** | Loads the previous clip's latent. A copy of nikodemon's Motion Context Load Latent. |
| **Geiru Context Trim** | Cuts the overlap off each decoded clip (picture and sound) so the clips join back to back. |
| **Geiru Clip Combiner** | Joins your finished shot videos back into one video, with the overlaps cut out and the sound blended at every seam. |

## Degradation protection (one switch)

Keystone, Late Lock, Keystone Attention and Context Noise keep their own settings. **Geiru Context**'s `degradation_protection` switch turns them all on (default) or off together. Use it on for long stretches of one scene, off around cuts. When the scene changes, point Keystone's `source_clip` at the first clip that fully shows the new scene.

**Wiring:** Geiru Context → Geiru Context Noise → (Geiru Anchoring) → Geiru Keystone → (Geiru Late Lock) → sampler, with the model through each of them, then through Geiru Keystone Attention to the guider.

**Turbo LoRA:** all testing used `minimax_h3_ref2v_turbo_8step_v1.0_768p_comfyui_resized_avg_rank_64_bf16`. Other turbos can handle the held frames differently; if you see degradation, try that one.

### Results

50-clip chain (about 5 min 20 s, four scenes, same seed): by clip 20 the plain chain had fallen apart; with protection it stayed clean.

![50-clip test, end of each section (protection on, top; plain chain, bottom)](https://raw.githubusercontent.com/roycho87/NerdNotes/main/20261101/media/beach_compare.png)

Brightness lost by clip 10 of a beach chain: 28% with no protection, 22% with keystone only, 8% with keystone + Keystone Attention. Over 30 clips it held about −9%, against −17% for keystone + capstone ([NerdNotes, tests 19 and 20](https://github.com/roycho87/NerdNotes)).

## Geiru Context

Copies the previous shot's real latents into the start of this shot and masks them so the sampler keeps them. Frame counts go 5, 22, 39, 56… (17n + 5); drop settings go in steps of 17.

- `head_frames`: the overlap with the previous shot.
- `drop_last`: frees the last held frames so the model remakes them.
- `hold_audio`: holds the previous shot's audio for the overlap. `audio_drop_last` trims it, `audio_feather_ticks` fades it at the join.
- `shot_number` (optional, from the Shot Counter): the first shot passes through.

**Recommended:** `head_frames` 39, `drop_last` 17.

**Clip length (a suggestion, not a requirement):** the nodes work at any length. **141**, **192**, **243**, **294** and **345** frames are suggested because they keep the held audio lined up with H3's audio grid. With other lengths the sound frames are misaligned with the video frames, which can cause a drone that slowly builds up over time. This is a general tip for any H3 chain, not something specific to these nodes.

**Joining:** with 39 / `drop_last` 17, the new shot's frames 0-21 are exact copies of the previous shot's 153-174. Either cut the last 39 frames off every clip except the last, or cut the last 17 off each clip and the first 22 off the next. [Seamless Video Combiner](https://github.com/roycho87/workflows/blob/main/workflows/seamless_video_combiner/clussy_origin_story.json) does it for you, sound included.

## Geiru Keystone

- **keystone** = clip 1's first frame, locked into each shot's latent 0. With Geiru Context in front, the real frame is put back after sampling.
- **capstone** = a frame from the end of clip 1, tacked onto the back of the shot for each model call and cut off again.

| Setting | Meaning |
|---|---|
| `placement` | `keystone front` (default, recommended), `keystone front + back`, `capstone front + back`, `keystone front + capstone back`. |
| `source_clip` | The clip they come from (1 by default). Change it when the scene changes. |
| `latent_folder` | Your chain's Save Latent folder (e.g. `h3_context`). Empty = use the source clip input. |

## Geiru Keystone Attention

Every frame's attention is shared between the prompt, references, sound, new frames, carried frames and keystone. Keystone Attention only re-splits the share between the **keystone** and the **carried frames**, on the 13 lighting blocks (31-33, 36-44, 47) that carry brightness. Works with any attention (Sage, PyTorch, Comfy Kitchen, ...).

Put it on the model line right before the guider and plug Keystone's `av_latent` into `latent`. It follows `degradation_protection`.

| Setting | Meaning |
|---|---|
| `balance` | How much harder the keystone pulls. 10 (default); 1 = off. |
| `take_from` | **context slice** (default, recommended): only the carried frames give up attention, about 5-10% slower. **whole pie**: everything gives up a little, near-free, holds less well. |
| `block_mode` / `blocks` | `lighting blocks`, or `custom blocks` with your own list. |

**With H3 Streamed Blocks (MAINodes):** set `kv_store` to **bf16 (exact)** and `kv_block` to **0** (the defaults). Same for Hybrid Windows' keystone attention.

## Geiru Context Noise

ethanfel's context noise on Geiru Context's held frames: most noise at the start of the held context, none at the join, so H3 reads the context instead of copying it. Strength 0.8, fade linear.

## Geiru Motion Context Adapter

A node in this suite that gives NikoDemon80's [H3 Motion Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) chains this suite's degradation protection (Keystone, Keystone Attention, Context Noise, and optionally the capstone), from one node. Install this suite next to H3 Motion Context and add the adapter to your Motion Context workflow.

**Needs H3 Motion Context 0.9 or newer.** On an older version it stops with an error saying so.

**Wiring:**

- H3 Motion Context's `latent` output → the adapter's `latent` → the sampler's `latent_image`
- model → the adapter's `model` → the guider

Motion Context has to be on **masked** hold. The adapter stops with an error that says what to fix if it isn't, or if anything else is wired wrong, so a render never quietly comes out unprotected.

**Refine pass:** the wire decides. Send the adapter's `model` to the refine too and the refine is protected. Send it the model from before the adapter and the refine runs plain. The held frames come back exactly as they were either way.

**Chain Upscale:** to get upscale protection, the adapter needs to be in the upscale workflow (wired or not), with `geiru_protection` on and set to **MC and Upscale** or **Upscale Only**.

| `degradation_protection` | Low-res chain | Upscale |
|---|---|---|
| Motion Context | protected | not protected |
| MC and Upscale (default) | protected | protected |
| Upscale Only | not protected | protected |

| Setting | Meaning |
|---|---|
| `geiru_protection` | On by default. Off = nothing is protected: the model and latent pass through, and Chain Upscale leaves the clip unprotected. |
| `source_clip` | The clip the keystone comes from. 1 by default; set it to the first clip of a new scene. |
| `keystone_attention` | How much harder the keystone pulls. 10 (default); 1 = off. |
| `block_mode` / `blocks` | `lighting blocks`, or `custom blocks` with your own list. |
| `head_chunks` | Memory use for keystone attention. 0 = auto. Same result either way. |
| `context_noise` / `context_noise_fade` | Context noise on the held frames. 0.8 (default); 0 = off. |
| `capstone` | off (default), or the step the source clip's last frame comes in at the back. |

The first clip, and every clip up to `source_clip`, passes through untouched.

Workflows saved with an older adapter need the node added again: the settings changed.

## Geiru Hybrid Windows

Built on **kijai**'s H3 context windows and works like **JalenBrunson**'s [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows) (after the [Rolling Diffusion](https://arxiv.org/abs/2402.09470) paper). I added the keystone, capstone and keystone attention.

1. Window 1 renders the first `switch_step` steps, then carries on to the end once to get its finished first frame (keystone) and last latent (capstone), and goes back.
2. Each later window renders its first `switch_step` steps in order, locked to the window before at the overlap, with the keystone.
3. The last steps run blended over the whole video, smoothing the joins.

GPU memory stays about the size of one window however long the video is: the full-length copies wait in system RAM, each window's own steps run on just that window, and they're freed before the blended steps.

Meant for fast-motion scenes that need to be seamless. Use at least two blend steps with `finished_handoff` on (e.g. `switch_step` 6 of 8). For one prompt per window, join one prompt node per window with **Conditioning Combine** into the guider and turn on `split_conds_to_windows`.

| Setting | Meaning |
|---|---|
| `context_length` / `context_overlap` | Window size and overlap in frames (17n + 5). |
| `switch_step` | Steps each window renders on its own before the blended finish. |
| `fuse_method` | How the blended steps average the windows (pyramid). |
| `freenoise` | Reuses window 1's noise for every window: more consistent, motion can repeat. |
| `split_conds_to_windows` | One prompt per window. |
| `crash_protection` | Saves after every window; press Run again after a crash to pick up there. |
| `detail_latent` | Optional input: use this latent's first frame as the keystone. |
| **Advanced** | |
| `keystone_swap` / `keystone_step` | The keystone locked into every later window, from `keystone_step`. |
| `keystone_attention` | Keystone Attention during each window's own steps, with the node's settings. |
| `back_capstone` / `capstone_step` | The capstone on the back of every later window, from `capstone_step`. |
| `context_noise` / `_strength` / `_fade` | Context noise on each window's locked overlap. |
| `sound_first` | Renders the sound first, then locks it in and renders the picture. |
| `finished_handoff` | Each window renders to the last step, and the next window locks to those finished frames. |

🎈 marks settings that must stay the same for a whole Window Director take.

**Top:** normal hybrid windows. **Bottom:** Geiru Hybrid Windows. Same seed and prompts.

https://github.com/user-attachments/assets/840d5913-4df5-488a-ae09-3f3056f7e9b7

## Geiru Window Director

Optional, after Hybrid Windows: build the render one window at a time instead of redoing the whole video when one window comes out wrong.

```
model → Geiru Hybrid Windows → Geiru Window Director → guider / sampler → VAE decode → video
```

| Button | What it does |
|---|---|
| **Approve** | Keeps this window and makes the next one. |
| **Run/Re-roll** | Makes the current window again. |
| **Rewind to selected** | Goes back to the window you clicked and makes it again. Later windows are dropped. |
| **Replace selected** | Once every window is made: makes only the window you clicked again, between its neighbours. Its start and the frames it hands to the next window are kept, so write the new middle to arrive there. Not window 1. |
| **Direct** | Approves on a loop until every window is made. |
| **Blend all** | Runs the blended last steps over the whole video (**Join all** with `bypass_blend` on). |
| **Reset** | Clears this run's saved windows. |

The strip shows one square per window (green = approved, yellow = ready, blue = rendering). Hover over a square to play a rough preview of that window.

![Window Director's strip: window 2 playing on hover](media/window_director_previews.png)

| Setting | Meaning |
|---|---|
| `run_name` | Each name keeps its own windows in `output/geiru_window_director/<run_name>/`. |
| `new_seed_on_reroll` | Off: same noise, so a window only changes if its prompt or the seed changes. On: fresh noise. |
| 🎈 `keep_late_steps` | Saves each window's later steps, so you can raise `switch_step` and Blend all from there without remaking windows. |
| `bypass_blend` | Join the windows as approved, no blend. Use with `finished_handoff` on. |
| `preview` | **this window** or **all windows so far**, for the live preview. |

You can change a window's prompt and the protection settings between windows. Changing a 🎈 setting stops the run: set it back or press Reset.

## Geiru Late Lock

Goes between Keystone and the sampler. For the first `swap_step` steps the slot is empty so the shot picks its own pose, then Keystone's latent comes in. `slots`: capstone (default), keystone, or both. Default `swap_step` 4.

## Geiru Anchoring

Like Geiru Context, but holds a source's frames at the end of the shot. **When bridging two clips:** H3 tends to match a clip's quality to the side that gives it more context. Giving the stronger clip the longer hold pulls the bridge toward that clip's quality. Keystone and Late Lock skip the capstone when Anchoring is used.

## Geiru Shot Counter

| Setting | Meaning |
|---|---|
| `use_classic_counter` on | The `shot_number` box is the shot (`increment`, `decrement`, `fixed`, or `follow motion context`). |
| `use_classic_counter` off | The shot is the highest saved latent in `latent_prefix` + 1. |

## Geiru Chain

A renamed copy of nikodemon's Chain node. It steps Geiru Load Latent and Geiru Save Latent, and also works with the Load / Save Latent nodes from Motion Context or seitanism's MultiRef. Keep Load Latent, Save Latent and Geiru Chain in the same group.

| Button | What it does |
|---|---|
| **Approve** | Moves Load and Save up one and runs the next shot. |
| **Run/Re-roll** | Runs the current shot again. |
| **Chain** | Approve on a loop (`segments` 0 = until Stop). |
| **Reset** | Sets Load 0 / Save 1. |
| **Clear latents** | Deletes the saved shots in the Load folder. |

## Geiru Save Latent and Geiru Load Latent

Copies of the Save Latent and Load Latent nodes from **NikoDemon80**'s [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) (GPL-3.0), renamed, so the workflows here need no other chain pack. All credit to him. The file format is the same, so files saved by either pack load in the other.

| Node | Setting | Meaning |
|---|---|---|
| Save | `filename_prefix` | Folder and name under ComfyUI's output folder, e.g. `h3_context/clip`. |
| Save | `clip_index` | Which clip this is. Clip 2 is saved as `clip_00002.safetensors`; a re-roll overwrites it. 0 saves a new file every run. |
| Load | `latent_path` | The chain folder (the same folder Save uses). |
| Load | `clip_index` | The clip to continue from. 0 on the first clip, which loads nothing. |
| Load | `stock_format` | On = a standard H3 latent that stock nodes accept. |

## Geiru Context Trim

Goes between the decode and the video save. With `overlap_frames` 39 and `drop_last` 17 (the same as Geiru Context), it cuts the held 22 frames off the front of every clip but the first, and 17 off the end of every clip but the last, so the saved clips join back to back. Sound is cut to match. Connect the Shot Counter's `shot_number` and set `first_shot` / `last_shot` so the first and last clips keep their ends. `last_shot` is 0 by default: the `drop_last` frames (17) are trimmed off the end of every clip. Set it to the number of your last clip to keep that clip's end. The sound trimming follows the Trim node in nikodemon's Motion Context.

## Geiru Clip Combiner

Joins your finished shot videos back into one video. It's a panel with buttons, no inputs or outputs.

It's based on my [Seamless Video Combiner](https://github.com/roycho87/workflows/tree/main/workflows/seamless_video_combiner) workflow and uses the same join math.

If you're going to join your clips with this node or the Seamless Video Combiner, it's better not to use Geiru Context Trim: they need the overlap frames to make the joins, and Trim cuts them off.

1. Pick a folder inside your output folder (the list is searchable, newest first, and looks for new folders each time you open it) and press **Load folder**, or **Load clips** to pick single clips from thumbnails (hover to play them with sound). You can also drop clips onto the clip bar.
2. Put the clips in order on the clip bar, or switch some off. **Clear** empties the clip bar (nothing is deleted from disk).
3. Watch the preview (▶ / ■, frame step, 1× to 3× speed, loop). The two-lane timeline shows the overlaps and joins, and you can drag the join lines.
4. Drag the yellow brackets to save only part of it.
5. Press **Combine**. The video is saved as `combined_00001.mp4` and so on.

Only clips with both picture and sound are listed. Each clip's real length is read from the file, so clips don't need to be the same length.

| Mode | What it does |
|---|---|
| Overlap | The next clip starts at its join frame. The clip before it loses (overlap − join) frames off its end. |
| Trim only odds | Odd clips lose the overlap at both ends, even clips stay whole. Going into an odd clip, the sound blend finishes 50 ms before the cut. |
| End to end | Nothing is cut. |

The sound is blended for 40 ms at every seam and stays the same length as the picture. **Advanced** has the codec (h264 / h265), CRF, preset and pixel format.

It only reads from and saves to ComfyUI's output folder. Clips you drop on the bar are copied into `output/clip_combiner_uploads/`.

Needs ffmpeg (on your system, or from the `imageio-ffmpeg` package).

## Example workflows

Copies with plain names are in [Workflows with Boring Names](example_workflows/workflows_with_boring_names).

| Workflow | Boring name | What it is |
|---|---|---|
| **Geiru Toneido Default** | `default_geiru_context_degradation_protection_workflow` | **Current default for continuations.** Context Noise + Keystone + Keystone Attention, with Geiru Save / Load Latent and Context Trim. |
| Easily Distracted Clown | `long_chain_keystone_attention_and_context_noise` | Context Noise + Keystone + Keystone Attention. |
| **Clown Biker Babe** | `hybrid_windows_window_director_8_windows` | **Current default for Hybrid Windows.** Window Director, 60 s in 8 windows. |
| Mad Clown Inventor | `long_chain_keystone_and_late_lock` | Keystone + capstone + Late Lock. |
| Noisy Clown | `long_chain_plus_context_noise` | Mad Clown Inventor + Context Noise. |
| Clown Coaster | `hybrid_windows_60_second_simple` | 60 s Hybrid Windows, 8 windows. |
| Clowns for Picard | `hybrid_windows_60_second_widescreen` | Clown Coaster in widescreen with `sound_first`. |
| Clown Control Freak | `hybrid_windows_window_director_3_windows` | Window Director, 3 windows. |
| everyone_wants_a_piece_of_the_clown | `motion_context_chain_cntxt_and_anchors` | Context + Anchoring chain. |
| withers_has_big_nattys | `static_vlog_odd_even_shots_cntxt_and_anchors` | Static vlog: odd shots fresh, even shots continue. |
| sane_clown_combiner | `join_clips_into_one_video` | Joins 10 chain clips into one video. |

**Chain examples:** load your pictures, write the prompt in **H3 Prompt IDE**, and press **Chain** (or **Run/Re-roll**) on Geiru Chain, not ComfyUI's Run. **Window Director examples:** start with **Run/Re-roll**; the READ ME note walks through it.

**Other packs the examples use:** [ComfyUI-H3-Prompt-IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE), [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes), [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite), [rgthree-comfy](https://github.com/rgthree/rgthree-comfy), [ComfyUI-Custom-Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts), [ComfyUI-Easy-Use](https://github.com/yolain/ComfyUI-Easy-Use), [ComfyMath](https://github.com/evanspearman/ComfyMath).

## Moved to experimental repos

- **Geiru Protection LoRA**: [Geiru-Protection-LoRa-Experimental](https://github.com/roycho87/Geiru-Protection-LoRa-Experimental).
- **Geiru Prophecy** and its workflows: [Geiru-Prophecy-Experimental-](https://github.com/roycho87/Geiru-Prophecy-Experimental-).

## Install

Install **Geiru Context Suite** from ComfyUI-Manager, or:

```
cd ComfyUI/custom_nodes
git clone https://github.com/roycho87/geiru_context_suite
```

No extra Python packages needed.
