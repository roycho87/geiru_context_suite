# Geiru Context Suite

ComfyUI nodes for long MiniMax H3 videos without the quality slowly falling apart: chains of clips, or one long render in overlapping windows.

## Credits come first

**It's really important to me to credit everybody who helped me get to this point.** I even credit some of the people I just had parallel thoughts with and didn't technically build upon, because I want their work to be recognized. Because the list was getting so large, I moved it to its own page:

### 👉 [CREDITS.md: everybody who helped me get this suite here](https://github.com/roycho87/geiru_context_suite/blob/main/CREDITS.md)

Please, everybody, take a look at it.

> Formerly the **Clown Context Suite** (renamed to avoid mix-ups with ClownsharkBatwing's [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) nodes). Old workflows still load.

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
| **Geiru Motion Context Adapter** | Adds the degradation protection to NikoDemon80's H3 Motion Context chains and Chain Upscale, from one node. Also works with seitanism's MultiRef and ethanfel's Context Loop. |
| **Geiru Upscale** | Upscales each clip of a chain right after it's saved, with its degradation protection, and continues from the last upscaled clip by itself. |
| **Geiru Upscale LoRA** | Optional, for Geiru Upscale: a LoRA for the upscale only, on just the steps you pick. |
| **Geiru Protection Override** | Optional, for Geiru Upscale: see each clip's protection settings while it upscales, or use your own. |
| **Geiru Decode** | Decodes an H3 clip, picture and sound, and saves it as an mp4. PNG frames only if you want them. |
| **Geiru Hybrid Windows** | One long render (a minute or more) in overlapping windows, with the keystone in every window. |
| **Geiru Window Director** | Optional, after Hybrid Windows: build the render one window at a time. |
| **Geiru Anchoring** | Holds a source's frames (and audio) at the end of this shot. |
| **Geiru Shot Counter** | The shot number. Can follow the Motion Context Chain node's count. |
| **Geiru Chain** | nikodemon's Motion Context Chain node, renamed. |
| **Geiru Save Latent** | Saves a clip's latent (video + audio) so the next clip can continue from it, with its prompt, conditioning, LoRAs and reference links. A copy of nikodemon's Motion Context Save Latent. |
| **Geiru Load Latent** | Loads the previous clip's latent. A copy of nikodemon's Motion Context Load Latent. |
| **Geiru Context Trim** | Cuts the overlap off each decoded clip (picture and sound) so the clips join back to back. |

## Degradation protection (one switch)

Keystone, Keystone Attention and Context Noise keep their own settings. **Geiru Context**'s `degradation_protection` switch turns them all on (default) or off together. Use it on for long stretches of one scene, off around cuts. When the scene changes, point Keystone's `source_clip` at the first clip that fully shows the new scene.

**Wiring:** Geiru Context → Geiru Context Noise → (Geiru Anchoring) → Geiru Keystone → sampler, with the model through each of them, then through Geiru Keystone Attention to the guider.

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
| `placement` | `keystone front` (default, recommended), `keystone front + back`, `capstone front + back`, `keystone front + capstone back`, `capstone front`. |
| `source_clip` | The clip they come from (1 by default). Change it when the scene changes. |
| `latent_folder` | Your chain's Save Latent folder (e.g. `h3_context`). Empty = use the source clip input. |
| `front_late_lock` | Steps before the front latent comes in. Until then the model sees the normal context frame there. 0 (default) = from the first step. |
| `back_late_lock` | Steps before the back latent is tacked on. 4 (default); 0 = from the first step. Greyed out when the placement has no back. |

Late lock needs the model plugged through Keystone.

The higher the front late lock, the more motion is freed up, but the less the keystone protects against degradation.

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

ethanfel's context noise on Geiru Context's held frames: most noise at the start of the held context, none at the join, so H3 reads the context instead of copying it. Strength 1.0 (default).

`fade` sets how the noise drops to none at the join:

- **linear** (default): an even fade.
- **ease**: drops off faster near the start.
- **ethanfel**: his own recipe. The noise stays full, then steps down over the last 4 latents, and is scaled at every step. It needs the model plugged through this node.

## Geiru Motion Context Adapter

A node in this suite that gives NikoDemon80's [H3 Motion Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context) chains this suite's degradation protection (Keystone, Keystone Attention, Context Noise, and optionally the capstone), from one node. Install this suite next to H3 Motion Context and add the adapter to your Motion Context workflow.

**Needs H3 Motion Context 0.9 or newer.** On an older version it stops with an error saying so.

**Wiring:**

- H3 Motion Context's `latent` output → the adapter's `latent` → the sampler's `latent_image`
- model → the adapter's `model` → the guider

Motion Context has to be on **masked** hold. The adapter stops with an error that says what to fix if it isn't, or if anything else is wired wrong, so a render never quietly comes out unprotected.

**Also works with MultiRef and Context Loop.** Same node, same settings, same wiring: the pack's context node → the adapter's `latent` → the sampler, and the model through the adapter. If the adapter doesn't find Motion Context, it looks for one of these nodes and counts the frames that are fully locked at the start of the clip.

| Pack | Wire it to | Notes |
|---|---|---|
| seitanism's [MultiRef](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef) | H3 Start Masked Context, H3 Generated AV Masked Context or H3 Song Audio + Masked Video Context | One adapter per continued clip. |
| ethanfel's [Context Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop) | MiniMax H3 Context Loop Context | One adapter, inside the loop. Scenes have to be on **Hard AV** or **Soft AV**. Guide, the default, doesn't lock any frames. For context noise, use the adapter's (`context_noise_fade` has an `ethanfel` choice) instead of Drift-Control. |

These two are new and haven't been run in a full render yet. If something breaks, please open an issue. The Chain Upscale protection below is only for H3 Motion Context.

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
| `context_noise` / `context_noise_fade` | Context noise on the held frames. 1.0 (default); 0 = off. Fade: linear (default), ease or ethanfel. |
| `capstone` | off (default), or the step the source clip's last frame comes in at the back. |

The first clip, and every clip up to `source_clip`, passes through untouched.

Workflows saved with an older adapter need the node added again: the settings changed.

## Geiru Upscale

Upscales a chain clip by clip, in the same run that makes it. It reads the file **Geiru Save Latent** just saved (the clip, its sound, its prompt and references, and its protection settings), so there's almost nothing to wire:

```
Geiru Save Latent (latent_path) → Geiru Upscale → Geiru Decode
model → Geiru Upscale
```

1. It makes the clip bigger with the H3 latent upscaler.
2. It holds the frames shared with the last upscaled clip, so the clips join exactly.
3. It redraws the last steps with the clip's own prompt, references and degradation protection. The sound goes through locked: the redraw hears it, and it comes out unchanged.
4. It saves the upscaled latent for the next clip.

**Ready-made workflow:** [Geiru_Cutting_Room_Upscale](https://github.com/roycho87/geiru_cutting_room/blob/main/example_workflows/Geiru_Cutting_Room_Upscale.json) in the Geiru Cutting Room.

**You need:**

- The **3D** H3 latent upscaler by **LBH-123-AI** ([download](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler)) in `models/latent_upscale_models`, and an up-to-date ComfyUI. No other node pack.
- The clip's prompt and references in its file. With [Geiru Reference To Video](https://github.com/roycho87/geiru_cutting_room) in the workflow that happens by itself. With another pack's node, wire its conditioning into Geiru Save Latent.

| Setting | Meaning |
|---|---|
| `scale` | How much bigger. 1.5 (default). Keep it the same for the whole chain. |
| `steps` / `redraw_steps` | The length of the whole schedule, and how many steps at the end of it are redrawn. 8 and 2 (default) runs steps 7 and 8. More redraw steps = more new detail, and more change. |
| `seed` | One seed for the whole chain. |
| `protection` | On (default): use the protection the clip was made with. Off: a plain upscale. |
| `tiling` / `token_budget` | Off (default): the whole frame at once. On: in tiles no bigger than `token_budget`, for less memory. INT8 models have crashed above about 75,000 tokens in one go, so turn it on for long clips. |
| `upscale_folder` | Where the upscaled latents go. Upscale in order from clip 1, and use another folder for another video. |

### Geiru Upscale LoRA

The clip's own LoRAs are not loaded for the upscale. LoRAs on the model you plug in are used on every step. For a LoRA on only some of the steps, use this node and plug it into `upscale_loras`. For more than one, plug them into each other.

`use_on_steps`: `8`, or `7-8`, or `5, 7`, or `all`. Steps count on the whole schedule, and only the redrawn ones run: with `redraw_steps` 2 that's 7 and 8, with 4 it's 5 to 8.

### Geiru Protection Override

You don't need this one. Without it, Geiru Upscale uses what each clip was made with.

- **follow latent notes** (default): the same, and the greyed-out settings show each clip's protection while it upscales.
- **custom protection settings**: use the settings on the node instead. They're the same as on Geiru Hybrid Windows, plus `source_clip`.

Clips saved with a version before 1.1.54 don't have their Keystone Attention settings in the file. They get the default (balance 10).

### Geiru Decode

| `decode` | |
|---|---|
| normal decode (default) | Fastest. The whole clip sits in RAM. |
| stream decode | Low RAM, slower. The frames go straight into the mp4. Same picture. |
| normal / stream decode + PNG | Also saves every frame as a PNG in `png_folder`, in a folder with the mp4's name. |

The mp4 is H.264 at crf 12, 24 fps. It works with any H3 video and audio latent, not only upscaled ones.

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

Late Lock is now part of **Geiru Keystone**: use `front_late_lock` and `back_late_lock` on the Keystone node. The separate Late Lock node is gone. In an older workflow, delete the missing Late Lock node and plug the model through Keystone instead.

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

**What Save Latent keeps with each clip.** Besides the latent, the clip's file holds its prompt, its conditioning (prompt plus references) and the LoRAs on the sampler's model, written the way H3 Motion Context writes them (its `clip_record.py`, unchanged), so its Chain Upscale and Chain Prompt can read clips saved here. [Geiru Upscale](#geiru-upscale) reads them too.

Three inputs on the node are marked **(optional with GCS)**: `prompt`, `conditioning` and `pin_frames`.
- With the [Geiru Cutting Room](https://github.com/roycho87/geiru_cutting_room) nodes in the workflow (Geiru Prompt, Geiru Media Loader, Geiru Reference To Video), leave them unwired. The prompt, the conditioning and the Media Loader's links to the reference files are picked up by themselves.
- Wire them only when they come from another pack's nodes. A wire always wins.
- The settings of the Geiru context and protection nodes (hold and drop, Keystone, Keystone Attention, Context Noise, Hybrid Windows), the reference links and, for context windows, every window's prompt are saved under separate `geiru_` labels that other packs skip.
- If a note can't be made, it's left out and the console says so. The latent always saves.

Saving the conditioning makes each clip file bigger, since it holds the encoded prompt and references.


## Geiru Context Trim

Goes between the decode and the video save. With `overlap_frames` 39 and `drop_last` 17 (the same as Geiru Context), it cuts the held 22 frames off the front of every clip but the first, and 17 off the end of every clip but the last, so the saved clips join back to back. Sound is cut to match. Connect the Shot Counter's `shot_number` and set `first_shot` / `last_shot` so the first and last clips keep their ends. `last_shot` is 0 by default: the `drop_last` frames (17) are trimmed off the end of every clip. Set it to the number of your last clip to keep that clip's end. The sound trimming follows the Trim node in nikodemon's Motion Context.

## Geiru Clip Combiner

**Moved to the [Geiru Cutting Room](https://github.com/roycho87/geiru_cutting_room)** in 1.1.50, because it's a better fit there. It's the same node with the same name, so workflows that use it keep working once the Cutting Room is installed.

## Example workflows

Copies with plain names are in [Workflows with Boring Names](example_workflows/workflows_with_boring_names).

| Workflow | Boring name | What it is |
|---|---|---|
| **Geiru Toneido Default** | `default_geiru_context_degradation_protection_workflow` | **Current default for continuations.** Context Noise + Keystone + Keystone Attention, with Geiru Save / Load Latent and Context Trim. |
| Easily Distracted Clown | `long_chain_keystone_attention_and_context_noise` | Context Noise + Keystone + Keystone Attention. |
| **Clown Biker Babe** | `hybrid_windows_window_director_8_windows` | **Current default for Hybrid Windows.** Window Director, 60 s in 8 windows. |
| Mad Clown Inventor | `long_chain_keystone_and_late_lock` | Keystone + capstone, with late lock. |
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
