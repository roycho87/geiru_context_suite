# Credits

Geiru Context Suite builds on other people's work. All credit to them:

- **seitanism**: [ComfyUI-H3-Motion-Context-MultiRef](https://github.com/seitanism/ComfyUI-H3-Motion-Context-MultiRef). Holding the previous shot's real latents, masked, at the start of the next one is his method; Geiru Context is built on it.
- **NikoDemon80**: [ComfyUI-H3-Motion-Context](https://github.com/NikoDemon80/ComfyUI-H3-Motion-Context), the Chain node (copied in as [Geiru Chain](README.md#geiru-chain)), the Save Latent and Load Latent nodes (copied in as [Geiru Save Latent and Geiru Load Latent](README.md#geiru-save-latent-and-geiru-load-latent)), the sound trimming in [Geiru Context Trim](README.md#geiru-context-trim) (all GPL-3.0), months of drift measurements, the idea behind Window Director, and the hooks in H3 Motion Context 0.9 that the Motion Context Adapter uses, and the Video Oasis Viewer that Geiru Clip Combiner's clip bar follows.
- **NikoDemon80** again, for [Geiru Upscale](README.md#geiru-upscale): the chain upscale method (upscale each clip of a chain and continue it from the last upscaled one), and clips that carry their own prompt and references, come from his H3 Chain Upscale.
- **bbaudio-2025**: [Comfyui-MMH3-UltimateUpscale](https://github.com/bbaudio-2025/Comfyui-MMH3-UltimateUpscale) (MIT). Geiru Upscale's tiling, with all the tiles stepped together, comes from it.
- **LBH-123-AI**: the [H3 latent upscaler](https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler) model Geiru Upscale runs.
- **ethanfel (Lumifel)**: the context noise idea behind Geiru Context Noise ([ComfyUI-MiniMaxH3-Context-Loop](https://github.com/ethanfel/ComfyUI-MiniMaxH3-Context-Loop)), and [ComfyUI-H3-Prompt-IDE](https://github.com/ethanfel/ComfyUI-H3-Prompt-IDE).
- **drozbay**: native H3 latent-mask support and the masked-extension method everything here relies on ([MaskVidExperiments](https://github.com/drozbay/MaskVidExperiments)).
- **kijai**: ComfyUI's MiniMax H3 support and the H3 context windows ([PR #17425](https://github.com/Comfy-Org/ComfyUI/pull/17425)) that Hybrid Windows is built on, and the memory fix idea from [PR #17993](https://github.com/Comfy-Org/ComfyUI/pull/17993).
- **JalenBrunson**: [ComfyUI-HybridWindows](https://github.com/Jalen-Brunson/ComfyUI-HybridWindows), which Geiru Hybrid Windows works like.
- **ckinpdx**: Carry Attention in [ComfyUI-MMH3Tools](https://github.com/ckinpdx/ComfyUI-MMH3Tools), which led to Geiru Keystone Attention.
- **TrentHunter82**: [TrentNodes](https://github.com/TrentHunter82/TrentNodes). Its degrade node showed how much a clean frame 0 matters (the idea behind Keystone).
- **justinthevoid**: Window Director's **Replace selected** ([PR #6](https://github.com/roycho87/geiru_context_suite/pull/6)).
- **Nekodificador**: [ComfyUI-NKD-Preview-Tools](https://github.com/Nekodificador/ComfyUI-NKD-Preview-Tools) (GPL-3.0). Geiru Clip Combiner (now in the [Geiru Cutting Room](https://github.com/roycho87/geiru_cutting_room))'s two-lane timeline follows his NKD Timeline and Video Viewer.
- **speedyrulz**: spying on his [fork](https://github.com/speedyrulz/geiru_context_suite) pointed out a bunch of mistakes I made with the default settings, and a good number of the fixes and improvements here came from it.
- **VeterinarianLow3011**: found and fixed the Sage attention bug in Keystone Attention that corrupted long clips (past ~100k tokens), and measured the speed-up.
- Everyone on the Banodoco Discord and r/StableDiffusion who tested, argued and shared results.
