"""Geiru Context Trim.

Cuts a decoded clip so the clips of a Geiru Context chain join back to
back, picture and sound together.

With overlap 39 / drop_last 17, each clip's first 39 frames line up with
the previous clip's last 39. Its first 22 are the previous clip's frames
(held), and the previous clip's last 17 get redrawn by this clip. So:

    every clip but the first   drop its first 22 frames (the held ones)
    every clip but the last    drop its last 17 frames (the next clip redraws them)

Audio is cut by the same durations. The kept sound is set to exactly
frames / fps (a long tail truncated, a short one padded with silence):
H3 rounds its audio grid to the nearest 40 Hz step, so each clip is off
by about 8 ms and that adds up down a chain. That part follows the Trim
node in NikoDemon80's ComfyUI-H3-Motion-Context (GPL-3.0).
"""

import torch

from .nodes import CATEGORY

WHO = "Geiru Context Trim"


class GeiruH3ContextTrimExperimental:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT")
    RETURN_NAMES = ("images", "audio", "head_trimmed", "tail_trimmed")
    FUNCTION = "trim"
    DESCRIPTION = (
        "Cuts a decoded clip of a Geiru Context chain so the clips join back to back: drops the held "
        "frames (overlap_frames - drop_last, e.g. 22) off the front of every clip but the first, and "
        "drop_last (e.g. 17) off the end of every clip but the last. Sound is cut to match. Connect "
        "shot_number so it knows the first and last clip."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "overlap_frames": ("INT", {
                    "default": 39, "min": 0, "max": 4096,
                    "tooltip": "The chain's overlap, same as Geiru Context head_frames (39)."}),
                "drop_last": ("INT", {
                    "default": 17, "min": 0, "max": 4096, "step": 17,
                    "tooltip": "Same as Geiru Context drop_last (17). This many frames come off the END of "
                               "every clip but the last; overlap_frames - drop_last (22) come off the "
                               "FRONT of every clip but the first."}),
                "first_shot": ("INT", {
                    "default": 1, "min": -9999, "max": 99999,
                    "tooltip": "Number of the first clip. Its front is kept. Needs shot_number."}),
                "last_shot": ("INT", {
                    "default": 0, "min": -9999, "max": 99999,
                    "tooltip": "0 = the drop_last frames (17) are trimmed off the end of every clip. "
                               "Set it to the number of your last clip to keep that clip's end. "
                               "Needs shot_number."}),
                "fps": ("FLOAT", {
                    "default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                    "tooltip": "Frame rate, to turn frames into sound duration. Match Create Video."}),
            },
            "optional": {
                "audio": ("AUDIO", {"tooltip": "Decoded sound for the same clip. Cut to match."}),
                "shot_number": ("INT", {
                    "forceInput": True,
                    "tooltip": "Your Shot Counter's shot_number. Without it both ends are always cut."}),
            },
        }

    def trim(self, images, overlap_frames, drop_last, first_shot, last_shot, fps, audio=None,
             shot_number=None):
        overlap, drop = int(overlap_frames), int(drop_last)
        held = overlap - drop
        if drop < 0 or held < 0:
            raise ValueError(f"{WHO}: drop_last {drop} is bigger than overlap_frames {overlap}.")
        is_first = is_last = False
        if shot_number is not None:
            shot = int(shot_number)
            last = int(last_shot)
            is_first = shot <= int(first_shot)
            is_last = last > 0 and shot >= last          # 0 = no last clip: every clip's end is cut
            where = "first clip" if is_first else ("last clip" if is_last else "middle clip")
            span = f"{int(first_shot)}..{last}" if last > 0 else f"{int(first_shot)}.. (no last clip set)"
            print(f"[{WHO}] shot {shot} of {span}: {where}")
        else:
            print(f"[{WHO}] no shot_number: cutting both ends (connect your Shot Counter so the first "
                  "and last clip keep theirs)")
        head = 0 if is_first else held
        tail = 0 if is_last else drop

        total = int(images.shape[0])
        keep = total - head - tail
        if keep <= 0:
            raise ValueError(f"{WHO}: cutting {head} + {tail} frames leaves nothing of a {total}-frame clip.")
        out_images = images[head:total - tail]

        out_audio = audio
        note = ""
        if audio is not None:
            waveform = audio["waveform"]
            sr = int(audio["sample_rate"])
            cut = int(round(head / float(fps) * sr))
            want = int(round(keep / float(fps) * sr))
            length = int(waveform.shape[-1])
            if cut >= length:
                raise ValueError(f"{WHO}: cutting {head} frames of sound leaves nothing. Check fps.")
            waveform = waveform[..., cut:cut + want]
            have = int(waveform.shape[-1])
            if have < want:
                waveform = torch.nn.functional.pad(waveform, (0, want - have))
                note = f", sound padded {want - have} samples of silence"
            out_audio = {"waveform": waveform, "sample_rate": sr}
            note = f"; sound {want / sr:.4f}s for {keep / float(fps):.4f}s of picture" + note
        print(f"[{WHO}] kept frames {head}..{total - tail - 1} of {total} (cut {head} off the front, "
              f"{tail} off the end){note}")
        return (out_images, out_audio, head, tail)


NODE_CLASS_MAPPINGS = {"GeiruH3ContextTrimExperimental": GeiruH3ContextTrimExperimental}
NODE_DISPLAY_NAME_MAPPINGS = {"GeiruH3ContextTrimExperimental": "Geiru Context Trim"}
