# wan-webui

Local WebUI and 12 GB-friendly low-VRAM runner for **Wan2.2 TI2V-5B**
(text-to-video and image-to-video).

This repository is split from the official
[Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) checkout, which stays
unmodified in a sibling folder. It contains:

- a small Python HTTP server (`server.py`) serving a Chinese-language
  single-page WebUI (`index.html`, `styles.css`, `app.js`) with prompt/image
  input, an upload thumbnail preview, live logs, job cancellation, and an
  output gallery;
- the low-VRAM inference engine (`run_lowvram.py` + `wan_lowvram.py`) that
  streams UMT5-XXL and the 5B DiT blocks through the GPU and decodes the VAE
  in bf16 tiles, so 720p (including 241-frame clips) fits on a 12 GB GPU with
  32 GB system RAM.

## Layout

```
D:\wan\
├─ Wan2.2\              upstream clone (unmodified), holds .venv
├─ Wan2.2-TI2V-5B\      model weights (~34 GB, not in git)
└─ WebUI\               this repository
   ├─ server.py         stdlib HTTP server (http://127.0.0.1:7860/)
   ├─ index.html / styles.css / app.js
   ├─ run_lowvram.py    CLI + runner launched by the WebUI
   ├─ wan_lowvram.py    low-VRAM engine (imports upstream wan.* modules)
   ├─ start.bat         Windows launcher for the WebUI
   ├─ scripts\          run_quick_test.bat, run_t2v.bat, run_i2v.bat
   ├─ outputs\          generated MP4s (gitignored)
   ├─ uploads\          temporary uploaded images (gitignored)
   ├─ README_LOWVRAM.md engine design, memory numbers, benchmarks
   └─ LICENSE.txt       Apache-2.0
```

## Requirements

- Windows with an NVIDIA GPU (developed on an RTX 4070 Ti 12 GB), 32 GB RAM
  recommended.
- Upstream Wan2.2 checked out next to this repo with its Python 3.12 virtualenv
  at `..\Wan2.2\.venv` (see `README_LOWVRAM.md` for the exact `uv` / `pip`
  install commands).
- Wan2.2 TI2V-5B weights in `..\Wan2.2-TI2V-5B` (or set `WAN22_CKPT_DIR`).

## Quick start

```bat
cd /d D:\wan\WebUI
start.bat
```

`start.bat` runs `server.py` with `..\Wan2.2\.venv\Scripts\python.exe` and
opens http://127.0.0.1:7860/.

- Switch between 文生视频 (text-to-video) and 图生视频 (image-to-video). In
  image mode, pick or drop a file in the upload box; the selected image shows
  as a thumbnail there before you generate.
- 反向提示词 is pre-filled with a default quality, anatomy, motion and artifact
  negative list (blurry/pixelated, deformed face/bad anatomy, extra fingers,
  robotic motion, flickering, warped background, shaky camera, floating
  objects, watermark/text, ...); edit it as needed, or clear the box to run
  without a negative prompt.
- Outputs are written to `outputs\` and shown in the preview pane.
- 循环回放 (loop): when set to 开启, a reversed copy of the generated video is
  appended to its end (forward + reverse, twice the length), so it plays
  forward then backward repeatedly. The WebUI passes `--loop` to the runner.
- Only one generation job runs at a time; a second request returns HTTP 409.

## Command line

Run from this folder (or use the wrappers in `scripts\`):

```powershell
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --size 832*480 --frame_num 17 --sample_steps 4 --sample_shift 3.0 --prompt "a red fox running through fresh snow at sunrise, cinematic" --save_file outputs\quick_test.mp4
```

See `README_LOWVRAM.md` for text-to-video, image-to-video (`--image`),
1080p post-upscaling (`--upscale 1080p`), all options, benchmark numbers and
the explanation of the memory-saving design.

## Configuration

| Setting | Default | Purpose |
|---|---|---|
| `--wan_repo` / `WAN22_DIR` | `..\Wan2.2` | upstream Wan2.2 checkout |
| `--ckpt_dir` / `WAN22_CKPT_DIR` | `..\Wan2.2-TI2V-5B` | model weights folder |
| `WAN_PYTHON` | `..\Wan2.2\.venv\Scripts\python.exe` | interpreter used by `server.py` |

The low-VRAM runner does not modify the upstream checkout: it imports
`wan.*` modules directly while skipping the optional S2V / Animate imports in
upstream `wan/__init__.py` (those need `decord`, `peft`, SAM-2).

## Credits and license

Based on [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) (Apache-2.0).
`wan_lowvram.py` and `run_lowvram.py` are derived from that project; see
`LICENSE.txt`.
