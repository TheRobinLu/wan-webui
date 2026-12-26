# Wan2.2 on RTX 4070 Ti 12 GB — low-VRAM engine

Low-VRAM runner for Wan2.2 TI2V-5B, developed and tested for:

- CPU: Intel Core i7-12700K (12 cores / 20 threads)
- RAM: 32 GB
- GPU: NVIDIA GeForce RTX 4070 Ti **12 GB VRAM**
- OS: Windows, driver 610.88
- Disk: `D:\wan` (plenty of free space)

## What is installed and where

| Component | Location | Notes |
|---|---|---|
| Official Wan2.2 repo (unmodified) | `D:\wan\Wan2.2` | cloned from `https://github.com/Wan-Video/Wan2.2` |
| Python venv (3.12) | `D:\wan\Wan2.2\.venv` | PyTorch 2.9.1+cu128, torchvision 0.24.1, torchaudio 2.9.1, diffusers 0.39.0, transformers 4.51.3, accelerate, flash-attn 2.8.3 |
| Model weights (TI2V-5B) | `D:\wan\Wan2.2-TI2V-5B` | official `Wan-AI/Wan2.2-TI2V-5B` files, ~34 GB (DiT + UMT5-XXL text encoder + Wan2.2 VAE + tokenizer) |
| WebUI + low-VRAM engine | `D:\wan\WebUI` (this repo) | `server.py`, `index.html`, `app.js`, `styles.css` |
| Low-VRAM runner | `D:\wan\WebUI\run_lowvram.py` | CLI + entry point used by the WebUI |
| Low-VRAM backend | `D:\wan\WebUI\wan_lowvram.py` | CPU↔GPU block swapping for UMT5 and the 5B DiT |
| Video outputs | `D:\wan\WebUI\outputs\` | generated `.mp4` files (gitignored) |

The Wan2.2 checkout is kept **clean**: the low-VRAM engine lives in this
repository and imports the upstream `wan.*` modules from `..\Wan2.2`
(`--wan_repo` / `WAN22_DIR`). `run_lowvram.py` registers a lightweight `wan`
package before importing, so upstream `wan/__init__.py` never runs its
optional `speech2video` / `animate` imports (which need `decord`, `peft`,
SAM-2 and are not used by TI2V-5B).

### Why only the 5B model?

Wan2.2 has two families:

- **TI2V-5B** (what is installed): one 5B model that does both text-to-video and
  image-to-video, 720p at 24 fps. It is the only model that is practical on a
  12 GB GPU with 32 GB RAM.
- **T2V-A14B / I2V-A14B** (NOT downloaded): each is a 27B-parameter mixture of
  two 14B experts (~57 GB of weights per task) and officially targets 80 GB
  GPUs. Running those on 12 GB requires heavy GGUF quantization + offloading
  and is much slower; they are a separate project.

## Important: the 12 GB mode

The official `generate.py` command for TI2V-5B is written for a **24 GB** GPU
(RTX 4090). On a 12 GB RTX 4070 Ti it runs out of GPU memory, and loading all
three models in fp32 can also exceed 32 GB of system RAM.

`run_lowvram.py` + `wan_lowvram.py` solve this without changing the model or
its output format:

1. Loads UMT5-XXL in bf16 on CPU RAM, streams its 24 blocks through the GPU one
   at a time to encode the prompt, then frees it.
2. Loads the 5B DiT directly in bf16 on CPU RAM (~10 GB, not ~20 GB fp32) and
   streams its 30 transformer blocks through the GPU one at a time for each
   denoising pass. Token-wise block work (norm/modulation, QKV/FFN projections,
   RoPE, residual adds) runs in 4096-token chunks so long clips such as
   704x1280 at 241 frames (52k tokens) stay inside 12 GB of VRAM.
3. Runs the VAE in bf16 on the GPU (`channels_last_3d` to avoid cuDNN's
   multi-GB workspace) and splits 720p decoding into overlapping tiles that
   are cross-faded on the CPU, so the final decode peaks around 5 GB VRAM even
   for the full 121-frame 720p clip. Longer clips automatically get smaller
   spatial tiles so decode memory stays in the same range.

### Long clips up to 241 frames

The WebUI frame slider goes up to 241. For 704x1280 image-to-video that is a
latent of `48 x 61 x 78 x 44` = 52,338 tokens, almost twice the 121-frame
27,280 tokens. The original low-VRAM block forward built full-sequence fp32
time-modulation and normalisation tensors (~0.6 GB each, plus a duplicated
3.8 GB projection), which reached 10.2 GB allocated and failed with
`torch.OutOfMemoryError` in `WanRMSNorm.forward` on the first step.
`wan_lowvram.py` now:

- chunks every token-wise op per 4096-token slice inside each transformer
  block (time modulation, norms, QKV/FFN linears, RoPE, residual adds) and
  only keeps the full-sequence tensors that attention needs (x, q, k, v);
- calls `flash_attn_varlen_func` directly instead of going through
  `model.flash_attention`, avoiding extra full-sequence K/V copies;
- scales VAE decode tiles down for long clips (tile volume capped at the
  121-frame 720p level).

The math matches `WanModel.forward`; the only difference is that chunked bf16
linears can pick different cuBLAS kernels, which changes individual outputs
by about 1 bf16 ULP, so results are not bit-identical to the unchunked path.

No quality is lost (weights are not quantized; only the VAE decode runs in
bf16, which differs from fp32 by ~0.2% on average). The main cost is speed
because transformer blocks cross PCIe every denoising step. Every launch also
spends a couple of minutes loading the text encoder and DiT before denoising
starts.

## How to run

Open **Command Prompt** or **PowerShell**, then:

```bat
cd /d D:\wan\WebUI
```

The commands below assume the standard layout: this repo at `D:\wan\WebUI`,
upstream Wan2.2 at `D:\wan\Wan2.2` (with its `.venv`), and weights at
`D:\wan\Wan2.2-TI2V-5B`. Override with `--wan_repo` / `WAN22_DIR`,
`--ckpt_dir` / `WAN22_CKPT_DIR`, or `WAN_PYTHON`.

### 1. First check: quick 480p test (recommended)

```bat
scripts\run_quick_test.bat
```

or directly:

```powershell
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --size 832*480 --frame_num 17 --sample_steps 4 --sample_shift 3.0 --prompt "a red fox running through fresh snow at sunrise, cinematic" --save_file outputs\quick_test.mp4
```

`--size` is `WIDTH*HEIGHT`. Any multiple of 32 works for local tests, but use
`1280*704` / `704*1280` for the intended 720p quality.

### 2. Text-to-video (720p, 121 frames = ~5 s at 24 fps, 50 steps)

```bat
scripts\run_t2v.bat
```

with your own prompt:

```powershell
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --prompt "A red fox running through snow at sunrise, cinematic lighting, slow motion" --save_file outputs\fox.mp4
```

or edit `scripts\run_t2v.bat` and double-click it. Defaults match the official
README: size `1280*704`, 121 frames, 50 steps, UNIPC solver, CFG 5.0,
shift 5.0. Output goes to `outputs\wan22_ti2v_5b_t2v_*.mp4` unless
`--save_file` is given.

**Upscale to 1080p after generation** (post-processing, no extra VRAM):

```powershell
.\scripts\run_t2v.bat --upscale 1080p
# or
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --prompt "A red fox running through snow" --upscale 1080p --save_file outputs\fox.mp4
```

The generated 720p video is kept as `outputs\fox.mp4`, and an ffmpeg Lanczos
upscale is saved beside it as `outputs\fox_1080p.mp4` (`linear upscale, H.264
CRF 16, yuv420p`). Aspect ratio is preserved: `1280*704` becomes `1920*1056`,
`832*480` becomes `1872*1080`, and portrait `704*1280` becomes `1056*1920`.
This is an upscale of the model's native 720p output, not native 1080p
generation.

**Loop playback (forward + reverse)** (`--loop`, or 循环回放 → 开启 in the
WebUI): after generation a complete reversed copy of the clip is appended to
its end. A 121-frame clip becomes 242 frames (twice the duration) and the
file is re-encoded once with libx264 CRF 16, `yuv420p`, no audio. At the join
the last frame appears twice and at the loop wrap the first frame appears
twice (one frame each). `--loop` runs before `--upscale 1080p`, so the
upscaled file is looped as well.

```powershell
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --prompt "A red fox running through snow" --loop --save_file outputs\fox.mp4
```

### 3. Image-to-video

```powershell
..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --image "D:\path\to\your_photo.jpg" --prompt "The subject turns their head and smiles, gentle camera push-in, natural light" --save_file outputs\my_i2v.mp4
```

or double-click `scripts\run_i2v.bat` (uses `..\Wan2.2\examples\i2v_input.JPG`
from the upstream repo).

For image-to-video, `--size 1280*704` sets the maximum output area; the output
keeps the aspect ratio of your photo and is center-cropped to fit 32-pixel
multiples (same behavior as the official code).

### Useful options

| Option | Default | Meaning |
|---|---|---|
| `--prompt` | cats boxing example | text prompt |
| `--negative_prompt` | built-in defect list (below) | negative prompt; the WebUI textarea is pre-filled with the same text, pass `""` (or clear the WebUI box) to disable it |
| `--image` | none | input image (I2V); omit for T2V |
| `--size` | `1280*704` | `1280*704` or `704*1280` for 720p; `832*480` for quick tests |
| `--frame_num` | `121` | frames, must be `4n+1` (49 ≈ 2 s, 81 ≈ 3.4 s, 121 ≈ 5 s) |
| `--sample_steps` | `50` | denoising steps; lower (e.g. 15–20) for previews |
| `--sample_shift` | `5.0` | 5.0 for 720p, 3.0 for 480p |
| `--sample_guide_scale` | `5.0` | CFG scale |
| `--base_seed` | `-1` | fixed seed for reproducible results |
| `--save_file` | auto in `outputs\` | output `.mp4` path |
| `--vae_device` | `cuda` | `cuda` = fast bf16 tiled VAE decode; `cpu` = slow fp32 fallback |
| `--upscale` | none | `--upscale 1080p` adds an ffmpeg Lanczos 1080p upscale saved as `<name>_1080p.mp4` |
| `--loop` | off | append a reversed copy at the end (forward + reverse, ping-pong loop; runs before `--upscale`) |
| `--wan_repo` | `..\Wan2.2` | upstream Wan2.2 checkout (`$WAN22_DIR`) |
| `--ckpt_dir` | `..\Wan2.2-TI2V-5B` | model weights folder (`$WAN22_CKPT_DIR`) |

Run `..\Wan2.2\.venv\Scripts\python.exe run_lowvram.py --help` for the full list.

Default negative prompt (pre-filled in the WebUI 反向提示词 box and used when
`--negative_prompt` is omitted):

```text
blurry, pixelated, low resolution, noisy, deformed face, bad anatomy, distorted body, extra fingers, missing fingers, malformed hands, robotic motion, stiff movement, unnatural gestures, flickering, jittering, identity inconsistency, warped background, distorted architecture, shaky camera, abrupt camera movement, floating objects, duplicated objects, morphing, watermark, subtitles, logo, text
```

## Tests run on this machine

All tests below were executed end-to-end with `run_lowvram.py` (originally from
the `Wan2.2` folder before the split; the engine code is unchanged) and
produced playable H.264 MP4s in `outputs\`:

| Test | Output | Total time | Denoise | Peak GPU memory (allocated) |
|---|---|---|---|---|
| T2V 832x480, 17 frames, 4 steps | `outputs\quick_test.mp4` | 148 s | 35 s (~8.7 s/step) | 5.40 GB |
| T2V 1280x704, 5 frames, 1 step | `outputs\smoke_720p.mp4` | 130 s | 19 s/step | 4.27 GB |
| I2V `examples\i2v_input.JPG` → 384x544, 9 frames, 2 steps | `outputs\smoke_i2v.mp4` | 140 s | 24 s (~12.1 s/step) | 3.46 GB |
| T2V **1280x704, 121 frames, 1 step** (full 5 s, 720p) | `outputs\smoke_720p_121f_1step.mp4` | 208 s | 40 s/step | 7.62 GB |
| VAE decode only, 1280x704, 121 frames (tiled, bf16) | – | 55–61 s | – | 4.90 GB |
| T2V **704x1280, 241 frames, 1 step** (long-clip test after the chunked-block fix) | temp file | 397 s | 61 s/step | 7.27 GB (reserved 7.60 GB) |

The 241-frame test encodes 53,680 tokens (sequence length), i.e. slightly more
than the 704x1280 241-frame image-to-video case that previously failed at
10.23 GiB allocated. Timeline: UMT5 encode 38 s, DiT load 50 s, 1 step (both
CFG forwards) 61 s, tiled VAE decode 234 s (21 tiles of ~10-12 s), mp4 save
13 s, total 397 s. The 15-step job that hit the OOM should therefore take
roughly 15 x 61 s + ~6 min of loading/VAE/saving (~21 min) and peak around
7.3 GB allocated VRAM.

The full 720p/121-frame test used 7.62 GB peak allocated VRAM (about 9.8 GB
reported by `nvidia-smi` including context/workspace) and 40 s per denoising
step. A real 50-step 720p video therefore takes roughly **35–40 minutes** on
this PC, plus about 2.5 minutes of model loading and 1 minute for the VAE
decode.

Note: `smoke.mp4`, `smoke_720p.mp4`, `smoke_720p_121f_1step.mp4` and other
`smoke_*` files are only pipeline checks (1–2 steps produce noisy/blurry
images). Use the normal 50-step defaults for real videos.

## Tips for 12 GB / 32 GB

- Close games, browsers with hardware acceleration, and other GPU apps before
  generating; the Windows desktop and apps already use ~2–2.5 GB of the 12 GB.
- Stop other heavy Python/AI programs while Wan runs: system RAM peaks around
  25 GB during UMT5 loading.
- 720p VAE decode is tiled automatically (about 1 minute on the 4070 Ti).
  `--vae_device cpu` is a very slow fp32 fallback (several minutes per second
  of video) and should only be needed if the desktop is using a lot of VRAM.
- Generation runs in the terminal, or in the local WebUI (`start.bat`,
  http://127.0.0.1:7860/). The WebUI runs one job at a time and rejects a
  second request with HTTP 409 while one is active.
- `scripts\run_quick_test.bat` is the fastest way to confirm everything still
  works after driver or package updates.

## Upstream compatibility

The official Wan2.2 checkout is not modified. The engine imports upstream
modules without executing the optional S2V / Animate imports in
`wan/__init__.py`, and all runner files (`run_lowvram.py`, `wan_lowvram.py`,
`scripts\*.bat`) live in this repository. The Wan2.2 code is licensed under
Apache-2.0 (see `LICENSE.txt`); `wan_lowvram.py` and `run_lowvram.py` are
derived from it.

`flash-attn` is a Windows prebuilt wheel
(`flash_attn-2.8.3+cu128torch2.9.0...win_amd64.whl`) installed after the CUDA
PyTorch wheels; the core model code was not modified for it.

## Manual install reference (already done)

If you ever need to rebuild the environment from scratch:

```powershell
cd D:\wan
git clone https://github.com/Wan-Video/Wan2.2.git
git clone https://github.com/TheRobinLu/wan-webui.git WebUI
cd Wan2.2
uv venv --python 3.12 .venv
# PyTorch 2.9.1 + CUDA 12.8 (Windows wheels)
uv pip install --python .venv\Scripts\python.exe torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
# Remaining dependencies (flash-attn is installed from the Windows prebuilt wheel)
uv pip install --python .venv\Scripts\python.exe "numpy>=1.23.5,<2" "opencv-python==4.11.0.86" "diffusers>=0.31.0" "transformers==4.51.3" "tokenizers>=0.20.3" "accelerate>=1.1.1" tqdm "imageio[ffmpeg]" imageio-ffmpeg easydict ftfy dashscope huggingface_hub safetensors sentencepiece
# Model weights (~34 GB)
hf download Wan-AI/Wan2.2-TI2V-5B --local-dir D:\wan\Wan2.2-TI2V-5B
```

The upstream Wan2.2 `README.md` (in `D:\wan\Wan2.2`) also documents the 14B,
S2V and Animate models, which need additional dependencies and much larger
hardware.
