#!/usr/bin/env python
"""Run Wan2.2 TI2V-5B on a 12 GB GPU using block swapping.

This is the low-VRAM runner bundled with the Wan2.2 WebUI repository. It
drives the unmodified upstream Wan2.2 code (``--wan_repo``, default
``../Wan2.2`` next to this project or ``$WAN22_DIR``) and needs that
checkout's virtualenv.

Examples (PowerShell, from the wan-webui folder):
  ..\\Wan2.2\\.venv\\Scripts\\python.exe run_lowvram.py --prompt "A red fox running through snow at sunrise"
  ..\\Wan2.2\\.venv\\Scripts\\python.exe run_lowvram.py --prompt "The cat turns its head and smiles" --image ..\\Wan2.2\\examples\\i2v_input.JPG
  ..\\Wan2.2\\.venv\\Scripts\\python.exe run_lowvram.py --prompt "waves on a beach" --size 832*480 --frame_num 49 --sample_steps 10 --save_file outputs\\test.mp4
  ..\\Wan2.2\\.venv\\Scripts\\python.exe run_lowvram.py --prompt "A red fox in snow" --upscale 1080p --save_file outputs\\fox.mp4
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

RUNNER_DIR = Path(__file__).resolve().parent
DEFAULT_WAN_REPO = os.environ.get('WAN22_DIR') or str(RUNNER_DIR.parent / 'Wan2.2')
DEFAULT_PROMPT = (
    'Two anthropomorphic cats in comfy boxing gear and bright gloves fight '
    'intensely on a spotlighted stage.')
DEFAULT_NEGATIVE_PROMPT = (
    'blurry, pixelated, low resolution, noisy, deformed face, bad anatomy, '
    'distorted body, extra fingers, missing fingers, malformed hands, '
    'robotic motion, stiff movement, unnatural gestures, flickering, jittering, '
    'identity inconsistency, warped background, distorted architecture, '
    'shaky camera, abrupt camera movement, floating objects, duplicated objects, '
    'morphing, watermark, subtitles, logo, text'
)


def _default_ckpt_dir(wan_repo):
    """Default checkpoint folder: Wan2.2-TI2V-5B next to the Wan2.2 checkout."""
    env = os.environ.get('WAN22_CKPT_DIR')
    if env:
        return env
    return str(Path(wan_repo).expanduser().resolve().parent / 'Wan2.2-TI2V-5B')


def _prepare_wan_import(wan_repo):
    """Make the upstream ``wan`` package importable without its ``__init__``.

    Upstream ``wan/__init__.py`` eagerly imports ``speech2video`` and
    ``animate``, which need optional packages (decord, peft, SAM-2) that
    TI2V-5B does not use. Registering a lightweight package object lets this
    runner import ``wan.configs`` / ``wan.modules.*`` directly while keeping
    the Wan2.2 checkout unmodified.
    """
    repo = Path(wan_repo).expanduser().resolve()
    wan_dir = repo / 'wan'
    if not (wan_dir / 'modules' / 'model.py').is_file():
        raise SystemExit(
            f'Wan2.2 repository not found at {repo} (missing wan/modules/model.py). '
            'Clone https://github.com/Wan-Video/Wan2.2 there, or pass --wan_repo '
            'or set WAN22_DIR.')
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    if 'wan' not in sys.modules:
        package = types.ModuleType('wan')
        package.__path__ = [str(wan_dir)]
        package.__package__ = 'wan'
        package.__file__ = str(wan_dir / '__init__.py')
        sys.modules['wan'] = package


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Wan2.2 TI2V-5B low-VRAM (12 GB GPU) text/image-to-video runner',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--task', default='ti2v-5B', choices=['ti2v-5B'],
                        help='Only the TI2V-5B model is supported by this runner.')
    parser.add_argument('--prompt', default=DEFAULT_PROMPT, help='Text prompt.')
    parser.add_argument('--negative_prompt', default=DEFAULT_NEGATIVE_PROMPT,
                        help='Negative prompt (default: built-in quality, anatomy and '
                             'artifact negative list, same as the WebUI default).')
    parser.add_argument('--image', default=None,
                        help='Input image path. Omit for text-to-video; provide for image-to-video.')
    parser.add_argument('--size', default='1280*704',
                        help="Output area 'WIDTH*HEIGHT'. 1280*704 or 704*1280 = 720p. "
                             'Multiples of 32 work; e.g. 832*480 for a quick 480p test.')
    parser.add_argument('--frame_num', type=int, default=121,
                        help='Frames to generate (4n+1; 121 = 5.04 s at 24 fps).')
    parser.add_argument('--sample_steps', type=int, default=50,
                        help='Denoising steps (official default 50; lower = faster preview).')
    parser.add_argument('--sample_shift', type=float, default=5.0,
                        help='Flow shift (5.0 for 720p, 3.0 for 480p).')
    parser.add_argument('--sample_guide_scale', type=float, default=5.0,
                        help='Classifier-free guidance scale.')
    parser.add_argument('--sample_solver', default='unipc', choices=['unipc', 'dpm++'])
    parser.add_argument('--base_seed', type=int, default=-1,
                        help='Random seed (-1 = random).')
    parser.add_argument('--wan_repo', default=DEFAULT_WAN_REPO,
                        help='Path to the upstream Wan-Video/Wan2.2 checkout '
                             '(default: ../Wan2.2 next to this project, or $WAN22_DIR).')
    parser.add_argument('--ckpt_dir', default=None,
                        help='Directory containing the Wan-AI/Wan2.2-TI2V-5B files '
                             '(default: Wan2.2-TI2V-5B next to the Wan2.2 checkout, '
                             'or $WAN22_CKPT_DIR).')
    parser.add_argument('--save_file', default=None,
                        help='Output .mp4 path (default: outputs/wan22_ti2v_5b_*.mp4).')
    parser.add_argument('--vae_device', default='cuda', choices=['cuda', 'cpu'],
                        help="'cuda' = fast bf16 tiled VAE decode; 'cpu' = very slow fp32 fallback.")
    parser.add_argument('--upscale', default=None, choices=['1080p'],
                        help="Post-process the result with ffmpeg: Lanczos upscale to 1080p "
                             "(landscape fits 1920x1080, portrait fits 1080x1920, aspect ratio "
                             "kept) and save as '<name>_1080p.mp4' next to the original.")
    parser.add_argument('--loop', action='store_true',
                        help='Append a reversed copy of the video to its end (forward + reverse, '
                             'ping-pong loop). Runs before --upscale and replaces the saved file.')
    args = parser.parse_args(argv)
    if not args.ckpt_dir:
        args.ckpt_dir = _default_ckpt_dir(args.wan_repo)
    return args


def _find_ffmpeg():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError(
            'ffmpeg was not found. Install ffmpeg or run "pip install imageio-ffmpeg".'
        ) from exc


def _probe_video_size(video_path):
    try:
        import imageio_ffmpeg
        gen = imageio_ffmpeg.read_frames(video_path)
        meta = next(gen)
        gen.close()
        return int(meta['size'][0]), int(meta['size'][1])
    except Exception:
        pass
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise RuntimeError('Could not determine video size (need imageio-ffmpeg or ffprobe).')
    out = subprocess.check_output(
        [ffprobe, '-v', 'error', '-select_streams', 'v:0',
         '-show_entries', 'stream=width,height', '-of', 'csv=p=0:s=x', video_path],
        text=True).strip()
    w, h = out.splitlines()[0].split('x')[:2]
    return int(w), int(h)


def upscale_video_to_1080p(video_path, src_size=None):
    """Upscale an mp4 to 1080p with ffmpeg/Lanczos and return the new path.

    The aspect ratio is preserved and both dimensions stay even:
    * landscape/square sources fit inside 1920x1080 (1280x704 -> 1920x1056)
    * portrait sources fit inside 1080x1920 (704x1280 -> 1056x1920)
    The original file is kept and the result is written as '<stem>_1080p.mp4'.
    """
    video_path = os.path.abspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f'Video not found: {video_path}')
    src_w, src_h = src_size if src_size is not None else _probe_video_size(video_path)
    if src_w >= src_h:
        box_w, box_h = 1920, 1080
    else:
        box_w, box_h = 1080, 1920
    scale = min(box_w / src_w, box_h / src_h)
    dst_w = max(2, int(round(src_w * scale / 2.0)) * 2)
    dst_h = max(2, int(round(src_h * scale / 2.0)) * 2)

    p = Path(video_path)
    out_path = p.with_name(f'{p.stem}_1080p.mp4')
    tmp_path = p.with_name(f'{p.stem}_1080p.tmp.mp4')
    ffmpeg = _find_ffmpeg()
    vf = f'scale={dst_w}:{dst_h}:flags=lanczos,format=yuv420p'
    cmd = [
        ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
        '-i', str(p), '-vf', vf,
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '16',
        '-movflags', '+faststart', '-an', str(tmp_path),
    ]
    print(f'[upscale] {src_w}x{src_h} -> {dst_w}x{dst_h} (1080p, Lanczos) ...', flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f'ffmpeg upscale failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}')
    os.replace(tmp_path, out_path)
    print(f'[upscale] Done in {time.time() - t0:.1f}s -> {out_path}', flush=True)
    return str(out_path)


def loop_video_pingpong(video_path):
    """Append a reversed copy of the video to its end (forward + reverse).

    The result replaces ``video_path`` in place. Everything is re-encoded once
    with libx264 (CRF 16, yuv420p) so the forward and reversed halves form one
    continuous, seekable mp4.
    """
    video_path = os.path.abspath(video_path)
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f'Video not found: {video_path}')
    p = Path(video_path)
    tmp_path = p.with_name(f'{p.stem}_loop.tmp.mp4')
    ffmpeg = _find_ffmpeg()
    filter_complex = (
        '[0:v]split=2[forward][source];'
        '[source]reverse[reversed];'
        '[forward][reversed]concat=n=2:v=1:a=0[v]'
    )
    cmd = [
        ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
        '-i', str(p),
        '-filter_complex', filter_complex,
        '-map', '[v]', '-an',
        '-c:v', 'libx264', '-preset', 'medium', '-crf', '16',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
        str(tmp_path),
    ]
    print('[loop] Appending reversed video ...', flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f'ffmpeg loop failed (exit {proc.returncode}):\n{proc.stdout[-2000:]}')
    os.replace(tmp_path, p)
    print(f'[loop] Done in {time.time() - t0:.1f}s -> {p}', flush=True)
    return str(p)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S',
        handlers=[logging.StreamHandler(stream=sys.stdout)],
    )
    # Keep stdout clean of repeated diffusers warnings.
    logging.getLogger('diffusers').setLevel(logging.WARNING)

    if not os.path.isfile(os.path.join(args.ckpt_dir, 'diffusion_pytorch_model.safetensors.index.json')):
        print(f'ERROR: Wan2.2 TI2V-5B checkpoint files were not found in: {args.ckpt_dir}',
              file=sys.stderr)
        print('Download them with:  hf download Wan-AI/Wan2.2-TI2V-5B --local-dir '
              f'"{args.ckpt_dir}"', file=sys.stderr)
        return 2

    _prepare_wan_import(args.wan_repo)
    from wan_lowvram import generate_ti2v_lowvram

    video, save_file = generate_ti2v_lowvram(
        prompt=args.prompt,
        ckpt_dir=args.ckpt_dir,
        negative_prompt=args.negative_prompt,
        image=args.image,
        size=args.size,
        frame_num=args.frame_num,
        shift=args.sample_shift,
        sample_solver=args.sample_solver,
        sampling_steps=args.sample_steps,
        guide_scale=args.sample_guide_scale,
        seed=args.base_seed,
        save_file=args.save_file,
        device='cuda',
        vae_device=args.vae_device,
        verbose=True,
    )
    print(f'\nVideo saved to: {os.path.abspath(save_file)}')
    if args.loop:
        save_file = loop_video_pingpong(save_file)
        print(f'Ping-pong loop video saved to: {os.path.abspath(save_file)}')
    if args.upscale == '1080p':
        src_size = (int(video.shape[3]), int(video.shape[2]))
        save_file = upscale_video_to_1080p(save_file, src_size=src_size)
        print(f'Upscaled 1080p video saved to: {os.path.abspath(save_file)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
