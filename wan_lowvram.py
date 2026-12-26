# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
"""Low-VRAM (12 GB class GPU) engine for Wan2.2 TI2V-5B.

This is an unofficial add-on that keeps the upstream Wan2.2 checkout untouched
and adds a block-swapping inference path. It imports the upstream ``wan.*``
modules (``run_lowvram.py`` prepares the package import):

* UMT5-XXL (bf16) is loaded on CPU RAM, its transformer blocks are streamed
  through the GPU one at a time, then it is freed before the DiT is loaded.
* Wan2.2 TI2V-5B (bf16) is loaded directly on CPU RAM (~10 GB) and its 30
  transformer blocks are streamed through the GPU one at a time. Inside each
  block, token-wise work (norm/modulation, QKV/FFN projections, RoPE, residual
  adds) runs in 4096-token chunks while flash attention runs on the full
  sequence, keeping 241-frame 720p clips (52k tokens) inside 12 GB of VRAM.
* The VAE runs in bf16 on the GPU with channels_last_3d activations (avoiding
  cuDNN's huge NCDHW workspace); large latents (720p) are decoded as
  overlapping, cross-faded spatial tiles to stay within ~5 GB of VRAM.

This trades speed (PCIe transfers every denoising step) for the ability to run
the official TI2V-5B weights at 720p on a 12 GB GPU with 32 GB system RAM.
"""
from __future__ import annotations

import gc
import logging
import math
import os
import random
import sys
import time
from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from tqdm import tqdm

from wan.configs import MAX_AREA_CONFIGS, SIZE_CONFIGS, WAN_CONFIGS
from wan.modules.model import WanModel, sinusoidal_embedding_1d
from wan.modules.t5 import fp16_clamp, umt5_xxl
from wan.modules.tokenizers import HuggingfaceTokenizer
from wan.modules.vae2_2 import Wan2_2_VAE
from wan.utils.fm_solvers import (
    FlowDPMSolverMultistepScheduler,
    get_sampling_sigmas,
    retrieve_timesteps,
)
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from wan.utils.utils import best_output_size, masks_like, save_video

__all__ = ['generate_ti2v_lowvram']

logger = logging.getLogger(__name__)


def _log(message: str) -> None:
    logger.info(message)
    # Also print when the caller has not configured the logging module.
    if not logging.getLogger().handlers:
        print(f"[lowvram] {message}", flush=True)


def _free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _load_t5_encoder(checkpoint_path: str, dtype: torch.dtype = torch.bfloat16):
    """Build UMT5-XXL on the meta device and assign the checkpoint weights."""
    with torch.device('meta'):
        encoder = umt5_xxl(
            encoder_only=True,
            return_tokenizer=False,
            dtype=dtype,
            device='meta',
        )

    state = None
    try:
        state = torch.load(
            checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
    except Exception:  # mmap is only supported for zipfile checkpoints
        state = torch.load(
            checkpoint_path, map_location='cpu', weights_only=True)
    try:
        missing, unexpected = encoder.load_state_dict(
            state, strict=False, assign=True)
    finally:
        del state
        gc.collect()

    if missing:
        raise RuntimeError(
            f'UMT5 checkpoint is missing {len(missing)} parameters, e.g. '
            f'{missing[:5]}')
    if unexpected:
        _log(f'UMT5 checkpoint had {len(unexpected)} unused keys (ignored).')

    encoder.eval().requires_grad_(False)
    return encoder


@torch.no_grad()
def _encode_text_lowvram(
    encoder,
    tokenizer: HuggingfaceTokenizer,
    text: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> List[torch.Tensor]:
    """UMT5 encoder forward that streams transformer blocks through the GPU.

    This mirrors T5Encoder.forward / T5SelfAttention.forward, but computes the
    shared relative-position bias once and keeps all 24 blocks on CPU.
    """
    ids, mask = tokenizer(text, return_mask=True, add_special_tokens=True)
    seq_lens = mask.gt(0).sum(dim=1).long()

    # Token embedding stays on CPU (2.1 GB); only the [1, 512, 4096] result moves.
    x = encoder.token_embedding(ids).to(device)
    mask = mask.to(device)

    first_block = encoder.blocks[0]
    first_block.pos_embedding.to(device)
    pos_bias = first_block.pos_embedding(x.size(1), x.size(1))
    first_block.pos_embedding.cpu()

    with torch.amp.autocast('cuda', dtype=dtype):
        for block in encoder.blocks:
            block.to(device)
            x = fp16_clamp(
                x + block.attn(block.norm1(x), mask=mask, pos_bias=pos_bias))
            x = fp16_clamp(x + block.ffn(block.norm2(x)))
            block.cpu()
        encoder.norm.to(device)
        x = encoder.norm(x)
        encoder.norm.cpu()

    return [u[:v].contiguous() for u, v in zip(x, seq_lens)]


def _load_dit(checkpoint_dir: str, dtype: torch.dtype = torch.bfloat16) -> WanModel:
    """Load the TI2V-5B DiT directly in bf16 on CPU (~10 GB instead of ~20 GB)."""
    last_error = None
    for kwargs in (
        dict(torch_dtype=dtype, low_cpu_mem_usage=True),
        dict(dtype=dtype, low_cpu_mem_usage=True),
    ):
        try:
            model = WanModel.from_pretrained(checkpoint_dir, **kwargs)
            break
        except TypeError as exc:
            last_error = exc
    else:
        raise last_error
    model.eval().requires_grad_(False)
    return model


def _prepare_dit_for_swap(model: WanModel, device: torch.device) -> None:
    """Move the small non-block parts of the DiT to the GPU (blocks stay on CPU)."""
    for name, param in model.named_parameters():
        if not name.startswith('blocks.'):
            param.data = param.data.to(device)
    model.freqs = model.freqs.to(device)


def _flash_varlen(q, k, v, lq, lk, window_size):
    """Single-sequence flash attention on flattened [L, heads, head_dim] tensors.

    Equivalent to calling model.flash_attention on [1, L, heads, dim] inputs
    with ``lens`` set, minus the redundant full-tensor copies of k/v.
    """
    from wan.modules import attention as attention_mod

    cu_q = torch.tensor([0, lq], dtype=torch.int32, device=q.device)
    cu_k = cu_q if lk == lq else torch.tensor(
        [0, lk], dtype=torch.int32, device=q.device)
    if attention_mod.FLASH_ATTN_3_AVAILABLE:
        out = attention_mod.flash_attn_interface.flash_attn_varlen_func(
            q=q, k=k, v=v,
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            seqused_q=None, seqused_k=None,
            max_seqlen_q=lq, max_seqlen_k=lk,
            softmax_scale=None, causal=False,
            deterministic=False)
        return out[0] if isinstance(out, tuple) else out
    if attention_mod.FLASH_ATTN_2_AVAILABLE:
        return attention_mod.flash_attn.flash_attn_varlen_func(
            q=q, k=k, v=v,
            cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=lq, max_seqlen_k=lk,
            dropout_p=0.0, softmax_scale=None, causal=False,
            window_size=tuple(window_size), deterministic=False)
    raise RuntimeError(
        'flash-attn is required for the low-VRAM Wan2.2 runner.')


def _rope_apply_range(x, start, grid_size, freqs, num_heads,
                      dtype=torch.bfloat16):
    """Chunked equivalent of model.py's rope_apply for token rows [start, end)."""
    f, h, w = grid_size
    c = x.size(-1) // 2
    freq_parts = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    idx = torch.arange(start, start + x.size(0), device=x.device)
    fi = torch.div(idx, h * w, rounding_mode='floor')
    rem = idx - fi * (h * w)
    hi = torch.div(rem, w, rounding_mode='floor')
    wi = rem - hi * w
    chunk_freqs = torch.cat(
        [freq_parts[0][fi], freq_parts[1][hi], freq_parts[2][wi]], dim=-1)
    x_i = torch.view_as_complex(
        x.to(torch.float64).reshape(x.size(0), num_heads, -1, 2))
    out = torch.view_as_real(x_i * chunk_freqs[:, None, :]).flatten(2)
    return out.to(torch.float32).to(dtype)


def _chunked_attention_block(block, x, e, context, grid_size, freqs,
                             chunk_tokens=4096):
    """Memory-lean equivalent of WanAttentionBlock.forward.

    Every token-wise operation (norm + modulation, QKV/FFN projections, RoPE,
    output projection, residual adds) is computed in slices of ``chunk_tokens``
    tokens, so long 720p clips (e.g. 704x1280, 241 frames = 52338 tokens) do
    not materialise sequence-sized fp32 modulation/normalisation tensors.
    Self-attention still uses flash attention over the full sequence.

    x: [1, S, dim] working buffer (bf16 for the first block, float32 after:
       matching the residual dtype of WanAttentionBlock.forward).
    e: [1, S, 6, dim] float32 time projection output (before ``modulation``).

    Returns the float32 residual stream [1, S, dim].
    """
    sa = block.self_attn
    ca = block.cross_attn
    dev = x.device
    s, dim = x.shape[1], x.shape[2]
    n, d = sa.num_heads, sa.head_dim
    bf16 = torch.amp.autocast('cuda', dtype=torch.bfloat16)
    fp32 = torch.amp.autocast('cuda', dtype=torch.float32)
    mod = block.modulation.float().squeeze(0)  # [6, dim]
    grid = tuple(int(v) for v in grid_size)
    # block(x) = x + y*e[2] is computed in float32, so the residual stream
    # becomes float32 after the first block. Reuse x in place when it already
    # is float32; otherwise write into a float32 buffer.
    x_in = x
    x_out = x if x.dtype == torch.float32 else torch.empty(
        x.shape, dtype=torch.float32, device=dev)

    # ---- self-attention QKV, chunked over tokens ----
    q = torch.empty((s, n, d), dtype=torch.bfloat16, device=dev)
    k = torch.empty_like(q)
    v = torch.empty_like(q)
    for s0 in range(0, s, chunk_tokens):
        s1 = min(s, s0 + chunk_tokens)
        ec = e[:, s0:s1]
        eta0 = ec[:, :, 0, :] + mod[0]
        eta1 = ec[:, :, 1, :] + mod[1]
        h = block.norm1(x_in[:, s0:s1]).float() * (1 + eta1) + eta0
        with bf16:
            qc = sa.norm_q(sa.q(h)).view(s1 - s0, n, d)
            kc = sa.norm_k(sa.k(h)).view(s1 - s0, n, d)
            vc = sa.v(h).view(s1 - s0, n, d)
        q[s0:s1].copy_(_rope_apply_range(qc, s0, grid, freqs, n))
        k[s0:s1].copy_(_rope_apply_range(kc, s0, grid, freqs, n))
        v[s0:s1].copy_(vc)
        del h, eta0, eta1, qc, kc, vc

    sa_out = _flash_varlen(q, k, v, s, s, tuple(sa.window_size))
    del q, k, v

    # ---- cross-attention context K/V (small) ----
    with bf16:
        ck = ca.norm_k(ca.k(context)).view(-1, n, d)
        cv = ca.v(context).view(-1, n, d)
    lc = ck.size(0)

    # ---- output projection, cross-attention, FFN and residuals, chunked ----
    for s0 in range(0, s, chunk_tokens):
        s1 = min(s, s0 + chunk_tokens)
        c = s1 - s0
        ec = e[:, s0:s1]
        with bf16:
            y = sa.o(sa_out[s0:s1].reshape(1, c, dim))
        with fp32:
            xc = x_in[:, s0:s1] + y * (ec[:, :, 2, :] + mod[2])
        del y
        with bf16:
            qc = ca.norm_q(ca.q(block.norm3(xc))).view(c, n, d)
            ca_out = _flash_varlen(qc, ck, cv, c, lc, (-1, -1))
            xc = xc + ca.o(ca_out.reshape(1, c, dim))
            h = (block.norm2(xc).float()
                 * (1 + (ec[:, :, 4, :] + mod[4]))
                 + (ec[:, :, 3, :] + mod[3]))
            yf = block.ffn(h)
        with fp32:
            x_out[:, s0:s1] = xc + yf * (ec[:, :, 5, :] + mod[5])
        del ec, qc, ca_out, h, yf, xc
    return x_out


@torch.no_grad()
def _dit_forward_swap(
    model: WanModel,
    x: List[torch.Tensor],
    t: torch.Tensor,
    context: List[torch.Tensor],
    seq_len: int,
    device: torch.device,
) -> List[torch.Tensor]:
    """Lean copy of WanModel.forward that loads each transformer block on demand.

    Must be called under ``torch.amp.autocast('cuda', dtype=torch.bfloat16)``
    like the original generate loop. Each block is streamed to the GPU one at
    a time and its token-wise ops run in memory-bounded chunks.
    """
    if model.freqs.device != device:
        model.freqs = model.freqs.to(device)

    # embeddings
    x = [model.patch_embedding(u.unsqueeze(0)) for u in x]
    grid_sizes = torch.stack(
        [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
    x = [u.flatten(2).transpose(1, 2) for u in x]
    seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
    assert seq_lens.max() <= seq_len
    x = torch.cat([
        torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))], dim=1)
        for u in x
    ])

    # time embeddings
    if t.dim() == 1:
        t = t.expand(t.size(0), seq_len)
    with torch.amp.autocast('cuda', dtype=torch.float32):
        bt = t.size(0)
        t = t.flatten()
        e = model.time_embedding(
            sinusoidal_embedding_1d(model.freq_dim, t).unflatten(
                0, (bt, seq_len)).float())
        e0 = model.time_projection(e).unflatten(2, (6, model.dim))
        assert e.dtype == torch.float32 and e0.dtype == torch.float32

    # context
    context_lens = None
    context = model.text_embedding(
        torch.stack([
            torch.cat([u, u.new_zeros(model.text_len - u.size(0), u.size(1))])
            for u in context
        ]))

    assert x.size(0) == 1, 'low-VRAM runner only supports a single sample'

    # transformer blocks, one at a time on the GPU (blocks stay on CPU)
    grid_size = tuple(int(v) for v in grid_sizes[0].tolist())
    for block in model.blocks:
        block.to(device)
        x = _chunked_attention_block(
            block, x, e0, context, grid_size, model.freqs)
        block.cpu()
    del e0

    x = model.head(x, e)
    x = model.unpatchify(x, grid_sizes)
    return [u.float() for u in x]


_CL3D_PATCHED = False


def _patch_causal_conv3d_for_cuda() -> None:
    """Keep 5D activations in channels_last_3d on CUDA.

    The stock Conv3d path on NCDHW tensors makes cuDNN reserve a multi-GB
    workspace for the wide decoder convolutions of the Wan2.2 VAE. Using the
    channels_last_3d memory format avoids that workspace and lets the whole VAE
    decode in bf16 inside 12 GB of VRAM (large frames are additionally tiled).
    """
    global _CL3D_PATCHED
    if _CL3D_PATCHED:
        return
    from wan.modules.vae2_2 import CausalConv3d

    def forward(self, x, cache_x=None):
        cl = torch.channels_last_3d
        if x.is_cuda and x.dim() == 5 and not x.is_contiguous(memory_format=cl):
            x = x.to(memory_format=cl)
        padding = list(self._padding)
        if cache_x is not None and self._padding[4] > 0:
            cache_x = cache_x.to(x.device)
            if (cache_x.is_cuda and cache_x.dim() == 5 and
                    not cache_x.is_contiguous(memory_format=cl)):
                cache_x = cache_x.to(memory_format=cl)
            x = torch.cat([cache_x, x], dim=2)
            if x.is_cuda and not x.is_contiguous(memory_format=cl):
                x = x.to(memory_format=cl)
            padding[4] -= cache_x.shape[2]
        x = F.pad(x, padding)
        if x.is_cuda and x.dim() == 5 and not x.is_contiguous(memory_format=cl):
            x = x.to(memory_format=cl)
        return self._conv_forward(x, self.weight, self.bias)

    CausalConv3d.forward = forward
    _CL3D_PATCHED = True


def _load_vae(vae_path: str, dtype: torch.dtype = torch.bfloat16) -> Wan2_2_VAE:
    return Wan2_2_VAE(vae_pth=vae_path, device='cpu', dtype=dtype)


def _vae_to_gpu_bf16(vae: Wan2_2_VAE, device: Union[str, torch.device]) -> None:
    """Move the VAE to CUDA in bf16 with channels_last weights for fast convs."""
    _patch_causal_conv3d_for_cuda()
    dev = torch.device(device)
    vae.model.to(device=dev, dtype=torch.bfloat16)
    for m in vae.model.modules():
        if isinstance(m, torch.nn.Conv3d):
            m.weight.data = m.weight.data.to(
                device=dev, memory_format=torch.channels_last_3d)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(device=dev)
        elif isinstance(m, torch.nn.Conv2d):
            m.weight.data = m.weight.data.to(
                device=dev, memory_format=torch.channels_last)
            if m.bias is not None:
                m.bias.data = m.bias.data.to(device=dev)
    vae.scale = [s.to(device=dev, dtype=torch.bfloat16) for s in vae.scale]
    vae.device = str(dev)
    vae.dtype = torch.bfloat16


def _vae_to_cpu(vae: Wan2_2_VAE) -> None:
    vae.model.to('cpu')
    vae.scale = [s.cpu() for s in vae.scale]
    vae.device = 'cpu'


@torch.no_grad()
def _vae_encode_bf16(vae: Wan2_2_VAE, img_t: torch.Tensor) -> List[torch.Tensor]:
    """Encode a [3, 1, H, W] image tensor on GPU with the bf16 VAE."""
    vae.model.eval()
    x = img_t.to(dtype=torch.bfloat16).unsqueeze(0)
    out = vae.model.encode(x, vae.scale)
    return [u.float().squeeze(0) for u in out]


def _make_windows(total: int, max_core: int, overlap: int = 4):
    """Split an axis into overlapping latent windows covering [0, total)."""
    if total <= max_core:
        return [(0, total)]
    n = math.ceil(total / max_core)
    core = math.ceil((total + (n - 1) * overlap) / n)
    last_start = total - core
    starts = [round(i * last_start / (n - 1)) for i in range(n)]
    return [(s, s + core) for s in starts]


def _window_weights(start: int, end: int, prev_end: int, next_start: int,
                    scale: int = 16) -> torch.Tensor:
    """1D linear cross-fade weights for a tile core [start, end) in pixels."""
    n = (end - start) * scale
    w = torch.ones(n, dtype=torch.float32)
    left_ov = max(0, prev_end - start) * scale
    right_ov = max(0, end - next_start) * scale
    if left_ov > 0:
        i = torch.arange(left_ov, dtype=torch.float32)
        w[:left_ov] = (i + 0.5) / left_ov
    if right_ov > 0:
        i = torch.arange(right_ov, dtype=torch.float32)
        w[n - right_ov:] *= (right_ov - i - 0.5) / right_ov
    return w


@torch.no_grad()
def _vae_decode_gpu_bf16(vae: Wan2_2_VAE, z: torch.Tensor,
                         device: Union[str, torch.device]) -> torch.Tensor:
    """Decode [48, F_lat, H_lat, W_lat] latents on GPU in bf16.

    Frames up to about 480p are decoded in one piece; larger latents are split
    into overlapping spatial tiles that are cross-faded on the CPU to keep GPU
    memory below ~6 GB.
    """
    _patch_causal_conv3d_for_cuda()
    vae.model.eval()
    dev = torch.device(device)
    z_bf16 = z.to(device=dev, dtype=torch.bfloat16)
    c, f_lat, h_lat, w_lat = z_bf16.shape
    scale = vae.scale

    if h_lat * w_lat <= 1700:
        out = vae.model.decode(z_bf16.unsqueeze(0), scale)
        return out[0].float().clamp_(-1, 1).cpu()

    # Tile volume budget (latent cells x latent frames) of the tested 720p
    # 121-frame tiles (~5 GB peak). Longer clips (e.g. 241 frames) get smaller
    # spatial tiles so decode memory stays in the same range.
    budget = 28 * 46 * 31
    max_core_h, max_core_w = 32, 48
    volume = max(1, f_lat) * h_lat * w_lat
    if volume > budget:
        tile_scale = math.sqrt(budget / volume)
        max_core_h = max(8, int(32 * tile_scale))
        max_core_w = max(8, int(48 * tile_scale))
    overlap, halo, px = 4, 4, 16
    ys = _make_windows(h_lat, max_core_h, overlap)
    xs = _make_windows(w_lat, max_core_w, overlap)
    out_frames = max(1, 4 * f_lat - 3)
    out_h, out_w = h_lat * px, w_lat * px
    acc = torch.zeros(3, out_frames, out_h, out_w, dtype=torch.float32)
    total_tiles = len(ys) * len(xs)
    tile_idx = 0
    for iy, (y0, y1) in enumerate(ys):
        prev_end = ys[iy - 1][1] if iy > 0 else 0
        next_start = ys[iy + 1][0] if iy + 1 < len(ys) else h_lat
        wy = _window_weights(y0, y1, prev_end, next_start, px)
        ey0, ey1 = max(0, y0 - halo), min(h_lat, y1 + halo)
        cy0, cy1 = (y0 - ey0) * px, (y1 - ey0) * px
        for ix, (x0, x1) in enumerate(xs):
            tile_idx += 1
            prev_endx = xs[ix - 1][1] if ix > 0 else 0
            next_startx = xs[ix + 1][0] if ix + 1 < len(xs) else w_lat
            wx = _window_weights(x0, x1, prev_endx, next_startx, px)
            ex0, ex1 = max(0, x0 - halo), min(w_lat, x1 + halo)
            cx0, cx1 = (x0 - ex0) * px, (x1 - ex0) * px
            t0 = time.time()
            tile = z_bf16[:, :, ey0:ey1, ex0:ex1].unsqueeze(0).contiguous()
            out = vae.model.decode(tile, scale)
            crop = out[0, :, :, cy0:cy1, cx0:cx1].to(
                device='cpu', dtype=torch.float32)
            del out, tile
            w2d = (wy[:, None] * wx[None, :]).unsqueeze(0)
            oy0, ox0 = y0 * px, x0 * px
            acc[:, :, oy0:oy0 + crop.shape[2], ox0:ox0 + crop.shape[3]] += crop * w2d
            del crop
            _free_memory()
            _log(f'  VAE tile {tile_idx}/{total_tiles} ({y0}:{y1}, {x0}:{x1}) '
                 f'done in {time.time() - t0:.1f}s')
    return acc.clamp_(-1.0, 1.0)


def _make_scheduler(cfg, solver: str, steps: int, shift: float, device):
    if solver == 'unipc':
        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=cfg.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=device, shift=shift)
        return scheduler, scheduler.timesteps
    if solver == 'dpm++':
        scheduler = FlowDPMSolverMultistepScheduler(
            num_train_timesteps=cfg.num_train_timesteps,
            shift=1,
            use_dynamic_shifting=False)
        sigmas = get_sampling_sigmas(steps, shift)
        timesteps, _ = retrieve_timesteps(
            scheduler, device=device, sigmas=sigmas)
        return scheduler, timesteps
    raise NotImplementedError(f'Unsupported solver: {solver}')


def _resolve_size(size: Union[str, Sequence[int]]) -> Tuple[int, int]:
    """Return (width, height) from '1280*704' or a (width, height) pair."""
    if isinstance(size, str):
        if size in SIZE_CONFIGS:
            return tuple(SIZE_CONFIGS[size])
        sep = '*' if '*' in size else ('x' if 'x' in size.lower() else None)
        if sep is None:
            raise ValueError(f'Unsupported size format: {size}')
        w, h = size.lower().split(sep)
        return int(w), int(h)
    w, h = size
    return int(w), int(h)


@torch.no_grad()
def generate_ti2v_lowvram(
    prompt: str,
    ckpt_dir: str,
    negative_prompt: Optional[str] = None,
    image: Optional[Union[str, os.PathLike, Image.Image]] = None,
    size: Union[str, Sequence[int]] = '1280*704',
    frame_num: int = 121,
    shift: float = 5.0,
    sample_solver: str = 'unipc',
    sampling_steps: int = 50,
    guide_scale: float = 5.0,
    seed: int = -1,
    save_file: Optional[str] = None,
    device: Union[str, torch.device] = 'cuda',
    vae_device: Union[str, torch.device] = 'cuda',
    verbose: bool = True,
) -> Tuple[torch.Tensor, str]:
    """Generate a video with Wan2.2 TI2V-5B using block swapping.

    Args:
        prompt: Text prompt.
        ckpt_dir: Directory with the official Wan2.2-TI2V-5B checkpoint files.
        negative_prompt: CFG negative prompt (None defaults to the official one;
            an empty string disables the negative prompt).
        image: Optional input image. When given, runs image-to-video.
        size: Output area as 'WIDTH*HEIGHT' (e.g. '1280*704') or (W, H).
            Width and height should be multiples of 32. For image-to-video the
            aspect ratio of the source image is preserved inside this area.
        frame_num: Number of frames, must be 4n+1 (121 = ~5 s at 24 fps).
        shift: Flow-matching shift (5.0 for 720p, 3.0 for 480p).
        sample_solver: 'unipc' or 'dpm++'.
        sampling_steps: Denoising steps (official default: 50).
        guide_scale: Classifier-free guidance scale (official default: 5.0).
        seed: Random seed, -1 for a random seed.
        save_file: Output mp4 path. If None, a name is generated next to cwd.
        device: CUDA device for compute.
        vae_device: Device used for the final VAE decode. 'cuda' uses the fast
            bf16 tiled decoder; 'cpu' is a slow fp32 fallback.
        verbose: Show a progress bar.

    Returns:
        (video_tensor, save_file) where video_tensor is [C, F, H, W] in [-1, 1].
    """
    total_t0 = time.time()
    device = torch.device(device)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for Wan2.2 TI2V-5B inference.')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    torch.cuda.set_device(device)
    cfg = WAN_CONFIGS['ti2v-5B']
    ckpt_dir = os.path.abspath(ckpt_dir)
    if not os.path.isdir(ckpt_dir):
        raise FileNotFoundError(f'Checkpoint directory not found: {ckpt_dir}')

    width, height = _resolve_size(size)
    if width % 32 or height % 32:
        raise ValueError(
            f'Width and height must be multiples of 32, got {width}x{height}')
    if frame_num < 1 or (frame_num - 1) % 4 != 0:
        raise ValueError(f'frame_num must be 4n+1 (e.g. 49, 81, 121), got {frame_num}')

    if negative_prompt is None:
        negative_prompt = cfg.sample_neg_prompt
    if seed is None or seed < 0:
        seed = random.randint(0, sys.maxsize)

    _log(f'Wan2.2 TI2V-5B low-VRAM mode | {"I2V" if image is not None else "T2V"} | '
         f'{width}x{height} | {frame_num} frames | {sampling_steps} steps | seed={seed}')
    _log(f'Checkpoint: {ckpt_dir}')

    # ------------------------------------------------------------------
    # 1) Text encoding with a block-swapped UMT5-XXL, then free it completely
    # ------------------------------------------------------------------
    t0 = time.time()
    tokenizer = HuggingfaceTokenizer(
        name=os.path.join(ckpt_dir, cfg.t5_tokenizer),
        seq_len=cfg.text_len,
        clean='whitespace',
    )
    _log('Loading UMT5-XXL text encoder in bf16 on CPU...')
    text_encoder = _load_t5_encoder(os.path.join(ckpt_dir, cfg.t5_checkpoint))
    _log(f'UMT5 loaded in {time.time() - t0:.1f}s; encoding prompt...')
    context = _encode_text_lowvram(text_encoder, tokenizer, [prompt], device)
    context_null = _encode_text_lowvram(
        text_encoder, tokenizer, [negative_prompt], device)
    del text_encoder, tokenizer
    _free_memory()
    _log(f'Text encoded and UMT5 freed in {time.time() - t0:.1f}s')

    seed_g = torch.Generator(device=device)
    seed_g.manual_seed(seed)

    # ------------------------------------------------------------------
    # 2) Optional image encoding (image-to-video) with the VAE on GPU
    # ------------------------------------------------------------------
    vae = None
    z = None
    latent_size = None  # (C, F_lat, H_lat, W_lat) after VAE encode
    if image is not None:
        t0 = time.time()
        if isinstance(image, (str, os.PathLike)):
            img = Image.open(image).convert('RGB')
        else:
            img = image.convert('RGB')
        max_area = width * height
        ih, iw = img.height, img.width
        dh, dw = cfg.patch_size[1] * cfg.vae_stride[1], cfg.patch_size[
            2] * cfg.vae_stride[2]
        ow, oh = best_output_size(iw, ih, dw, dh, max_area)
        scale = max(ow / iw, oh / ih)
        img = img.resize((round(iw * scale), round(ih * scale)), Image.LANCZOS)
        x1 = (img.width - ow) // 2
        y1 = (img.height - oh) // 2
        img = img.crop((x1, y1, x1 + ow, y1 + oh))
        img_t = TF.to_tensor(img).sub_(0.5).div_(0.5).to(device).unsqueeze(1)
        _log(f'Encoding {ow}x{oh} input image with VAE...')
        vae = _load_vae(os.path.join(ckpt_dir, cfg.vae_checkpoint))
        _vae_to_gpu_bf16(vae, device)
        z = _vae_encode_bf16(vae, img_t)
        del img_t, img
        _vae_to_cpu(vae)
        _free_memory()
        latent_frames = (frame_num - 1) // cfg.vae_stride[0] + 1
        latent_size = (z[0].shape[0], latent_frames, oh // cfg.vae_stride[1],
                       ow // cfg.vae_stride[2])
        _log(f'Image encoded in {time.time() - t0:.1f}s; output {ow}x{oh}, '
             f'latent {tuple(z[0].shape)}')

    # ------------------------------------------------------------------
    # 3) Load the DiT in bf16 on CPU, set up latents and scheduler
    # ------------------------------------------------------------------
    t0 = time.time()
    _log('Loading Wan2.2 TI2V-5B DiT in bf16 on CPU (this takes a minute)...')
    model = _load_dit(ckpt_dir)
    _prepare_dit_for_swap(model, device)
    _free_memory()
    _log(f'DiT loaded in {time.time() - t0:.1f}s')

    latent_frames = (frame_num - 1) // cfg.vae_stride[0] + 1
    if image is not None:
        c, _, lat_h, lat_w = latent_size
        latent_shape = (c, latent_frames, lat_h, lat_w)
        seq_len = (latent_frames * lat_h * lat_w //
                   (cfg.patch_size[1] * cfg.patch_size[2]))
        seq_len = int(math.ceil(seq_len))  # sp_size == 1
        noise = torch.randn(
            *latent_shape, dtype=torch.float32, generator=seed_g, device=device)
        latent = noise
        mask1, mask2 = masks_like([noise], zero=True)
        latent = (1. - mask2[0]) * z[0] + mask2[0] * latent
        cond_context = [context[0]]
        null_context = context_null
    else:
        latent_shape = (48, latent_frames, height // cfg.vae_stride[1],
                        width // cfg.vae_stride[2])
        seq_len = (latent_shape[2] * latent_shape[3] //
                   (cfg.patch_size[1] * cfg.patch_size[2]) * latent_frames)
        seq_len = int(math.ceil(seq_len))
        noise = [
            torch.randn(
                *latent_shape, dtype=torch.float32, generator=seed_g,
                device=device)
        ]
        latents = noise
        mask1, mask2 = masks_like(noise, zero=False)
        cond_context = context
        null_context = context_null
    _log(f'Latent shape {latent_shape}, sequence length {seq_len}')

    scheduler, timesteps = _make_scheduler(
        cfg, sample_solver, sampling_steps, shift, device)

    # ------------------------------------------------------------------
    # 4) Denoising loop (DiT blocks streamed from CPU)
    # ------------------------------------------------------------------
    step_t0 = time.time()
    pbar = tqdm(timesteps, disable=not verbose, desc='Denoising')
    for step_idx, t in enumerate(pbar):
        if image is not None:
            latent_model_input = [latent.to(device)]
            timestep = torch.stack([t]).to(device)
            temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
            temp_ts = torch.cat([
                temp_ts,
                temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep
            ])
            timestep = temp_ts.unsqueeze(0)
            with torch.amp.autocast('cuda', dtype=cfg.param_dtype):
                noise_pred_cond = _dit_forward_swap(
                    model, latent_model_input, timestep,
                    context=cond_context, seq_len=seq_len, device=device)[0]
                noise_pred_uncond = _dit_forward_swap(
                    model, latent_model_input, timestep,
                    context=null_context, seq_len=seq_len, device=device)[0]
            noise_pred = noise_pred_uncond + guide_scale * (
                noise_pred_cond - noise_pred_uncond)
            temp_x0 = scheduler.step(
                noise_pred.unsqueeze(0), t, latent.unsqueeze(0),
                return_dict=False, generator=seed_g)[0]
            latent = temp_x0.squeeze(0)
            latent = (1. - mask2[0]) * z[0] + mask2[0] * latent
            x0 = [latent]
        else:
            latent_model_input = latents
            timestep = torch.stack([t])
            temp_ts = (mask2[0][0][:, ::2, ::2] * timestep).flatten()
            temp_ts = torch.cat([
                temp_ts,
                temp_ts.new_ones(seq_len - temp_ts.size(0)) * timestep
            ])
            timestep = temp_ts.unsqueeze(0)
            with torch.amp.autocast('cuda', dtype=cfg.param_dtype):
                noise_pred_cond = _dit_forward_swap(
                    model, latent_model_input, timestep,
                    context=cond_context, seq_len=seq_len, device=device)[0]
                noise_pred_uncond = _dit_forward_swap(
                    model, latent_model_input, timestep,
                    context=null_context, seq_len=seq_len, device=device)[0]
            noise_pred = noise_pred_uncond + guide_scale * (
                noise_pred_cond - noise_pred_uncond)
            temp_x0 = scheduler.step(
                noise_pred.unsqueeze(0), t, latents[0].unsqueeze(0),
                return_dict=False, generator=seed_g)[0]
            latents = [temp_x0.squeeze(0)]
            x0 = latents
        elapsed = time.time() - step_t0
        pbar.set_postfix_str(f'{elapsed:.0f}s elapsed')
        if verbose and (step_idx == 0 or step_idx == len(timesteps) - 1 or
                        (step_idx + 1) % 5 == 0):
            tqdm.write(
                f'[lowvram] step {step_idx + 1}/{len(timesteps)} | '
                f'{elapsed / (step_idx + 1):.1f}s/step | '
                f'elapsed {elapsed:.0f}s', file=sys.stdout)
    del model, scheduler, timesteps, noise
    _free_memory()
    _log(f'Denoising finished in {time.time() - step_t0:.1f}s; DiT freed')

    # ------------------------------------------------------------------
    # 5) VAE decode
    # ------------------------------------------------------------------
    t0 = time.time()
    vae_path = os.path.join(ckpt_dir, cfg.vae_checkpoint)
    if torch.device(vae_device).type == 'cuda':
        if vae is None:
            vae = _load_vae(vae_path, dtype=torch.bfloat16)
        _vae_to_gpu_bf16(vae, device)
        _log(f'Decoding {frame_num} frames with the bf16 VAE on {device}...')
        video = _vae_decode_gpu_bf16(vae, x0[0], device)
    else:
        # Fallback: original full-precision VAE decode on CPU (slow but uses
        # almost no VRAM).
        del vae
        vae = _load_vae(vae_path, dtype=torch.float32)
        _log(f'Decoding {frame_num} frames with the fp32 VAE on CPU...')
        with torch.no_grad():
            videos = vae.decode([x0[0].cpu()])
        video = videos[0].detach().float().cpu()
        del videos
    del vae, x0
    _free_memory()
    _log(f'VAE decode finished in {time.time() - t0:.1f}s; '
         f'video tensor {tuple(video.shape)}')

    if save_file is None:
        os.makedirs('outputs', exist_ok=True)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        tag = 'i2v' if image is not None else 't2v'
        save_file = os.path.join(
            'outputs', f'wan22_ti2v_5b_{tag}_{width}x{height}_{frame_num}f_{stamp}.mp4')
    save_dir = os.path.dirname(os.path.abspath(save_file))
    os.makedirs(save_dir, exist_ok=True)
    _log(f'Saving video to {save_file} ...')
    save_video(
        tensor=video[None],
        save_file=save_file,
        fps=cfg.sample_fps,
        nrow=1,
        normalize=True,
        value_range=(-1, 1),
    )
    if not os.path.exists(save_file):
        raise RuntimeError(f'Failed to write video file: {save_file}')
    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 3)
        _log(f'Peak GPU memory: allocated {peak_alloc:.2f} GB, reserved {peak_reserved:.2f} GB')
    _log(f'Done in {time.time() - total_t0:.1f}s total -> {save_file}')
    return video, save_file
