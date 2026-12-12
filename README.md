# Kandinsky ImageSR 2.0 — Custom Optimized Build (NVIDIA Turing / RTX 2080 Ti)

This fork of the official `kandinsky-imagesr` ComfyUI node pack is tuned for a
2× NVIDIA RTX 2080 Ti 22 GB (sm75, Turing) box: no native bfloat16, no FP8, no
FlashAttention-3. Everything below was measured on that hardware with the
8.1 s test clip (720×1280 → 1440×2560, ×2, 243 frames
@ 30 fps). The upstream documentation is kept unchanged below this section.

---

## 1. Optimizations (final version)

### 1.1 DiT (transformer)

| # | Optimization | File(s) | Measured effect |
|---|---|---|---|
| 1 | Removed the hard "native bfloat16 required" gate; compute dtype auto-selects **fp16** on pre-Ampere GPUs | `_node.py` | Runs at all on Turing (was: hard error) |
| 2 | **Pure-fp16 baked-block path**: skips the per-block `.float()` / `.type_as()` round-trips; `xattn_bias_table` and baked modulation tables stay fp16 | `baked_transformer.py`, `quantization.py` | 748.7 → 679.9 ms/tile (eager) |
| 3 | **`ck_int8` attention backend**: comfy-kitchen INT8 QK/PV attention (`int8_attention`) wired into a custom `Kandinsky5AttnProcessor` | `attention.py` | 6.39 → 1.86 ms/layer |
| 4 | **Per-block `torch.compile`** (`dynamic=False`, cudagraphs off); node forces `inductor.compile_threads = 1` when `TORCHINDUCTOR_COMPILE_THREADS` is unset (fixes the Triton "0 active drivers" multi-process bug) | `_node.py` | 679.9 → 494.6 ms/tile |
| 5 | Per-frame results moved to the CPU intermediate device inside the Upscale node (long videos no longer accumulate ~11 GB of fp32 frames on the GPU) | `_node.py` | Prevents OOM on 243-frame batches |

### 1.2 VAE — Turing INT8x32 IMMA (`turing_int8_conv2d.cu` / `.py`)

| # | Optimization | Measured effect (1024² tile, enc+dec) |
|---|---|---|
| 6 | cuDNN **`NCHW_VECT_C` INT8x32 IMMA** `Conv2d` kernels (the only INT8 conv path that hits Tensor cores on sm75); per-device cuDNN handle / workspace / plan cache (safe for dual-GPU) | — |
| 7 | Fused **GroupNorm + SiLU + pack** (NCHW fp16 → INT8x32) and fused **GroupNorm + SiLU** directly on INT8x32; fused **residual add + unpack** (single- and dual-branch) | kills ~53 ms/tile of standalone norm/SiLU/pack kernels |
| 8 | **`TuringInt8ResnetBlock2D`**: INT8x32-native ResNet forward (conv1 → fused GN+SiLU → conv2 → fused add), no pack/unpack between layers | 339 → 289 ms/tile |
| 9 | **Chunked exact FP16 TensorCore attention** for the VAE `mid_block` (head_dim 512 > the 256 cap of `ck_int8`; `cublasGemmEx` with FP32 accumulate/output to avoid fp16 score overflow at seq 16384) | 32.3 → ~10 ms per attention block |
| 10 | First-run **calibration** from up to 4 input frames; sensitive encoder blocks (`encoder.down_blocks.3`, `encoder.mid_block`) stay fp16 by default (recovers ≈ +9.5 dB) | 289 → **216.4 ms/tile (2.24× vs fp16 eager)** |
| 11 | VAE defaults to **fp16** (not fp32) on pre-Ampere GPUs | — |

### 1.3 System / node

| # | Feature | File |
|---|---|---|
| 12 | **Dual-GPU mode** (`gpu_mode = single/dual`): multi-frame batches run a dynamic frame-level work queue across both GPUs (≈2×); a single image uses the pipeline's tile-level `secondary_pipeline`; auto-falls back to single when <2 CUDA GPUs are visible | `_node.py` |
| 13 | UI: `transformer_weights` and `vae` are **filename-only dropdowns** (auto-scanned from `models/diffusion_models` and `models/vae`); the `model` path input was removed; `compile_vae_decoder` sits directly under `vae` | `_node.py` |
| 14 | **Fully offline standalone loading**: the DiT config is read from the safetensors' embedded metadata; the FLUX VAE config is built in; **no `config.json` / `model_index.json` required** | `_node.py`, `quantization.py` |

---

## 2. Speed test results (RTX 2080 Ti 22 GB, sm75)

### 2.1 Per-frame, single GPU (same clip, ×2)

| Configuration | s/frame |
|---|---:|
| Baseline `bf16` DiT + `fp32` VAE (standalone measurement) | 22.4 |
| fp16 DiT + fp16 VAE, native SDPA | 8.9 |
| + `ck_int8` attention | 8.0 |
| + pure-fp16 blocks | 7.5 |
| + DiT `torch.compile` | **6.4** |
| + INT8x32 IMMA VAE (derived from tile benchmarks: 2.97 DiT + 1.30 VAE) | ≈4.3 |

### 2.2 Full 243-frame video, wall clock

| Configuration | Wall time | Output |
|---|---:|---|
| Baseline bf16, 1 GPU (extrapolated) | ≈90.7 min | — |
| fp16 VAE + `ck_int8` + DiT compile, 2 GPUs (2 processes) | 13.5 min (809 s) | `output/Kandinsky-ImageSR/<clip>_2x_ckint8.mp4` |
| **Final: INT8x32 VAE + `ck_int8` + DiT compile, 2 GPUs (in-node frame-parallel)** | **10.2 min (610 s**, incl. model load, DiT compile, VAE calibration and mp4 encode) | `output/Kandinsky-ImageSR/<clip>_2x_v5_int8vae.mp4` |

Per-GPU steady state in the final run: 4.61 s/frame (GPU A) / 4.90 s/frame (GPU B)
→ ≈2.5 s/frame effective wall throughput; **≈9× faster than the bf16 baseline**.

### 2.3 Component micro-benchmarks (1024² tile)

| Component | Config | Time |
|---|---|---:|
| DiT forward | fp16 eager / fp16+ck_int8 / +compile | 679.9 / 679.9− / **494.6 ms** |
| DiT attention per layer | fp16 SDPA vs ck_int8 | 6.39 vs **1.86 ms** |
| VAE enc+dec | fp16 eager | 482.5 ms |
| VAE enc+dec | fp16 + torch.compile | 467.9 ms |
| VAE enc+dec | INT8x32 layer-wise | 339.0 ms |
| VAE enc+dec | INT8x32 fused ResNet (v3) | 289.1 ms |
| VAE enc+dec | **INT8x32 fused + fast attn (v5, final)** | **216.4 ms** |

### 2.4 Quality notes

- INT8x32 VAE vs fp16 VAE, VAE-only: **PSNR ≈ 41.3 dB**, no NaN.
- End-to-end full-res frames vs the fp16-VAE run: ≈30.7 dB (the DiT amplifies
  encoder quantization error); keeping `encoder.down_blocks.3` + `encoder.mid_block`
  in fp16 recovers ≈ +9.5 dB (41.35 dB). Judged visually acceptable.
- `compile_vae_encoder` was tested and rejected: ~5 ms/tile gain, first-run
  compile cost, and possible fine-detail changes.

---

## 3. Node parameters

### `Load Kandinsky ImageSR 2.0` (`LoadKandinskyImageSR`)

| Parameter | Type / default | Notes |
|---|---|---|
| `transformer_weights` | combo, `Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors` | DiT weights, filename-only dropdown; scans `models/diffusion_models` (+ `unet/`, `diffusers/`). `none (use model default)` loads the bundled BF16 transformer (needs HF). |
| `vae` | combo, `Kandinsky-ImageSR-2.0-vae.safetensors` | VAE weights, filename-only dropdown; scans `models/vae`. Accepts Diffusers-format safetensors **and** single-file LDM VAEs (e.g. `ae.safetensors`). `auto (from model)` uses the base repo's VAE (needs HF/network). |
| `compile_vae_decoder` | bool, `False` | `torch.compile` on `vae.decoder` at first run. Only useful when `int8_vae = False`; **keep False with `int8_vae = True`** (the INT8 path is already faster and compile adds no gain). |
| `compile_vae_encoder` | bool, `False` | Marginal (~5 ms/tile); can change fine detail. Keep False. |
| `compile_dit` | bool, `False` (recommend **True**) | Compiles the 50 DiT blocks (≈1.37× on the DiT). Pays a one-time compile on the first run. |
| `attention` | combo `native/auto/flash/flash3/ck_int8`, `native` (recommend **`ck_int8`** on Turing) | `ck_int8` = comfy-kitchen INT8 attention; `flash3` needs Hopper. |
| `int8_vae` | bool, `False` (recommend **True** on Turing) | Enables the INT8x32 IMMA VAE + fast exact mid-block attention. Calibrates from ≤4 input frames on first run; skips the sensitive encoder blocks by default. |
| `gpu_mode` | combo `single/dual`, `single` | `dual` builds a second pipeline on the 2nd visible GPU: frame-parallel queue for video batches, tile-level for single images. Auto-falls back to `single`. |

### `Upscale with Kandinsky ImageSR 2.0` (`KandinskyImageSRUpscale`)

| Parameter | Type / default | Notes |
|---|---|---|
| `scale` | combo `x1/x2/x4`, `x4` | Use `x2` for 720p → 1440p. |
| `creativity` | int 0–8, `4` | Model-default enhancement level. |

**Recommended preset** (matches the bundled example workflow
`example_workflows/Kandinsky ImageSR 2.0 - INT8 ConvRot.json`):
`transformer_weights = Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors`,
`vae = Kandinsky-ImageSR-2.0-vae.safetensors`, `compile_vae_decoder = False`,
`compile_vae_encoder = False`, `compile_dit = True`, `attention = ck_int8`,
`int8_vae = True`, `gpu_mode = dual` (2-GPU launch) — or `single` on a 1-GPU launch.

---

## 4. Model file locations

Only two files are needed; **no `config.json` / `model_index.json` anywhere**
(`<ComfyUI>` = your ComfyUI install root):

| Model | Path | Size |
|---|---|---:|
| DiT (INT8 ConvRot) | `<ComfyUI>/models/diffusion_models/Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors` | 3.8 GB |
| VAE (FLUX / ImageSR) | `<ComfyUI>/models/vae/Kandinsky-ImageSR-2.0-vae.safetensors` | 160 MB |

---

## 5. Download addresses

| Model | Source | Mirror (CN) |
|---|---|---|
| DiT INT8 ConvRot | https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot (file `Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors`) | https://hf-mirror.com/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot |
| VAE | https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0 → `vae/diffusion_pytorch_model.safetensors` (identical to the FLUX.1-schnell VAE) | https://hf-mirror.com/kandinskylab/Kandinsky-ImageSR-2.0 |

DiT SHA256: `0235bdb16fa3c6c1169975b247f70f52127ceecae76b58399955a2172ddaf084`.
After downloading the VAE, rename `diffusion_pytorch_model.safetensors` →
`Kandinsky-ImageSR-2.0-vae.safetensors` and place both files as in §4.

---

## 6. Launching ComfyUI with dual GPUs

Foreground (logs to the terminal, `Ctrl+C` to stop):

```bash
cd <ComfyUI>
CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python main.py \
  --cache-none --enable-manager --use-ck-attention --fast-disk \
  --disable-comfy-compiler --port 8190
```

Notes:
- `<ComfyUI>` is your ComfyUI install root; adjust `CUDA_VISIBLE_DEVICES` to the
  GPUs you want to use (e.g. `2,3`).
- With a 1-GPU launch (`CUDA_VISIBLE_DEVICES=2`) the node still runs and
  `gpu_mode = dual` automatically falls back to single.
- `TORCHINDUCTOR_COMPILE_THREADS=1` and `HF_ENDPOINT` no longer need to be set
  in the launch environment: the node forces `inductor.compile_threads = 1`
  itself, and all models load from the local paths in §4 (offline).
- After editing node code, restart ComfyUI (custom nodes are imported at startup).

---
# Kandinsky ImageSR 2.0 for ComfyUI

Enhance images at their original resolution (1x) or upscale by 2x or 4x with
creativity levels 0 through 8. The workflow uses ComfyUI's `IMAGE` type for
input and output. ComfyUI manages GPU residency for the ImageSR transformer and VAE.

For video upscaling, see **Kandinsky 6.0 Video Super-Resolution**.
[Demo](https://huggingface.co/spaces/kandinskylab/Kandinsky-6.0-VSR-Demo) · [Model](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) · [GitHub](https://github.com/kandinskylab/kandinsky-video-sr)

## Install

The node requires a CUDA GPU with native bfloat16 support.

### ComfyUI Manager

In ComfyUI Manager, search for **Kandinsky ImageSR 2.0** (`kandinsky-imagesr`) and install it.
[Package on Comfy Registry](https://registry.comfy.org/nodes/kandinsky-imagesr).

Or install it with Comfy CLI.

```bash
comfy node registry-install kandinsky-imagesr
```

If the loader reports an older Diffusers version, run
`python -m pip install "diffusers>=0.41.0"` with ComfyUI's Python, then restart ComfyUI.

### Install from source

Run these commands from the ImageSR repository root using ComfyUI's Python.

```bash
python -m pip install -e .
cp -r comfyui /path/to/ComfyUI/custom_nodes/kandinsky-imagesr
```

## Run the example workflow

Restart ComfyUI after installation. Open [Kandinsky ImageSR 2.0](example_workflows/Kandinsky%20ImageSR%202.0.json)
and select an input in **Load Image**. Choose the scale and creativity in
**Upscale with Kandinsky ImageSR 2.0**. Level 4 is the model default and
uses a timestep of 0.05 at ×1.

## Models

**Load Kandinsky ImageSR 2.0** accepts the published Hugging Face model ID or an
absolute path to a local Diffusers bundle containing `model_index.json`. The
first run downloads the model when using a Hub ID. For local weights, enter the
local directory in the loader.

The published model ID supports all three scales. To pin the model for local use,
download the [BF16 bundle with baked modulation](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0/tree/44f95143faaac940723baba66e82ad01e8f0cba7)
and enter its local path in **model**. Use the same Python environment as ComfyUI.

```bash
hf download kandinskylab/Kandinsky-ImageSR-2.0 \
  --revision 44f95143faaac940723baba66e82ad01e8f0cba7 \
  --include model_index.json --include 'transformer/*' --include 'vae/*' \
  --local-dir ./imagesr-bf16
```

For the separately released GGUF, download the `Q8_0.gguf` file from
[Kandinsky ImageSR 2.0 GGUF](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-GGUF).
Set **model** to that repo ID and **transformer_weights** to the downloaded
file. The GGUF repository supplies the matching VAE and configuration.

For repeated work on a CUDA GPU, enable **compile_vae_decoder** to compile the
VAE decoder on the first image and reuse it on later executions. Add
**compile_dit** to compile the repeated transformer blocks. The optional
**compile_vae_encoder** gives higher throughput and can change fine detail.
Use **attention** to select the backend. **native** uses PyTorch SDPA.
**flash3** requires the `flash3` extra and a supported Hopper GPU.

The optional **transformer_weights** field accepts a local ImageSR GGUF file,
an INT8 ConvRot Safetensors file, or a TorchAO FP8 transformer directory. The Registry package includes the GGUF
loader. For a source install, use `pip install -e '.[gguf]'` for GGUF or
`pip install -e '.[fp8]'` for FP8. Keep the same base model in
the **model** field to supply the VAE and the pipeline settings.
Use the matching BF16 modulation bundle with weights exported from it.

### INT8 ConvRot

Update **Kandinsky ImageSR 2.0** to version **0.1.1** or newer in ComfyUI
Manager. Download the [INT8 ConvRot weights](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-INT8-ConvRot) and open the
[ConvRot workflow](example_workflows/Kandinsky%20ImageSR%202.0%20-%20INT8%20ConvRot.json).
In the loader, keep `kandinskylab/Kandinsky-ImageSR-2.0` in **model** and set
**transformer_weights** to the local Safetensors file. Choose ×1, ×2 or ×4
and a Creativity level from 0 to 8.

The Registry package includes Comfy Kitchen 0.2.42 or newer as a dependency.
For a source install, install the `convrot` extra with ComfyUI's Python.

```bash
python -m pip install -e '.[convrot]'
```

## H100 inference time

The standalone pipeline benchmark uses a 1024 × 1024 input, 25% overlap,
compiled DiT and VAE decoder, and FlashAttention-3. It used `t = 0.025` at ×1
and Creativity 4 at ×2 and ×4. Values are medians of three warmed runs
before PNG export.

| Weights | ×1 | ×2 | ×4 | ×4 peak PyTorch VRAM |
|---|---:|---:|---:|---:|
| BF16 with baked modulation | 0.172 s | 1.46 s | 4.04 s | 9.35 GiB |
| GGUF Q8_0 | 0.178 s | 1.52 s | 4.25 s | 5.92 GiB |

For ×4 from 2K to 8K, the paired standalone BF16 run took 19.56 s on one
H100 and 11.88 s on two H100s.
See the [full benchmark and compilation settings](https://github.com/kandinskylab/kandinsky-image-sr/blob/main/docs/optimizations.md#native-resolution-release).

## Publish to Comfy Registry

Create or select your team publisher at [Comfy Registry](https://registry.comfy.org)
and generate a publishing API key for that publisher. The package ID is
`kandinsky-imagesr`. Update the version in `comfyui/pyproject.toml` for every
subsequent release.

From this checkout, use Python 3.11 or newer to stage the standalone package.
The output directory includes the matching ImageSR runtime and the example
workflow.

```bash
python comfyui/prepare_registry.py /path/to/kandinsky-imagesr --publisher YOUR_PUBLISHER_ID
cd /path/to/kandinsky-imagesr
git init
git add .
git commit -m "Prepare Kandinsky ImageSR for Comfy Registry"
python -m pip install comfy-cli
comfy node publish
```

Paste the API key at the CLI prompt. See the
[official publishing guide](https://docs.comfy.org/registry/publishing).
