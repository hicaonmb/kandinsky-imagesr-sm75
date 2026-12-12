"""ComfyUI nodes for Kandinsky ImageSR 2.0."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

import folder_paths
import torch
import torch.nn.functional as F
from comfy import model_management, model_patcher
from comfy_api.latest import ComfyExtension, io
from diffusers import __version__ as diffusers_version
from diffusers.models.attention_dispatch import attention_backend
from packaging.version import Version

from kandinsky_image_sr import KandinskyImageSRPipeline
from kandinsky_image_sr.attention import AttentionBackend, configure_attention

DEFAULT_MODEL = "kandinskylab/Kandinsky-ImageSR-2.0"
PREFERRED_DIT = "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors"
PREFERRED_VAE = "Kandinsky-ImageSR-2.0-vae.safetensors"
AUTO_VAE = "auto (from model)"
NONE_DIT = "none (use model default)"
ImageSRModel = io.Custom("KANDINSKY_IMAGESR_MODEL")

FLUX_VAE_CONFIG = {
    "act_fn": "silu",
    "block_out_channels": [128, 256, 512, 512],
    "down_block_types": ["DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D", "DownEncoderBlock2D"],
    "force_upcast": True,
    "in_channels": 3,
    "latent_channels": 16,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 1024,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "up_block_types": ["UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D", "UpDecoderBlock2D"],
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}


def _extra_model_roots() -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()
    for key in ("diffusion_models", "vae", "checkpoints"):
        for p in folder_paths.get_folder_paths(key):
            parent = Path(p).parent
            key_s = str(parent)
            if key_s not in seen and parent.is_dir():
                seen.add(key_s)
                roots.append(parent)
    return roots


def _default_model_bundle() -> str:
    for root in _extra_model_roots():
        for cand in (root / "Kandinsky-ImageSR-2.0", root / "diffusers" / "Kandinsky-ImageSR-2.0"):
            if cand.is_dir() and (cand / "model_index.json").is_file():
                return str(cand)
    return DEFAULT_MODEL


def _discover_dit_weights_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in folder_paths.get_filename_list("diffusion_models"):
        full = folder_paths.get_full_path("diffusion_models", name)
        if full and Path(full).suffix.lower() in (".safetensors", ".gguf"):
            mapping.setdefault(Path(full).name, full)
    mapping[NONE_DIT] = ""
    if PREFERRED_DIT in mapping:
        mapping = {PREFERRED_DIT: mapping[PREFERRED_DIT], **{k: v for k, v in mapping.items() if k != PREFERRED_DIT}}
    return mapping


def _discover_vae_files_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    for name in folder_paths.get_filename_list("vae"):
        full = folder_paths.get_full_path("vae", name)
        if full:
            mapping.setdefault(Path(full).name, full)
    mapping[AUTO_VAE] = ""
    if PREFERRED_VAE in mapping:
        mapping = {PREFERRED_VAE: mapping[PREFERRED_VAE], **{k: v for k, v in mapping.items() if k != PREFERRED_VAE}}
    return mapping


def _resolve_selection(value: str, mapping: dict[str, str], empty_marker: str) -> str:
    v = value.strip() if isinstance(value, str) else ""
    if not v or v == empty_marker:
        return ""
    if v in mapping:
        return mapping[v]
    p = Path(v)
    if p.is_file() or p.is_dir():
        return str(p)
    if p.name in mapping:
        return mapping[p.name]
    raise FileNotFoundError(f"Model file not found: {value}")


def _load_vae_override(vae_path: str, model_bundle: str, dtype: torch.dtype):
    import json
    from diffusers import AutoencoderKL
    from safetensors import safe_open
    from safetensors.torch import load_file

    vp = Path(vae_path)
    if not vp.is_file():
        raise FileNotFoundError(f"VAE file not found: {vae_path}")
    cfg_dir = Path(model_bundle) / "vae" if Path(model_bundle).is_dir() else None
    if vp.suffix.lower() == ".safetensors":
        with safe_open(vp, framework="pt", device="cpu") as f:
            sample_keys = set(list(f.keys())[:20])
        is_diffusers = any("up_blocks" in k or "down_blocks" in k or "mid_block" in k for k in sample_keys)
        if is_diffusers:
            cfg_file = vp.parent / "config.json"
            if not cfg_file.is_file() and cfg_dir is not None:
                cfg_file = cfg_dir / "config.json"
            if cfg_file.is_file():
                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                vae = AutoencoderKL.from_config({k: v for k, v in cfg.items() if not k.startswith("_")})
            else:
                vae = AutoencoderKL.from_config(FLUX_VAE_CONFIG)
            vae.load_state_dict(load_file(str(vp)), strict=True)
            return vae.to(dtype=dtype)
    from diffusers.models.single_file_utils import convert_ldm_vae_checkpoint

    sd = load_file(str(vp))
    vae = AutoencoderKL.from_config(FLUX_VAE_CONFIG)
    converted = convert_ldm_vae_checkpoint(sd, vae.config)
    vae.load_state_dict(converted, strict=True)
    return vae.to(dtype=dtype)
@dataclass(frozen=True)
class LoadedImageSR:
    pipeline: KandinskyImageSRPipeline
    patcher: model_patcher.ModelPatcher
    int8_vae: bool = False
    secondary_pipeline: KandinskyImageSRPipeline | None = None


def _build_pipeline(
    model: str,
    weights: str,
    vae_path: str,
    target_device: torch.device,
    dtype: torch.dtype,
    attention: str,
    compile_vae_decoder: bool,
    compile_vae_encoder: bool,
    compile_dit: bool,
) -> KandinskyImageSRPipeline:
    vae_override = None
    if vae_path and vae_path != AUTO_VAE:
        vae_dtype = torch.float16 if not torch.cuda.is_bf16_supported(including_emulation=False) else dtype
        vae_override = _load_vae_override(vae_path, model, vae_dtype)
    if weights:
        from kandinsky_image_sr.quantization import load_quantized_pipeline

        if Path(weights).is_dir() or target_device != model_management.get_torch_device():
            model_management.free_memory(12 << 30, target_device)
            pipe = load_quantized_pipeline(model, weights, target_device, dtype=dtype, vae=vae_override)
        else:
            pipe = load_quantized_pipeline(model, weights, "cpu", dtype=dtype, vae=vae_override)
    else:
        pipe = KandinskyImageSRPipeline.from_pretrained(model, dtype=dtype)
        if vae_override is not None:
            pipe.vae = vae_override.to(device=target_device)
        if target_device != model_management.get_torch_device():
            pipe.to(target_device)
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        # Pre-Ampere GPUs run bf16/fp32 VAE much slower; fp16 keeps tensor-core speed.
        pipe.vae.to(torch.float16)
    with attention_backend():
        configure_attention(pipe.transformer, AttentionBackend(attention), target_device)
    if compile_vae_decoder:
        pipe.compile_vae_decoder()
    if compile_vae_encoder:
        pipe.compile_vae_encoder()
    if compile_dit:
        import os
        import torch._inductor.config as inductor_config

        if "TORCHINDUCTOR_COMPILE_THREADS" not in os.environ:
            inductor_config.compile_threads = 1
        for block in pipe.transformer.visual_transformer_blocks:
            block.compile(dynamic=False, options={"triton.cudagraphs": False})
    return pipe


class LoadKandinskyImageSR(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        dit_choices = list(_discover_dit_weights_map().keys())
        vae_choices = list(_discover_vae_files_map().keys())
        return io.Schema(
            node_id="LoadKandinskyImageSR",
            display_name="Load Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                io.Combo.Input(
                    "transformer_weights",
                    options=dit_choices,
                    default=dit_choices[0],
                    tooltip="DiT transformer weights (INT8 ConvRot / GGUF / FP8, or none for base bundle)",
                ),
                io.Combo.Input(
                    "vae",
                    options=vae_choices,
                    default=vae_choices[0],
                    tooltip="VAE weights path (FLUX/ImageSR Diffusers safetensors or ae.safetensors)",
                ),
                io.Boolean.Input("compile_vae_decoder", default=False, tooltip="Compile the decoder on the first run"),
                io.Boolean.Input(
                    "compile_vae_encoder",
                    default=False,
                    optional=True,
                    tooltip="Compile the VAE encoder on the first run",
                ),
                io.Boolean.Input(
                    "compile_dit", default=False, optional=True, tooltip="Compile the repeated transformer blocks"
                ),
                io.Combo.Input(
                    "attention",
                    options=[backend.value for backend in AttentionBackend],
                    default=AttentionBackend.NATIVE.value,
                    optional=True,
                    tooltip="PyTorch SDPA by default. Select FlashAttention-3 on a supported Hopper GPU",
                ),
                io.Boolean.Input(
                    "int8_vae",
                    default=False,
                    optional=True,
                    tooltip="Use Turing INT8x32 IMMA Conv2d + chunked exact attention for the VAE (sm75+)",
                ),
                io.Combo.Input(
                    "gpu_mode",
                    options=["single", "dual"],
                    default="single",
                    optional=True,
                    tooltip="Use 1 GPU (single) or 2 GPUs (dual: frame-parallel for video, tile-parallel for 1 image). Auto-falls back to single if <2 CUDA GPUs are visible.",
                ),
            ],
            outputs=[ImageSRModel.Output("imagesr_model")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(
        cls,
        transformer_weights: str,
        vae: str,
        compile_vae_decoder: bool,
        compile_vae_encoder: bool = False,
        compile_dit: bool = False,
        attention: str = AttentionBackend.NATIVE.value,
        int8_vae: bool = False,
        gpu_mode: str = "single",
        model: str = "",
    ) -> io.NodeOutput:
        if Version(diffusers_version) < Version("0.41.0"):
            raise RuntimeError(
                f"Kandinsky ImageSR requires Diffusers 0.41.0 or newer (found {diffusers_version}). "
                "Update Diffusers in ComfyUI's Python environment, then restart ComfyUI."
            )
        device = model_management.get_torch_device()
        if device.type != "cuda":
            raise ValueError("Kandinsky ImageSR currently requires a CUDA device.")
        # Pre-Ampere GPUs have no native bfloat16; fp16 uses tensor cores and is faster there.
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        model = model.strip() if isinstance(model, str) and model.strip() else _default_model_bundle()
        weights = _resolve_selection(transformer_weights, _discover_dit_weights_map(), NONE_DIT)
        vae_path = _resolve_selection(vae, _discover_vae_files_map(), AUTO_VAE)
        pipe = _build_pipeline(
            model, weights, vae_path, device, dtype, attention, compile_vae_decoder, compile_vae_encoder, compile_dit
        )
        if int8_vae:
            # Pre-compile the Turing INT8x32 extension now; actual calibration happens lazily
            # in KandinskyImageSRUpscale on the first input tile.
            from kandinsky_image_sr.turing_int8_conv2d import load_turing_int8_conv2d

            load_turing_int8_conv2d()
        module = torch.nn.ModuleDict({"transformer": pipe.transformer, "vae": pipe.vae})
        patcher = model_patcher.ModelPatcher(module, load_device=device, offload_device=torch.device("cpu"))

        secondary_pipe = None
        if gpu_mode == "dual" and torch.cuda.device_count() >= 2:
            primary_idx = 0 if device.index is None else device.index
            sec_idx = next((i for i in range(torch.cuda.device_count()) if i != primary_idx), None)
            if sec_idx is not None:
                sec_device = torch.device(f"cuda:{sec_idx}")
                secondary_pipe = _build_pipeline(
                    model, weights, vae_path, sec_device, dtype, attention, compile_vae_decoder, compile_vae_encoder, compile_dit
                )

        return io.NodeOutput(
            LoadedImageSR(
                pipe,
                patcher,
                int8_vae=int8_vae,
                secondary_pipeline=secondary_pipe,
            )
        )


class KandinskyImageSRUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="KandinskyImageSRUpscale",
            display_name="Upscale with Kandinsky ImageSR 2.0",
            category="Kandinsky/ImageSR",
            inputs=[
                ImageSRModel.Input("imagesr_model"),
                io.Image.Input("image"),
                io.Combo.Input("scale", options=["x1", "x2", "x4"], default="x4"),
                io.Int.Input("creativity", default=4, min=0, max=8),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    @torch.inference_mode(False)
    @torch.no_grad()
    def execute(cls, imagesr_model: LoadedImageSR, image: torch.Tensor, scale: str, creativity: int) -> io.NodeOutput:
        factor = {"x1": 1, "x2": 2, "x4": 4}[scale]
        if factor not in imagesr_model.pipeline.upscale_factors:
            raise ValueError(f"Choose a model bundle that supports {scale}.")
        _, height, width, _ = image.shape
        output_pixels = height * width * factor**2
        # Reserve room for the tile activations and full-resolution blend buffers.
        memory_required = (4 << 30) + 32 * output_pixels
        model_management.load_models_gpu([imagesr_model.patcher], memory_required=memory_required, force_full_load=True)

        if imagesr_model.int8_vae:
            from kandinsky_image_sr.turing_int8_conv2d import calibrate_and_convert_vae_fused

            raw_samples = []
            step = max(1, image.shape[0] // 4)
            for idx in range(0, image.shape[0], step):
                frame = image[idx].movedim(-1, 0).unsqueeze(0).to(dtype=torch.float32)
                tile = F.interpolate(frame, size=(1024, 1024), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                raw_samples.append((tile * 2.0 - 1.0).to(dtype=torch.float16))
                if len(raw_samples) >= 4:
                    break

            for pipe in (imagesr_model.pipeline, imagesr_model.secondary_pipeline):
                if pipe is None or getattr(pipe.vae, "_turing_int8_converted", False):
                    continue
                dev = next(pipe.vae.parameters()).device
                if dev.type != "cuda":
                    dev = model_management.get_torch_device()
                pipe.vae.to(device=dev, dtype=torch.float16)
                dev_samples = [s.to(device=dev) for s in raw_samples]
                calibrate_and_convert_vae_fused(pipe.vae, dev_samples, min_channels=128, fast_attention=True)
                pipe.vae._turing_int8_converted = True

        intermediate = model_management.intermediate_device()
        frames = list(image.unbind(0))
        sec_pipe = imagesr_model.secondary_pipeline

        if sec_pipe is None:
            results = []
            for item in frames:
                model_management.throw_exception_if_processing_interrupted()
                result = imagesr_model.pipeline(
                    item.movedim(-1, 0), upscale_factor=factor, creativity=creativity, output_type="pt"
                )
                results.append(result.images.movedim(1, -1).to(intermediate))
        elif len(frames) == 1:
            # Single image: use tile-level secondary_pipeline parallelism across the 2 GPUs.
            model_management.throw_exception_if_processing_interrupted()
            result = imagesr_model.pipeline(
                frames[0].movedim(-1, 0),
                upscale_factor=factor,
                creativity=creativity,
                secondary_pipeline=sec_pipe,
                output_type="pt",
            )
            results = [result.images.movedim(1, -1).to(intermediate)]
        else:
            # Video / multi-frame batch: dynamic frame-level queue across both GPUs (~2x speedup).
            results = [None] * len(frames)
            next_idx = 0
            lock = threading.Lock()

            def _run_worker(worker_pipe: KandinskyImageSRPipeline) -> None:
                nonlocal next_idx
                dev = next(worker_pipe.vae.parameters()).device
                with torch.cuda.device(dev), torch.inference_mode(False), torch.no_grad():
                    while True:
                        model_management.throw_exception_if_processing_interrupted()
                        with lock:
                            if next_idx >= len(frames):
                                return
                            idx = next_idx
                            next_idx += 1
                        out = worker_pipe(
                            frames[idx].movedim(-1, 0),
                            upscale_factor=factor,
                            creativity=creativity,
                            output_type="pt",
                        )
                        results[idx] = out.images.movedim(1, -1).to(intermediate)

            with ThreadPoolExecutor(max_workers=2) as pool:
                f0 = pool.submit(_run_worker, imagesr_model.pipeline)
                f1 = pool.submit(_run_worker, sec_pipe)
                f0.result()
                f1.result()

        output = results[0] if len(results) == 1 else torch.cat(results, dim=0)
        return io.NodeOutput(output)


class KandinskyImageSRExtension(ComfyExtension):
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [LoadKandinskyImageSR, KandinskyImageSRUpscale]


async def comfy_entrypoint() -> ComfyExtension:
    return KandinskyImageSRExtension()
