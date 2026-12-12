"""Load ImageSR transformer weights with the original Diffusers VAE and pipeline config."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from kandinsky_image_sr import KandinskyImageSRBakedTransformer3DModel, KandinskyImageSRPipeline

GGUF_ARCHITECTURE = "kandinsky-imagesr"
GGUF_CONFIG = f"{GGUF_ARCHITECTURE}.transformer_config"
CONVROT_GROUP_SIZES = (4, 16, 64, 256, 1024)


def gguf_config(config) -> str:
    return json.dumps({key: value for key, value in config.items() if not key.startswith("_")}, sort_keys=True)


def image_sr_linear_weights(transformer: KandinskyImageSRBakedTransformer3DModel) -> set[str]:
    return {
        f"{name}.weight"
        for name, module in transformer.named_modules()
        if isinstance(module, nn.Linear)
        and name.startswith("visual_transformer_blocks.")
        and not any(part in transformer._keep_in_fp32_modules for part in name.split("."))
    }


def _load_gguf_transformer(model: str, weights: Path, device: torch.device):
    import gguf
    from accelerate import init_empty_weights
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter

    cls = KandinskyImageSRBakedTransformer3DModel
    config = cls.load_config(model, subfolder="transformer")
    reader = gguf.GGUFReader(weights)
    architecture = reader.get_field("general.architecture")
    stored_config = reader.get_field(GGUF_CONFIG)
    if architecture is None or architecture.contents() != GGUF_ARCHITECTURE:
        raise ValueError(f"{weights} is not a Kandinsky ImageSR GGUF file")
    if stored_config is None or stored_config.contents() != gguf_config(config):
        raise ValueError("GGUF transformer config does not match the base ImageSR model")
    del reader

    # RoPE has non-persistent buffers that must be initialized from the config.
    with init_empty_weights(include_buffers=False):
        transformer = cls.from_config(config)
    expected = transformer.state_dict()
    tensors = load_gguf_checkpoint(str(weights), return_tensors=True)
    if tensors.keys() != expected.keys():
        raise ValueError("GGUF tensor names do not match the ImageSR transformer")

    for name, value in tensors.items():
        if isinstance(value, GGUFParameter):
            owner, _, attr = name.rpartition(".")
            original = transformer.get_submodule(owner)
            if attr != "weight" or not isinstance(original, nn.Linear) or value.quant_shape != expected[name].shape:
                raise ValueError(f"GGUF tensor {name!r} does not match a transformer linear layer")
            parent, _, child = owner.rpartition(".")
            replacement = GGUFLinear(
                original.in_features,
                original.out_features,
                bias=original.bias is not None,
                compute_dtype=torch.bfloat16,
                device="meta",
            )
            replacement.requires_grad_(False)
            replacement.weight = value.to(device)
            transformer.get_submodule(parent).set_submodule(child, replacement)
            tensors[name] = replacement.weight
        else:
            keep_fp32 = any(key in name.split(".") for key in cls._keep_in_fp32_modules)
            dtype = torch.float32 if keep_fp32 else torch.bfloat16
            tensors[name] = value.to(device=device, dtype=dtype)
    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.to(device=device).requires_grad_(False).eval()


class _ConvRotLinear(nn.Linear):
    """Keep the CUDA 12 fallback local to this layer in standalone inference."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        from comfy_kitchen import registry

        with registry.use_backend("eager"):
            return super().forward(input)


def _load_convrot_transformer(model: str, weights: Path, device: torch.device, dtype: torch.dtype = torch.bfloat16):
    from accelerate import init_empty_weights
    from safetensors import safe_open

    try:
        from comfy_kitchen import registry
        from comfy_kitchen.tensor import QuantizedTensor, TensorWiseINT8Layout
    except ImportError as error:
        message = "ImageSR INT8 ConvRot requires comfy-kitchen. Install kandinsky-image-sr[convrot]."
        raise ImportError(message) from error

    cls = KandinskyImageSRBakedTransformer3DModel
    with safe_open(weights, framework="pt", device="cpu") as state:
        raw_cfg = (state.metadata() or {}).get(GGUF_CONFIG)
    if raw_cfg:
        config = json.loads(raw_cfg)
    else:
        config = cls.load_config(model, subfolder="transformer")
    # Keep the nonpersistent RoPE buffers initialized, as with GGUF.
    with init_empty_weights(include_buffers=False):
        transformer = cls.from_config(config)
    expected = transformer.state_dict()
    quantizable = image_sr_linear_weights(transformer)
    cuda_version = torch.version.cuda
    # ComfyUI already disables the CUDA 13 kernels on PyTorch cu12x.
    use_reference = bool(cuda_version and int(cuda_version.split(".")[0]) < 13 and registry.is_available("cuda"))
    tensors = {}
    with safe_open(weights, framework="pt", device="cpu") as state:
        if (state.metadata() or {}).get(GGUF_CONFIG) != gguf_config(config):
            raise ValueError("INT8 ConvRot weights must contain the matching ImageSR transformer configuration")
        keys = set(state.keys())
        layers = {key.removesuffix(".comfy_quant") for key in keys if key.endswith(".comfy_quant")}
        extra = {f"{layer}.{suffix}" for layer in layers for suffix in ("comfy_quant", "weight_scale")}
        if not layers or keys != expected.keys() | extra or not {f"{p}.weight" for p in layers} <= quantizable:
            raise ValueError("INT8 ConvRot tensor names do not match the ImageSR transformer")
        for name, reference in expected.items():
            value = state.get_tensor(name)
            if value.shape != reference.shape:
                raise ValueError(f"Unexpected INT8 ConvRot tensor shape for {name}")
            layer = name.removesuffix(".weight")
            if name.endswith(".weight") and layer in layers:
                marker = state.get_tensor(f"{layer}.comfy_quant")
                if marker.dtype != torch.uint8 or marker.ndim != 1 or marker.numel() > 4096:
                    raise ValueError(f"Invalid INT8 ConvRot metadata for {name}")
                try:
                    quant = json.loads(bytes(marker.tolist()))
                except ValueError as error:
                    raise ValueError(f"Invalid INT8 ConvRot metadata for {name}") from error
                if not isinstance(quant, dict):
                    raise ValueError(f"Invalid INT8 ConvRot metadata for {name}")
                group = quant.get("convrot_groupsize", 256)
                scale = state.get_tensor(f"{layer}.weight_scale")
                if (
                    value.dtype != torch.int8
                    or quant.get("format") != "int8_tensorwise"
                    or quant.get("convrot") is not True
                    or type(group) is not int
                    or group not in CONVROT_GROUP_SIZES
                    or value.shape[1] % group
                    or scale.dtype != torch.float32
                    or scale.shape not in ((value.shape[0],), (value.shape[0], 1))
                    or not ((scale > 0) & torch.isfinite(scale)).all()
                ):
                    raise ValueError(f"Invalid INT8 ConvRot weight or scales for {name}")
                params = TensorWiseINT8Layout.Params(
                    scale=scale.reshape(-1, 1).to(device),
                    orig_dtype=dtype,
                    orig_shape=tuple(value.shape),
                    convrot=True,
                    convrot_groupsize=group,
                )
                weight = QuantizedTensor(value.to(device), "TensorWiseINT8Layout", params)
                tensors[name] = nn.Parameter(weight, requires_grad=False)
                if use_reference:
                    linear = transformer.get_submodule(layer)
                    transformer.set_submodule(
                        layer,
                        _ConvRotLinear(
                            linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta"
                        ),
                    )
            else:
                if not value.is_floating_point():
                    raise ValueError(f"Expected a floating-point ImageSR tensor for {name}")
                # In fp16 mode, cast per-block baked tables too so block math avoids fp32 roundtrips.
                parts = name.split(".")
                keep_fp32 = any(key in parts for key in cls._keep_in_fp32_modules) and not (
                    dtype == torch.float16 and "xattn_bias_table" in parts
                )
                tensors[name] = value.to(device=device, dtype=torch.float32 if keep_fp32 else dtype)

    transformer.load_state_dict(tensors, strict=True, assign=True)
    return transformer.to(device=device).requires_grad_(False).eval()


def load_quantized_pipeline(
    model: str,
    weights: str | Path,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    vae: torch.nn.Module | None = None,
) -> KandinskyImageSRPipeline:
    """Use a local GGUF, INT8 ConvRot Safetensors or TorchAO transformer with ImageSR."""
    device = torch.device(device)
    weights = Path(weights)
    if weights.is_file() and weights.suffix.lower() == ".gguf":
        transformer = _load_gguf_transformer(model, weights, device)
    elif weights.is_file() and weights.suffix.lower() == ".safetensors":
        transformer = _load_convrot_transformer(model, weights, device, dtype)
    elif weights.is_dir():
        if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
            raise ValueError("TorchAO FP8 ImageSR requires an NVIDIA GPU with compute capability 8.9 or newer")
        # Diffusers casts during reload. TorchAO needs the normal Tensor subclass
        # dispatch here, even if the caller wraps a whole workflow in inference mode.
        with torch.inference_mode(False), torch.no_grad():
            transformer = KandinskyImageSRBakedTransformer3DModel.from_pretrained(
                weights, dtype=torch.bfloat16, device_map={"": str(device)}, local_files_only=True
            )
        base_config = transformer.load_config(model, subfolder="transformer")
        actual = {key: transformer.config[key] for key in base_config if not key.startswith("_")}
        if gguf_config(base_config) != gguf_config(actual):
            raise ValueError("Quantized transformer config does not match the base ImageSR model")
    else:
        raise ValueError("weights must point to ImageSR GGUF, INT8 ConvRot Safetensors or a TorchAO directory")
    if vae is not None:
        pipeline = KandinskyImageSRPipeline(transformer=transformer, vae=vae)
    else:
        pipeline = KandinskyImageSRPipeline.from_pretrained(model, transformer=transformer, dtype=dtype)
    pipeline.vae.to(device)
    return pipeline
