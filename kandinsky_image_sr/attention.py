"""Attention backend selection with a FlashAttention-2 fallback to PyTorch SDPA."""

from __future__ import annotations

from enum import Enum
from typing import Protocol

import torch


class AttentionBackend(str, Enum):
    """Attention backends the pipeline can run on.

    `AUTO` uses FlashAttention-2 when the `flash-attn` package is usable on a CUDA device
    and PyTorch SDPA otherwise.
    """

    AUTO = "auto"
    CK_INT8 = "ck_int8"
    FLASH = "flash"
    FLASH3 = "flash3"
    NATIVE = "native"


class _CKInt8AttnProcessor:
    """Kandinsky 5 attention processor backed by comfy-kitchen INT8 attention."""

    def __init__(self) -> None:
        from comfy_kitchen.sage_attention import int8_attention

        self._int8_attention = int8_attention

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, rotary_emb=None, sparse_params=None):
        query = attn.to_query(hidden_states)
        context = hidden_states if encoder_hidden_states is None else encoder_hidden_states
        key = attn.to_key(context)
        value = attn.to_value(context)

        q_shape, kv_shape = query.shape[:-1], key.shape[:-1]
        query = query.reshape(*q_shape, attn.num_heads, -1)
        key = key.reshape(*kv_shape, attn.num_heads, -1)
        value = value.reshape(*kv_shape, attn.num_heads, -1)

        if query.dtype == torch.float16:
            query = attn.query_norm(query)
            key = attn.key_norm(key)
            if rotary_emb is not None:
                rope = rotary_emb.to(value.dtype)
                query = (rope * query.reshape(*query.shape[:-1], -1, 1, 2).to(value.dtype)).sum(dim=-1).reshape(*query.shape)
                key = (rope * key.reshape(*key.shape[:-1], -1, 1, 2).to(value.dtype)).sum(dim=-1).reshape(*key.shape)
            query = query.to(value.dtype)
            key = key.to(value.dtype)
        else:
            query = attn.query_norm(query.float()).type_as(query)
            key = attn.key_norm(key.float()).type_as(key)
            if rotary_emb is not None:
                def apply_rotary(x, rope):
                    x_ = x.reshape(*x.shape[:-1], -1, 1, 2).to(torch.float32)
                    return (rope * x_).sum(dim=-1).reshape(*x.shape).to(x.dtype)

                query = apply_rotary(query, rotary_emb)
                key = apply_rotary(key, rotary_emb)

        if sparse_params is not None:
            raise ValueError("ck_int8 attention does not support sparse_params")

        out = self._int8_attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
        out = out.transpose(1, 2).flatten(-2, -1)
        return attn.out_layer(out)


def _configure_ck_int8(transformer: AttentionConfigurable, device: torch.device) -> AttentionBackend:
    if device.type != "cuda":
        raise ValueError(f"ck_int8 attention requires a CUDA device, got {device}")
    from comfy_kitchen.sage_attention import is_available

    if not is_available(device):
        raise RuntimeError(f"comfy-kitchen INT8 attention is not available on {device}")
    processor = _CKInt8AttnProcessor()
    for module in transformer.modules():
        if hasattr(module, "set_processor") and hasattr(module, "to_query"):
            module.set_processor(processor)
    return AttentionBackend.CK_INT8


class AttentionConfigurable(Protocol):
    """Any Diffusers model exposing `set_attention_backend`."""

    def set_attention_backend(self, backend: str) -> None: ...


def configure_attention(
    transformer: AttentionConfigurable, backend: AttentionBackend, device: torch.device
) -> AttentionBackend:
    """Switch the transformer to an attention backend.

    Args:
        transformer: Model whose attention backend is switched, e.g. `pipe.transformer`.
        backend: Requested backend. `AUTO` falls back to `NATIVE` when FlashAttention-2 is unavailable.
        device: Device the transformer runs on. FlashAttention backends need CUDA.

    Returns:
        The backend actually in use.

    Raises:
        ValueError: If a FlashAttention backend is requested on a non-CUDA device.
        RuntimeError: If Diffusers cannot load the requested backend.
    """
    if backend is AttentionBackend.FLASH and device.type != "cuda":
        raise ValueError(f"FlashAttention-2 requires a CUDA device, got {device}")
    if backend is AttentionBackend.CK_INT8:
        return _configure_ck_int8(transformer, device)
    if backend is AttentionBackend.FLASH3:
        if device.type != "cuda":
            raise ValueError(f"FlashAttention-3 requires a CUDA device, got {device}")
        transformer.set_attention_backend("_flash_3_hub")
        return backend
    if backend is AttentionBackend.AUTO:
        return try_flash_or_native(transformer, device)
    transformer.set_attention_backend(backend.value)
    return backend


def try_flash_or_native(transformer: AttentionConfigurable, device: torch.device) -> AttentionBackend:
    """Use FlashAttention-2 when it is usable on `device`, PyTorch SDPA otherwise."""
    if device.type == "cuda":
        try:
            transformer.set_attention_backend(AttentionBackend.FLASH.value)
        except RuntimeError:
            pass
        else:
            return AttentionBackend.FLASH
    transformer.set_attention_backend(AttentionBackend.NATIVE.value)
    return AttentionBackend.NATIVE
