# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Numerical tests for the HIF8_ATTN diffusion backend on Ascend NPU."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends import hif8_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.hif8_attn import Hif8AttnImpl
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.npu.attention import hif8_quant_fa

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A5"}, num_cards=1)]

requires_npu = pytest.mark.skipif(
    not current_omni_platform.is_npu(), reason="HiFloat8 attention requires Ascend NPU"
)

_HEADS = 4
_HEAD_DIM = 128
_SCALE = _HEAD_DIM**-0.5


def _device() -> torch.device:
    return torch.device(current_omni_platform.device_type)


def _reference(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Dense non-causal attention in fp32: ``softmax(q k^T scale) v`` over BSND."""
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), key.float()) * scale
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("bhqk,bkhd->bqhd", probs, value.float())


def _max_relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out - ref).abs().max() / ref.abs().max()).item()


@requires_npu
@pytest.mark.parametrize("magnitude", [1.0, 2.0])
def test_constant_value_keeps_its_magnitude(magnitude):
    """A constant V must come back as that constant, not as a rescaled copy.

    Every softmax row sums to one, so the reference output equals V for any
    Q/K. An encoding path that drops the dequantization scale returns the same
    bytes for V=1 and V=2 and fails here.
    """
    torch.manual_seed(0)
    device = _device()
    query = torch.randn(1, 64, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    key = torch.randn(1, 64, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    value = torch.full((1, 64, _HEADS, _HEAD_DIM), magnitude, dtype=torch.bfloat16, device=device)

    out = hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=_SCALE).float().cpu()

    torch.testing.assert_close(out, torch.full_like(out, magnitude), rtol=2e-2, atol=2e-2)


@requires_npu
def test_matches_bf16_reference():
    torch.manual_seed(0)
    device = _device()
    query = torch.randn(1, 256, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    key = torch.randn(1, 256, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    value = torch.randn(1, 256, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)

    out = hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=_SCALE).float().cpu()
    ref = _reference(query.cpu(), key.cpu(), value.cpu(), _SCALE)

    # Cosine similarity is dominated by the mean and hides softmax distortion.
    # On random inputs a correct encode measures cos ~0.9985 and a largest error
    # of about 9% of the output scale; dropping a dequantization scale moves
    # that error past 100%.
    assert torch.nn.functional.cosine_similarity(out.flatten(), ref.flatten(), dim=0) >= 0.99
    assert _max_relative_error(out, ref) <= 0.15


@requires_npu
def test_h3_packed_call_uses_hifloat8_and_backfills_padding():
    hif8_attn._FALLBACK_LOGGED.clear()
    torch.manual_seed(0)
    device = _device()
    used, total = 192, 256
    impl = Hif8AttnImpl(
        num_heads=_HEADS,
        head_size=_HEAD_DIM,
        softmax_scale=_SCALE,
        causal=False,
        num_kv_heads=_HEADS,
    )
    query = torch.randn(1, total, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    key = torch.randn(1, total, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    value = torch.randn(1, total, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=device)
    cu = torch.tensor([0, used, total], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        attn_mask=None,
        packed_padding=PackedPaddingMetadata(
            q_length=used, kv_length=used, cu_seqlens_q=cu[:2], cu_seqlens_k=cu[:2]
        ),
        extra={
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
            "valid_kv_length": used,
            "npu_attn_varlen": True,
        },
    )

    out = impl.forward_npu(query, key, value, metadata)

    assert hif8_attn._FALLBACK_LOGGED == set()
    assert out.shape == query.shape
    assert torch.equal(out[:, used:], torch.zeros_like(out[:, used:]))
    ref = _reference(query[:, :used].cpu(), key[:, :used].cpu(), value[:, :used].cpu(), _SCALE)
    assert _max_relative_error(out[:, :used].float().cpu(), ref) <= 0.15


@requires_npu
def test_call_survives_after_mindiesd_vendor_library_loads():
    """The production failure mode, on hardware.

    MindIE-SD's vendor op library exports ``aclnnQuantFlashAttnMetadataGetWorkspaceSize``
    with a different ABI, and the quant_flash_attn extension binds to whichever
    library is loaded first. Once the operator has been warmed, loading that
    library no longer breaks the call; without the warm-up this segfaults.
    """
    import ctypes
    import importlib.util
    import pathlib

    spec = importlib.util.find_spec("mindiesd")
    if spec is None or spec.origin is None:
        pytest.skip("MindIE-SD is not installed")
    library = (
        pathlib.Path(spec.origin).parent / "ops" / "vendors" / "aie_ascendc" / "op_api" / "lib" / "libcust_opapi.so"
    )
    if not library.exists():
        pytest.skip(f"{library} is not present")

    hif8_quant_fa.warm_up()  # a no-op when an earlier test already bound the operator
    ctypes.CDLL(str(library), mode=ctypes.RTLD_GLOBAL)

    torch.manual_seed(0)
    query = torch.randn(1, 64, _HEADS, _HEAD_DIM, dtype=torch.bfloat16, device=_device())
    out = hif8_quant_fa.quant_fa_forward(query, query, query, softmax_scale=_SCALE).float().cpu()

    assert torch.isfinite(out).all()
