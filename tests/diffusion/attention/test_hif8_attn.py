# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contract tests for the opt-in HIF8_ATTN diffusion backend (no NPU needed)."""

from __future__ import annotations

import os
import sys
import types
from typing import Any

import pytest
import torch

from vllm_omni.diffusion.attention.backends import hif8_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend, FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.hif8_attn import Hif8AttnBackend, Hif8AttnImpl
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.data import AttentionSpec
from vllm_omni.platforms.npu.attention import hif8_quant_fa

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_HEADS = 4
_HEAD_DIM = 128
_SCALE = _HEAD_DIM**-0.5
_PARENT_RESULT = "parent-bf16-output"

_REAL_WARM_UP = hif8_quant_fa.warm_up


@pytest.fixture(autouse=True)
def _isolated_fallback_state(monkeypatch):
    monkeypatch.delenv("HIF8_ATTN_STRICT", raising=False)
    monkeypatch.setattr(hif8_quant_fa, "warm_up", lambda: None)
    hif8_attn._FALLBACK_LOGGED.clear()
    yield
    hif8_attn._FALLBACK_LOGGED.clear()


class _Recorder:
    """Callable stand-in that records its calls and returns a fixed result."""

    def __init__(self, result):
        self.calls = []
        self._result = result

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self._result


def _make_impl(**overrides) -> Hif8AttnImpl:
    kwargs = {
        "num_heads": _HEADS,
        "head_size": _HEAD_DIM,
        "softmax_scale": _SCALE,
        "causal": False,
        "num_kv_heads": _HEADS,
    }
    kwargs.update(overrides)
    return Hif8AttnImpl(**kwargs)


def _qkv(total: int, *, dtype=torch.bfloat16, head_dim: int = _HEAD_DIM):
    torch.manual_seed(0)
    shape = (1, total, _HEADS, head_dim)
    return (torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype), torch.randn(shape, dtype=dtype))


def _h3_metadata(used: int, total: int, **overrides) -> AttentionMetadata:
    """AttentionMetadata shaped like MiniMax-H3's single-request ``[real, pad]`` packing."""
    cu = torch.tensor([0, used, total] if used < total else [0, total], dtype=torch.int32)
    kwargs = {
        "attn_mask": None,
        "packed_padding": PackedPaddingMetadata(
            q_length=used, kv_length=used, cu_seqlens_q=cu[:2], cu_seqlens_k=cu[:2]
        ),
        "extra": {
            "cu_seqlens_q": cu,
            "cu_seqlens_k": cu,
            "max_seqlen_q": used,
            "max_seqlen_k": used,
            "valid_kv_length": used,
            "npu_attn_varlen": True,
        },
    }
    kwargs.update(overrides)
    return AttentionMetadata(**kwargs)


def _metadata_cases() -> dict[str, AttentionMetadata]:
    base = _h3_metadata(6, 10)
    ring = _h3_metadata(6, 10)
    ring.extra["npu_attn_varlen"] = False
    kv_quant = _h3_metadata(6, 10)
    kv_quant.extra["kv_cache_dtype"] = "fp8"
    vsa = _h3_metadata(6, 10)
    vsa.extra["vsa_h3_sparsity"] = 0.5
    spans = _h3_metadata(6, 10, full_attn_spans=[(0, 4)])
    mask = _h3_metadata(6, 10, attn_mask=torch.ones(10, 10, dtype=torch.bool))
    multi_doc_cu = torch.tensor([0, 3, 6, 10], dtype=torch.int32)
    multi_doc = AttentionMetadata(
        attn_mask=None,
        packed_padding=PackedPaddingMetadata(
            q_length=3, kv_length=3, cu_seqlens_q=multi_doc_cu[:3], cu_seqlens_k=multi_doc_cu[:3]
        ),
        extra={
            "cu_seqlens_q": multi_doc_cu,
            "cu_seqlens_k": multi_doc_cu,
            "max_seqlen_q": 3,
            "max_seqlen_k": 3,
            "npu_attn_varlen": True,
        },
    )
    no_packed_keys = _h3_metadata(6, 10)
    no_packed_keys.extra = {"npu_attn_varlen": True}
    return {
        "h3": base,
        "ring": ring,
        "kv_quant": kv_quant,
        "vsa": vsa,
        "spans": spans,
        "mask": mask,
        "multi_doc": multi_doc,
        "no_packed_keys": no_packed_keys,
        "none": None,
    }


def _fake_quant_fa(calls):
    def forward(query, key, value, *, softmax_scale, rht, rht_threshold, rht_seed):
        calls.append(
            {
                "q": query,
                "k": key,
                "v": value,
                "softmax_scale": softmax_scale,
                "rht": rht,
                "rht_threshold": rht_threshold,
                "rht_seed": rht_seed,
            }
        )
        return torch.zeros_like(query)

    return forward


def test_backend_is_an_opt_in_enum_member():
    assert DiffusionAttentionBackendEnum.HIF8_ATTN.get_class() is Hif8AttnBackend
    assert DiffusionAttentionBackendEnum["HIF8_ATTN"] is DiffusionAttentionBackendEnum.HIF8_ATTN
    assert Hif8AttnBackend.get_name() == "HIF8_ATTN"
    assert Hif8AttnBackend.get_impl_cls() is Hif8AttnImpl
    assert Hif8AttnBackend.supported_platforms == ("npu",)
    assert DiffusionAttentionBackendEnum.FLASH_ATTN.get_class() is FlashAttentionBackend
    assert FlashAttentionBackend.get_impl_cls() is FlashAttentionImpl


def test_impl_accepts_the_kwargs_attention_layer_passes():
    impl = Hif8AttnImpl(
        num_heads=_HEADS,
        head_size=_HEAD_DIM,
        softmax_scale=_SCALE,
        causal=False,
        num_kv_heads=_HEADS,
        qkv_layout="BSND",
        prefix="blocks.0.attn",
        backend_kwargs=None,
        role="self",
        computation="self",
        backend_explicit=True,
    )
    assert (impl.num_heads, impl.head_size, impl.num_kv_heads) == (_HEADS, _HEAD_DIM, _HEADS)
    assert impl.softmax_scale == _SCALE
    assert impl.causal is False


def test_impl_warms_up_the_operator_when_it_is_constructed(monkeypatch):
    calls = []
    monkeypatch.setattr(hif8_quant_fa, "warm_up", lambda: calls.append(1))

    _make_impl()

    assert len(calls) == 1


def test_impl_construction_propagates_a_warm_up_failure(monkeypatch):
    def failing_warm_up():
        raise RuntimeError("MindIE-SD is already loaded in this process")

    monkeypatch.setattr(hif8_quant_fa, "warm_up", failing_warm_up)

    with pytest.raises(RuntimeError, match="MindIE-SD"):
        _make_impl()


def test_warm_up_fails_fast_when_mindiesd_is_imported(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))

    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        _REAL_WARM_UP()
    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        hif8_quant_fa.check_can_warm()


def test_warm_up_fails_fast_when_mindiesd_library_is_mapped(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setattr(hif8_quant_fa, "mindiesd_vendor_lib_loaded", lambda *args, **kwargs: True)

    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        _REAL_WARM_UP()
    with pytest.raises(RuntimeError, match="MindIE-SD is already loaded in this process"):
        hif8_quant_fa.check_can_warm()


def test_warm_up_is_a_noop_once_the_operator_is_bound(monkeypatch):
    def must_not_run(*args, **kwargs):
        raise AssertionError("the process map must not be read after a warm-up")

    monkeypatch.setattr(hif8_quant_fa, "_warmed", True)
    monkeypatch.setattr(hif8_quant_fa, "mindiesd_vendor_lib_loaded", must_not_run)

    _REAL_WARM_UP()
    hif8_quant_fa.check_can_warm()


def test_validate_available_fails_fast_when_mindiesd_is_already_loaded(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: True)
    monkeypatch.setattr(hif8_quant_fa, "check_device_supported", lambda: "Ascend950DT_9582")
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setitem(sys.modules, "mindiesd", types.ModuleType("mindiesd"))

    with pytest.raises(RuntimeError, match="MindIE-SD"):
        Hif8AttnBackend.validate_available()


@pytest.mark.parametrize("device_name", ["Ascend910B3", "Ascend910_9391", "Ascend310P3"])
def test_check_device_supported_rejects_other_socs(monkeypatch, device_name):
    fake: Any = types.ModuleType("torch_npu")
    fake.npu = types.SimpleNamespace(get_device_name=lambda device: device_name, current_device=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)

    with pytest.raises(RuntimeError, match="950PR/950DT"):
        hif8_quant_fa.check_device_supported()


@pytest.mark.parametrize("device_name", ["Ascend950PR_9581", "Ascend950DT_9582"])
def test_check_device_supported_accepts_950(monkeypatch, device_name):
    fake: Any = types.ModuleType("torch_npu")
    fake.npu = types.SimpleNamespace(get_device_name=lambda device: device_name, current_device=lambda: 0)
    monkeypatch.setitem(sys.modules, "torch_npu", fake)

    assert hif8_quant_fa.check_device_supported() == device_name


def test_validate_available_rejects_an_unsupported_device(monkeypatch):
    def failing_device_check():
        raise RuntimeError("HIF8_ATTN needs an Ascend 950PR/950DT device (Atlas A5)")

    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: True)
    monkeypatch.setattr(hif8_quant_fa, "check_device_supported", failing_device_check)

    with pytest.raises(RuntimeError, match="950PR/950DT"):
        Hif8AttnBackend.validate_available()


def test_mindiesd_vendor_lib_loaded_matches_only_mindiesd_paths(tmp_path):
    maps = tmp_path / "maps"
    cann_line = "7f00-7f01 r-xp 0 00:00 0 /cann/opp/vendors/batch_invariant/op_api/lib/libcust_opapi.so\n"
    mindiesd_line = (
        "7f02-7f03 r-xp 0 00:00 0 /site-packages/mindiesd/ops/vendors/aie_ascendc/op_api/lib/libcust_opapi.so\n"
    )

    maps.write_text(cann_line + mindiesd_line)
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(maps)) is True

    maps.write_text(cann_line)
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(maps)) is False
    assert hif8_quant_fa.mindiesd_vendor_lib_loaded(str(tmp_path / "missing")) is False


@pytest.mark.parametrize(("used", "total"), [(6, 10), (10, 10)])
def test_h3_single_document_call_runs_the_hifloat8_path(monkeypatch, used, total):
    calls: list = []
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", _fake_quant_fa(calls))
    query, key, value = _qkv(total)

    out = _make_impl().forward_npu(query, key, value, _h3_metadata(used, total))

    assert len(calls) == 1
    assert calls[0]["q"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["k"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["v"].shape == (1, used, _HEADS, _HEAD_DIM)
    assert calls[0]["softmax_scale"] == _SCALE
    assert calls[0]["rht"] is False
    assert calls[0]["rht_threshold"] == 0.0
    assert calls[0]["rht_seed"] == 1234
    assert out.shape == query.shape
    assert torch.equal(out[:, used:], torch.zeros_like(out[:, used:]))
    assert hif8_attn._FALLBACK_LOGGED == set()


@pytest.mark.parametrize(
    ("impl_kwargs", "case", "dtype", "head_dim", "reason"),
    [
        pytest.param({"causal": True}, "h3", torch.bfloat16, _HEAD_DIM, "causal attention", id="causal"),
        pytest.param({"num_kv_heads": _HEADS // 2}, "h3", torch.bfloat16, _HEAD_DIM, "GQA", id="gqa"),
        pytest.param({"head_size": 96}, "h3", torch.bfloat16, 96, "head_size=96", id="head-size"),
        pytest.param({}, "h3", torch.float32, _HEAD_DIM, "dtype=torch.float32", id="dtype"),
        pytest.param({}, "none", torch.bfloat16, _HEAD_DIM, "no attention metadata", id="no-metadata"),
        pytest.param({}, "mask", torch.bfloat16, _HEAD_DIM, "caller-provided attention mask", id="attn-mask"),
        pytest.param({}, "kv_quant", torch.bfloat16, _HEAD_DIM, "kv_cache_dtype=fp8", id="kv-cache-dtype"),
        pytest.param({}, "vsa", torch.bfloat16, _HEAD_DIM, "non-default attention mode: vsa_h3_sparsity", id="vsa"),
        pytest.param({}, "spans", torch.bfloat16, _HEAD_DIM, "piecewise attention", id="piecewise"),
        pytest.param({}, "ring", torch.bfloat16, _HEAD_DIM, "ring sequence parallelism", id="ring"),
        pytest.param({}, "multi_doc", torch.bfloat16, _HEAD_DIM, "multi-document packed_padding", id="multi-doc"),
        pytest.param(
            {},
            "no_packed_keys",
            torch.bfloat16,
            _HEAD_DIM,
            "packed metadata is not a single [real, pad] document",
            id="no-packed-keys",
        ),
    ],
)
def test_unsupported_calls_fall_back_to_the_parent(monkeypatch, impl_kwargs, case, dtype, head_dim, reason):
    calls: list = []
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", _fake_quant_fa(calls))
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    query, key, value = _qkv(10, dtype=dtype, head_dim=head_dim)

    out = _make_impl(**impl_kwargs).forward_npu(query, key, value, _metadata_cases()[case])

    assert out == _PARENT_RESULT
    assert len(parent.calls) == 1
    assert calls == []
    assert len(hif8_attn._FALLBACK_LOGGED) == 1
    assert reason in next(iter(hif8_attn._FALLBACK_LOGGED))


def test_each_fallback_reason_is_logged_once(monkeypatch):
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    impl = _make_impl(causal=True)
    query, key, value = _qkv(10)

    for _ in range(3):
        assert impl.forward_npu(query, key, value, _h3_metadata(6, 10)) == _PARENT_RESULT

    assert len(parent.calls) == 3
    assert hif8_attn._FALLBACK_LOGGED == {"causal attention"}


def test_strict_mode_turns_a_fallback_into_an_error(monkeypatch):
    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    monkeypatch.setenv("HIF8_ATTN_STRICT", "1")
    query, key, value = _qkv(10)

    with pytest.raises(RuntimeError, match="HIF8_ATTN strict mode: causal attention"):
        _make_impl(causal=True).forward_npu(query, key, value, _h3_metadata(6, 10))

    assert parent.calls == []
    assert hif8_attn._FALLBACK_LOGGED == set()


def test_operator_failure_falls_back_and_strict_mode_raises(monkeypatch):
    def failing_forward(*args, **kwargs):
        raise RuntimeError("boom")

    parent = _Recorder(_PARENT_RESULT)
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", failing_forward)
    monkeypatch.setattr(FlashAttentionImpl, "forward_npu", parent)
    query, key, value = _qkv(10)

    assert _make_impl().forward_npu(query, key, value, _h3_metadata(6, 10)) == _PARENT_RESULT
    assert hif8_attn._FALLBACK_LOGGED == {"quant_flash_attn failed: RuntimeError"}

    monkeypatch.setenv("HIF8_ATTN_STRICT", "1")
    with pytest.raises(RuntimeError, match="quant_flash_attn failed: RuntimeError"):
        _make_impl().forward_npu(query, key, value, _h3_metadata(6, 10))


def _install_fake_operator(monkeypatch, recorded, *, dynamic_quant=None):
    """Register fake ``torch_npu`` / ``cann_ops_transformer`` modules and reset the binding.

    Operator calls land in ``recorded["op_calls"]``; the default fake encoder records its
    arguments in ``recorded["encode"]``.
    """

    def default_dynamic_quant(x, smooth_scales, group_index, dst_type, quant_mode, dst_type_max):
        recorded["encode"] = {"dst_type": dst_type, "quant_mode": quant_mode, "dst_type_max": dst_type_max}
        recorded.setdefault("encode_inputs", []).append(x.clone())
        return torch.zeros_like(x, dtype=torch.uint8), (x.float().abs().amax() / dst_type_max).view(1)

    fake_torch_npu: Any = types.ModuleType("torch_npu")
    fake_torch_npu.npu_dynamic_quant = dynamic_quant or default_dynamic_quant
    monkeypatch.setitem(sys.modules, "torch_npu", fake_torch_npu)

    def fake_op(q, k, v, q_scale, k_scale, v_scale, **kwargs):
        recorded.setdefault("op_calls", []).append(
            {
                "args": (q, k, v, q_scale, k_scale, v_scale),
                "kwargs": kwargs,
                "opp_path_during_call": os.environ.get("ASCEND_CUSTOM_OPP_PATH"),
            }
        )
        return torch.zeros(q.shape, dtype=torch.bfloat16), None

    setattr(fake_op, "MaskMode", types.SimpleNamespace(NO_MASK="NO_MASK"))
    fake_op_module: Any = types.ModuleType("cann_ops_transformer.ops.attention.quant_flash_attn")
    fake_op_module.quant_flash_attn = fake_op
    fake_op_module.quant_flash_attn_metadata = lambda **kwargs: ("metadata", kwargs)
    fake_attention: Any = types.ModuleType("cann_ops_transformer.ops.attention")
    fake_attention.quant_flash_attn = fake_op_module
    fake_ops: Any = types.ModuleType("cann_ops_transformer.ops")
    fake_ops.attention = fake_attention
    fake_root: Any = types.ModuleType("cann_ops_transformer")
    fake_root.ops = fake_ops
    for name, module in (
        ("cann_ops_transformer", fake_root),
        ("cann_ops_transformer.ops", fake_ops),
        ("cann_ops_transformer.ops.attention", fake_attention),
        ("cann_ops_transformer.ops.attention.quant_flash_attn", fake_op_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    monkeypatch.setattr(hif8_quant_fa, "_quant_fa", None)
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa_metadata", None)
    monkeypatch.setattr(hif8_quant_fa, "_warmed", False)
    monkeypatch.setattr(hif8_quant_fa, "_fused_encode_ok", True)
    monkeypatch.setenv("ASCEND_CUSTOM_OPP_PATH", "/vendor/opp")
    return fake_torch_npu


def test_binding_hands_descale_and_softmax_scale_to_the_operator(monkeypatch):
    """The operator must receive the dequantization scales, not bare codes.

    Encoding without handing the scale back is what silently drops the
    magnitude of V, so this is checked against a fake operator package.
    """
    recorded: dict = {}
    _install_fake_operator(monkeypatch, recorded)

    query, key, value = _qkv(8)
    out = hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert out.shape == query.shape
    assert out.dtype == torch.bfloat16
    assert recorded["encode"] == {"dst_type": 290, "quant_mode": "pertensor", "dst_type_max": 15.0}

    call = recorded["op_calls"][0]
    codes, scales = call["args"][:3], call["args"][3:]
    assert [code.dtype for code in codes] == [torch.uint8] * 3
    for scale, tensor in zip(scales, (query, key, value)):
        torch.testing.assert_close(scale, (tensor.float().abs().amax() / 15.0).view(1))
    assert call["kwargs"]["softmax_scale"] == 0.25
    assert call["opp_path_during_call"] is None
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/vendor/opp"


def test_binding_only_clears_the_opp_path_for_the_first_call(monkeypatch):
    recorded: dict = {}
    _install_fake_operator(monkeypatch, recorded)
    query, key, value = _qkv(8)

    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert [call["opp_path_during_call"] for call in recorded["op_calls"]] == [None, "/vendor/opp"]
    assert os.environ["ASCEND_CUSTOM_OPP_PATH"] == "/vendor/opp"


def test_binding_falls_back_to_the_reference_encoder_after_a_fused_failure(monkeypatch):
    recorded: dict = {}
    attempts = []

    def failing_dynamic_quant(*args, **kwargs):
        attempts.append(1)
        raise RuntimeError("fused encode unavailable")

    _install_fake_operator(monkeypatch, recorded, dynamic_quant=failing_dynamic_quant)
    cast_calls = []

    def cast_to_fp8(x, dtype):
        cast_calls.append((x, dtype))
        return torch.zeros_like(x, dtype=torch.uint8)

    fake_cd: Any = types.ModuleType("torch_npu._C._cd")
    fake_cd.cast_to_fp8 = cast_to_fp8
    fake_cd.DType = types.SimpleNamespace(hifloat8="hifloat8")
    fake_c: Any = types.ModuleType("torch_npu._C")
    fake_c._cd = fake_cd
    monkeypatch.setitem(sys.modules, "torch_npu._C", fake_c)
    monkeypatch.setitem(sys.modules, "torch_npu._C._cd", fake_cd)

    query, key, value = _qkv(8)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)
    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25)

    assert len(attempts) == 1
    assert len(cast_calls) == 6
    assert hif8_quant_fa._fused_encode_ok is False
    assert all(dtype == "hifloat8" for _, dtype in cast_calls)
    assert float(cast_calls[0][0].abs().max()) == pytest.approx(15.0, rel=1e-2)


def test_is_available_is_false_without_the_operator_package(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa", None)
    monkeypatch.setattr(hif8_quant_fa, "_quant_fa_metadata", None)
    monkeypatch.setitem(sys.modules, "cann_ops_transformer", types.ModuleType("cann_ops_transformer"))

    assert hif8_quant_fa.is_available() is False


def test_validate_available_reports_a_missing_operator_package(monkeypatch):
    monkeypatch.setattr(hif8_quant_fa, "is_available", lambda: False)

    with pytest.raises(ImportError, match="cann_ops_transformer"):
        Hif8AttnBackend.validate_available()


@pytest.mark.parametrize(
    ("packed_padding", "expected"),
    [
        pytest.param(
            PackedPaddingMetadata(
                q_length=7, kv_length=7, cu_seqlens_q=torch.tensor([0, 7]), cu_seqlens_k=torch.tensor([0, 7])
            ),
            True,
            id="canonical",
        ),
        pytest.param(
            PackedPaddingMetadata(
                q_length=7, kv_length=8, cu_seqlens_q=torch.tensor([0, 7]), cu_seqlens_k=torch.tensor([0, 8])
            ),
            False,
            id="q-ne-kv",
        ),
        pytest.param(
            PackedPaddingMetadata(
                q_length=9, kv_length=9, cu_seqlens_q=torch.tensor([0, 4, 9]), cu_seqlens_k=torch.tensor([0, 4, 9])
            ),
            False,
            id="three-entry-cu",
        ),
        pytest.param(
            types.SimpleNamespace(
                q_length=torch.tensor(7),
                kv_length=torch.tensor(7),
                cu_seqlens_q=torch.tensor([0, 7]),
                cu_seqlens_k=torch.tensor([0, 7]),
            ),
            False,
            id="tensor-lengths",
        ),
        pytest.param(
            types.SimpleNamespace(q_length=7, kv_length=7, cu_seqlens_q=None, cu_seqlens_k=None),
            False,
            id="no-cu",
        ),
        pytest.param(object(), False, id="not-a-metadata"),
    ],
)
def test_single_doc_packed_padding_predicate(packed_padding, expected):
    assert hif8_attn._is_single_doc_packed_padding(packed_padding) is expected


def test_rht_config_is_serialized_and_forwarded(monkeypatch):
    quant = {"rht": True, "rht_threshold": 0.5, "rht_seed": 7}
    spec = AttentionSpec(backend="HIF8_ATTN", quant=quant)
    assert spec.backend_kwargs() == {"quant": quant}

    calls: list = []
    monkeypatch.setattr(hif8_quant_fa, "quant_fa_forward", _fake_quant_fa(calls))
    query, key, value = _qkv(10)
    impl = _make_impl(backend_kwargs=spec.backend_kwargs())

    impl.forward_npu(query, key, value, _h3_metadata(6, 10))

    assert impl.rht is True
    assert impl.rht_threshold == 0.5
    assert impl.rht_seed == 7
    assert calls[0]["rht"] is True
    assert calls[0]["rht_threshold"] == 0.5
    assert calls[0]["rht_seed"] == 7


def test_rht_quant_rejects_other_backends():
    with pytest.raises(ValueError, match="require the HIF8_ATTN backend"):
        AttentionSpec(backend="FLASH_ATTN", quant={"rht": True})


@pytest.mark.parametrize("threshold", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_rht_threshold_must_be_finite_and_nonnegative(threshold):
    backend_kwargs = {"quant": {"rht": True, "rht_threshold": threshold}}
    with pytest.raises(ValueError, match="rht_threshold"):
        _make_impl(backend_kwargs=backend_kwargs)
    with pytest.raises(ValueError, match="rht_threshold"):
        AttentionSpec(backend="HIF8_ATTN", quant=backend_kwargs["quant"])


@pytest.mark.parametrize("seed", [1234.0, "1234", True])
def test_rht_seed_must_be_an_integer(seed):
    backend_kwargs = {"quant": {"rht": True, "rht_seed": seed}}
    with pytest.raises(ValueError, match="rht_seed"):
        _make_impl(backend_kwargs=backend_kwargs)
    with pytest.raises(ValueError, match="rht_seed"):
        AttentionSpec(backend="HIF8_ATTN", quant=backend_kwargs["quant"])


def test_rht_rejects_a_non_power_of_two_head_size_at_construction():
    with pytest.raises(ValueError, match="power-of-two head size; got 72"):
        _make_impl(head_size=72, backend_kwargs={"quant": {"rht": True}})


def test_rht_fp32_matrix_is_orthogonal_and_preserves_scores():
    matrix = hif8_quant_fa._rht_mat(8, torch.device("cpu"), torch.float32)
    assert hif8_quant_fa._rht_mat(8, torch.device("cpu"), torch.float32) is matrix
    seeded_matrix = hif8_quant_fa._rht_mat(8, torch.device("cpu"), torch.float32, seed=7)
    assert seeded_matrix is not matrix
    assert hif8_quant_fa._rht_mat(8, torch.device("cpu"), torch.float32, seed=7) is seeded_matrix
    assert not torch.equal(seeded_matrix, matrix)
    torch.testing.assert_close(matrix.T @ matrix, torch.eye(8), rtol=1e-6, atol=1e-6)

    query, key, _ = _qkv(6, dtype=torch.float32, head_dim=8)
    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold=0.0)

    torch.testing.assert_close(rotated_query, query @ matrix, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rotated_key, key @ matrix, rtol=1e-6, atol=1e-6)
    scores = torch.einsum("bshd,bthd->bhst", query, key)
    rotated_scores = torch.einsum("bshd,bthd->bhst", rotated_query, rotated_key)
    torch.testing.assert_close(rotated_scores, scores, rtol=1e-5, atol=2e-5)


def _reference_rht_bnsd(query, key, threshold):
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    query_amax = query.abs().amax(dim=(0, 2, 3))
    key_amax = key.abs().amax(dim=(0, 2, 3))
    head_amax = torch.maximum(query_amax, key_amax)
    selected = (head_amax > threshold * head_amax.median()).view(1, -1, 1, 1)
    matrix = hif8_quant_fa._rht_mat(query.shape[-1], query.device, query.dtype)

    def apply(tensor):
        return torch.where(selected, tensor @ matrix, tensor).permute(0, 2, 1, 3)

    return apply(query), apply(key)


def test_rht_bsnd_matches_the_training_bnsd_reduction_and_selection():
    query, key, _ = _qkv(6, dtype=torch.float32, head_dim=8)
    query[:, :, 2, :] *= 16
    key[:, :, 2, :] *= 16

    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold=2.0)
    expected_query, expected_key = _reference_rht_bnsd(query, key, threshold=2.0)

    torch.testing.assert_close(rotated_query, expected_query, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(rotated_key, expected_key, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize(
    ("magnitudes", "threshold", "selected_heads"),
    [
        pytest.param([1, 1, 8, 1], 2.0, {2}, id="outlier"),
        pytest.param([1, 2, 3, 4], 1.5, {3}, id="even-head-lower-median"),
    ],
)
def test_rht_rotates_only_selected_heads(magnitudes, threshold, selected_heads):
    query = torch.zeros(1, 3, _HEADS, 8)
    key = torch.zeros_like(query)
    for head, magnitude in enumerate(magnitudes):
        query[0, 0, head, 0] = magnitude
        key[0, 1, head, 0] = magnitude

    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold)

    for head in range(_HEADS):
        if head in selected_heads:
            assert not torch.equal(rotated_query[:, :, head], query[:, :, head])
            assert not torch.equal(rotated_key[:, :, head], key[:, :, head])
        else:
            assert torch.equal(rotated_query[:, :, head], query[:, :, head])
            assert torch.equal(rotated_key[:, :, head], key[:, :, head])


def test_rht_empty_selection_and_all_zero_inputs_are_unchanged():
    query, key, _ = _qkv(6, dtype=torch.float32, head_dim=8)
    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold=1e9)
    assert torch.equal(rotated_query, query)
    assert torch.equal(rotated_key, key)

    query.zero_()
    key.zero_()
    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold=0.0)
    assert torch.equal(rotated_query, query)
    assert torch.equal(rotated_key, key)


def test_rht_empty_tensors_are_returned_unchanged():
    query = torch.zeros(0, 4, _HEADS, 8)
    key = torch.zeros(0, 4, _HEADS, 8)
    rotated_query, rotated_key = hif8_quant_fa._rht_select_bsnd(query, key, threshold=0.0)
    assert rotated_query is query
    assert rotated_key is key


def test_rht_recomputes_quant_scales_and_leaves_value_untouched(monkeypatch):
    recorded: dict = {}
    _install_fake_operator(monkeypatch, recorded)
    query, key, value = _qkv(8, dtype=torch.float32, head_dim=8)

    hif8_quant_fa.quant_fa_forward(query, key, value, softmax_scale=0.25, rht=True, rht_seed=7)

    matrix = hif8_quant_fa._rht_mat(8, query.device, query.dtype, seed=7)
    expected_inputs = (query @ matrix, key @ matrix, value)
    assert len(recorded["encode_inputs"]) == 3
    for actual, expected in zip(recorded["encode_inputs"], expected_inputs):
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert torch.equal(recorded["encode_inputs"][2], value)

    scales = recorded["op_calls"][0]["args"][3:]
    for scale, tensor in zip(scales, expected_inputs):
        torch.testing.assert_close(scale, (tensor.float().abs().amax() / 15.0).view(1))


@pytest.mark.parametrize("rht", [1, "true", 0.0])
def test_rht_must_be_a_bool(rht):
    backend_kwargs = {"quant": {"rht": rht}}
    with pytest.raises(ValueError, match="quant.rht"):
        _make_impl(backend_kwargs=backend_kwargs)
    with pytest.raises(ValueError, match="quant.rht"):
        AttentionSpec(backend="HIF8_ATTN", quant=backend_kwargs["quant"])


def test_rht_config_defaults_and_null_values():
    assert hif8_quant_fa.validate_rht_config(128, None) == (False, 0.0, 1234)
    assert hif8_quant_fa.validate_rht_config(128, {}) == (False, 0.0, 1234)
    assert hif8_quant_fa.validate_rht_config(128, {"rht": None, "rht_threshold": None, "rht_seed": None}) == (
        False,
        0.0,
        1234,
    )
    assert hif8_quant_fa.validate_rht_config(128, {"rht": True, "rht_threshold": 2.0, "rht_seed": 7}) == (True, 2.0, 7)


def test_rht_quant_is_enabled_only_by_the_rht_switch():
    assert AttentionSpec(backend="HIF8_ATTN", quant={"rht": True}).quant.enabled is True
    spec = AttentionSpec(backend="HIF8_ATTN", quant={"rht_threshold": 0.5, "rht_seed": 7})
    assert spec.quant.enabled is False
    assert spec.backend_kwargs() == {"quant": {"rht_threshold": 0.5, "rht_seed": 7}}


def test_rht_matrix_cache_is_bounded():
    assert hif8_quant_fa._build_rht_mat.cache_info().maxsize == hif8_quant_fa._RHT_MAT_CACHE_SIZE
    for seed in range(hif8_quant_fa._RHT_MAT_CACHE_SIZE + 4):
        hif8_quant_fa._rht_mat(16, torch.device("cpu"), torch.float32, seed=seed)
    assert hif8_quant_fa._build_rht_mat.cache_info().currsize <= hif8_quant_fa._RHT_MAT_CACHE_SIZE
