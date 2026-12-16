# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HiFloat8 (HiF8) W8A8 online quantization for diffusion transformers on Ascend NPU.

Mirrors the DiffusionInt8Config / LinearMethodBase framework of
``vllm_omni/quantization/int8_config.py`` (rather than a custom nn.Module), in a separate
file so the INT8 path is left untouched.

Site mapping (training-time fake quantization -> real quantization at A5 deployment):
  W  trunk weights (qkv/out/fc1/fc2 x 50 layers = 200 linears) -> converted to HiF8 online at
     load time (uint8 carrier + scale)
  A  qkv_proj input activation                                 -> per-tensor dynamic quantization
                                                                  (native matmul x1)
  E  fc1 input activation                                      -> per-tensor dynamic quantization
  F  post-SwiGLU -> fc2 input activation                        -> per-tensor dynamic quantization
  C  O projection output                                        -> not quantized (the native matmul
                                                                  emits bf16 directly, slightly better
                                                                  than the training-time recipe)

Site pruning: only qkv_proj/out_proj/fc1/fc2 are quantized (matching the 200 trunk linears used
in training); adaln/patch/time_embedder/final_layer are not quantized (the is_layer_skipped_hif8
allowlist).

Quantization scheme: weights and activations each carry a single per-tensor scale anchored at
15, ``scale = amax / 15``, and the code is ``cast_to_fp8(x / scale)``. Activations are quantized
with ``npu_dynamic_quant(..., quant_mode="pertensor", dst_type_max=15)``; the default per-token
mode does not match this scheme.

Key APIs (measured on A5 / CANN 9.2.0):
  torch_npu.hifloat8 (dtype code 290)
  torch_npu.npu_quantize(x, scale, None, HIF8)
  torch_npu.npu_quant_matmul(a_q, b_q, scale, pertoken_scale=..., x1_dtype=HIF8,
                             x2_dtype=HIF8, output_dtype=torch.bfloat16)
    scale          = weight scale (amax/15, shape [1] for per-tensor)
    pertoken_scale = activation scale (1-D; shape [M] for per-token, and [M,1] is rejected on A5)

HiF8 encoding path (A5 report section 3.6.1):
  amax -> scale = amax/15 -> cast_to_fp8(x / scale, DType.hifloat8) -> .view(torch.uint8) + store scale
  Round-trip error ~2.3%.
"""

import os
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.nn import Module
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.parameter import ModelWeightParameter

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Wide-layer fallback: the N limit of A5 npu_quant_matmul (65535 on 910B3, unknown on A5).
NPU_QUANT_MATMUL_MAX_OUT_FEATURES = int(os.environ.get("HIF8_MAX_N", "65535"))

# Top grid point (15) of the 3-bit grid, matching the training-time P_HIF8_SCALE.
HIF8_ANCHOR = 15.0

# Trunk linear layers that are quantized (matching the 200 linears used in training).
HIF8_LINEAR_NAMES = ("qkv_proj", "out_proj", "fc1", "fc2")
# Layers that are explicitly not quantized (allowlist).
HIF8_SKIP_NAMES = (
    "adaln",
    "patch_embed",
    "time_embedder",
    "final_layer",
    "pos_embed",
    "proj_in",
    "proj_out",
    "conv_in",
    "conv_out",
)


def _hif8_dtype() -> torch.dtype:
    """Return torch_npu's HiFloat8 dtype (dtype code 290).

    torch_npu is imported lazily so that CUDA CI can import this module.
    """
    import torch_npu

    if not hasattr(torch_npu, "hifloat8"):
        raise RuntimeError(
            "torch_npu has no 'hifloat8' attribute (dtype code 290). "
            "This build/runtime lacks HiF8 dtype — cannot run HiF8 quantization. "
            "Check torch_npu version / CANN runtime (requires CANN 9.2)."
        )
    return torch_npu.hifloat8


def is_layer_skipped_hif8(prefix: str) -> bool:
    """Allowlist: only the 4 kinds of DiT trunk (transformer.blocks) linears are quantized.

    - Only layers whose prefix contains ``transformer.blocks.N`` match (keeping the text encoder,
      audio/video VAE and other components out)
    - The layer name must be one of HIF8_LINEAR_NAMES (qkv/out/fc1/fc2)
    - Allowlisted layers (adaln/patch/final, ...) are not quantized
    """
    # The real prefix in the H3 DiT is ``blocks.N.attn.qkv_proj`` (MiniMaxH3DiTModel hard-codes
    # prefix=f"blocks.{i}"), not transformer.blocks.*. Both are accepted.
    is_dit_trunk = ("transformer.blocks." in prefix) or prefix.startswith("blocks.")
    if not is_dit_trunk:
        return True  # anything outside the DiT trunk is never quantized
    last = prefix.split(".")[-1]
    if last not in HIF8_LINEAR_NAMES:
        return True
    return any(skip in prefix for skip in HIF8_SKIP_NAMES)


def _hif8_scale(x: torch.Tensor, anchor: float = HIF8_ANCHOR) -> torch.Tensor:
    """Per-tensor weight scale = amax / anchor."""
    # bfloat16 amax is not supported on CPU, so cast to float32 first (bf16 is native on NPU).
    xf = x.float() if x.device.type == "cpu" else x
    amax = xf.abs().amax()
    # Guard against 0 / non-finite values.
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax, torch.ones_like(amax))
    return (amax / anchor).float()


def _hif8_cache_dir() -> Optional[str]:
    """Offline quantization cache directory (enabled when HIF8_WEIGHT_CACHE is set)."""
    return os.environ.get("HIF8_WEIGHT_CACHE") or None


def _hif8_cache_id() -> str:
    """Cache owner id: distributed rank first, then the RANK environment variable, finally the NPU device."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return "rank%d" % dist.get_rank()
    except Exception:
        pass
    for v in ("RANK", "VLLM_RANK"):
        if os.environ.get(v) is not None:
            return "rank%s" % os.environ[v]
    try:
        import torch_npu

        return "dev%d" % torch_npu.npu.current_device()
    except Exception:
        return "dev0"


def _hif8_cache_path(prefix: str) -> Optional[str]:
    d = _hif8_cache_dir()
    if not d or not prefix:
        return None
    return os.path.join(d, "%s_%s.pt" % (_hif8_cache_id(), prefix.replace("/", "_")))


def _hif8_encode(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """bf16 [N,K] weight -> HiF8 carrier (uint8), output layout [K,N].

    - The scale must be divided out before quantizing (matching the verified E1: npu_quantize(x/s)
      rather than a bare cast, otherwise the matmul applying the scale again double-scales and the
      numerics collapse, see E4 0.81)
    - The weight is laid out as [N,K] (output, input) in vllm while the matmul x2 needs [K,N],
      hence the transpose + contiguous here.
    """
    import torch_npu

    # scale must be 1-D (A5 npu_quantize requires 1-D scales; a 0-D scalar raises EZ1001).
    if scale.dim() == 0:
        scale = scale.reshape(1)
    x_kn = x.t().contiguous()
    h = torch_npu.npu_quantize(x_kn, scale, None, _hif8_dtype())
    return h.view(torch.uint8)


# ---------------------------------------------------------------------------
# Linear method (mirrors NPUInt8OnlineLinearMethod, but with HiF8 encoding)
# ---------------------------------------------------------------------------
class Hif8OnlineLinearMethod(LinearMethodBase):
    """A5-native HiF8 W8A8 linear: weights are converted to HiF8 at load time, activations are
    quantized per tensor dynamically.

    Mirrors NPUInt8OnlineLinearMethod of int8_config.py (LazyWeightMixin + LinearMethodBase),
    but the weight encoding goes through HiF8 (cast_to_fp8 -> uint8 carrier + scale).
    """

    def __init__(self, quant_config: "DiffusionHif8Config"):
        self.quant_config = quant_config
        self.anchor = getattr(quant_config, "anchor", HIF8_ANCHOR)
        self._already_called_process_weights_after_loading = False
        self._prefix: str | None = None  # injected by get_quant_method (offline cache key)

    # -- Weight creation ----------------------------------------------------
    def create_weights(self, layer: LinearBase, *args, **kwargs) -> None:
        """Create the weight parameters: bf16 weight (with weight_loader) + scale.

        Runs the wide-layer fallback check first (when N > NPU_QUANT_MATMUL_MAX_OUT_FEATURES the
        layer falls back to bf16 and no quantized parameters are created). The helpers below bind
        vLLM's ``LinearMethodBase.create_weights`` arguments by name, so keyword and positional
        callers behave the same.
        """
        if self._fell_back_to_unquantized(layer, *args, **kwargs):
            return
        self._create_quant_weights(layer, *args, **kwargs)

    def _fell_back_to_unquantized(
        self,
        layer: LinearBase,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> bool:
        """Wide-layer fallback: keep the layer in bf16 when its width exceeds the kernel limit.

        The limit is checked against the full ``output_size``. int8_config checks
        the per-partition width instead, because that is what the kernel sees; at
        TP > 1 the two disagree for widths between the limit and limit x TP. This
        port keeps the validated HiF8 behaviour so the set of quantized layers
        does not change; revisit the per-partition check separately.

        The fallback weight is a ``ModelWeightParameter`` carrying the layer's
        ``weight_loader`` so vLLM's TP-sharded loading lines up, and
        ``layer.quant_method`` is swapped for ``UnquantizedLinearMethod`` so a
        later ``apply`` takes the bf16 path instead of reading a missing
        ``hif8_weight``.
        """
        if output_size <= NPU_QUANT_MATMUL_MAX_OUT_FEATURES:
            return False

        logger.warning_once(
            "Keeping a %d-wide linear unquantized: npu_quant_matmul rejects an output dimension past %d.",
            output_size,
            NPU_QUANT_MATMUL_MAX_OUT_FEATURES,
        )
        layer.quant_method = UnquantizedLinearMethod()
        weight = ModelWeightParameter(
            data=torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        weight.requires_grad_(False)
        layer.register_parameter("weight", weight)
        return True

    def _create_quant_weights(
        self,
        layer: LinearBase,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Create the weight parameters: only the bf16 weight (with weight_loader) + scale.

        The weight uses the per-partition sizes vLLM passes
        (``input_size_per_partition`` / ``output_partition_sizes``) so that
        ``MergedColumnParallelLinear`` / ``QKVParallelLinear`` loaders TP-shard
        gate/up and q/k/v correctly.

        The HiF8 carrier (uint8) is allocated later in
        ``process_weights_after_loading`` to avoid holding bf16 and uint8 copies
        at once during loading.
        """
        weight = ModelWeightParameter(
            data=torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        weight.requires_grad_(False)
        layer.register_parameter("weight", weight)
        weight_scale = torch.nn.Parameter(
            torch.ones(1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: Module) -> None:
        """Online bf16 -> HiF8 (uint8 carrier + scale) at load time, then release bf16.

        The hif8 carrier is only allocated here (deferred allocation), so peak memory = full
        bf16 + one layer of uint8.
        """
        if self._already_called_process_weights_after_loading:
            return
        self._already_called_process_weights_after_loading = True

        w = layer.weight.data
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        scale = _hif8_scale(w, self.anchor)

        # Prefer the offline quantization cache (HIF8_WEIGHT_CACHE); on a hit, skip online quantization.
        hif8 = None
        cpath = _hif8_cache_path(self._prefix)
        if cpath and os.path.exists(cpath):
            try:
                entry = torch.load(cpath, map_location="cpu")
                _sc = float(entry["amax_scale"])
                if (
                    tuple(entry["shape"]) == tuple(w.shape)
                    and abs(_sc - float(scale)) <= 1e-6 * max(1.0, float(scale))
                    and float(entry.get("anchor", 0)) == float(self.anchor)
                ):
                    hif8 = entry["hif8"].to(w.device)
                    logger.info("[hif8_cache] HIT %s", self._prefix)
                else:
                    logger.warning("[hif8_cache] STALE %s (shape/scale/anchor mismatch)", self._prefix)
            except Exception as e:  # pragma: no cover
                logger.warning("[hif8_cache] load failed %s: %r", self._prefix, e)
        if hif8 is None:
            hif8 = _hif8_encode(w, scale)
            if cpath:
                try:
                    os.makedirs(os.path.dirname(cpath), exist_ok=True)
                    torch.save(
                        {
                            "hif8": hif8.cpu(),
                            "amax_scale": scale.cpu(),
                            "shape": tuple(w.shape),
                            "anchor": float(self.anchor),
                        },
                        cpath + ".tmp",
                    )
                    os.replace(cpath + ".tmp", cpath)
                    logger.info("[hif8_cache] SAVE %s -> %s", self._prefix, cpath)
                except Exception as e:  # pragma: no cover
                    logger.warning("[hif8_cache] save failed %s: %r", self._prefix, e)
        layer.register_parameter(
            "hif8_weight",
            torch.nn.Parameter(hif8, requires_grad=False),
        )
        layer.weight_scale.data.copy_(scale)
        # Release the bf16 weight to save device memory (HiF8 weights 62 -> 43GiB, /1.44).
        if getattr(self.quant_config, "drop_bf16_weight", True):
            # Replace it with an empty parameter so external code touching layer.weight does not
            # trip the __setattr__ validation; apply only reads hif8_weight.
            layer.register_parameter(
                "weight",
                torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False),
            )

    # -- Forward ------------------------------------------------------------
    def apply(self, layer: LinearBase, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Per-tensor dynamic activation quantization -> npu_quant_matmul (x1/x2 both hif8)."""
        import torch_npu

        ori_shape = x.shape
        x = x.reshape(-1, ori_shape[-1])

        # Per-tensor dynamic activation quantization: npu_dynamic_quant (fused amax+cast) matches
        # the encoding primitive of hif8_qfa.py (dst_type=290=hifloat8, dst_type_max=15).
        # quant_mode="pertensor" is required: the default (not passing it) is per-token (scale
        # [M]), which does not match the per-tensor semantics of the training-side Spec section
        # 3.2 (probes show pertensor is bit-identical to the manual amax/15 encoding). The weight
        # likewise uses a single per-tensor scale (w_scale [1]).
        hif8_dtype = _hif8_dtype()
        a_q, a_scale = torch_npu.npu_dynamic_quant(
            x,
            smooth_scales=None,
            group_index=None,
            dst_type=hif8_dtype,
            quant_mode="pertensor",
            dst_type_max=int(self.anchor),
        )
        a_q = a_q.contiguous()

        # Weight scale (per-tensor [1]).
        w_scale = layer.weight_scale.float()

        out = torch_npu.npu_quant_matmul(
            a_q,
            layer.hif8_weight,
            w_scale,
            pertoken_scale=a_scale,
            x1_dtype=hif8_dtype,
            x2_dtype=hif8_dtype,
            output_dtype=torch.bfloat16,
        )
        if bias is not None:
            out = out + bias
        out = out.reshape(*ori_shape[:-1], -1)
        return out


# ---------------------------------------------------------------------------
# Config (mirrors DiffusionInt8Config(QuantizationConfig))
# ---------------------------------------------------------------------------
class DiffusionHif8Config(QuantizationConfig):
    """HiF8 quantization config for the H3 DiT (two-level injection: top-level symlink + inner
    FL2VA config).

    quantization_config: {"transformer": {"method": "hif8"}}
    """

    def __init__(
        self,
        quantization_config: dict[str, Any] | None = None,
        anchor: float = HIF8_ANCHOR,
        drop_bf16_weight: bool = True,
    ) -> None:
        super().__init__()
        self.quantization_config = quantization_config or {
            "transformer": {"method": "hif8"},
        }
        self.anchor = anchor
        self.drop_bf16_weight = drop_bf16_weight

    # -- QuantizationConfig abstract methods (mirroring DiffusionInt8Config) --
    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "hif8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper") -> None:
        """No-op: the layer scope is hard-coded by prefix, so there is no layer list to remap."""

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DiffusionHif8Config":
        return cls(
            quantization_config=config.get("quantization_config"),
            anchor=config.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=config.get("drop_bf16_weight", True),
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional["QuantizeMethodBase"]:
        """Return the quantization method for a layer prefix; allowlisted layers get
        UnquantizedLinearMethod.

        This is the only dispatch entry for quantization methods (the framework calls it through
        component_config.py). The old get_method() has been removed: it had drifted from
        get_quant_method (allowlisted layers returned UnquantizedLinearMethod in one and None in
        the other) and had no external callers.
        """
        if is_layer_skipped_hif8(prefix):
            return UnquantizedLinearMethod()
        method = Hif8OnlineLinearMethod(self)
        method._prefix = prefix
        return method

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantization_config": self.quantization_config,
            "anchor": self.anchor,
            "drop_bf16_weight": self.drop_bf16_weight,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DiffusionHif8Config":
        return cls(
            quantization_config=d.get("quantization_config"),
            anchor=d.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=d.get("drop_bf16_weight", True),
        )
