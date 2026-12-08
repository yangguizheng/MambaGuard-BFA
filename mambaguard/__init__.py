"""Orthogonal model transforms and defenses against weight bit flips."""

from .core import (
    BlockHadamardLinear,
    FloatDefenseGuard,
    Int8Linear,
    TiedContractiveEmbedding,
    TiedRotatedLMHead,
    apply_mambaguard_transform,
    apply_structured_Q,
    build_sylvester_hadamard,
    check_weight_tying,
    classify_param_component,
    flip_bit_inplace,
    fwht_block_lastdim,
    largest_pow2_divisor,
    make_structured_residual_factors,
    quantize_model_int8_linear,
    unique_param_bytes,
)

__all__ = [
    "BlockHadamardLinear",
    "FloatDefenseGuard",
    "Int8Linear",
    "TiedContractiveEmbedding",
    "TiedRotatedLMHead",
    "apply_mambaguard_transform",
    "apply_structured_Q",
    "build_sylvester_hadamard",
    "check_weight_tying",
    "classify_param_component",
    "flip_bit_inplace",
    "fwht_block_lastdim",
    "largest_pow2_divisor",
    "make_structured_residual_factors",
    "quantize_model_int8_linear",
    "unique_param_bytes",
]
