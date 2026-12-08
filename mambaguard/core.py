import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm.ops.triton.layer_norm import RMSNorm as MambaRMSNorm
    from mamba_ssm.ops.triton.layernorm_gated import RMSNorm as MambaRMSNormGated
except Exception:
    MambaRMSNorm = nn.Module
    MambaRMSNormGated = nn.Module

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _group_bound_sanitize_kernel(w_ptr, gb_ptr, n_elements, GROUP_SIZE: tl.constexpr, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        wf = w.to(tl.float32)
        g_idx = offs // GROUP_SIZE
        b = tl.load(gb_ptr + g_idx, mask=mask, other=1e30).to(tl.float32)
        is_bad = (wf != wf) | (tl.abs(wf) > b)
        tl.store(w_ptr + offs, 0.0, mask=mask & is_bad)

    @triton.jit
    def _tensor_bound_sanitize_kernel(w_ptr, bound_val, n_elements, BLOCK_SIZE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        w = tl.load(w_ptr + offs, mask=mask, other=0.0)
        wf = w.to(tl.float32)
        is_bad = (wf != wf) | (tl.abs(wf) > bound_val)
        tl.store(w_ptr + offs, 0.0, mask=mask & is_bad)

    HAS_TRITON_GUARD = True
except Exception:
    HAS_TRITON_GUARD = False


# ---------------- Accurate Component Taxonomy ----------------

def classify_param_component(name: str) -> str:
    nl = name.lower()
    # Check dt_bias / dt_proj BEFORE D so 'mixer.dt_proj' / 'mixer.dt_bias' are never mislabeled as 'D'
    if "dt_bias" in nl or "dt_proj" in nl:
        return "dt_proj"
    if "a_log" in nl:
        return "A_log"
    if nl.endswith(".d") or ".d." in nl or nl == "d":
        return "D"
    if "conv1d" in nl:
        return "conv1d"
    if "x_proj" in nl:
        return "x_proj"
    if "in_proj" in nl:
        return "in_proj"
    if "out_proj" in nl:
        return "out_proj"
    if "gamma_f" in nl or "inv_sf" in nl or "norm" in nl or "ln_" in nl:
        return "norm"
    if "embed" in nl or "wte" in nl or "wpe" in nl or "lm_head" in nl:
        return "embed_head"
    if any(k in nl for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj", "c_attn", "c_proj", "c_fc")):
        return "transformer_proj"
    return "other"


def is_ssm_nonrotatable(name: str) -> bool:
    return classify_param_component(name) in ("A_log", "D", "dt_proj", "conv1d")


def is_ssm_core_with_norm(name: str) -> bool:
    return classify_param_component(name) in ("A_log", "D", "dt_proj", "conv1d", "norm")


# ---------------- Orthogonal / Hadamard Primitives ----------------

def build_sylvester_hadamard(size: int, dtype=torch.float64) -> torch.Tensor:
    assert size >= 1 and (size & (size - 1)) == 0, f"Hadamard size must be power of 2, got {size}"
    H = torch.tensor([[1.0]], dtype=dtype)
    while H.size(0) < size:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(size)


def largest_pow2_divisor(dim: int) -> int:
    b = 1
    while (b * 2) <= dim and dim % (b * 2) == 0:
        b *= 2
    return b


def fwht_block_lastdim(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Exact orthogonal Fast Walsh-Hadamard Transform along last dim in blocks of block_size (power of 2).
Requires ZERO stored matrix; self-inverse: FWHT(FWHT(x)) = x."""
    orig_shape = x.shape
    D = orig_shape[-1]
    assert D % block_size == 0
    y = x.reshape(-1, D // block_size, block_size)
    h = 1
    while h < block_size:
        y = y.reshape(-1, D // block_size, block_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape(orig_shape) * (1.0 / math.sqrt(block_size))


def make_structured_residual_factors(dim: int, seed: int = 1234, device="cuda") -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, int]:
    """Builds exact orthogonal Q_res = (U_{n_blk} kron H_b) @ diag(signs_res)
where b is the largest power-of-2 dividing dim, and n_blk = dim // b (1 for 1024/2048, 3 for 768/1536).
Returns (Q_res_fp64, U_fp64_or_None, signs_fp64, b).
Applying Q_res or Q_res^T online requires only FWHT(b), optional tiny (n_blk x n_blk) matmul, and signs!"""
    b = largest_pow2_divisor(dim)
    H = build_sylvester_hadamard(b, dtype=torch.float64)
    n_blk = dim // b
    if n_blk == 1:
        U = None
        Q = H
    else:
        g = torch.Generator().manual_seed(seed)
        R = torch.randn((n_blk, n_blk), generator=g, dtype=torch.float64)
        U, _ = torch.linalg.qr(R)
        Q = torch.kron(U.contiguous(), H.contiguous())
    g2 = torch.Generator().manual_seed(seed + 7)
    signs = torch.where(torch.rand(dim, generator=g2) > 0.5, 1.0, -1.0).double()
    Q = (Q * signs.unsqueeze(0)).contiguous()
    return (
        Q.to(device=device),
        U.to(device=device) if U is not None else None,
        signs.to(device=device),
        b,
    )


def apply_structured_Q(x: torch.Tensor, U: Optional[torch.Tensor], signs: torch.Tensor, b: int, transpose: bool = False) -> torch.Tensor:
    """Applies x @ Q (transpose=False) or x @ Q^T (transpose=True) where Q = (U kron H_b) diag(signs)."""
    orig_shape = x.shape
    D = orig_shape[-1]
    n_blk = D // b
    if not transpose:
        # x @ (U kron H_b) @ diag(signs)
        y = fwht_block_lastdim(x, b)
        if U is not None:
            y = y.reshape(-1, n_blk, b)
            # Right-multiply block index by U: out[m, j, k] = sum_i y[m, i, k] * U[i, j]
            y = torch.einsum("mik,ij->mjk", y, U).reshape(orig_shape)
        return y * signs
    else:
        # x @ diag(signs) @ (U^T kron H_b)
        y = x * signs
        if U is not None:
            y = y.reshape(-1, n_blk, b)
            # Right-multiply block index by U^T: out[m, j, k] = sum_i y[m, i, k] * U[j, i]
            y = torch.einsum("mik,ji->mjk", y, U).reshape(orig_shape)
        return fwht_block_lastdim(y, b)


# ---------------- Zero-Parameter Shared-Unit RMSNorm Wrappers ----------------

class SharedUnitRMSNorm(MambaRMSNorm):
    """RMSNorm with a shared unit vector after folding its scale into a projection.

    The plain-list reference avoids registering duplicate buffers while retaining
    the original RMSNorm type required by fused normalization kernels."""
    def __init__(self, orig_norm: nn.Module, shared_ones_box: List[torch.Tensor]):
        nn.Module.__init__(self)
        self.eps = orig_norm.eps
        self.bias = None
        self.drop = getattr(orig_norm, "drop", None)
        # Keep reference inside a plain list so PyTorch does NOT register duplicate buffers per layer
        self._shared_ones_box = shared_ones_box

    @property
    def weight(self) -> torch.Tensor:
        return self._shared_ones_box[0]


class SharedUnitRMSNormGated(MambaRMSNormGated):
    """Subclass of Mamba-2's RMSNormGated with per-layer weight Parameter REMOVED after folding into out_proj."""
    def __init__(self, orig_norm: nn.Module, shared_ones_box: List[torch.Tensor]):
        nn.Module.__init__(self)
        self.eps = orig_norm.eps
        self.bias = None
        self.group_size = getattr(orig_norm, "group_size", None)
        self.norm_before_gate = getattr(orig_norm, "norm_before_gate", False)
        self._shared_ones_box = shared_ones_box

    @property
    def weight(self) -> torch.Tensor:
        return self._shared_ones_box[0]


class SharedUnitLlamaRMSNorm(nn.Module):
    """Zero-parameter RMSNorm for Llama/SmolLM2 after folding weight into downstream projections."""
    def __init__(self, eps: float):
        super().__init__()
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hs = hidden_states.to(torch.float32)
        variance = hs.pow(2).mean(-1, keepdim=True)
        hs = hs * torch.rsqrt(variance + self.variance_epsilon)
        return hs.to(input_dtype)


# ---------------- Contractive Tied Embedding & LM Head ----------------

class TiedContractiveEmbedding(nn.Module):
    """Wraps embedding lookup when s_f = max(|gamma_f|, 1.0) is absorbed into the shared embedding/lm_head weight.
Computes: ((W_tied[ids] @ Q_res^T) * inv_sf) @ Q_res = E[ids] @ Q_res,
where 0 < inv_sf <= 1.0 is strictly contractive (never amplifies bit-flips)."""
    def __init__(
        self,
        tied_weight: nn.Parameter,
        inv_sf: torch.Tensor,
        U_res: Optional[torch.Tensor],
        signs_res: torch.Tensor,
        b_res: int,
    ):
        super().__init__()
        self.weight = tied_weight
        self.b_res = b_res
        dtype = tied_weight.dtype
        self.register_buffer("inv_sf", inv_sf.to(dtype).contiguous())
        self.register_buffer("signs_res", signs_res.to(dtype).contiguous())
        if U_res is not None:
            self.register_buffer("U_res", U_res.to(dtype).contiguous())
        else:
            self.U_res = None

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = F.embedding(input_ids, self.weight)
        in_dtype = x.dtype
        U = self.U_res.float() if self.U_res is not None else None
        s = self.signs_res.float()
        u = apply_structured_Q(x.float(), U, s, self.b_res, transpose=True)
        u = u * self.inv_sf.float()
        return apply_structured_Q(u, U, s, self.b_res, transpose=False).to(in_dtype)


class TiedRotatedLMHead(nn.Module):
    """Preserves EXACT weight tying between embedding.weight and lm_head.weight (0 extra bytes for lm_head!).
With Contractive Tied Decomposition s_f = max(|gamma_f|, 1.0), gamma_f_tilde = gamma_f / s_f in [-1, 1]:
  W_tied = (E * s_f) @ Q_res
  logits = (((u_f' @ Q_res^T) * gamma_f_tilde) @ Q_res) @ W_tied^T = (u_f * gamma_f) @ E^T
Both ends (inv_sf <= 1 at embedding, |gamma_f_tilde| <= 1 at lm_head) are purely contractive!"""
    def __init__(
        self,
        tied_weight: nn.Parameter,
        gamma_f: torch.Tensor,
        U_res: Optional[torch.Tensor],
        signs_res: torch.Tensor,
        b_res: int,
        bias: Optional[nn.Parameter] = None,
    ):
        super().__init__()
        self.weight = tied_weight  # Exact same nn.Parameter object as embedding.weight!
        self.bias = bias
        self.b_res = b_res
        dtype = tied_weight.dtype
        self.register_buffer("gamma_f", gamma_f.to(dtype).contiguous())
        self.register_buffer("signs_res", signs_res.to(dtype).contiguous())
        if U_res is not None:
            self.register_buffer("U_res", U_res.to(dtype).contiguous())
        else:
            self.U_res = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        U = self.U_res.float() if self.U_res is not None else None
        s = self.signs_res.float()
        u = apply_structured_Q(x.float(), U, s, self.b_res, transpose=True)
        u = u * self.gamma_f.float()
        y = apply_structured_Q(u, U, s, self.b_res, transpose=False).to(in_dtype)
        return F.linear(y, self.weight, self.bias)


# ---------------- Shared-Hadamard Online Input Rotation for Projections ----------------

class BlockHadamardLinear(nn.Module):
    """Online input rotation for linear projections (e.g., Mamba out_proj, Transformer o_proj/down_proj/c_proj/c_fc).
Supports:
  - rot_mode="block_hadamard": shares ONE single (B x B) H_blk buffer across all layers of same block size (32 KB for B=128)
  - rot_mode="fwht": 0 stored matrix (only per-layer signs)
  - rot_mode="full": per-layer dense (d_in x d_in) Q_in (kept only as heavy reference baseline)
Output side optionally absorbs Q_out^T offline at 0 runtime cost."""
    def __init__(
        self,
        orig_linear: nn.Module,
        Q_out: Optional[torch.Tensor],
        rot_mode: str = "block_hadamard",
        block_size: int = 128,
        seed: int = 2026,
        shared_H_box: Optional[List[torch.Tensor]] = None,
        is_conv1d_gpt2: bool = False,
    ):
        super().__init__()
        self.rot_mode = rot_mode
        dtype = orig_linear.weight.dtype
        device = orig_linear.weight.device

        # GPT-2 Conv1D stores weight transposed as (in_features, out_features)
        if is_conv1d_gpt2:
            W64 = orig_linear.weight.detach().T.double()  # (out, in)
        else:
            W64 = orig_linear.weight.detach().double()  # (out, in)
        d_out, d_in = W64.shape

        if rot_mode in ("block_hadamard", "fwht"):
            b = min(block_size, largest_pow2_divisor(d_in))
            while b > 1 and (d_in % b != 0 or (b & (b - 1)) != 0):
                b //= 2
            self.block_size = b
        else:
            self.block_size = d_in

        with torch.no_grad():
            W_out_rot = (Q_out.to(device=device, dtype=torch.float64).T @ W64) if Q_out is not None else W64

            g = torch.Generator().manual_seed(seed)
            signs = torch.where(torch.rand(d_in, generator=g) > 0.5, 1.0, -1.0).to(device=device, dtype=torch.float64)
            self.register_buffer("signs", signs.to(dtype).contiguous())

            if rot_mode == "full":
                Q_in64, _, _, _ = make_structured_residual_factors(d_in, seed=seed, device=device)
                self.register_buffer("Q_in", Q_in64.to(dtype).contiguous())
                self._shared_H_box = None
                W_new = (W_out_rot @ Q_in64).to(dtype)
            elif rot_mode == "block_hadamard":
                H_blk64 = build_sylvester_hadamard(self.block_size, dtype=torch.float64).to(device)
                if shared_H_box is not None and shared_H_box[0].size(0) == self.block_size:
                    self._shared_H_box = shared_H_box
                    self.H_blk_local = None
                else:
                    self._shared_H_box = None
                    self.register_buffer("H_blk_local", H_blk64.to(dtype).contiguous())
                W_s = W_out_rot * signs.unsqueeze(0)
                W_blk = W_s.reshape(d_out, d_in // self.block_size, self.block_size)
                W_new = torch.matmul(W_blk, H_blk64).reshape_as(W_s).to(dtype)
            elif rot_mode == "fwht":
                self._shared_H_box = None
                self.H_blk_local = None
                W_s = W_out_rot * signs.unsqueeze(0)
                W_new = fwht_block_lastdim(W_s, self.block_size).to(dtype)
            else:
                raise ValueError(rot_mode)

            self.weight = nn.Parameter(W_new.contiguous())
            if hasattr(orig_linear, "bias") and orig_linear.bias is not None:
                b64 = orig_linear.bias.detach().double()
                b_new = (b64 @ Q_out.to(device=device, dtype=torch.float64)).to(dtype) if Q_out is not None else b64.to(dtype)
                self.bias = nn.Parameter(b_new.contiguous())
            else:
                self.bias = None

    def _get_H_blk(self) -> torch.Tensor:
        if self._shared_H_box is not None:
            return self._shared_H_box[0]
        return self.H_blk_local

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rot_mode == "full":
            xr = x @ self.Q_in
        elif self.rot_mode == "block_hadamard":
            xs = x * self.signs
            B = self.block_size
            xr = torch.matmul(xs.reshape(*xs.shape[:-1], xs.shape[-1] // B, B), self._get_H_blk()).reshape_as(xs)
        else:  # fwht
            xr = fwht_block_lastdim(x * self.signs, self.block_size)
        return F.linear(xr, self.weight, self.bias)


# ---------------- Full Equivalence-Preserving Model Transforms ----------------

def apply_mambaguard_transform(
    model: nn.Module,
    model_family: str,
    device: torch.device,
    fold_norms: bool = True,
    fold_mixer_norm: bool = True,
    rotate: bool = True,
    out_rot_mode: str = "block_hadamard",
    block_size: int = 128,
    rot_seed: int = 0,
):
    """Apply norm folding and orthogonal rotations after selecting device and dtype.

    Mamba and Llama retain tied embedding and output weights through Contractive
    Tied Decomposition. Shared unit scales and Hadamard matrices are counted as
    protected constants. Set fold_mixer_norm=False for the final Mamba-2 setup.
    GPT-2 uses online projection rotations because LayerNorm subtracts the mean;
    its separate output weight is included in the storage accounting.
    rot_seed offsets the residual and projection seeds; zero is the default."""
    if model_family in ("mamba1", "mamba2"):
        bb = model.backbone
        d_model = bb.embedding.weight.shape[1]
        dtype = bb.embedding.weight.dtype

        if rotate:
            Q_res64, U_res64, signs_res64, b_res = make_structured_residual_factors(d_model, seed=1000 + d_model + rot_seed * 997, device=device)
        else:
            Q_res64 = torch.eye(d_model, device=device, dtype=torch.float64)
            U_res64, signs_res64, b_res = None, torch.ones(d_model, device=device, dtype=torch.float64), 1

        # Shared single read-only unit_gamma buffer for folded RMSNorms (accounted in Protected Constants!)
        if fold_norms:
            bb.register_buffer("_mg_unit_gamma_res", torch.ones(d_model, device=device, dtype=dtype))
            shared_res_box = [bb._mg_unit_gamma_res]

        shared_H_box = None
        if rotate and out_rot_mode == "block_hadamard":
            d_in0 = bb.layers[0].mixer.out_proj.in_features
            b0 = min(block_size, largest_pow2_divisor(d_in0))
            H0 = build_sylvester_hadamard(b0, dtype=torch.float64).to(device=device, dtype=dtype).contiguous()
            bb.register_buffer("_mg_shared_H_blk", H0)
            shared_H_box = [bb._mg_shared_H_blk]

        shared_inner_box = None
        with torch.no_grad():
            # 1. Contractive Tied Decomposition: s_f = max(|gamma_f|, 1.0) absorbed into tied weight!
            if rotate:
                orig_emb_w = bb.embedding.weight.detach().double()
                gamma_f64 = bb.norm_f.weight.detach().double()
                sf64 = torch.clamp(gamma_f64.abs(), min=1.0)
                gamma_f_tilde64 = gamma_f64 / sf64
                inv_sf64 = 1.0 / sf64
                bb.embedding.weight.copy_(((orig_emb_w * sf64.unsqueeze(0)) @ Q_res64).to(dtype).contiguous())
                tied_w = bb.embedding.weight
                bb.embedding = TiedContractiveEmbedding(
                    tied_weight=tied_w,
                    inv_sf=inv_sf64,
                    U_res=U_res64,
                    signs_res=signs_res64,
                    b_res=b_res,
                )
                if fold_norms:
                    bb.norm_f = SharedUnitRMSNorm(bb.norm_f, shared_res_box)
                else:
                    bb.norm_f = SharedUnitRMSNorm(bb.norm_f, [torch.ones(d_model, device=device, dtype=dtype)])
                model.lm_head = TiedRotatedLMHead(
                    tied_weight=tied_w,
                    gamma_f=gamma_f_tilde64,
                    U_res=U_res64,
                    signs_res=signs_res64,
                    b_res=b_res,
                    bias=model.lm_head.bias,
                )
            else:
                model.lm_head.weight = bb.embedding.weight

            # 2. Layers
            for li, layer in enumerate(bb.layers):
                mx = layer.mixer
                if rotate:
                    if hasattr(mx, "use_fast_path"):
                        mx.use_fast_path = False
                    if hasattr(mx, "use_mem_eff_path"):
                        mx.use_mem_eff_path = False

                if fold_norms:
                    gamma_l = layer.norm.weight.detach().double()
                    W_in = mx.in_proj.weight.detach().double()
                    W_in_new = (W_in * gamma_l.unsqueeze(0))
                    if rotate:
                        W_in_new = W_in_new @ Q_res64
                    mx.in_proj.weight.copy_(W_in_new.to(dtype))
                    layer.norm = SharedUnitRMSNorm(layer.norm, shared_res_box)
                elif rotate:
                    raise ValueError("Residual rotation requires folding outer RMSNorms.")

                if fold_norms and fold_mixer_norm and hasattr(mx, "norm") and hasattr(mx.norm, "weight") and mx.norm.weight is not None:
                    g_mx = mx.norm.weight.detach().double()
                    mx.out_proj.weight.copy_((mx.out_proj.weight.detach().double() * g_mx.unsqueeze(0)).to(dtype))
                    if shared_inner_box is None:
                        bb.register_buffer("_mg_unit_gamma_inner", torch.ones(g_mx.numel(), device=device, dtype=dtype))
                        shared_inner_box = [bb._mg_unit_gamma_inner]
                    mx.norm = SharedUnitRMSNormGated(mx.norm, shared_inner_box)

                if rotate:
                    mx.out_proj = BlockHadamardLinear(
                        mx.out_proj,
                        Q_out=Q_res64,
                        rot_mode=out_rot_mode,
                        block_size=block_size,
                        seed=2000 + li + rot_seed * 997,
                        shared_H_box=shared_H_box,
                    )

    elif model_family == "llama":
        # Fair RMSNorm Transformer control (e.g., SmolLM2-135M)
        bb = model.model
        d_model = bb.embed_tokens.weight.shape[1]
        dtype = bb.embed_tokens.weight.dtype
        Q_res64, U_res64, signs_res64, b_res = make_structured_residual_factors(d_model, seed=1000 + d_model, device=device)

        shared_H_attn = None
        shared_H_mlp = None
        if rotate and out_rot_mode == "block_hadamard":
            d_attn = bb.layers[0].self_attn.o_proj.in_features
            d_mlp = bb.layers[0].mlp.down_proj.in_features
            b_a = min(block_size, largest_pow2_divisor(d_attn))
            b_m = min(block_size, largest_pow2_divisor(d_mlp))
            bb.register_buffer("_mg_shared_H_attn", build_sylvester_hadamard(b_a, dtype=torch.float64).to(device=device, dtype=dtype).contiguous())
            shared_H_attn = [bb._mg_shared_H_attn]
            if b_m == b_a:
                shared_H_mlp = shared_H_attn
            else:
                bb.register_buffer("_mg_shared_H_mlp", build_sylvester_hadamard(b_m, dtype=torch.float64).to(device=device, dtype=dtype).contiguous())
                shared_H_mlp = [bb._mg_shared_H_mlp]

        with torch.no_grad():
            if rotate:
                orig_emb = bb.embed_tokens.weight.detach().double()
                gamma_f64 = bb.norm.weight.detach().double()
                sf64 = torch.clamp(gamma_f64.abs(), min=1.0)
                gamma_f_tilde64 = gamma_f64 / sf64
                inv_sf64 = 1.0 / sf64
                bb.embed_tokens.weight.copy_(((orig_emb * sf64.unsqueeze(0)) @ Q_res64).to(dtype).contiguous())
                tied_w = bb.embed_tokens.weight
                bb.embed_tokens = TiedContractiveEmbedding(
                    tied_weight=tied_w,
                    inv_sf=inv_sf64,
                    U_res=U_res64,
                    signs_res=signs_res64,
                    b_res=b_res,
                )
                bb.norm = SharedUnitLlamaRMSNorm(bb.norm.variance_epsilon)
                model.lm_head = TiedRotatedLMHead(
                    tied_weight=tied_w,
                    gamma_f=gamma_f_tilde64,
                    U_res=U_res64,
                    signs_res=signs_res64,
                    b_res=b_res,
                    bias=model.lm_head.bias,
                )

            for li, layer in enumerate(bb.layers):
                if fold_norms:
                    g1 = layer.input_layernorm.weight.detach().double()
                    for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                        W = proj.weight.detach().double() * g1.unsqueeze(0)
                        if rotate:
                            W = W @ Q_res64
                        proj.weight.copy_(W.to(dtype))
                    layer.input_layernorm = SharedUnitLlamaRMSNorm(layer.input_layernorm.variance_epsilon)

                    g2 = layer.post_attention_layernorm.weight.detach().double()
                    for proj in (layer.mlp.gate_proj, layer.mlp.up_proj):
                        W = proj.weight.detach().double() * g2.unsqueeze(0)
                        if rotate:
                            W = W @ Q_res64
                        proj.weight.copy_(W.to(dtype))
                    layer.post_attention_layernorm = SharedUnitLlamaRMSNorm(layer.post_attention_layernorm.variance_epsilon)

                if rotate:
                    layer.self_attn.o_proj = BlockHadamardLinear(
                        layer.self_attn.o_proj, Q_out=Q_res64, rot_mode=out_rot_mode,
                        block_size=block_size, seed=2000 + li * 2, shared_H_box=shared_H_attn,
                    )
                    layer.mlp.down_proj = BlockHadamardLinear(
                        layer.mlp.down_proj, Q_out=Q_res64, rot_mode=out_rot_mode,
                        block_size=block_size, seed=2001 + li * 2, shared_H_box=shared_H_mlp,
                    )

    elif model_family == "gpt2":
        # Fair GPT-2 control: online Block-Hadamard on ALL linear projections (c_attn, c_proj, c_fc) + tied lm_head!
        # LayerNorms cannot be folded due to mean subtraction; they remain explicit parameters and are counted in Protected Scope!
        tr = model.transformer
        d_model = tr.wte.weight.shape[1]
        dtype = tr.wte.weight.dtype
        b0 = min(block_size, largest_pow2_divisor(d_model))
        H0 = build_sylvester_hadamard(b0, dtype=torch.float64).to(device=device, dtype=dtype).contiguous()
        tr.register_buffer("_mg_shared_H_blk", H0)
        shared_H_box = [tr._mg_shared_H_blk]

        if rotate:
            for li, blk in enumerate(tr.h):
                blk.attn.c_attn = BlockHadamardLinear(
                    blk.attn.c_attn, Q_out=None, rot_mode=out_rot_mode, block_size=block_size,
                    seed=3000 + li * 4, shared_H_box=shared_H_box, is_conv1d_gpt2=True,
                )
                blk.attn.c_proj = BlockHadamardLinear(
                    blk.attn.c_proj, Q_out=None, rot_mode=out_rot_mode, block_size=block_size,
                    seed=3001 + li * 4, shared_H_box=shared_H_box, is_conv1d_gpt2=True,
                )
                blk.mlp.c_fc = BlockHadamardLinear(
                    blk.mlp.c_fc, Q_out=None, rot_mode=out_rot_mode, block_size=block_size,
                    seed=3002 + li * 4, shared_H_box=shared_H_box, is_conv1d_gpt2=True,
                )
                blk.mlp.c_proj = BlockHadamardLinear(
                    blk.mlp.c_proj, Q_out=None, rot_mode=out_rot_mode, block_size=block_size,
                    seed=3003 + li * 4, shared_H_box=shared_H_box, is_conv1d_gpt2=True,
                )
            # GPT-2 LayerNorm prevents offline residual rotation; wrapping lm_head unties it from wte (+31.02% bytes, counted in accounting).
            model.lm_head = BlockHadamardLinear(
                model.lm_head, Q_out=None, rot_mode=out_rot_mode, block_size=block_size,
                seed=3999 + rot_seed * 997, shared_H_box=shared_H_box, is_conv1d_gpt2=False,
            )


# ---------------- IEEE-754 Bit-Flip Primitives ----------------

def get_int_view(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
    if t.dtype == torch.float32:
        return t.view(torch.int32), 32
    if t.dtype in (torch.bfloat16, torch.float16):
        return t.view(torch.int16), 16
    raise ValueError(f"Unsupported float dtype: {t.dtype}")


def flip_bit_inplace(t: torch.Tensor, flat_idx: int, bit_pos: int):
    iv, nbits = get_int_view(t)
    flat = iv.view(-1)
    mask = 1 << bit_pos
    if nbits == 16 and bit_pos == 15:
        mask = -32768
    elif nbits == 32 and bit_pos == 31:
        mask = -2147483648
    flat[flat_idx] = flat[flat_idx] ^ mask


def simulate_flip_vec(vals: torch.Tensor, bit_pos: int) -> torch.Tensor:
    out = vals.clone()
    iv, nbits = get_int_view(out)
    mask = 1 << bit_pos
    if nbits == 16 and bit_pos == 15:
        mask = -32768
    elif nbits == 32 and bit_pos == 31:
        mask = -2147483648
    iv ^= mask
    return out


# ---------------- Transparent Byte-Level Storage Accounting ----------------

def unique_param_bytes(model: nn.Module) -> int:
    seen: Set[int] = set()
    tot = 0
    for _, p in model.named_parameters():
        ptr = p.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            tot += p.numel() * p.element_size()
    return tot


def unique_buffer_bytes(model: nn.Module, exclude_names: Optional[Set[str]] = None) -> int:
    seen: Set[int] = set()
    tot = 0
    for n, b in model.named_buffers():
        if exclude_names and n in exclude_names:
            continue
        ptr = b.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            tot += b.numel() * b.element_size()
    return tot


def check_weight_tying(model: nn.Module, model_family: str) -> bool:
    if model_family in ("mamba1", "mamba2"):
        return model.lm_head.weight.data_ptr() == model.backbone.embedding.weight.data_ptr()
    if model_family == "llama":
        return model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    if model_family == "gpt2":
        return model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()
    return False


# ---------------- Closed-Threat-Model Float Defense Guard ----------------

class FloatDefenseGuard:
    """Closed-threat-model defense guard with:
- ZERO hidden free protection on requires_grad=False params (all folded norms are parameterless).
- Explicit Protected Domain covering protected params + protected buffers (gamma_f, signs, shared H_blk, U_res, unit_gamma) + bounds.
- Option protect_buffers=False for explicit Buffer-Attack counter-evidence experiments!
- Vectorized zero-allocation-bloat apply_inplace() for fast check_every=1 online sanitization.
- Complete byte-level accounting (protected scope %, SECDED extra storage %, untie extra bytes)."""
    def __init__(
        self,
        model: nn.Module,
        defense_type: str,
        base_model_bytes: int,
        group_size: int = 64,
        margin: float = 1.05,
        seed: int = 42,
        protect_buffers: bool = True,
        matched_budget_bytes: Optional[int] = None,
    ):
        self.defense_type = defense_type
        self.group_size = group_size
        self.base_model_bytes = base_model_bytes
        self.protect_buffers = protect_buffers

        self.protected_param_names: Set[str] = set()
        self.protected_buffer_names: Set[str] = set()
        self.random_protected_indices: Dict[str, torch.Tensor] = {}
        self.random_protected_sets: Dict[str, Set[int]] = {}
        self.tensor_bounds: Dict[str, float] = {}
        self.group_bounds: Dict[str, torch.Tensor] = {}

        # Deduplicate tied weights by data_ptr when counting parameters
        all_params = list(model.named_parameters())
        unique_params: List[Tuple[str, nn.Parameter]] = []
        seen_ptrs: Set[int] = set()
        for n, p in all_params:
            if p.data_ptr() not in seen_ptrs:
                seen_ptrs.add(p.data_ptr())
                unique_params.append((n, p))

        # Verify ZERO hidden nontrainable parameters exist!
        nontrainable = [n for n, p in unique_params if not p.requires_grad]
        assert len(nontrainable) == 0, f"Unexpected nontrainable parameters (no free protection allowed!): {nontrainable}"

        # 1. Decide protected parameters
        if defense_type in ("ssm_ecc_only", "gb_plus_ssm_ecc_norot", "fold_gb_plus_ssm_ecc_norot", "mambaguard_full"):
            for n, p in unique_params:
                # For untransformed/fold-only Mamba or GPT-2, norms are explicit parameters -> protect SSM core + remaining norms
                # For transformed Mamba/Llama, outer norms are eliminated; only SSM core (A_log/D/dt_proj/conv1d) remains as params
                if is_ssm_core_with_norm(n):
                    self.protected_param_names.add(n)
        elif defense_type in ("random_ecc", "rot_g64_random_ecc_fair"):
            rng = np.random.default_rng(seed)
            # For rot_g64_random_ecc_fair: hold rotation buffers + group_bounds IDENTICAL to mambaguard_full,
            # and randomize ONLY the remaining protected parameter budget (= SSM core + remaining norm bytes)!
            if matched_budget_bytes is not None:
                target_bytes = matched_budget_bytes
            else:
                target_bytes = sum(p.numel() * p.element_size() for n, p in unique_params if is_ssm_core_with_norm(n))
            tot_bytes = sum(p.numel() * p.element_size() for _, p in unique_params)
            ratio = min(1.0, target_bytes / max(tot_bytes, 1))
            for n, p in unique_params:
                k = int(round(p.numel() * ratio))
                if k >= p.numel():
                    self.protected_param_names.add(n)
                elif k > 0:
                    chosen = rng.choice(p.numel(), size=k, replace=False)
                    chosen.sort()
                    self.random_protected_indices[n] = torch.tensor(chosen, device=p.device, dtype=torch.long)
                    self.random_protected_sets[n] = set(int(x) for x in chosen.tolist())

        # 2. Decide protected buffers (rotation constants, gamma_f, inv_sf, shared unit_gamma)
        rot_buffer_keywords = ("gamma_f", "inv_sf", "signs", "U_res", "H_blk", "Q_in", "_mg_unit_gamma", "_mg_shared_H")
        if protect_buffers and defense_type in ("mambaguard_full", "rot_g64_no_ecc", "rot_g64_random_ecc_fair", "fold_gb_plus_ssm_ecc_norot"):
            for bn, b in model.named_buffers():
                if any(k in bn for k in rot_buffer_keywords):
                    if defense_type == "rot_g64_no_ecc" and ("gamma_f" in bn or "inv_sf" in bn):
                        continue
                    self.protected_buffer_names.add(bn)

        # 3. Bounds metadata (only for unprotected parameters)
        use_tensor_bound = (defense_type == "range_clip")
        use_group_bound = defense_type in (
            "group_bound_only", "gb_plus_ssm_ecc_norot", "fold_gb_plus_ssm_ecc_norot",
            "rot_g64_no_ecc", "rot_g64_random_ecc_fair", "mambaguard_full",
        )
        with torch.no_grad():
            for n, p in unique_params:
                if n in self.protected_param_names:
                    continue
                if use_tensor_bound:
                    self.tensor_bounds[n] = max(float(p.detach().abs().max().item()) * margin, 1e-6)
                elif use_group_bound:
                    flat = p.detach().abs().reshape(-1)
                    pad = (group_size - (flat.numel() % group_size)) % group_size
                    fp = F.pad(flat, (0, pad), value=0.0) if pad > 0 else flat
                    # Store bounds in same dtype as weights (BF16/FP32) for accurate memory accounting
                    gb = (fp.view(-1, group_size).amax(dim=1).clamp(min=1e-6) * margin).to(p.dtype).contiguous()
                    self.group_bounds[n] = gb

        # 4. Complete Byte-Level Storage Accounting
        self.accounting = self._compute_accounting(model, unique_params)

    def _compute_accounting(self, model: nn.Module, unique_params: List[Tuple[str, nn.Parameter]]) -> Dict:
        cur_param_bytes = sum(p.numel() * p.element_size() for _, p in unique_params)
        untie_extra_bytes = max(0, cur_param_bytes - self.base_model_bytes)

        prot_param_bytes = 0
        prot_param_elems = 0
        tot_param_elems = sum(p.numel() for _, p in unique_params)
        for n, p in unique_params:
            if n in self.protected_param_names:
                prot_param_bytes += p.numel() * p.element_size()
                prot_param_elems += p.numel()
            elif n in self.random_protected_indices:
                k = int(self.random_protected_indices[n].numel())
                prot_param_bytes += k * p.element_size()
                prot_param_elems += k

        seen_buf_ptrs: Set[int] = set()
        prot_buf_bytes = 0
        all_rot_buf_bytes = 0
        for bn, b in model.named_buffers():
            ptr = b.data_ptr()
            if ptr in seen_buf_ptrs:
                continue
            seen_buf_ptrs.add(ptr)
            sz = b.numel() * b.element_size()
            if any(k in bn for k in ("gamma_f", "inv_sf", "signs", "U_res", "H_blk", "Q_in", "_mg_unit_gamma", "_mg_shared_H")):
                all_rot_buf_bytes += sz
            if bn in self.protected_buffer_names:
                prot_buf_bytes += sz

        meta_bytes = 0
        meta_scalars = 0
        for _, _v in self.tensor_bounds.items():
            meta_bytes += 4
            meta_scalars += 1
        for _, gb in self.group_bounds.items():
            meta_bytes += gb.numel() * gb.element_size()
            meta_scalars += gb.numel()

        total_protected_scope_bytes = prot_param_bytes + prot_buf_bytes + meta_bytes
        # Deployment estimate assuming ideal trusted region with SECDED 12.5% parity overhead
        secded_parity_bytes = int(math.ceil(total_protected_scope_bytes * 0.125))
        extra_storage_bytes_secded = untie_extra_bytes + all_rot_buf_bytes + meta_bytes + secded_parity_bytes
        # Software simulation resident extra bytes (guard holds clean copies of protected params + buffers + random indices + bounds)
        rand_idx_bytes = sum(t.numel() * t.element_size() for t in self.random_protected_indices.values())
        sim_backup_bytes = prot_param_bytes + prot_buf_bytes
        sim_total_extra_bytes = untie_extra_bytes + all_rot_buf_bytes + meta_bytes + sim_backup_bytes + rand_idx_bytes

        denom = max(self.base_model_bytes, 1)
        return {
            "base_model_bytes": self.base_model_bytes,
            "cur_param_bytes": cur_param_bytes,
            "untie_extra_bytes": untie_extra_bytes,
            "untie_extra_pct": round(untie_extra_bytes / denom * 100.0, 4),
            "prot_param_bytes": prot_param_bytes,
            "prot_param_pct": round(prot_param_bytes / denom * 100.0, 4),
            "prot_buf_bytes": prot_buf_bytes,
            "all_rot_buf_bytes": all_rot_buf_bytes,
            "rot_buf_pct": round(all_rot_buf_bytes / denom * 100.0, 4),
            "meta_bytes": meta_bytes,
            "meta_pct": round(meta_bytes / denom * 100.0, 4),
            "total_protected_scope_bytes": total_protected_scope_bytes,
            "total_protected_scope_pct": round(total_protected_scope_bytes / denom * 100.0, 4),
            "secded_parity_bytes": secded_parity_bytes,
            "extra_storage_bytes_secded": extra_storage_bytes_secded,
            "extra_storage_pct_secded": round(extra_storage_bytes_secded / denom * 100.0, 4),
            "sim_backup_bytes": sim_backup_bytes,
            "sim_rand_idx_bytes": rand_idx_bytes,
            "sim_total_extra_bytes": sim_total_extra_bytes,
            "sim_total_extra_pct": round(sim_total_extra_bytes / denom * 100.0, 4),
            "tot_param_elems": tot_param_elems,
            "prot_param_elems": prot_param_elems,
            "meta_scalars": meta_scalars,
        }

    def is_param_protected(self, name: str, flat_idx: int) -> bool:
        if name in self.protected_param_names:
            return True
        if name in self.random_protected_sets:
            return flat_idx in self.random_protected_sets[name]
        return False

    def is_buffer_protected(self, name: str) -> bool:
        return name in self.protected_buffer_names

    def sanitize_vec(self, name: str, flat_idxs: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        if name in self.tensor_bounds:
            b = self.tensor_bounds[name]
            bad = (~torch.isfinite(vals)) | (vals.abs() > b)
            return torch.where(bad, torch.zeros_like(vals), vals)
        if name in self.group_bounds:
            gb = self.group_bounds[name]
            eb = gb[torch.div(flat_idxs, self.group_size, rounding_mode="floor")]
            bad = (~torch.isfinite(vals)) | (vals.abs() > eb)
            return torch.where(bad, torch.zeros_like(vals), vals)
        return vals

    @torch.no_grad()
    def apply_inplace(
        self,
        model: nn.Module,
        clean_param_backup: Dict[str, torch.Tensor],
        clean_buf_backup: Optional[Dict[str, torch.Tensor]] = None,
    ):
        """1-pass write-on-fault Triton sanitization (zero CPU-GPU sync, ~0.3ms for 130M params!)."""
        seen_ptrs: Set[int] = set()
        G = self.group_size
        for n, p in model.named_parameters():
            ptr = p.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            if n in self.protected_param_names:
                p.data.copy_(clean_param_backup[n])
                continue
            if n in self.random_protected_indices:
                idx_t = self.random_protected_indices[n]
                p.data.view(-1)[idx_t] = clean_param_backup[n].view(-1)[idx_t]
            if n in self.tensor_bounds:
                b = float(self.tensor_bounds[n])
                if HAS_TRITON_GUARD and p.is_cuda and p.is_contiguous():
                    nel = p.numel()
                    _tensor_bound_sanitize_kernel[(triton.cdiv(nel, 1024),)](p.data, b, nel, BLOCK_SIZE=1024)
                else:
                    bad = (~torch.isfinite(p.data)) | (p.data.abs() > b)
                    p.data.masked_fill_(bad, 0.0)
            elif n in self.group_bounds:
                gb = self.group_bounds[n]
                if HAS_TRITON_GUARD and p.is_cuda and p.is_contiguous():
                    nel = p.numel()
                    _group_bound_sanitize_kernel[(triton.cdiv(nel, 1024),)](p.data, gb, nel, GROUP_SIZE=G, BLOCK_SIZE=1024)
                else:
                    flat = p.data.reshape(-1)
                    n_full = (flat.numel() // G) * G
                    if n_full > 0:
                        mat = flat[:n_full].view(-1, G)
                        bmat = gb[:n_full // G].unsqueeze(1)
                        bad = (~torch.isfinite(mat)) | (mat.abs() > bmat)
                        mat.masked_fill_(bad, 0.0)
                    if n_full < flat.numel():
                        tail = flat[n_full:]
                        btail = gb[-1]
                        bad_t = (~torch.isfinite(tail)) | (tail.abs() > btail)
                        tail.masked_fill_(bad_t, 0.0)

        if clean_buf_backup is not None and self.protected_buffer_names:
            for bn, b in model.named_buffers():
                if bn in self.protected_buffer_names and bn in clean_buf_backup:
                    b.data.copy_(clean_buf_backup[bn])


# ---------------- Simulated W8A16 INT8 Linear ----------------

class Int8Linear(nn.Module):
    """Simulate symmetric per-channel W8A16 weight-only quantization.

    Initialize and restore the floating-point proxy from the same stored integer
    weights and scales. Matrix multiplication uses dequantized floating-point
    weights; this is not a dedicated integer inference kernel."""
    def __init__(self, orig_module: nn.Module):
        super().__init__()
        W = orig_module.weight.detach().float()
        self.out_dtype = orig_module.weight.dtype
        scale_f32 = (W.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-8)
        scale_stored = scale_f32.to(self.out_dtype).contiguous()
        # Quantize using the EXACT stored scale so init and restore are bit-identical!
        qw = torch.clamp(torch.round(W / scale_stored.float().clamp(min=1e-8)), -127, 127).to(torch.int8).contiguous()
        self.register_buffer("qweight", qw)
        self.register_buffer("scale", scale_stored)
        self.weight = nn.Parameter((qw.float() * scale_stored.float()).to(self.out_dtype).contiguous())

        if hasattr(orig_module, "bias") and orig_module.bias is not None:
            self.bias = nn.Parameter(orig_module.bias.detach().clone())
        else:
            self.bias = None

        # Carry through rotation info if wrapping BlockHadamardLinear or TiedRotatedLMHead
        self.is_tied_rotated_lm = isinstance(orig_module, TiedRotatedLMHead)
        if self.is_tied_rotated_lm:
            self.b_res = orig_module.b_res
            self.register_buffer("gamma_f", orig_module.gamma_f.clone())
            self.register_buffer("signs_res", orig_module.signs_res.clone())
            if orig_module.U_res is not None:
                self.register_buffer("U_res", orig_module.U_res.clone())
            else:
                self.U_res = None
            self.rot_mode = None
        else:
            self.rot_mode = getattr(orig_module, "rot_mode", None)
            self.block_size = getattr(orig_module, "block_size", 128)
            self._shared_H_box = getattr(orig_module, "_shared_H_box", None)
            if hasattr(orig_module, "signs"):
                self.register_buffer("signs", orig_module.signs.clone())
            if hasattr(orig_module, "H_blk_local") and orig_module.H_blk_local is not None:
                self.register_buffer("H_blk_local", orig_module.H_blk_local.clone())
            else:
                self.H_blk_local = None
            if hasattr(orig_module, "Q_in"):
                self.register_buffer("Q_in", orig_module.Q_in.clone())

    def sync_float_from_qweight(self):
        with torch.no_grad():
            self.weight.data.copy_((self.qweight.float() * self.scale.float()).to(self.out_dtype))

    def _get_H_blk(self) -> torch.Tensor:
        if self._shared_H_box is not None:
            return self._shared_H_box[0]
        return self.H_blk_local

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_tied_rotated_lm:
            in_dtype = x.dtype
            U = self.U_res.float() if self.U_res is not None else None
            s = self.signs_res.float()
            u = apply_structured_Q(x.float(), U, s, self.b_res, transpose=True)
            u = u * self.gamma_f.float()
            x = apply_structured_Q(u, U, s, self.b_res, transpose=False).to(in_dtype)
        elif self.rot_mode == "full":
            x = x @ self.Q_in
        elif self.rot_mode == "block_hadamard":
            xs = x * self.signs
            B = self.block_size
            x = torch.matmul(xs.reshape(*xs.shape[:-1], xs.shape[-1] // B, B), self._get_H_blk()).reshape_as(xs)
        elif self.rot_mode == "fwht":
            x = fwht_block_lastdim(x * self.signs, self.block_size)
        return F.linear(x, self.weight, self.bias)


def quantize_model_int8_linear(model: nn.Module):
    """Quantize linear projections (in_proj, out_proj, x_proj, lm_head) to simulated W8A16 Int8Linear."""
    if hasattr(model, "lm_head"):
        model.lm_head = Int8Linear(model.lm_head)
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        for layer in model.backbone.layers:
            mx = layer.mixer
            if hasattr(mx, "use_fast_path"):
                mx.use_fast_path = False
            if hasattr(mx, "use_mem_eff_path"):
                mx.use_mem_eff_path = False
            mx.in_proj = Int8Linear(mx.in_proj)
            mx.out_proj = Int8Linear(mx.out_proj)
            if hasattr(mx, "x_proj"):
                mx.x_proj = Int8Linear(mx.x_proj)
