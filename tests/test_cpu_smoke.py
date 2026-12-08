"""Deterministic CPU checks requiring only NumPy and PyTorch."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from torch import nn
from torch.nn import functional as F

from mambaguard.core import (
    BlockHadamardLinear,
    FloatDefenseGuard,
    TiedContractiveEmbedding,
    TiedRotatedLMHead,
    apply_structured_Q,
    build_sylvester_hadamard,
    fwht_block_lastdim,
    make_structured_residual_factors,
    unique_param_bytes,
)


class CpuSmokeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)

    def test_contractive_tied_decomposition(self):
        for dim in (8, 12):
            with self.subTest(dim=dim):
                embedding = torch.randn(19, dim)
                gamma = torch.linspace(-3.0, 3.0, dim)
                gamma[dim // 2] = 0.0
                scale = gamma.abs().clamp(min=1.0)
                inverse = scale.reciprocal()
                gamma_scaled = gamma / scale
                q, u, signs, block = make_structured_residual_factors(dim, device="cpu")
                weight = nn.Parameter(((embedding.double() * scale.double()) @ q).float())
                emb = TiedContractiveEmbedding(weight, inverse, u, signs, block)
                bias = nn.Parameter(torch.randn(19))
                head = TiedRotatedLMHead(weight, gamma_scaled, u, signs, block, bias)
                self.assertIs(emb.weight, head.weight)
                self.assertTrue(bool(((inverse > 0) & (inverse <= 1)).all()))
                self.assertTrue(bool((gamma_scaled.abs() <= 1).all()))
                ids = torch.tensor([[0, 7, 18], [3, 5, 1]])
                expected_emb = (F.embedding(ids, embedding).double() @ q).float()
                torch.testing.assert_close(emb(ids), expected_emb, rtol=2e-5, atol=3e-6)
                hidden = torch.randn(2, 3, dim)
                rotated_hidden = (hidden.double() @ q).float()
                expected_logits = F.linear(hidden * gamma, embedding, bias)
                torch.testing.assert_close(head(rotated_hidden), expected_logits, rtol=2e-5, atol=2e-5)

    def test_hadamard_and_structured_orthogonality(self):
        for block in (1, 2, 8, 128):
            with self.subTest(block=block):
                h = build_sylvester_hadamard(block)
                torch.testing.assert_close(h.T @ h, torch.eye(block, dtype=torch.float64), rtol=1e-12, atol=1e-12)
                x = torch.randn(2, 3 * block, dtype=torch.float64)
                expected = (x.reshape(2, 3, block) @ h).reshape_as(x)
                actual = fwht_block_lastdim(x, block)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
                torch.testing.assert_close(fwht_block_lastdim(actual, block), x, rtol=1e-12, atol=1e-12)
        for dim in (8, 12, 15):
            q, u, signs, block = make_structured_residual_factors(dim, device="cpu")
            torch.testing.assert_close(q.T @ q, torch.eye(dim, dtype=torch.float64), rtol=1e-12, atol=1e-12)
            x = torch.randn(2, dim, dtype=torch.float64)
            for transpose in (False, True):
                actual = apply_structured_Q(x, u, signs, block, transpose=transpose)
                torch.testing.assert_close(actual, x @ (q.T if transpose else q), rtol=1e-12, atol=1e-12)

    def test_block_linear_equivalence(self):
        layer = nn.Linear(12, 8, bias=True).double()
        x = torch.randn(2, 3, 12, dtype=torch.float64)
        q, _, _, _ = make_structured_residual_factors(8, device="cpu")
        for mode in ("block_hadamard", "fwht", "full"):
            with self.subTest(mode=mode):
                rotated = BlockHadamardLinear(layer, q, rot_mode=mode, block_size=4)
                torch.testing.assert_close(rotated(x), layer(x) @ q, rtol=1e-12, atol=1e-12)

    def test_group_bounds_and_partial_groups(self):
        for dtype in (torch.float32, torch.bfloat16):
            for length in (1, 63, 64, 65, 129):
                with self.subTest(dtype=dtype, length=length):
                    model = nn.Module()
                    model.register_parameter("weight", nn.Parameter(torch.linspace(-2, 2, length, dtype=dtype)))
                    clean = model.weight.detach().clone()
                    guard = FloatDefenseGuard(model, "group_bound_only", unique_param_bytes(model), group_size=64)
                    expected_bounds = torch.stack([
                        clean[start:start + 64].abs().max().clamp(min=1e-6) * 1.05
                        for start in range(0, length, 64)
                    ]).to(dtype)
                    torch.testing.assert_close(guard.group_bounds["weight"], expected_bounds, rtol=0, atol=0)
                    guard.apply_inplace(model, {})
                    torch.testing.assert_close(model.weight, clean, rtol=0, atol=0)
                    indexes = torch.arange(length)
                    bounds = expected_bounds[indexes // 64]
                    values = clean.clone()
                    faults = (float("nan"), float("inf"), float("-inf"), 1000.0, -1000.0)
                    for index, value in zip(sorted(set([0, length // 2, length - 1, min(1, length - 1), min(2, length - 1)])), faults):
                        values[index] = value
                    bad = ~torch.isfinite(values) | (values.abs() > bounds)
                    expected = torch.where(bad, torch.zeros_like(values), values)
                    torch.testing.assert_close(guard.sanitize_vec("weight", indexes, values), expected, rtol=0, atol=0)
                    with torch.no_grad():
                        model.weight.copy_(values)
                    guard.apply_inplace(model, {})
                    torch.testing.assert_close(model.weight, expected, rtol=0, atol=0)
                    # Bounds preserve values at the threshold and cannot detect a sign-only change.
                    torch.testing.assert_close(guard.sanitize_vec("weight", indexes, bounds), bounds, rtol=0, atol=0)
                    torch.testing.assert_close(guard.sanitize_vec("weight", indexes, -clean), -clean, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
