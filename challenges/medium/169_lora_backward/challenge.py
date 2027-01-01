import ctypes
from typing import Any, Dict, List

import torch
from core.challenge_base import ChallengeBase


class Challenge(ChallengeBase):
    name = "LoRA Backward"
    # dA and dB are sums over every token (8,192 terms on the performance case, where |dA| reaches
    # ~1,600 and |dB| ~1,000). Against a float64 recomputation, float32 results in any summation
    # order (cuBLAS-style, token-chunked split-K, one sequential accumulator over all tokens) use
    # at most ~12% of the atol + rtol * |ref| budget. Rounding x / dy / A / B to FP16 exceeds it
    # by 5-33x (BF16 by 40-300x), and storing h / g in FP16 by 4-19x. Forgetting or doubling
    # lora_scale, overwriting dx, or dropping a token chunk misses by orders of magnitude more.
    atol = 1e-02
    rtol = 1e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        dy: torch.Tensor,
        dx: torch.Tensor,
        dA: torch.Tensor,
        dB: torch.Tensor,
        num_tokens: int,
        d_in: int,
        d_out: int,
        rank: int,
        lora_scale: float,
    ):
        assert x.shape == (num_tokens, d_in)
        assert A.shape == (rank, d_in)
        assert B.shape == (d_out, rank)
        assert dy.shape == (num_tokens, d_out)
        assert dx.shape == (num_tokens, d_in)
        assert dA.shape == (rank, d_in)
        assert dB.shape == (d_out, rank)
        for t in (x, A, B, dy, dx, dA, dB):
            assert t.dtype == torch.float32

        # Forward was y = x W^T + s * (x A^T) B^T with W frozen.
        h = torch.mm(x, A.t())  # (num_tokens, rank): LoRA hidden activations (recomputed)
        g = torch.mm(dy, B)  # (num_tokens, rank): gradient w.r.t. h, divided by s

        dA.copy_(lora_scale * torch.mm(g.t(), x))
        dB.copy_(lora_scale * torch.mm(dy.t(), h))
        # dx already holds the frozen base-path gradient dy @ W; accumulate the LoRA path.
        dx.add_(lora_scale * torch.mm(g, A))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "x": (ctypes.POINTER(ctypes.c_float), "in"),
            "A": (ctypes.POINTER(ctypes.c_float), "in"),
            "B": (ctypes.POINTER(ctypes.c_float), "in"),
            "dy": (ctypes.POINTER(ctypes.c_float), "in"),
            "dx": (ctypes.POINTER(ctypes.c_float), "inout"),
            "dA": (ctypes.POINTER(ctypes.c_float), "out"),
            "dB": (ctypes.POINTER(ctypes.c_float), "out"),
            "num_tokens": (ctypes.c_int, "in"),
            "d_in": (ctypes.c_int, "in"),
            "d_out": (ctypes.c_int, "in"),
            "rank": (ctypes.c_int, "in"),
            "lora_scale": (ctypes.c_float, "in"),
        }

    def _pack(self, x, A, B, dy, dx, lora_scale) -> Dict[str, Any]:
        num_tokens, d_in = x.shape
        d_out, rank = B.shape
        dev, f32 = self.device, torch.float32
        return {
            "x": x.to(device=dev, dtype=f32),
            "A": A.to(device=dev, dtype=f32),
            "B": B.to(device=dev, dtype=f32),
            "dy": dy.to(device=dev, dtype=f32),
            "dx": dx.to(device=dev, dtype=f32),
            # dA / dB are not zero-initialized: solutions that accumulate partial sums
            # (split-K over tokens, atomics) must initialize them first.
            "dA": torch.full((rank, d_in), 123.0, device=dev, dtype=f32),
            "dB": torch.full((d_out, rank), 123.0, device=dev, dtype=f32),
            "num_tokens": num_tokens,
            "d_in": d_in,
            "d_out": d_out,
            "rank": rank,
            "lora_scale": lora_scale,
        }

    def _build(
        self,
        num_tokens: int,
        d_in: int,
        d_out: int,
        rank: int,
        lora_scale: float = 2.0,
        seed: int = 0,
        x_range=(-1.0, 1.0),
        dy_range=(-1.0, 1.0),
        w_range=(-0.1, 0.1),
    ) -> Dict[str, Any]:
        # Generated on CPU so the data is identical on every device.
        gen = torch.Generator().manual_seed(seed)

        def uni(shape, lo_hi):
            lo, hi = lo_hi
            return torch.rand(shape, generator=gen, dtype=torch.float32) * (hi - lo) + lo

        x = uni((num_tokens, d_in), x_range)
        A = uni((rank, d_in), w_range)
        B = uni((d_out, rank), w_range)
        dy = uni((num_tokens, d_out), dy_range)
        dx = uni((num_tokens, d_in), (-1.0, 1.0))
        return self._pack(x, A, B, dy, dx, lora_scale)

    def generate_example_test(self) -> Dict[str, Any]:
        x = torch.tensor([[1.0, 0.0, 2.0], [0.0, -1.0, 1.0]])
        A = torch.tensor([[1.0, 1.0, 0.0], [0.0, 1.0, -1.0]])
        B = torch.tensor([[1.0, 0.0], [-1.0, 2.0]])
        dy = torch.tensor([[1.0, 2.0], [3.0, 1.0]])
        dx = torch.tensor([[0.5, 0.0, -0.5], [1.0, 1.0, 1.0]])
        return self._pack(x, A, B, dy, dx, 0.5)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []

        # Hand-computed example (h = [[1,-2],[-1,-2]], g = [[-1,4],[2,2]]):
        # dA = [[-0.5,-1,0],[2,-1,5]], dB = [[-1,-4],[0.5,-3]], dx = [[0,1.5,-2.5],[2,3,0]].
        tests.append(self.generate_example_test())

        # Minimal: one token, d_in = d_out = rank = 1.
        tests.append(self._build(1, 1, 1, 1, lora_scale=3.0, seed=1))

        # d_in != d_out != rank (3, 5, 2) with lora_scale = 0.25: catches transposed A / B
        # indexing, swapped d_in / d_out strides, and applying lora_scale zero or two times
        # (s vs s^2 differ by 4x) on any of the three outputs.
        tests.append(self._build(4, 3, 5, 2, lora_scale=0.25, seed=2))

        # Zero upstream gradient: dA and dB must be exactly 0 (catches leaving the 123.0
        # garbage) and dx must equal its input unchanged (catches overwriting dx).
        zero_dy = self._build(16, 32, 24, 4, seed=3)
        zero_dy["dy"].zero_()
        tests.append(zero_dy)

        # Zero activations: h = 0 so dB = 0 and dA = 0, but the LoRA path still adds
        # s * (dy B) A to dx -- catches skipping the dx update when x (or h) is zero.
        zero_x = self._build(8, 16, 16, 4, seed=4)
        zero_x["x"].zero_()
        tests.append(zero_x)

        # All-negative x and dy with all-positive A, B: every term of every sum has the same
        # sign, so a dropped or double-counted token / column shows up as a large bias.
        tests.append(
            self._build(
                64,
                64,
                128,
                8,
                lora_scale=0.5,
                seed=5,
                x_range=(-1.0, -0.1),
                dy_range=(-1.0, -0.1),
                w_range=(0.01, 0.1),
            )
        )

        # Power-of-2 shapes.
        tests.append(self._build(256, 128, 256, 16, seed=6))

        # Non-power-of-2 dims and odd rank 7: exercises d_in / d_out tile tails and
        # implementations that assume rank is a multiple of 4 / 8 / 16.
        tests.append(self._build(100, 255, 30, 7, lora_scale=1.5, seed=7))

        # Long token axis with narrow matrices: dA / dB are reductions over 4,099 tokens, so a
        # split-over-tokens solution must combine every partial (including the 3-token tail
        # chunk) instead of overwriting.
        tests.append(self._build(4099, 32, 48, 8, seed=8))

        # Maximum rank 64 with non-multiple-of-tile dims.
        tests.append(self._build(300, 200, 129, 64, lora_scale=0.125, seed=9))

        # Realistic: 2,048 tokens, attention projection 1,024 -> 1,536, rank 16.
        tests.append(self._build(2048, 1024, 1536, 16, lora_scale=2.0, seed=10))

        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # LLaMA-2-7B MLP up-projection (4,096 -> 11,008) fine-tuned with rank-16 LoRA
        # (alpha = 32, so lora_scale = 2), micro-batch of 4 sequences x 2,048 tokens.
        return self._build(8192, 4096, 11008, 16, lora_scale=2.0, seed=169)
