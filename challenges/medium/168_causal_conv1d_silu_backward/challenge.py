import ctypes
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from core.challenge_base import ChallengeBase


class Challenge(ChallengeBase):
    name = "Causal Conv1d SiLU Backward"
    # dx is a K-term sum of O(1) values; dweight / dbias are sums over up to B*L = 65,536 terms
    # (O(sqrt(B*L)) for random data), so a different float32 reduction order changes them by
    # ~1e-6 relative. Every targeted mistake below (missing SiLU derivative term, dropped bias,
    # reading across a batch boundary, wrong tap direction, one missing timestep) changes at
    # least one output by >= 1e-2, far outside atol = rtol = 1e-3.
    atol = 1e-03
    rtol = 1e-03
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        dy: torch.Tensor,
        dx: torch.Tensor,
        dweight: torch.Tensor,
        dbias: torch.Tensor,
        B: int,
        L: int,
        D: int,
        K: int,
    ):
        assert x.shape == (B, L, D)
        assert weight.shape == (D, K)
        assert bias.shape == (D,)
        assert dy.shape == (B, L, D)
        assert dx.shape == (B, L, D)
        assert dweight.shape == (D, K)
        assert dbias.shape == (D,)
        assert x.dtype == weight.dtype == bias.dtype == dy.dtype == torch.float32
        assert dx.dtype == dweight.dtype == dbias.dtype == torch.float32

        # x_pad[:, j, :] = x[:, j - (K - 1), :], zero for negative positions.
        x_pad = F.pad(x, (0, 0, K - 1, 0))

        # Recompute the forward pre-activation: pre[b, l, d] = bias[d] + sum_k w[d, k] x[b, l-k, d]
        pre = bias.view(1, 1, D).expand(B, L, D).clone()
        for k in range(K):
            pre = pre + weight[:, k] * x_pad[:, K - 1 - k : K - 1 - k + L, :]

        # d/dpre silu(pre) = s * (1 + pre * (1 - s)), s = sigmoid(pre)
        s = torch.sigmoid(pre)
        g = dy * (s * (1.0 + pre * (1.0 - s)))

        dbias.copy_(g.sum(dim=(0, 1)))
        for k in range(K):
            dweight[:, k] = (g * x_pad[:, K - 1 - k : K - 1 - k + L, :]).sum(dim=(0, 1))

        # dx[b, l, d] = sum_k w[d, k] g[b, l+k, d], zero for l + k >= L (anti-causal).
        g_pad = F.pad(g, (0, 0, 0, K - 1))
        acc = torch.zeros_like(x)
        for k in range(K):
            acc = acc + weight[:, k] * g_pad[:, k : k + L, :]
        dx.copy_(acc)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "x": (ctypes.POINTER(ctypes.c_float), "in"),
            "weight": (ctypes.POINTER(ctypes.c_float), "in"),
            "bias": (ctypes.POINTER(ctypes.c_float), "in"),
            "dy": (ctypes.POINTER(ctypes.c_float), "in"),
            "dx": (ctypes.POINTER(ctypes.c_float), "out"),
            "dweight": (ctypes.POINTER(ctypes.c_float), "out"),
            "dbias": (ctypes.POINTER(ctypes.c_float), "out"),
            "B": (ctypes.c_int, "in"),
            "L": (ctypes.c_int, "in"),
            "D": (ctypes.c_int, "in"),
            "K": (ctypes.c_int, "in"),
        }

    def _outputs(self, B, L, D, K):
        # Outputs are pre-filled with garbage so solutions that accumulate dweight / dbias with
        # atomics onto an assumed-zero buffer, or skip writing part of dx, fail.
        dev, f32 = self.device, torch.float32
        return {
            "dx": torch.full((B, L, D), 123.0, device=dev, dtype=f32),
            "dweight": torch.full((D, K), 123.0, device=dev, dtype=f32),
            "dbias": torch.full((D,), 123.0, device=dev, dtype=f32),
        }

    def _case(self, x, weight, bias, dy):
        B, L, D = x.shape
        K = weight.shape[1]
        return {
            "x": x,
            "weight": weight,
            "bias": bias,
            "dy": dy,
            **self._outputs(B, L, D, K),
            "B": B,
            "L": L,
            "D": D,
            "K": K,
        }

    def _make(self, B, L, D, K, seed, w_scale=0.5, bias_scale=0.5, x_scale=1.0):
        torch.manual_seed(seed)
        dev, f32 = self.device, torch.float32
        x = torch.randn(B, L, D, device=dev, dtype=f32) * x_scale
        weight = torch.randn(D, K, device=dev, dtype=f32) * w_scale
        bias = torch.randn(D, device=dev, dtype=f32) * bias_scale
        dy = torch.randn(B, L, D, device=dev, dtype=f32)
        return self._case(x, weight, bias, dy)

    def _t(self, vals):
        return torch.tensor(vals, device=self.device, dtype=torch.float32)

    def generate_example_test(self) -> Dict[str, Any]:
        x = self._t([[[1.0, -1.0], [2.0, 0.5], [0.0, 1.0], [-1.0, 2.0]]])
        weight = self._t([[1.0, 0.5], [-1.0, 1.0]])
        bias = self._t([0.0, 0.5])
        dy = self._t([[[1.0, 1.0], [0.5, -1.0], [-1.0, 0.0], [2.0, 1.0]]])
        return self._case(x, weight, bias, dy)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests = []

        tests.append(self.generate_example_test())

        # Hand-checkable case with pre == 0 everywhere, so silu'(0) = 1/2 exactly and g = dy / 2.
        # Channel 0 has weight = bias = 0, channel 1 has x = 0 and bias = 0. With B=1, L=3, K=2:
        #   x[:, 0] = [1, 2, 3], dy[:, 0] = [2, 4, 6] -> g[:, 0] = [1, 2, 3]
        #     dweight[0] = [1*1 + 2*2 + 3*3, 2*1 + 3*2] = [14, 8], dbias[0] = 6, dx[:, 0] = 0
        #   weight[1] = [3, -1], dy[:, 1] = [2, -2, 4] -> g[:, 1] = [1, -1, 2]
        #     dx[:, 1] = [3*1 - 1*(-1), 3*(-1) - 1*2, 3*2] = [4, -5, 6]
        #     dweight[1] = [0, 0], dbias[1] = 2
        # This checks the reference itself, including the anti-causal direction of dx and the
        # dropped tap at the end of the sequence.
        tests.append(
            self._case(
                self._t([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]]),
                self._t([[0.0, 0.0], [3.0, -1.0]]),
                self._t([0.0, 0.0]),
                self._t([[[2.0, 2.0], [4.0, -2.0], [6.0, 4.0]]]),
            )
        )

        # Minimal shapes: single element with K=1 (no temporal halo at all), and L=2 < K=4 so
        # most taps fall outside the sequence on both the causal and anti-causal side.
        tests.append(self._make(1, 1, 1, 1, seed=1))
        tests.append(self._make(1, 2, 3, 4, seed=2))

        # Batch-boundary bleed: x is large only at the last positions of every sequence and dy
        # is nonzero only at the first positions. In a correct kernel x[b, L-1] never meets
        # g[b+1, 0], so dweight must be exactly 0 and dx at the tail of each sequence must
        # ignore the next sequence's g. Catches kernels that treat (B, L) as one flat axis.
        c = self._make(4, 5, 3, 4, seed=3)
        c["x"][:, :3, :] = 0.0
        c["x"][:, 3:, :] *= 10.0
        c["dy"][:, 2:, :] = 0.0
        tests.append(c)

        # Strongly negative and strongly positive pre-activations (bias = -4 / +4): silu'(pre)
        # is negative for pre < -1.28 and exceeds 1 for pre > 0. Catches using sigmoid(pre)
        # (missing the pre * s * (1 - s) term), using dy unchanged, and dropping the bias
        # from the recomputed pre-activation.
        c = self._make(2, 16, 8, 3, seed=4, w_scale=0.3, x_scale=0.5)
        c["bias"][0::2] = -4.0
        c["bias"][1::2] = 4.0
        tests.append(c)

        # Zero upstream gradient: all outputs must be exactly 0 (catches unwritten outputs).
        c = self._make(2, 8, 4, 4, seed=5)
        c["dy"].zero_()
        tests.append(c)

        # Zero input with nonzero bias: pre = bias, dweight must be exactly 0 while dbias and dx
        # are not.
        c = self._make(1, 16, 32, 4, seed=6)
        c["x"].zero_()
        tests.append(c)

        # Powers of two (including max kernel width K=8).
        tests.append(self._make(2, 64, 32, 4, seed=7))
        tests.append(self._make(4, 128, 256, 8, seed=8))

        # Non-power-of-two sequence lengths and channel counts: L-chunk tails whose K-1 halo
        # crosses a tile edge, and channel tails not divisible by a warp or vector width.
        tests.append(self._make(3, 30, 100, 3, seed=9))
        tests.append(self._make(2, 255, 33, 4, seed=10))
        tests.append(self._make(1, 1000, 1, 2, seed=11))

        # Long sequence with many L-chunks per channel and an odd tail: dweight / dbias need a
        # reduction across many blocks; catches overwriting instead of accumulating partials.
        tests.append(self._make(4, 4097, 64, 4, seed=12))

        # Realistic Mamba-style shape.
        tests.append(self._make(2, 1024, 1536, 4, seed=13))

        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # Batch 8 x 2,048 tokens through a Mamba-style short conv with 4,096 channels, K = 4.
        return self._make(8, 2048, 4096, 4, seed=0)
