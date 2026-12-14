import ctypes
import math
from typing import Any, Dict, List

import torch
from core.challenge_base import ChallengeBase


class Challenge(ChallengeBase):
    name = "Sinkhorn MoE Routing"
    # Outputs lie in [0, 1]. Each iteration reduces over E (rows) and over T (columns); float32
    # reduction-order differences give <= ~1e-5 absolute error for the tested inputs (checked
    # against a float64 reference). Running one iteration too many or too few, normalizing columns
    # before rows, subtracting a per-expert max, or recomputing the row scale after the last
    # column step changes outputs by >= 1e-1 on the targeted (non-converged) cases below.
    # The 8,192-token and performance cases use _make_skewed, which keeps the iteration far from
    # converged for all n_iters = 20 iterations: stopping even one iteration early is about 10x
    # (8,192 tokens) to 16x (performance case) outside the tolerance, and stopping after ~5
    # iterations, which is enough on well-mixed random logits, is over 1,000x outside, so a
    # solution has to run exactly n_iters iterations.
    atol = 1e-04
    rtol = 1e-04
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        logits: torch.Tensor,
        output: torch.Tensor,
        T: int,
        E: int,
        n_iters: int,
    ):
        assert logits.shape == (T, E)
        assert output.shape == (T, E)
        assert logits.dtype == torch.float32
        assert output.dtype == torch.float32
        assert n_iters >= 1

        K = torch.exp(logits)
        c = torch.ones(E, device=logits.device, dtype=logits.dtype)
        r = None
        for _ in range(n_iters):
            r = 1.0 / torch.sum(K * c.unsqueeze(0), dim=1)
            c = (T / E) / torch.sum(K * r.unsqueeze(1), dim=0)
        output.copy_(r.unsqueeze(1) * K * c.unsqueeze(0))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "logits": (ctypes.POINTER(ctypes.c_float), "in"),
            "output": (ctypes.POINTER(ctypes.c_float), "out"),
            "T": (ctypes.c_int, "in"),
            "E": (ctypes.c_int, "in"),
            "n_iters": (ctypes.c_int, "in"),
        }

    def _case(self, logits, n_iters):
        T, E = logits.shape
        return {
            "logits": logits.contiguous(),
            # Pre-filled with garbage so unwritten elements are caught.
            "output": torch.full((T, E), 123.0, device=self.device, dtype=torch.float32),
            "T": T,
            "E": E,
            "n_iters": n_iters,
        }

    def _make(self, T, E, n_iters, seed, scale=1.0, expert_bias=0.0, token_bias=0.0):
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(T, E, generator=g) * scale
        # Per-expert bias makes some experts globally popular, so the column constraint is far
        # from satisfied and few-iteration results depend on the exact update order.
        x = x + torch.randn(1, E, generator=g) * expert_bias
        # Per-token offset (row scaling of exp(logits)) must be absorbed by the row step.
        x = x + torch.randn(T, 1, generator=g) * token_bias
        x = x.clamp(-10.0, 10.0)
        return self._case(x.to(device=self.device, dtype=torch.float32), n_iters)

    def _make_skewed(self, T, E, n_iters, seed, frac_first=0.65, affinity=10.0, noise=1.0):
        # Imbalanced router: a fraction frac_first of the tokens strongly prefers the first half of
        # the experts (logit + affinity) and the rest strongly prefers the second half. Making the
        # expert loads equal to T/E forces mass across the weak (about e^-affinity) coupling between
        # the two groups, so Sinkhorn-Knopp converges slowly: the output keeps changing at every one
        # of 20 iterations and a solver that stops early (for example when the scale factors stop
        # changing on well-mixed random logits) fails the checker.
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(T, E, generator=g) * noise
        token_group = torch.rand(T, generator=g) >= frac_first
        expert_group = torch.arange(E) >= E // 2
        x += affinity * (token_group.unsqueeze(1) == expert_group.unsqueeze(0))
        x.clamp_(-10.0, 10.0)
        return self._case(x.to(device=self.device, dtype=torch.float32), n_iters)

    def generate_example_test(self) -> Dict[str, Any]:
        logits = torch.tensor(
            [[2.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, -1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        return self._case(logits, 1)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        dev, f32 = self.device, torch.float32
        tests = []

        tests.append(self.generate_example_test())

        # Hand-computed: K = [[1, 3], [1, 1]], one iteration gives r = [1/4, 1/2],
        # c = [4/3, 4/5], output = [[1/3, 3/5], [2/3, 2/5]] (columns sum to T/E = 1).
        tests.append(
            self._case(torch.tensor([[0.0, math.log(3.0)], [0.0, 0.0]], device=dev, dtype=f32), 1)
        )

        # E = 1: every entry is exactly 1 (catches dividing by the wrong count).
        tests.append(self._make(3, 1, 2, seed=1, scale=3.0))

        # T = 1: single token; the column step forces every entry to 1/E.
        tests.append(self._make(1, 3, 1, seed=2, scale=2.0))

        # All-zero logits: uniform output 1/E everywhere.
        tests.append(self._case(torch.zeros(16, 4, device=dev, dtype=f32), 5))

        # Few iterations with strongly skewed experts: far from convergence, so running n_iters
        # +/- 1, swapping row/column order, or recomputing r after the last column step differ
        # by >= 1e-1.
        tests.append(self._make(64, 16, 3, seed=3, scale=2.0, expert_bias=3.0))

        # Negative-only logits, non-power-of-two T and E, single iteration.
        t = self._make(255, 7, 1, seed=4, scale=1.5, expert_bias=2.0)
        t["logits"] = -t["logits"].abs()
        tests.append(t)

        # Large per-expert offsets: subtracting a per-expert (column) max before exp is NOT
        # equivalent at finite n_iters and is caught here. Large per-token offsets check that a
        # per-row shift (which is equivalent) is handled.
        tests.append(self._make(100, 30, 2, seed=5, scale=1.0, expert_bias=3.0, token_bias=3.0))

        # Power-of-two shapes, mixed values.
        tests.append(self._make(1024, 64, 10, seed=6, scale=1.0, expert_bias=1.0))

        # E not a multiple of the warp size and T with a ragged last tile; many blocks contribute
        # to each column sum (catches races / missing synchronization between the row and column
        # steps and lost partial sums across blocks).
        tests.append(self._make(4099, 129, 2, seed=7, scale=2.0, expert_bias=4.0))

        # Maximum E with skew and few iterations.
        tests.append(self._make(2000, 256, 2, seed=8, scale=2.0, expert_bias=4.0))

        # Realistic router shape: 8,192 tokens, 64 experts, 20 iterations, imbalanced router (65%
        # of the tokens prefer the first 32 experts). Not converged after 19 iterations, so a
        # solver that stops early fails here as well as on the performance case.
        tests.append(self._make_skewed(8192, 64, 20, seed=9))

        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._make_skewed(524288, 128, 20, seed=0)
