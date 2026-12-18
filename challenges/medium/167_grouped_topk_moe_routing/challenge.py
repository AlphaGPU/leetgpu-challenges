import ctypes
from typing import Any, Dict, List

import torch
from core.challenge_base import ChallengeBase

# All scores and biases are multiples of 2^-10, so every biased score (score + bias) and every
# group score (sum of two biased scores) is exact in float32. Expert / group selection therefore
# does not depend on summation order or rounding, and ties are real ties that must be broken by
# the documented rule (lower index wins).
GRID = 1024.0


class Challenge(ChallengeBase):
    name = "Grouped Top-K MoE Routing"
    # Selection (topk_ids) is exact; it is compared as integers, so any wrong expert, wrong order
    # or wrong tie-break differs by >= 1. Each weight is s / (sum of <= 32 selected scores) * scale
    # where the sum of grid values is exact, so a correct float32 kernel is within a couple of
    # ulps (< 1e-6 for weights <= 2.5). Using the biased score instead of the raw score, dropping
    # the renormalization, or forgetting the scaling factor moves weights by >= 1e-3.
    atol = 1e-05
    rtol = 1e-05
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        scores: torch.Tensor,
        bias: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        T: int,
        E: int,
        n_group: int,
        topk_group: int,
        top_k: int,
        routed_scaling_factor: float,
    ):
        assert scores.shape == (T, E)
        assert bias.shape == (E,)
        assert topk_weights.shape == (T, top_k)
        assert topk_ids.shape == (T, top_k)
        assert scores.dtype == torch.float32
        assert bias.dtype == torch.float32
        assert topk_weights.dtype == torch.float32
        assert topk_ids.dtype == torch.int32
        assert E % n_group == 0
        group_size = E // n_group
        assert group_size >= 2
        assert 1 <= topk_group <= n_group
        assert 1 <= top_k <= topk_group * group_size

        biased = scores + bias.unsqueeze(0)

        # Group score = sum of the two largest biased scores in the group.
        top2 = torch.topk(biased.view(T, n_group, group_size), 2, dim=-1).values
        group_scores = top2.sum(dim=-1)

        # Keep the topk_group best groups (stable descending sort: lower group index wins ties).
        group_order = torch.sort(group_scores, dim=-1, descending=True, stable=True).indices
        kept_groups = group_order[:, :topk_group]
        group_mask = torch.zeros((T, n_group), dtype=torch.bool, device=scores.device)
        group_mask.scatter_(1, kept_groups, True)
        expert_mask = group_mask.unsqueeze(-1).expand(T, n_group, group_size).reshape(T, E)

        # Experts in pruned groups can never be chosen, even if every kept expert is negative.
        masked = biased.masked_fill(~expert_mask, float("-inf"))
        expert_order = torch.sort(masked, dim=-1, descending=True, stable=True).indices
        ids = expert_order[:, :top_k]

        # Gate weights come from the raw (unbiased) scores, renormalized over the selected experts.
        w = torch.gather(scores, 1, ids)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * routed_scaling_factor

        topk_weights.copy_(w)
        topk_ids.copy_(ids.to(torch.int32))

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "scores": (ctypes.POINTER(ctypes.c_float), "in"),
            "bias": (ctypes.POINTER(ctypes.c_float), "in"),
            "topk_weights": (ctypes.POINTER(ctypes.c_float), "out"),
            "topk_ids": (ctypes.POINTER(ctypes.c_int), "out"),
            "T": (ctypes.c_int, "in"),
            "E": (ctypes.c_int, "in"),
            "n_group": (ctypes.c_int, "in"),
            "topk_group": (ctypes.c_int, "in"),
            "top_k": (ctypes.c_int, "in"),
            "routed_scaling_factor": (ctypes.c_float, "in"),
        }

    def _make(
        self,
        scores: torch.Tensor,
        bias: torch.Tensor,
        n_group: int,
        topk_group: int,
        top_k: int,
        routed_scaling_factor: float,
    ) -> Dict[str, Any]:
        T, E = scores.shape
        return {
            "scores": scores.to(device=self.device, dtype=torch.float32).contiguous(),
            "bias": bias.to(device=self.device, dtype=torch.float32).contiguous(),
            # Pre-filled with garbage so unwritten outputs are caught.
            "topk_weights": torch.full((T, top_k), -7.0, device=self.device, dtype=torch.float32),
            "topk_ids": torch.full((T, top_k), -1, device=self.device, dtype=torch.int32),
            "T": T,
            "E": E,
            "n_group": n_group,
            "topk_group": topk_group,
            "top_k": top_k,
            "routed_scaling_factor": routed_scaling_factor,
        }

    def _rand(
        self,
        T: int,
        E: int,
        n_group: int,
        topk_group: int,
        top_k: int,
        scale: float,
        seed: int,
        bias_range: float = 0.25,
    ) -> Dict[str, Any]:
        torch.manual_seed(seed)
        logits = torch.randn((T, E), device=self.device) * 1.5
        scores = torch.round(torch.sigmoid(logits) * GRID) / GRID
        bias = torch.rand((E,), device=self.device) * 2.0 - 1.0
        bias = torch.round(bias * bias_range * GRID) / GRID
        return self._make(scores, bias, n_group, topk_group, top_k, scale)

    def generate_example_test(self) -> Dict[str, Any]:
        dev = self.device
        scores = torch.tensor(
            [
                [0.5, 0.25, 0.75, 0.125, 1.0, 0.0, 0.375, 0.625],
                [0.25, 0.25, 0.5, 0.5, 0.25, 0.75, 0.0, 0.0],
            ],
            device=dev,
        )
        bias = torch.tensor([0.0, 0.0, 0.0, 0.25, -0.5, 0.0, 0.0, 0.25], device=dev)
        return self._make(scores, bias, n_group=4, topk_group=2, top_k=3, routed_scaling_factor=2.0)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        dev = self.device
        tests = []

        # Hand-computed example. Row 0: biased = [.5,.25,.75,.375,.5,0,.375,.875], group scores
        # [.75, 1.125, .5, 1.25] -> groups 3, 1 -> experts 7, 2, then 3 (ties 6, lower index);
        # weights = [.625, .75, .125] / 1.5 * 2. Row 1: group scores [.5, 1.25, .5, .25] -> group
        # 1, then group 0 (ties group 2) -> experts 3, 2, 0 (ties 1); expert 5 (biased .75) is
        # pruned with its group. Expected ids [[7, 2, 3], [3, 2, 0]], weights
        # [[5/6, 1, 1/6], [.8, .8, .4]]; checked against the reference in development.
        tests.append(self.generate_example_test())

        # Minimal: one token, two experts in one group, pick one.
        tests.append(
            self._make(
                torch.tensor([[0.25, 0.5]], device=dev),
                torch.tensor([0.5, 0.0], device=dev),
                1,
                1,
                1,
                1.0,
            )
        )

        # Group-score definition trap (E=12, 3 groups of 4, keep 1 group, top-2 experts):
        #   group 0 = [1, 0, 0, 0]          max 1.0,  top-2 sum 1.0,  full sum 1.0
        #   group 1 = [.625, .625, 0, 0]    max .625, top-2 sum 1.25, full sum 1.25
        #   group 2 = [.5, .5, .5, .5]      max .5,   top-2 sum 1.0,  full sum 2.0
        # Correct picks group 1 (experts 4, 5). Ranking groups by max picks group 0, by full sum
        # group 2, and skipping group pruning picks expert 0. Rows permute the groups.
        g0 = [1.0, 0.0, 0.0, 0.0]
        g1 = [0.625, 0.625, 0.0, 0.0]
        g2 = [0.5, 0.5, 0.5, 0.5]
        tests.append(
            self._make(
                torch.tensor([g0 + g1 + g2, g2 + g0 + g1, g1 + g2 + g0], device=dev),
                torch.zeros(12, device=dev),
                n_group=3,
                topk_group=1,
                top_k=2,
                routed_scaling_factor=1.0,
            )
        )

        # Negative biased scores: every biased score is in [-0.5, -0.25], and top_k equals the
        # number of experts in the kept groups. Masking pruned experts with 0 (instead of -inf)
        # makes them win over the negative kept experts.
        torch.manual_seed(3)
        neg_scores = torch.randint(0, 257, (5, 8), device=dev).float() / GRID
        tests.append(self._make(neg_scores, torch.full((8,), -0.5, device=dev), 4, 2, 4, 1.0))

        # Bias flips selection: large bias range (+-0.75) so the biased and raw rankings differ
        # in most rows. Catches selecting on raw scores and weighting with biased scores.
        tests.append(
            self._rand(
                T=32, E=16, n_group=4, topk_group=2, top_k=3, scale=1.5, seed=4, bias_range=0.75
            )
        )

        # Heavy ties: scores in {0, 0.5, 1}, zero bias. Every row has tied experts and tied
        # groups, so both tie-break rules (lower expert / group index first) and the output
        # order are checked.
        torch.manual_seed(5)
        tie_scores = torch.randint(0, 3, (64, 32), device=dev).float() * 0.5
        tests.append(self._make(tie_scores, torch.zeros(32, device=dev), 4, 2, 6, 1.0))

        # All-zero scores and bias: all experts tie, ids = first experts of groups 0..topk_group-1,
        # weights = 0 / (0 + 1e-20) = 0 (dividing without the epsilon gives NaN).
        tests.append(
            self._make(torch.zeros((4, 16), device=dev), torch.zeros(16, device=dev), 4, 2, 5, 2.5)
        )

        # n_group = 1: degenerates to plain biased top-k over all experts.
        tests.append(self._rand(T=3, E=16, n_group=1, topk_group=1, top_k=4, scale=1.0, seed=7))

        # topk_group = n_group: no pruning; group stage must not change the result.
        tests.append(self._rand(T=4, E=24, n_group=3, topk_group=3, top_k=7, scale=1.0, seed=8))

        # Group size 2 (top-2 = whole group), top_k spanning every expert of the kept groups.
        tests.append(self._rand(T=16, E=32, n_group=16, topk_group=4, top_k=8, scale=1.0, seed=9))

        # Power-of-2 shapes.
        tests.append(self._rand(T=256, E=64, n_group=8, topk_group=3, top_k=6, scale=1.0, seed=10))

        # Non-power-of-2: 96 experts in 6 groups of 16; DeepSeek-V2 style 160 experts in 8 groups
        # of 20 (group not aligned to 32-lane warps or 4-wide vector loads).
        tests.append(self._rand(T=100, E=96, n_group=6, topk_group=2, top_k=5, scale=1.0, seed=11))
        tests.append(
            self._rand(T=255, E=160, n_group=8, topk_group=3, top_k=6, scale=16.0, seed=12)
        )

        # Realistic: DeepSeek-V3 routing config.
        tests.append(
            self._rand(T=4096, E=256, n_group=8, topk_group=4, top_k=8, scale=2.5, seed=13)
        )

        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        # DeepSeek-V3 router (256 experts, 8 groups, keep 4, top-8, scale 2.5) on a large prefill
        # batch of 262,144 tokens. scores is 256 MiB; outputs are 16 MiB.
        return self._rand(
            T=262144, E=256, n_group=8, topk_group=4, top_k=8, scale=2.5, seed=167, bias_range=0.1
        )
