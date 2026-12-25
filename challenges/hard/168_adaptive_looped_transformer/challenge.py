import ctypes
import math
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from core.challenge_base import ChallengeBase

# Fixed architecture of the shared looped block
D = 256  # model dimension
H = 8  # number of attention heads
DH = D // H  # 32
FFN = 512  # SwiGLU hidden dimension
EPS = 1e-5  # RMSNorm epsilon

# Weight buffer layout offsets (all matrices stored row-major as (out_dim, in_dim))
O_RMS1_W = 0
O_WQ = O_RMS1_W + D  # Q projection: D x D
O_WK = O_WQ + D * D  # K projection: D x D
O_WV = O_WK + D * D  # V projection: D x D
O_WO = O_WV + D * D  # output projection: D x D
O_RMS2_W = O_WO + D * D  # RMSNorm 2 weights: D
O_WGATE = O_RMS2_W + D  # gate projection: FFN x D
O_WUP = O_WGATE + FFN * D  # up projection: FFN x D
O_WDOWN = O_WUP + FFN * D  # down projection: D x FFN
O_W_HALT = O_WDOWN + D * FFN  # halting gate weights: D
O_B_HALT = O_W_HALT + D  # halting gate bias: 1
TOTAL_WEIGHTS = O_B_HALT + 1


class Challenge(ChallengeBase):
    name = "Adaptive Looped Transformer"
    atol = 0.001
    rtol = 0.001
    num_gpus = 1
    access_tier = "free"

    def reference_impl(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        weights: torch.Tensor,
        seq_len: int,
        max_loops: int,
        threshold: float,
    ):
        assert x.shape == (seq_len, D)
        assert output.shape == (seq_len, D)
        assert weights.shape == (TOTAL_WEIGHTS,)
        assert x.dtype == output.dtype == weights.dtype

        rms1_w = weights[O_RMS1_W:O_WQ]
        W_q = weights[O_WQ:O_WK].view(D, D)
        W_k = weights[O_WK:O_WV].view(D, D)
        W_v = weights[O_WV:O_WO].view(D, D)
        W_o = weights[O_WO:O_RMS2_W].view(D, D)
        rms2_w = weights[O_RMS2_W:O_WGATE]
        W_gate = weights[O_WGATE:O_WUP].view(FFN, D)
        W_up = weights[O_WUP:O_WDOWN].view(FFN, D)
        W_down = weights[O_WDOWN:O_W_HALT].view(D, FFN)
        w_halt = weights[O_W_HALT:O_B_HALT]
        b_halt = weights[O_B_HALT]

        def rms_norm(z, w):
            return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + EPS) * w

        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=x.dtype),
            diagonal=1,
        )

        def block(h):
            # pre-norm causal multi-head self-attention
            z = rms_norm(h, rms1_w)
            q = (z @ W_q.T).view(seq_len, H, DH).transpose(0, 1)
            k = (z @ W_k.T).view(seq_len, H, DH).transpose(0, 1)
            v = (z @ W_v.T).view(seq_len, H, DH).transpose(0, 1)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(DH) + causal_mask
            attn = torch.matmul(torch.softmax(scores, dim=-1), v)
            attn = attn.transpose(0, 1).reshape(seq_len, D) @ W_o.T
            h1 = h + attn
            # pre-norm SwiGLU feed-forward
            z2 = rms_norm(h1, rms2_w)
            ffn = (F.silu(z2 @ W_gate.T) * (z2 @ W_up.T)) @ W_down.T
            return h1 + ffn

        h = x.clone()
        cum = torch.zeros(seq_len, device=x.device, dtype=x.dtype)
        active = torch.ones(seq_len, device=x.device, dtype=torch.bool)
        for t in range(max_loops):
            u = block(h)
            p = torch.sigmoid(u @ w_halt + b_halt)
            cum_new = cum + p
            halt_now = (cum_new >= threshold) | (t == max_loops - 1)
            # active tokens move to the block output; halted tokens keep their frozen state
            h = torch.where(active.unsqueeze(1), u, h)
            cum = torch.where(active, cum_new, cum)
            active = active & ~halt_now
        output.copy_(h)

    def get_solve_signature(self) -> Dict[str, tuple]:
        return {
            "x": (ctypes.POINTER(ctypes.c_float), "in"),
            "output": (ctypes.POINTER(ctypes.c_float), "out"),
            "weights": (ctypes.POINTER(ctypes.c_float), "in"),
            "seq_len": (ctypes.c_int, "in"),
            "max_loops": (ctypes.c_int, "in"),
            "threshold": (ctypes.c_float, "in"),
        }

    def _make_weights(self, halt_w_scale=0.5, halt_bias=0.0, zero_updates=False):
        device = "cpu"
        dtype = torch.float32
        scale = 1.0 / math.sqrt(D)
        rms1_w = torch.empty(D, device=device, dtype=dtype).uniform_(0.8, 1.2)
        mats = [torch.empty(D, D, device=device, dtype=dtype).normal_(0, scale) for _ in range(4)]
        rms2_w = torch.empty(D, device=device, dtype=dtype).uniform_(0.8, 1.2)
        W_gate = torch.empty(FFN, D, device=device, dtype=dtype).normal_(0, scale)
        W_up = torch.empty(FFN, D, device=device, dtype=dtype).normal_(0, scale)
        W_down = torch.empty(D, FFN, device=device, dtype=dtype).normal_(0, 1.0 / math.sqrt(FFN))
        if zero_updates:
            # attention output projection and FFN down projection are zero: the block is the
            # identity, so every token's state (and halting logit) stays equal to its input
            mats[3] = torch.zeros(D, D, device=device, dtype=dtype)
            W_down = torch.zeros(D, FFN, device=device, dtype=dtype)
        w_halt = torch.empty(D, device=device, dtype=dtype).normal_(0, halt_w_scale)
        b_halt = torch.tensor([halt_bias], device=device, dtype=dtype)
        return torch.cat(
            [rms1_w]
            + [m.flatten() for m in mats]
            + [rms2_w, W_gate.flatten(), W_up.flatten(), W_down.flatten(), w_halt, b_halt]
        )

    def _make_test_case(
        self,
        seq_len,
        max_loops,
        threshold=0.9,
        seed=0,
        halt_w_scale=0.5,
        halt_bias=0.0,
        zero_x=False,
        zero_updates=False,
        ramp_halt=False,
    ):
        # generate on the CPU so the data (and the example shown in challenge.html) is the same
        # on every accelerator, then move to self.device
        torch.manual_seed(seed)
        dtype = torch.float32
        device = "cpu"
        weights = self._make_weights(halt_w_scale, halt_bias, zero_updates)
        if zero_x:
            x = torch.zeros(seq_len, D, device=device, dtype=dtype)
        else:
            x = torch.empty(seq_len, D, device=device, dtype=dtype).uniform_(-1.0, 1.0)
        if ramp_halt:
            # identity block + halting weights on one coordinate that ramps across tokens, so
            # token i halts at a step that grows with i (mixed halting steps in one sequence)
            x = torch.empty(seq_len, D, device=device, dtype=dtype).uniform_(-0.5, 0.5)
            ramp = torch.linspace(-3.0, 3.0, seq_len, device=device, dtype=dtype)
            x[:, 0] = ramp
            weights[O_W_HALT:O_B_HALT] = 0.0
            weights[O_W_HALT] = -1.0
            weights[O_B_HALT] = 0.0
        return {
            "x": x.to(self.device),
            "output": torch.empty(seq_len, D, device=self.device, dtype=dtype),
            "weights": weights.to(self.device),
            "seq_len": seq_len,
            "max_loops": max_loops,
            "threshold": float(threshold),
        }

    def generate_example_test(self) -> Dict[str, Any]:
        return self._make_test_case(4, 4, threshold=0.9, seed=0)

    def generate_functional_test(self) -> List[Dict[str, Any]]:
        tests: List[Dict[str, Any]] = []

        # 1: the example (seq_len 4, max_loops 4)
        tests.append(self.generate_example_test())

        # 2: single token, max_loops 1: attention weight is exactly 1, output is one block pass
        tests.append(self._make_test_case(1, 1, seed=1))

        # 3: all-zero input with max_loops 3
        tests.append(self._make_test_case(4, 3, seed=2, zero_x=True))

        # 4: every token halts at step 0 (b_halt = +20 makes every p ~ 1 >= threshold). Catches
        # implementations that always run all max_loops iterations and return the final state.
        tests.append(self._make_test_case(16, 6, seed=3, halt_w_scale=0.0, halt_bias=20.0))

        # 5: no token halts before the last step (b_halt = -20 makes every p ~ 0). Catches an
        # off-by-one that stops at max_loops - 1 iterations, and halting on cum > threshold - 1.
        tests.append(self._make_test_case(16, 6, seed=4, halt_w_scale=0.0, halt_bias=-20.0))

        # 6: mixed halting steps within one sequence, identity block, halting logit = -x[i, 0]
        # ramping from +3 to -3. Early tokens halt at step 0, late tokens never reach the
        # threshold. Catches updating halted tokens in later steps and dropping halted tokens
        # (or their frozen keys/values) from later causal attention.
        tests.append(
            self._make_test_case(30, 8, threshold=0.9, seed=5, zero_updates=True, ramp_halt=True)
        )

        # 7: same mixed-halting construction without the identity block, so frozen states feed
        # keys/values that differ from what an unfrozen recomputation would produce
        mixed = self._make_test_case(30, 8, threshold=0.9, seed=6, ramp_halt=True)
        tests.append(mixed)

        # 8: max_loops = 1 with a strongly negative bias: the last step must halt every token
        # even though the cumulative probability is far below the threshold
        tests.append(self._make_test_case(7, 1, seed=7, halt_w_scale=0.0, halt_bias=-20.0))

        # 9: threshold at the low end of its range with a moderate gate
        tests.append(self._make_test_case(64, 5, threshold=0.5, seed=8, halt_w_scale=1.0))

        # 10: threshold = 1.0 (upper end): no token can halt at step 0, so halting needs at least
        # two accumulated steps; catches remainder-style ACT rules that halt at 1 - eps. The gate
        # is kept small (|logit| of a few units) so sigmoid never rounds to exactly 1.0 in fp32,
        # which would make halting decisions depend on rounding rather than on the algorithm
        tests.append(
            self._make_test_case(100, 8, threshold=1.0, seed=9, halt_w_scale=0.15, halt_bias=-0.5)
        )

        # 11: non-power-of-two length, more loops
        tests.append(self._make_test_case(255, 4, threshold=0.8, seed=10, halt_w_scale=1.0))

        # 12: power-of-two length, realistic-ish
        tests.append(self._make_test_case(512, 6, threshold=0.9, seed=11, halt_w_scale=1.0))

        return tests

    def generate_performance_test(self) -> Dict[str, Any]:
        return self._make_test_case(2048, 8, threshold=0.9, seed=12, halt_w_scale=1.0)
