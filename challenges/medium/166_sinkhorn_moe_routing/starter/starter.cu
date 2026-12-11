#include <cuda_runtime.h>

// logits, output are device pointers
extern "C" void solve(const float* logits, float* output, int T, int E, int n_iters) {}
