#include <cuda_runtime.h>

// x, A, B, dy, dx, dA, dB are device pointers
extern "C" void solve(const float* x, const float* A, const float* B, const float* dy, float* dx,
                      float* dA, float* dB, int num_tokens, int d_in, int d_out, int rank,
                      float lora_scale) {}
