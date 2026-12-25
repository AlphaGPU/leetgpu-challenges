#include <cuda_runtime.h>

// x, weight, bias, dy, dx, dweight, dbias are device pointers
extern "C" void solve(const float* x, const float* weight, const float* bias, const float* dy,
                      float* dx, float* dweight, float* dbias, int B, int L, int D, int K) {}
