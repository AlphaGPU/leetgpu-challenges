#include <cuda_runtime.h>

// scores, bias, topk_weights, topk_ids are device pointers
extern "C" void solve(const float* scores, const float* bias, float* topk_weights, int* topk_ids,
                      int T, int E, int n_group, int topk_group, int top_k,
                      float routed_scaling_factor) {}
