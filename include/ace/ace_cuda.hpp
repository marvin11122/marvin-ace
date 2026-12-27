#pragma once
#include <cuda_runtime_api.h>
namespace ace_cuda {
struct Params { float q; float epsilon; unsigned max_steps; };
void launch_fixed(const float3* x0,const float3* bias,const float4* rotor,float3* out,
                  unsigned n,float q,unsigned steps,cudaStream_t stream=0);
void launch_adaptive(const float3* x0,const float3* bias,const float4* rotor,float3* out,
                     unsigned* steps,float* bound,unsigned char* converged,
                     unsigned n,Params p,cudaStream_t stream=0);
}
