#include <cuda_runtime.h>
#include <cmath>

namespace ace_cuda {
struct Params { float q; float epsilon; unsigned max_steps; };
__device__ __forceinline__ float3 rotate_sandwich(float4 r,float3 v) {
  const float a=r.x*r.x,b=r.y*r.y,c=r.z*r.z,d=r.w*r.w;
  const float e=r.x*r.y,f=r.x*r.z,g=r.x*r.w;
  const float h=r.y*r.z,i=r.y*r.w,j=r.z*r.w;
  return make_float3(v.x*(a+b-c-d)+2.f*v.y*(h-g)+2.f*v.z*(i+f),
                     2.f*v.x*(h+g)+v.y*(a-b+c-d)+2.f*v.z*(j-e),
                     2.f*v.x*(i-f)+2.f*v.y*(j+e)+v.z*(a-b-c+d));
}
__global__ void rotor_contract_fixed(const float3* __restrict__ x0,const float3* __restrict__ bias,
  const float4* __restrict__ rotor,float3* __restrict__ out,unsigned n,float q,unsigned steps) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
  const float4 r=rotor[0]; float3 x=x0[i]; const float3 b=bias[i];
  for(unsigned k=0;k<steps;++k){const float3 y=rotate_sandwich(r,x);x=make_float3(q*y.x+b.x,q*y.y+b.y,q*y.z+b.z);} out[i]=x;
}
__global__ void rotor_contract_adaptive(const float3* __restrict__ x0,const float3* __restrict__ bias,
  const float4* __restrict__ rotor,float3* __restrict__ out,unsigned* __restrict__ steps_out,
  float* __restrict__ bound_out,unsigned char* __restrict__ converged_out,unsigned n,Params p) {
  const unsigned i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n)return;
  const float4 r=rotor[0]; const float3 b=bias[i]; float3 x=x0[i];
  const float threshold=(1.f-p.q)*p.epsilon; float delta=INFINITY; unsigned k=0;
  for(;k<p.max_steps;++k){const float3 y=rotate_sandwich(r,x);const float3 next=make_float3(p.q*y.x+b.x,p.q*y.y+b.y,p.q*y.z+b.z);
    const float dx=next.x-x.x,dy=next.y-x.y,dz=next.z-x.z;const float delta2=dx*dx+dy*dy+dz*dz;x=next;if(delta2<=threshold*threshold){delta=sqrtf(delta2);++k;break;}delta=sqrtf(delta2);}
  out[i]=x;steps_out[i]=k;bound_out[i]=delta/(1.f-p.q);converged_out[i]=(delta<=threshold)?1:0;
}
}

namespace ace_cuda {
void launch_fixed(const float3* x0,const float3* bias,const float4* rotor,float3* out,
                  unsigned n,float q,unsigned steps,cudaStream_t stream) {
  constexpr unsigned threads=256; const unsigned blocks=(n+threads-1)/threads;
  rotor_contract_fixed<<<blocks,threads,0,stream>>>(x0,bias,rotor,out,n,q,steps);
}
void launch_adaptive(const float3* x0,const float3* bias,const float4* rotor,float3* out,
                     unsigned* steps,float* bound,unsigned char* converged,
                     unsigned n,Params p,cudaStream_t stream) {
  constexpr unsigned threads=256; const unsigned blocks=(n+threads-1)/threads;
  rotor_contract_adaptive<<<blocks,threads,0,stream>>>(x0,bias,rotor,out,steps,bound,converged,n,p);
}
}
