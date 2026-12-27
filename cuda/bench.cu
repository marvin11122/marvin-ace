#include "ace/ace_cuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
#define CUDA_OK(call) do { cudaError_t e=(call); if(e!=cudaSuccess){std::cerr<<"CUDA error: "<<cudaGetErrorString(e)<<" at "<<__FILE__<<":"<<__LINE__<<"\n";return 3;} } while(0)

int main(int argc,char**argv){
  const unsigned n=argc>1?static_cast<unsigned>(std::strtoul(argv[1],nullptr,10)):1000000;
  const float q=argc>2?std::strtof(argv[2],nullptr):0.90f,eps=argc>3?std::strtof(argv[3],nullptr):1e-5f;
  const unsigned fixed_steps=argc>4?static_cast<unsigned>(std::strtoul(argv[4],nullptr,10)):256;
  std::mt19937 rng(0xACE2026);std::uniform_real_distribution<float>d(-1.f,1.f);
  std::vector<float3> hx(n),hb(n),hout(n);std::vector<unsigned> hs(n);std::vector<float> hbound(n);std::vector<unsigned char> hc(n);
  for(unsigned i=0;i<n;++i){hx[i]=make_float3(d(rng),d(rng),d(rng));hb[i]=make_float3(.2f*d(rng),.2f*d(rng),.2f*d(rng));}
  const float angle=.62f;const float4 hr=make_float4(std::cos(angle*.5f),0.f,0.f,std::sin(angle*.5f));
  float3 *dx=nullptr,*db=nullptr,*dy=nullptr;float4 *dr=nullptr;unsigned *ds=nullptr;float *dBound=nullptr;unsigned char *dc=nullptr;
  CUDA_OK(cudaMalloc(&dx,n*sizeof(float3)));CUDA_OK(cudaMalloc(&db,n*sizeof(float3)));CUDA_OK(cudaMalloc(&dy,n*sizeof(float3)));CUDA_OK(cudaMalloc(&dr,sizeof(float4)));
  CUDA_OK(cudaMalloc(&ds,n*sizeof(unsigned)));CUDA_OK(cudaMalloc(&dBound,n*sizeof(float)));CUDA_OK(cudaMalloc(&dc,n));
  CUDA_OK(cudaMemcpy(dx,hx.data(),n*sizeof(float3),cudaMemcpyHostToDevice));CUDA_OK(cudaMemcpy(db,hb.data(),n*sizeof(float3),cudaMemcpyHostToDevice));CUDA_OK(cudaMemcpy(dr,&hr,sizeof(float4),cudaMemcpyHostToDevice));
  cudaEvent_t a,z;CUDA_OK(cudaEventCreate(&a));CUDA_OK(cudaEventCreate(&z));
  ace_cuda::launch_fixed(dx,db,dr,dy,n,q,fixed_steps);CUDA_OK(cudaGetLastError());CUDA_OK(cudaDeviceSynchronize());
  CUDA_OK(cudaEventRecord(a));for(int k=0;k<5;++k)ace_cuda::launch_fixed(dx,db,dr,dy,n,q,fixed_steps);CUDA_OK(cudaEventRecord(z));CUDA_OK(cudaEventSynchronize(z));float fixed_ms=0;CUDA_OK(cudaEventElapsedTime(&fixed_ms,a,z));fixed_ms/=5.f;
  ace_cuda::Params p{q,eps,4096};
  CUDA_OK(cudaEventRecord(a));for(int k=0;k<5;++k)ace_cuda::launch_adaptive(dx,db,dr,dy,ds,dBound,dc,n,p);CUDA_OK(cudaEventRecord(z));CUDA_OK(cudaEventSynchronize(z));float adaptive_ms=0;CUDA_OK(cudaEventElapsedTime(&adaptive_ms,a,z));adaptive_ms/=5.f;
  CUDA_OK(cudaMemcpy(hout.data(),dy,n*sizeof(float3),cudaMemcpyDeviceToHost));CUDA_OK(cudaMemcpy(hs.data(),ds,n*sizeof(unsigned),cudaMemcpyDeviceToHost));CUDA_OK(cudaMemcpy(hbound.data(),dBound,n*sizeof(float),cudaMemcpyDeviceToHost));CUDA_OK(cudaMemcpy(hc.data(),dc,n,cudaMemcpyDeviceToHost));
  double mean_steps=0,mean_bound=0;unsigned converged=0;for(unsigned i=0;i<n;++i){mean_steps+=hs[i];mean_bound+=hbound[i];converged+=hc[i]!=0;}mean_steps/=n;mean_bound/=n;
  int dev=0;cudaDeviceProp prop{};CUDA_OK(cudaGetDevice(&dev));CUDA_OK(cudaGetDeviceProperties(&prop,dev));
  std::cout<<"MARVIN_ACE_CUDA_BENCH v0.1\nGPU,"<<prop.name<<"\ncount,"<<n<<"\nq,"<<q<<"\nepsilon,"<<eps<<"\nfixed_steps,"<<fixed_steps<<"\n";
  std::cout<<std::setprecision(10)<<"fixed_kernel_ms,"<<fixed_ms<<"\nadaptive_kernel_ms,"<<adaptive_ms<<"\nadaptive_mean_steps,"<<mean_steps<<"\nconverged,"<<converged<<"\nmean_certified_bound,"<<mean_bound<<"\n";
  CUDA_OK(cudaFree(dx));CUDA_OK(cudaFree(db));CUDA_OK(cudaFree(dy));CUDA_OK(cudaFree(dr));CUDA_OK(cudaFree(ds));CUDA_OK(cudaFree(dBound));CUDA_OK(cudaFree(dc));CUDA_OK(cudaEventDestroy(a));CUDA_OK(cudaEventDestroy(z));
  return converged==n?0:2;
}
