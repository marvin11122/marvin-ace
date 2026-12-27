#include "ace/ace.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>
using clock_type=std::chrono::steady_clock;
static double ms(clock_type::time_point a,clock_type::time_point b){return std::chrono::duration<double,std::milli>(b-a).count();}
static double median(std::vector<double> v){std::sort(v.begin(),v.end());return v[v.size()/2];}
int main(int argc,char**argv){
  const std::size_t n=argc>1?static_cast<std::size_t>(std::strtoull(argv[1],nullptr,10)):200000;
  const double q=argc>2?std::strtod(argv[2],nullptr):0.90;
  const double eps=argc>3?std::strtod(argv[3],nullptr):1e-5;
  const std::uint32_t user_fixed_steps=argc>4?static_cast<std::uint32_t>(std::strtoul(argv[4],nullptr,10)):256;
  const ace::Rotor r=ace::normalize({std::cos(0.31),0.0,0.0,std::sin(0.31)});
  const ace::Params p{q,eps,4096};
  std::mt19937_64 rng(0xACE2026ULL); std::uniform_real_distribution<double>d(-1.0,1.0);
  std::vector<ace::Vec3> x0(n),b(n),fixed_user(n),fixed_safe(n),reference(n); std::vector<ace::Result> adaptive(n);
  for(std::size_t i=0;i<n;++i){x0[i]={d(rng),d(rng),d(rng)};b[i]={0.2*d(rng),0.2*d(rng),0.2*d(rng)};}
  double max_delta0=0.0;
  for(std::size_t i=0;i<n;++i) max_delta0=std::max(max_delta0,ace::distance(ace::step(r,x0[i],b[i],q),x0[i]));
  const double threshold=(1.0-q)*eps;
  std::uint32_t safe_steps=0;
  if(max_delta0>threshold){
    if(q==0.0) safe_steps=1;
    else safe_steps=static_cast<std::uint32_t>(std::ceil(std::log(threshold/max_delta0)/std::log(q)))+1U;
  }
  for(std::size_t i=0;i<std::min<std::size_t>(n,1024);++i){
    fixed_user[i]=ace::solve_fixed(r,x0[i],b[i],q,user_fixed_steps);
    fixed_safe[i]=ace::solve_fixed(r,x0[i],b[i],q,safe_steps);
    adaptive[i]=ace::solve_adaptive(r,x0[i],b[i],p);
  }
  std::vector<double> user_times,safe_times,adaptive_times;
  for(int rep=0;rep<5;++rep){
    auto a=clock_type::now();for(std::size_t i=0;i<n;++i)fixed_user[i]=ace::solve_fixed(r,x0[i],b[i],q,user_fixed_steps);auto z=clock_type::now();user_times.push_back(ms(a,z));
    a=clock_type::now();for(std::size_t i=0;i<n;++i)fixed_safe[i]=ace::solve_fixed(r,x0[i],b[i],q,safe_steps);z=clock_type::now();safe_times.push_back(ms(a,z));
    a=clock_type::now();for(std::size_t i=0;i<n;++i)adaptive[i]=ace::solve_adaptive(r,x0[i],b[i],p);z=clock_type::now();adaptive_times.push_back(ms(a,z));
  }
  for(std::size_t i=0;i<n;++i) reference[i]=ace::solve_fixed(r,x0[i],b[i],q,4096);
  double max_error=0.0,max_user_error=0.0,max_safe_error=0.0,max_bound=0.0,mean_steps=0.0,mean_bound=0.0; std::size_t converged=0;
  for(std::size_t i=0;i<n;++i){
    max_error=std::max(max_error,ace::distance(adaptive[i].value,reference[i]));
    max_user_error=std::max(max_user_error,ace::distance(fixed_user[i],reference[i]));
    max_safe_error=std::max(max_safe_error,ace::distance(fixed_safe[i],reference[i]));
    mean_steps+=adaptive[i].steps;mean_bound+=adaptive[i].certified_error;max_bound=std::max(max_bound,adaptive[i].certified_error);converged+=adaptive[i].converged?1:0;
  }
  mean_steps/=static_cast<double>(n);mean_bound/=static_cast<double>(n);
  std::cout<<"MARVIN_ACE_BENCH v0.2\nbackend,cpu_reference\ncount,"<<n<<"\nq,"<<q<<"\nepsilon,"<<eps<<"\nuser_fixed_steps,"<<user_fixed_steps<<"\ncertified_fixed_steps,"<<safe_steps<<"\nrepetitions,5\n";
  std::cout<<std::setprecision(12)<<"user_fixed_median_ms,"<<median(user_times)<<"\ncertified_fixed_median_ms,"<<median(safe_times)<<"\nadaptive_median_ms,"<<median(adaptive_times)<<"\n";
  std::cout<<"adaptive_mean_steps,"<<mean_steps<<"\nadaptive_converged,"<<converged<<"\nmax_error_vs_deep_reference,"<<max_error<<"\nmax_user_fixed_error_vs_deep_reference,"<<max_user_error<<"\nmax_certified_fixed_error_vs_deep_reference,"<<max_safe_error<<"\nmean_certified_bound,"<<mean_bound<<"\nmax_certified_bound,"<<max_bound<<"\n";
  std::cout<<"reference_depth,4096\nnote,certified fixed depth uses q^k*max_initial_delta/(1-q) <= epsilon in exact arithmetic\n";
  return converged==n?0:2;
}
