#include "ace/ace.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
static void require(bool x,const char*m){if(!x)throw std::runtime_error(m);}
int main(){
  const ace::Rotor id{1,0,0,0};
  const ace::Vec3 v{1.25,-2.0,0.5};
  require(ace::distance(ace::sandwich(id,v),v)<1e-12,"identity rotor");
  const ace::Rotor rz{std::cos(0.25),0,0,std::sin(0.25)};
  const auto rv=ace::sandwich(rz,v);
  require(std::abs(ace::norm(rv)-ace::norm(v))<1e-12,"rotor preserves norm");
  const ace::Params p{0.8,1e-8,10000}; const ace::Vec3 x0{0.3,-0.4,0.7},b{0.1,0.2,-0.05};
  const auto a=ace::solve_adaptive(rz,x0,b,p);
  const auto ref=ace::solve_fixed(rz,x0,b,p.q,10000);
  require(a.converged,"adaptive converges");
  require(ace::distance(a.value,ref)<=p.epsilon*1.01,"certified adaptive error");
  require(a.certified_error<=p.epsilon*(1.0+1e-10),"certificate threshold");
  const auto times=ace::maxplus_earliest_finish(4,{{0,1,3},{0,2,2},{1,3,4},{2,3,9}});
  require(times[3]==11.0,"max-plus critical path");
  bool cycle=false;try{(void)ace::maxplus_earliest_finish(2,{{0,1,1},{1,0,1}});}catch(const std::invalid_argument&){cycle=true;}
  require(cycle,"cycle detection");
  const auto order=ace::lpt_order({{0,2.0},{1,9.0},{2,4.0}});
  require(order.size()==3 && order[0]==1 && order[1]==2,"LPT ordering");
  std::cout<<"ACE_TESTS PASS\n";
}
