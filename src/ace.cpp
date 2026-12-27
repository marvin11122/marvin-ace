#include "ace/ace.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace ace {
namespace {
Vec3 sandwich_unit(const Rotor& r, const Vec3& v) {
  const double a=r.s*r.s, b=r.b23*r.b23, c=r.b31*r.b31, d=r.b12*r.b12;
  const double e=r.s*r.b23, f=r.s*r.b31, g=r.s*r.b12;
  const double h=r.b23*r.b31, i=r.b23*r.b12, j=r.b31*r.b12;
  return {v.x*(a+b-c-d)+2.0*v.y*(h-g)+2.0*v.z*(i+f),
          2.0*v.x*(h+g)+v.y*(a-b+c-d)+2.0*v.z*(j-e),
          2.0*v.x*(i-f)+2.0*v.y*(j+e)+v.z*(a-b-c+d)};
}
Vec3 step_unit(const Rotor& r,const Vec3& x,const Vec3& b,double q) {
  const Vec3 y=sandwich_unit(r,x); return {q*y.x+b.x,q*y.y+b.y,q*y.z+b.z};
}
}
Rotor normalize(Rotor r) {
  const double n2 = r.s*r.s + r.b23*r.b23 + r.b31*r.b31 + r.b12*r.b12;
  if (!(n2 > 0.0) || !std::isfinite(n2)) throw std::invalid_argument("rotor must have finite nonzero norm");
  const double inv = 1.0/std::sqrt(n2);
  r.s*=inv; r.b23*=inv; r.b31*=inv; r.b12*=inv;
  return r;
}
Vec3 sandwich(const Rotor& in, const Vec3& v) { return sandwich_unit(normalize(in),v); }
Vec3 step(const Rotor& r, const Vec3& x, const Vec3& b, double q) {
  return step_unit(normalize(r),x,b,q);
}
double norm(const Vec3& v) { return std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z); }
double distance(const Vec3& a,const Vec3& b) { return norm({a.x-b.x,a.y-b.y,a.z-b.z}); }
Result solve_adaptive(const Rotor& r, Vec3 x, Vec3 b, const Params& p) {
  if (!(p.q>=0.0 && p.q<1.0)) throw std::invalid_argument("q must be in [0,1)");
  if (!(p.epsilon>0.0) || p.max_steps==0) throw std::invalid_argument("epsilon and max_steps must be positive");
  const double threshold=(1.0-p.q)*p.epsilon;
  const Rotor rn=normalize(r);
  Result out{};
  for (std::uint32_t k=0;k<p.max_steps;++k) {
    const Vec3 next=step_unit(rn,x,b,p.q);
    const double dx=next.x-x.x,dy=next.y-x.y,dz=next.z-x.z;
    const double delta2=dx*dx+dy*dy+dz*dz;
    x=next;
    out.steps=k+1;
    if (delta2<=threshold*threshold) { out.last_delta=std::sqrt(delta2); out.certified_error=out.last_delta/(1.0-p.q); out.converged=true; break; }
    out.last_delta=std::sqrt(delta2); out.certified_error=out.last_delta/(1.0-p.q);
  }
  out.value=x;
  return out;
}
Vec3 solve_fixed(const Rotor& r, Vec3 x, Vec3 b, double q, std::uint32_t steps) {
  if (!(q>=0.0 && q<1.0)) throw std::invalid_argument("q must be in [0,1)");
  const Rotor rn=normalize(r);
  for (std::uint32_t k=0;k<steps;++k) x=step_unit(rn,x,b,q);
  return x;
}
std::vector<std::uint32_t> lpt_order(const std::vector<Task>& tasks) {
  std::vector<std::uint32_t> order(tasks.size());
  for (std::size_t i=0;i<tasks.size();++i) order[i]=static_cast<std::uint32_t>(i);
  std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){ return tasks[a].estimated_cost>tasks[b].estimated_cost; });
  return order;
}
std::vector<double> maxplus_earliest_finish(std::size_t n,const std::vector<std::array<std::uint32_t,3>>& edges) {
  std::vector<std::vector<std::pair<std::uint32_t,double>>> adj(n);
  std::vector<std::uint32_t> indegree(n,0);
  for (const auto& e:edges) {
    if (e[0]>=n || e[1]>=n) throw std::invalid_argument("DAG edge endpoint out of range");
    adj[e[0]].push_back({e[1],static_cast<double>(e[2])}); ++indegree[e[1]];
  }
  std::queue<std::uint32_t> q;
  for (std::uint32_t i=0;i<n;++i) if (!indegree[i]) q.push(i);
  std::vector<double> finish(n,0.0); std::size_t visited=0;
  while(!q.empty()) {
    auto u=q.front(); q.pop(); ++visited;
    for (auto [v,w]:adj[u]) { finish[v]=std::max(finish[v],finish[u]+w); if(--indegree[v]==0) q.push(v); }
  }
  if (visited!=n) throw std::invalid_argument("dependency graph contains a cycle");
  return finish;
}
}
