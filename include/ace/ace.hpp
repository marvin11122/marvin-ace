#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ace {
struct Vec3 { double x{}, y{}, z{}; };
struct Rotor { double s{1.0}, b23{}, b31{}, b12{}; };
struct Params { double q{0.90}; double epsilon{1e-5}; std::uint32_t max_steps{4096}; };
struct Result { Vec3 value{}; std::uint32_t steps{}; double last_delta{}; double certified_error{}; bool converged{}; };
struct Task { std::uint32_t id{}; double estimated_cost{}; };

Rotor normalize(Rotor r);
Vec3 sandwich(const Rotor& r, const Vec3& v);
Vec3 step(const Rotor& r, const Vec3& x, const Vec3& b, double q);
Result solve_adaptive(const Rotor& r, Vec3 x0, Vec3 b, const Params& p);
Vec3 solve_fixed(const Rotor& r, Vec3 x0, Vec3 b, double q, std::uint32_t steps);
std::vector<std::uint32_t> lpt_order(const std::vector<Task>& tasks);
std::vector<double> maxplus_earliest_finish(
    std::size_t node_count,
    const std::vector<std::array<std::uint32_t,3>>& edges_and_weights);
double norm(const Vec3& v);
double distance(const Vec3& a, const Vec3& b);
}
