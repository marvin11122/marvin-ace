# MARVIN ACE — mathematical contract (v0.1)

## 1. Geometric state transform

For a unit rotor R in Cl+(3,0), define rho_R(x)=R x reverse(R). On grade-1 vectors this is an orthogonal map, hence ||rho_R(x)-rho_R(y)||_2 = ||x-y||_2 and ||rho_R(x)||_2=||x||_2. The implementation stores the even subalgebra as (s,b23,b31,b12), matching the existing `marvin-ga` convention. Inputs are normalized at the API boundary.

## 2. Contractive rotor recurrence

F(x)=q rho_R(x)+b, with 0 <= q < 1. Then F is a contraction with constant q. Banach's fixed-point theorem gives a unique x*. Let d_k=||x_(k+1)-x_k||. Since x_(k+1)-x_k=(q rho_R-I)(x_k-x*) and the smallest singular value of I-q rho_R is at least 1-q, we have ||x_k-x*|| <= d_k/(1-q). Thus d_k <= (1-q) epsilon is a sufficient stopping condition for ||x_k-x*|| <= epsilon.

The bound applies in exact arithmetic. Floating-point evaluation adds rounding error; v0.1 reports the analytic bound but does not yet include a rigorous accumulated-roundoff interval. Validation therefore compares against a high-depth reference and records maximum observed error.

## 3. Tropical dependency scheduling

For a DAG with edge u->v and nonnegative integer edge weight w_uv, earliest-finish values obey E(v)=max_(u->v)(E(u)+w_uv), with source values zero. This is max-plus linear propagation and computes weighted critical-path lengths. v0.1 includes a DAG implementation and cycle rejection. LPT ordering is a separate independent-task heuristic; it is not a substitute for DAG critical-path scheduling.

## 4. What is not claimed

The rotor recurrence is a controlled numerical test problem, not a language-model layer. Its adaptive savings do not establish gains in transformer inference, KV-cache efficiency, or RL throughput. Those require separate model-level experiments and quality metrics.
