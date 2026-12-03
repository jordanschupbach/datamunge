#pragma once

/// @file frank_wolfe.hpp
/// @brief The Frank-Wolfe (conditional gradient) method for smooth convex minimisation over a
///        compact convex set, with the duality-gap certificate, three step rules, away-step and
///        pairwise variants, linear minimisation oracles, and Gaussian-location NPMLE.
///
/// Frank-Wolfe never projects onto the feasible set \f$C\f$. Each step asks a *linear
/// minimisation oracle* (LMO) for \f$s_k=\arg\min_{s\in C}\langle\nabla f(x_k),s\rangle\f$, a
/// vertex of \f$C\f$, and moves towards it: \f$x_{k+1}=x_k+\gamma_k(s_k-x_k)\f$. Iterates are
/// convex combinations of vertices, so they stay feasible and, over the simplex or an
/// \f$\ell_1\f$ ball, sparse. The *Frank-Wolfe gap*
/// \f$g_k=\langle\nabla f(x_k),x_k-s_k\rangle\f$ bounds \f$f(x_k)-f^\star\f$ from above at no
/// extra cost.
///
/// The vanilla method converges at rate \f$O(1/k)\f$, and no faster when the optimum lies on a
/// face of a polytope: it zig-zags towards the face. The away-step and pairwise variants
/// (Wolfe 1970; Lacoste-Julien and Jaggi 2015) keep the iterate's active set of vertices and
/// can move weight *away* from a bad vertex, which gives linear convergence for strongly
/// convex objectives over polytopes.

#include <datamunge/algorithms/frank_wolfe.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <vector>

namespace datamunge::algorithms {

/// @brief Step-size rule for `frank_wolfe`.
enum class FrankWolfeStep {
    Standard,  ///< \f$\gamma_k=2/(k+2)\f$; vanilla variant only.
    ShortStep, ///< \f$\gamma=\min(\gamma_{\max}, \langle-\nabla f,d\rangle/(L\|d\|^2))\f$; needs `lipschitz`.
    LineSearch ///< Exact line search: safeguarded regula falsi on \f$\langle\nabla f(x+\gamma d),d\rangle\f$ over \f$[0,\gamma_{\max}]\f$.
};

/// @brief Which directions `frank_wolfe` may take.
enum class FrankWolfeVariant {
    Vanilla,  ///< Always towards the LMO vertex.
    AwayStep, ///< Towards the LMO vertex, or away from the worst active vertex, whichever descends faster.
    Pairwise  ///< Move weight from the worst active vertex straight to the LMO vertex.
};

/// @brief What one Frank-Wolfe iteration did.
enum class FrankWolfeMove : char {
    Forward  = 'F', ///< Step towards the LMO vertex.
    Away     = 'A', ///< Step away from an active vertex, which stays active.
    Drop     = 'D', ///< Away or pairwise step that removed an active vertex.
    Pairwise = 'P'  ///< Pairwise step that kept both vertices active.
};

/// @brief Options for `frank_wolfe`.
struct FrankWolfeOptions {
    int               max_iter          = 1000;                     ///< Maximum number of steps.
    double            tolerance         = 0.0;                      ///< Stop when the Frank-Wolfe gap is at most this.
    FrankWolfeVariant variant           = FrankWolfeVariant::Vanilla; ///< Directions allowed.
    FrankWolfeStep    step              = FrankWolfeStep::Standard; ///< Step-size rule.
    double            lipschitz         = 0.0;                      ///< Gradient Lipschitz constant (ShortStep).
    int               line_search_iters = 60;                       ///< Maximum slope evaluations per line search.
    bool              record_path       = false;                    ///< Keep every iterate in `path`.
};

/// @brief Result and trace of `frank_wolfe`.
struct FrankWolfeResult {
    std::vector<double>              x;             ///< Final iterate.
    std::vector<double>              objective;     ///< \f$f(x_k)\f$ for \f$k=0,\dots,K\f$ (size iterations+1).
    std::vector<double>              gap;           ///< Frank-Wolfe gap \f$g_k\f$ for \f$k=0,\dots,K\f$.
    std::vector<double>              step_size;     ///< \f$\gamma_k\f$ of each step.
    std::vector<FrankWolfeMove>      moves;         ///< Kind of each step.
    std::vector<int>                 active_atoms;  ///< Active vertices after each step.
    std::vector<std::vector<double>> path;          ///< \f$x_0,\dots,x_K\f$ (if `record_path`).
    std::vector<std::vector<double>> atoms;         ///< Final active vertices.
    std::vector<double>              weights;       ///< Their convex weights (sum 1).
    int                              iterations{};  ///< Steps taken, \f$K\f$.
    bool                             converged{};   ///< Whether the gap reached `tolerance`.
};

/// @brief Bridge from the C++ templates to the C kernel (datamunge/algorithms/frank_wolfe.h).
namespace frank_wolfe_detail {

/// @brief The user's callables, borrowed for one run.
template <class F, class Grad, class Lmo>
struct Callbacks {
    F&    f;    ///< Objective.
    Grad& grad; ///< Gradient.
    Lmo&  lmo;  ///< Linear minimisation oracle.
};

/// @brief Copies the first @p n entries of @p v to @p out (zeros past a short @p v).
template <class V>
void fill(const V& v, double* out, std::size_t n) {
    const std::size_t m = std::min<std::size_t>(v.size(), n);
    for (std::size_t i = 0; i < m; ++i) out[i] = v[i];
    for (std::size_t i = m; i < n; ++i) out[i] = 0.0;
}

/// @brief C objective trampoline.
template <class C>
datamunge_status objective(void* ctx, const double* x, std::size_t n, double* out) {
    return base::guard([&] { *out = static_cast<double>(static_cast<C*>(ctx)->f(std::vector<double>(x, x + n))); });
}

/// @brief C gradient trampoline.
template <class C>
datamunge_status gradient(void* ctx, const double* x, std::size_t n, double* out) {
    return base::guard([&] { fill(static_cast<C*>(ctx)->grad(std::vector<double>(x, x + n)), out, n); });
}

/// @brief C oracle trampoline.
template <class C>
datamunge_status oracle(void* ctx, const double* g, std::size_t n, double* out) {
    return base::guard([&] { fill(static_cast<C*>(ctx)->lmo(std::vector<double>(g, g + n)), out, n); });
}

/// @brief C options from C++ options.
inline datamunge_algorithms_FrankWolfeOptions c_options(const FrankWolfeOptions& o) {
    datamunge_algorithms_FrankWolfeOptions c = datamunge_algorithms_frank_wolfe_default_options();
    c.max_iter          = o.max_iter;
    c.tolerance         = o.tolerance;
    c.variant           = static_cast<datamunge_algorithms_FrankWolfeVariant>(o.variant);
    c.step              = static_cast<datamunge_algorithms_FrankWolfeStep>(o.step);
    c.lipschitz         = o.lipschitz;
    c.line_search_iters = o.line_search_iters;
    c.record_path       = o.record_path;
    return c;
}

/// @brief Rows of a row-major block.
inline std::vector<std::vector<double>> rows(const double* data, std::size_t count, std::size_t n) {
    std::vector<std::vector<double>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.emplace_back(data + i * n, data + (i + 1) * n);
    return out;
}

/// @brief Owns a C result for the duration of the conversion.
struct ResultOwner {
    datamunge_algorithms_FrankWolfeResult r{}; ///< The C result.
    ~ResultOwner() { datamunge_algorithms_FrankWolfeResult_free(&r); }
};

/// @brief The C++ result from a C result.
inline FrankWolfeResult convert(const datamunge_algorithms_FrankWolfeResult& c) {
    FrankWolfeResult r;
    r.x.assign(c.x, c.x + c.n);
    r.objective.assign(c.objective, c.objective + c.record_count);
    r.gap.assign(c.gap, c.gap + c.record_count);
    const auto k = static_cast<std::size_t>(c.iterations);
    if (k) {
        r.step_size.assign(c.step_size, c.step_size + k);
        for (std::size_t i = 0; i < k; ++i) r.moves.push_back(static_cast<FrankWolfeMove>(c.moves[i]));
        r.active_atoms.assign(c.active_atoms, c.active_atoms + k);
    }
    r.path       = rows(c.path, c.path_count, c.n);
    r.atoms      = rows(c.atoms, c.atom_count, c.n);
    r.weights.assign(c.weights, c.weights + c.atom_count);
    r.iterations = c.iterations;
    r.converged  = c.converged;
    return r;
}

} // namespace frank_wolfe_detail

/// @brief Minimise a smooth convex @p f over a compact convex set given by its LMO, starting
///        from a convex combination of known points of the set.
///
/// The iterate is kept as a convex combination of "atoms": the starting atoms and the vertices
/// the LMO returns. Away-step and pairwise moves shift weight between them, so they need no
/// knowledge of the set beyond the oracle, and can drop any starting atom.
/// @param f Objective, `double(const std::vector<double>&)`.
/// @param grad Gradient, `std::vector<double>(const std::vector<double>&)`.
/// @param lmo Linear minimisation oracle: given a gradient @c g, returns a point of the set
///        minimising \f$\langle g,s\rangle\f$ (a vertex, so that equal vertices compare equal).
/// @param atoms Starting points of the set (all the same length).
/// @param weights Their convex weights (nonnegative, summing to 1).
/// @param options Iterations, tolerance, variant, step rule, path recording.
/// @return The final iterate with its objective, gap, step and active-set trace.
/// @throws std::invalid_argument If @p atoms is empty or does not match @p weights, if a
///         Standard step is asked for with away or pairwise moves, or ShortStep without a
///         positive `lipschitz`.
/// @throws std::logic_error If no active vertex can be chosen for an away or pairwise move
///         (every gradient product is NaN).
/// Exceptions thrown by @p f, @p grad or @p lmo propagate unchanged.
template <class F, class Grad, class Lmo>
FrankWolfeResult frank_wolfe(F f, Grad grad, Lmo lmo, std::vector<std::vector<double>> atoms,
                             std::vector<double> weights, const FrankWolfeOptions& options) {
    namespace d = frank_wolfe_detail;
    using C     = d::Callbacks<F, Grad, Lmo>;
    C                   callbacks{f, grad, lmo};
    const std::size_t   n = atoms.empty() ? 0 : atoms.front().size();
    std::vector<double> flat(atoms.size() * n);
    for (std::size_t a = 0; a < atoms.size(); ++a) d::fill(atoms[a], flat.data() + a * n, n);
    const auto     c = d::c_options(options);
    d::ResultOwner o;
    base::check(datamunge_algorithms_frank_wolfe(&d::objective<C>, &d::gradient<C>, &d::oracle<C>, &callbacks,
                                                 flat.data(), atoms.size(), n, weights.data(), weights.size(), &c,
                                                 &o.r));
    return d::convert(o.r);
}

/// @brief Minimise a smooth convex @p f over a compact convex set given by its LMO, from the
///        feasible point @p x0 (a single starting atom).
/// @param f Objective, `double(const std::vector<double>&)`.
/// @param grad Gradient, `std::vector<double>(const std::vector<double>&)`.
/// @param lmo Linear minimisation oracle.
/// @param x0 Feasible starting point.
/// @param options Iterations, tolerance, variant, step rule, path recording.
/// @return The final iterate with its objective, gap, step and active-set trace.
/// @throws std::invalid_argument As for the atoms overload.
template <class F, class Grad, class Lmo>
FrankWolfeResult frank_wolfe(F f, Grad grad, Lmo lmo, std::vector<double> x0, const FrankWolfeOptions& options) {
    return frank_wolfe(f, grad, lmo, std::vector<std::vector<double>>{std::move(x0)}, std::vector<double>{1.0},
                       options);
}

/// @brief Vanilla Frank-Wolfe with the standard step \f$2/(k+2)\f$ for exactly @p iters steps.
/// @param f Objective.
/// @param grad Gradient.
/// @param lmo Linear minimisation oracle.
/// @param x0 Feasible starting point.
/// @param iters Number of steps; `objective` has @p iters + 1 entries.
/// @return The final iterate and its trace.
template <class F, class Grad, class Lmo>
FrankWolfeResult frank_wolfe(F f, Grad grad, Lmo lmo, std::vector<double> x0, int iters) {
    FrankWolfeOptions options;
    options.max_iter  = iters;
    options.tolerance = -std::numeric_limits<double>::infinity();
    return frank_wolfe(f, grad, lmo, std::move(x0), options);
}

/// @brief LMO for the probability simplex \f$\{x\ge0,\sum x_i=1\}\f$: the unit vector on the
///        coordinate with the smallest gradient.
/// @param g Gradient.
/// @return The minimising vertex.
inline std::vector<double> simplex_lmo(const std::vector<double>& g) {
    std::vector<double> s(g.size());
    datamunge_algorithms_simplex_lmo(g.data(), g.size(), s.data());
    return s;
}

/// @brief LMO for the \f$\ell_1\f$ ball \f$\{\|x\|_1\le r\}\f$: \f$-r\,\mathrm{sign}(g_i)e_i\f$ on
///        the coordinate with the largest \f$|g_i|\f$.
/// @param g Gradient.
/// @param radius Ball radius \f$r\f$.
/// @return The minimising vertex.
inline std::vector<double> l1_ball_lmo(const std::vector<double>& g, double radius) {
    std::vector<double> s(g.size());
    datamunge_algorithms_l1_ball_lmo(g.data(), g.size(), radius, s.data());
    return s;
}

/// @brief LMO for the convex hull of a finite list of vertices: the vertex minimising
///        \f$\langle g,v\rangle\f$ (the first on ties).
/// @param g Gradient.
/// @param vertices The polytope's vertices.
/// @return The minimising vertex.
/// @throws std::invalid_argument If @p vertices is empty.
inline std::vector<double> vertex_lmo(const std::vector<double>& g, const std::vector<std::vector<double>>& vertices) {
    std::vector<const double*> rows;
    rows.reserve(vertices.size());
    for (const auto& v : vertices) rows.push_back(v.data());
    std::size_t best = 0;
    base::check(datamunge_algorithms_vertex_lmo(g.data(), g.size(), rows.data(), rows.size(), &best));
    return vertices[best];
}

/// @brief Fit of mixing weights on a fixed grid of Gaussian locations.
struct MixingWeightsFit {
    std::vector<double> grid;           ///< Component locations \f$\mu_j\f$.
    std::vector<double> weights;        ///< Mixing weights \f$\pi_j\f$ (sum 1).
    double              log_likelihood{}; ///< Final \f$\sum_i\log\sum_j\pi_j\varphi_\sigma(x_i-\mu_j)\f$.
    std::vector<double> objective;      ///< Mean negative log-likelihood per iteration.
    std::vector<double> gap;            ///< Frank-Wolfe gap \f$\max_j D_j-1\f$ per iteration.
    std::vector<int>    support;        ///< Grid points with positive weight per iteration (EM: above \f$10^{-8}\f$).
    int                 iterations{};   ///< Iterations run.
    bool                converged{};    ///< Whether the gap reached the tolerance.
};

/// @brief Kiefer-Wolfowitz nonparametric MLE of a Gaussian location mixture with known
///        \f$\sigma\f$, on a fixed grid of locations, by Frank-Wolfe over the simplex.
///
/// Minimises \f$f(\pi)=-\frac1n\sum_i\log\sum_j\pi_j\varphi_{ij}\f$ with
/// \f$\varphi_{ij}=\varphi_\sigma(x_i-\mu_j)\f$. The gradient is \f$-D_j\f$ with
/// \f$D_j=\frac1n\sum_i\varphi_{ij}/m_i\f$ and \f$m_i=\sum_k\pi_k\varphi_{ik}\f$, so the
/// Frank-Wolfe gap is \f$\max_jD_j-1\f$: zero exactly at the optimum (Lindsay 1983). Starts
/// from equal weights on every grid point, each its own atom, so `support` is the number of
/// grid points with positive weight: vanilla steps never remove one, away and pairwise steps
/// can. The variant and step come from @p options.
/// @param data Observations \f$x_i\f$.
/// @param grid Locations \f$\mu_j\f$.
/// @param sigma Known component standard deviation.
/// @param options Frank-Wolfe options.
/// @return The weights and the per-iteration trace.
/// @throws std::invalid_argument If data or grid is empty or sigma is not positive.
MixingWeightsFit gaussian_location_npmle(const std::vector<double>& data, const std::vector<double>& grid,
                                         double sigma, const FrankWolfeOptions& options);

/// @brief The same mixing-weights problem solved by EM, \f$\pi_j\leftarrow\pi_jD_j\f$, from the
///        uniform weights, for comparison with `gaussian_location_npmle`.
///
/// EM increases the likelihood at every step and keeps every weight positive, so it never
/// reaches a sparse solution in finite time.
/// @param data Observations.
/// @param grid Locations.
/// @param sigma Known component standard deviation.
/// @param max_iter Maximum iterations.
/// @param tolerance Stop when the gap \f$\max_jD_j-1\f$ is at most this.
/// @return The weights and trace (`support` counts weights above \f$10^{-8}\f$).
/// @throws std::invalid_argument If data or grid is empty or sigma is not positive.
MixingWeightsFit gaussian_location_em(const std::vector<double>& data, const std::vector<double>& grid,
                                      double sigma, int max_iter, double tolerance);

} // namespace datamunge::algorithms
