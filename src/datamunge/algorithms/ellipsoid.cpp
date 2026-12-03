/// @file ellipsoid.cpp
/// @brief Ellipsoid cuts and optimizer: thin wrappers over the C API (ellipsoid.h).
#include <datamunge/algorithms/ellipsoid.hpp>
#include <datamunge/algorithms/ellipsoid.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <functional>
#include <vector>

namespace datamunge::algorithms {
/// @brief Private conversions between the C++ records and the C API.
namespace {
static_assert(static_cast<int>(EllipsoidStop::iteration_limit) == DATAMUNGE_ALGORITHMS_ELLIPSOID_ITERATION_LIMIT);
static_assert(static_cast<int>(EllipsoidStop::zero_subgradient) == DATAMUNGE_ALGORITHMS_ELLIPSOID_ZERO_SUBGRADIENT);
static_assert(static_cast<int>(EllipsoidStop::support_tolerance) == DATAMUNGE_ALGORITHMS_ELLIPSOID_SUPPORT_TOLERANCE);
static_assert(static_cast<int>(EllipsoidStop::center_stagnation) == DATAMUNGE_ALGORITHMS_ELLIPSOID_CENTER_STAGNATION);
static_assert(sizeof(graphics::DiagramPoint) == sizeof(datamunge_plot_DiagramPoint));

using Objective   = std::function<double(const std::vector<double>&)>; ///< C++ objective callback.
using Subgradient = std::function<std::vector<double>(const std::vector<double>&)>; ///< C++ oracle callback.

/// @brief Borrowed C view of a C++ state, valid while the state lives.
struct View {
    std::vector<datamunge_cvec_f64> rows; ///< One view per factor row.
    datamunge_algorithms_EllipsoidStateView view{}; ///< The C view.
    /// @brief Views @p s.
    /// @param s The C++ state.
    explicit View(const EllipsoidState& s) {
        rows.reserve(s.lower.size());
        for (const auto& r : s.lower) rows.push_back(datamunge_cvec_f64_of(r.data(), r.size()));
        view = {s.center.data(), s.center.size(), rows.data(), rows.size()};
    }
};

/// @brief C++ state from flat C arrays.
/// @param center n coordinates.
/// @param lower Row-major n by n factor.
/// @param n Dimension.
/// @return The owned C++ state.
EllipsoidState state_of(const double* center, const double* lower, std::size_t n) {
    EllipsoidState s;
    s.center.assign(center, center + n);
    s.lower.reserve(n);
    for (std::size_t i = 0; i < n; ++i) s.lower.emplace_back(lower + i * n, lower + (i + 1) * n);
    return s;
}

/// @brief C++ state from an owned C state.
/// @param s The C state.
/// @return The owned C++ state.
EllipsoidState state_of(const datamunge_algorithms_EllipsoidState& s) { return state_of(s.center, s.lower, s.n); }

/// @brief C++ outcome from an owned C outcome.
/// @param o The C outcome.
/// @return The owned C++ outcome.
EllipsoidOutcome outcome_of(const datamunge_algorithms_EllipsoidOutcome& o) {
    EllipsoidOutcome out;
    out.result.x.assign(o.x, o.x + o.state.n);
    out.result.value = o.value;
    out.result.iterations = o.iterations;
    out.state = state_of(o.state);
    out.stop = static_cast<EllipsoidStop>(o.stop);
    out.has_support_bound = o.has_support_bound;
    out.last_support_bound = o.last_support_bound;
    out.work = {o.work.objective_calls, o.work.subgradient_calls, o.work.updates, o.work.support_products,
                o.work.factor_entries_updated};
    return out;
}

/// @brief Both C++ callbacks of one optimizer call.
struct Callbacks {
    const Objective* f; ///< Objective.
    const Subgradient* g; ///< Subgradient oracle.
};

/// @brief C objective trampoline.
/// @param context Callbacks.
/// @param x Center coordinates.
/// @param n Their number.
/// @param out Receives f(x).
/// @return The status for the C code.
datamunge_status objective(void* context, const double* x, std::size_t n, double* out) {
    return base::guard([&] { *out = (*static_cast<Callbacks*>(context)->f)(std::vector<double>(x, x + n)); });
}

/// @brief C subgradient trampoline (reports the returned length; copies only a matching one).
/// @param context Callbacks.
/// @param x Center coordinates.
/// @param n Their number.
/// @param out Receives the gradient.
/// @param size Receives its length.
/// @return The status for the C code.
datamunge_status subgradient(void* context, const double* x, std::size_t n, double* out, std::size_t* size) {
    return base::guard([&] {
        const auto g = (*static_cast<Callbacks*>(context)->g)(std::vector<double>(x, x + n));
        *size = g.size();
        if (g.size() == n) std::copy(g.begin(), g.end(), out);
    });
}

/// @brief Owns a C outcome.
struct OutcomeHolder {
    datamunge_algorithms_EllipsoidOutcome o{}; ///< The outcome.
    ~OutcomeHolder() { datamunge_algorithms_EllipsoidOutcome_free(&o); }
};
/// @brief Owns a C trace.
struct TraceHolder {
    datamunge_algorithms_EllipsoidTrace t{}; ///< The trace.
    ~TraceHolder() { datamunge_algorithms_EllipsoidTrace_free(&t); }
};
/// @brief Owns a C cut.
struct CutHolder {
    datamunge_algorithms_EllipsoidCut c{}; ///< The cut.
    ~CutHolder() { datamunge_algorithms_EllipsoidCut_free(&c); }
};
} // namespace

EllipsoidState ellipsoid_ball(const std::vector<double>& center, double radius) {
    datamunge_algorithms_EllipsoidState s{};
    base::check(datamunge_algorithms_ellipsoid_ball(center.data(), center.size(), radius, &s));
    try {
        auto out = state_of(s);
        datamunge_algorithms_EllipsoidState_free(&s);
        return out;
    } catch (...) {
        datamunge_algorithms_EllipsoidState_free(&s);
        throw;
    }
}

double ellipsoid_log_volume(const EllipsoidState& state) {
    const View v(state);
    double out = 0;
    base::check(datamunge_algorithms_ellipsoid_log_volume(&v.view, &out));
    return out;
}

double ellipsoid_log_volume_ratio(std::size_t dimension) {
    double out = 0;
    base::check(datamunge_algorithms_ellipsoid_log_volume_ratio(dimension, &out));
    return out;
}

EllipsoidCut ellipsoid_central_cut(const EllipsoidState& state, const std::vector<double>& gradient) {
    const View v(state);
    CutHolder h;
    base::check(datamunge_algorithms_ellipsoid_central_cut(&v.view, gradient.data(), gradient.size(), &h.c));
    EllipsoidCut out;
    out.state = state_of(h.c.state);
    out.support_bound = h.c.support_bound;
    out.log_volume_before = h.c.log_volume_before;
    out.log_volume_after = h.c.log_volume_after;
    out.center_changed = h.c.center_changed;
    return out;
}

std::vector<graphics::DiagramPoint> ellipsoid_outline(const EllipsoidState& state, std::size_t segments,
                                                      std::size_t max_segments) {
    const View v(state);
    datamunge_plot_DiagramPoint* p = nullptr;
    std::size_t count = 0;
    base::check(datamunge_algorithms_ellipsoid_outline(&v.view, segments, max_segments, &p, &count));
    base::Handle<void, datamunge_free> owned(p);
    std::vector<graphics::DiagramPoint> points;
    points.reserve(count);
    for (std::size_t i = 0; i < count; ++i) points.push_back({p[i].x, p[i].y});
    return points;
}

EllipsoidOutcome ellipsoid_minimize_work(const std::function<double(const std::vector<double>&)>& f,
    const std::function<std::vector<double>(const std::vector<double>&)>& subgradient_fn, const std::vector<double>& center,
    double radius, int max_iter, double tol) {
    Callbacks cb{&f, &subgradient_fn};
    OutcomeHolder h;
    base::check(datamunge_algorithms_ellipsoid_minimize_work(f ? objective : nullptr,
                                                             subgradient_fn ? subgradient : nullptr, &cb,
                                                             center.data(), center.size(), radius, max_iter, tol,
                                                             &h.o));
    return outcome_of(h.o);
}

EllipsoidTrace ellipsoid_minimize_trace(const std::function<double(const std::vector<double>&)>& f,
    const std::function<std::vector<double>(const std::vector<double>&)>& subgradient_fn, const std::vector<double>& center,
    double radius, int max_iter, double tol, std::size_t max_entries) {
    Callbacks cb{&f, &subgradient_fn};
    TraceHolder h;
    base::check(datamunge_algorithms_ellipsoid_minimize_trace(f ? objective : nullptr,
                                                              subgradient_fn ? subgradient : nullptr, &cb,
                                                              center.data(), center.size(), radius, max_iter, tol,
                                                              max_entries, &h.t));
    const auto& t = h.t;
    const std::size_t n = t.n;
    EllipsoidTrace out;
    out.outcome = outcome_of(t.outcome);
    out.samples.reserve(t.sample_count);
    for (std::size_t k = 0; k < t.sample_count; ++k)
        out.samples.push_back({state_of(t.sample_centers + k * n, t.sample_lowers + k * n * n, n),
                               t.samples[k].objective, t.samples[k].best_value, t.samples[k].log_volume});
    out.iterations.reserve(t.iteration_count);
    for (std::size_t k = 0; k < t.iteration_count; ++k)
        out.iterations.push_back({t.iterations[k].state_index,
                                  std::vector<double>(t.gradients + k * n, t.gradients + (k + 1) * n),
                                  t.iterations[k].support_bound, t.iterations[k].updated});
    out.captured_entries = t.captured_entries;
    return out;
}

EllipsoidResult ellipsoid_minimize(const std::function<double(const std::vector<double>&)>& f,
    const std::function<std::vector<double>(const std::vector<double>&)>& subgradient_fn, std::vector<double> center,
    double radius, int max_iter, double tol) {
    return ellipsoid_minimize_work(f, subgradient_fn, center, radius, max_iter, tol).result;
}
} // namespace datamunge::algorithms
