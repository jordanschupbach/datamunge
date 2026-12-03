/// @file gmm_estimation.cpp
/// @brief Generalized method of moments (wrapper over gmm_estimation.h).

#include <datamunge/stats/gmm_estimation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gmm_estimation.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <vector>

namespace datamunge::stats {
/// @brief Trampolines from the C moment callbacks to the C++ functions.
namespace {

using Matrix = linalg::DenseMatrix<double>; ///< Dense matrix of doubles.

/// @brief The C++ callbacks and the matrices they last returned.
struct Context {
    const MomentFunction* moments;  ///< Moment function.
    const MomentJacobian* jacobian; ///< Optional Jacobian.
    Matrix last_moments;            ///< Storage behind the last moment view.
    Matrix last_jacobian;           ///< Storage behind the last Jacobian view.
};

/// @brief Calls @p f(theta) into @p slot and exposes it through @p out.
///
/// A std::runtime_error (the class the line search treats as "outside the domain") maps to
/// DATAMUNGE_RUNTIME_ERROR and any other exception to DATAMUNGE_LOGIC_ERROR; either is held for
/// base::check to rethrow. Every call first drops an exception held from an earlier call: the C
/// code swallows runtime-class failures of trial points and always evaluates again afterwards.
/// @param f Callback.
/// @param slot Storage for the result.
/// @param theta Parameters.
/// @param k Number of parameters.
/// @param out Receives the view.
/// @return The status for the C code.
template <class F>
datamunge_status call(const F& f, Matrix& slot, const double* theta, std::size_t k, datamunge_cmat_f64* out) noexcept {
    base::detail::pending_exception = nullptr;
    try {
        slot = f(std::vector<double>(theta, theta + k));
        *out = datamunge_cmat_f64_of(slot.data().data(), slot.rows(), slot.cols());
        return DATAMUNGE_OK;
    } catch (const std::runtime_error&) {
        base::detail::pending_exception = std::current_exception();
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "a callback threw a C++ exception");
    } catch (...) {
        base::detail::pending_exception = std::current_exception();
        return datamunge_error(DATAMUNGE_LOGIC_ERROR, "a callback threw a C++ exception");
    }
}

/// @brief C moment trampoline.
datamunge_status moments_cb(void* user, const double* theta, std::size_t k, datamunge_cmat_f64* out) {
    auto* c = static_cast<Context*>(user);
    return call(*c->moments, c->last_moments, theta, k, out);
}

/// @brief C Jacobian trampoline.
datamunge_status jacobian_cb(void* user, const double* theta, std::size_t k, datamunge_cmat_f64* out) {
    auto* c = static_cast<Context*>(user);
    return call(*c->jacobian, c->last_jacobian, theta, k, out);
}

/// @brief Releases a C result.
struct Release {
    datamunge_stats_GmmResult* r; ///< Result.
    ~Release() { datamunge_stats_GmmResult_clear(r); }
};

} // namespace

GmmResult generalized_method_of_moments(const MomentFunction& moments, const std::vector<double>& start,
                                        const GmmOptions& options) {
    Context ctx{&moments, &options.jacobian, {}, {}};
    const datamunge_stats_GmmMoments cb{moments ? &moments_cb : nullptr, options.jacobian ? &jacobian_cb : nullptr,
                                        &ctx};
    const auto& iw = options.initial_weights;
    const datamunge_stats_GmmOptions o{static_cast<int>(options.estimator),
                                       datamunge_cmat_f64_of(iw.data().data(), iw.rows(), iw.cols()),
                                       options.centered ? 1 : 0,
                                       options.max_iterations,
                                       options.tolerance,
                                       options.confidence};
    datamunge_stats_GmmResult c{};
    base::detail::pending_exception = nullptr;
    const datamunge_status st = datamunge_stats_generalized_method_of_moments(&cb, start.data(), start.size(), &o, &c);
    Release release{&c};
    if (st == DATAMUNGE_OK)
        base::detail::pending_exception = nullptr;
    base::check(st);
    const std::size_t k = c.k, q = c.q;
    GmmResult out;
    out.coefficients.assign(c.coefficients, c.coefficients + k);
    out.standard_errors.assign(c.standard_errors, c.standard_errors + k);
    out.z_values.assign(c.z_values, c.z_values + k);
    out.p_values.assign(c.p_values, c.p_values + k);
    out.lower.assign(c.lower, c.lower + k);
    out.upper.assign(c.upper, c.upper + k);
    out.covariance = Matrix(k, k, 0.0);
    std::copy(c.covariance, c.covariance + k * k, out.covariance.data().begin());
    out.weights = Matrix(q, q, 0.0);
    std::copy(c.weights, c.weights + q * q, out.weights.data().begin());
    out.mean_moments.assign(c.mean_moments, c.mean_moments + q);
    out.objective = c.objective;
    out.j_statistic = c.j_statistic;
    out.j_p_value = c.j_p_value;
    out.df = c.df;
    out.n = c.n;
    out.steps = c.steps;
    out.converged = c.converged != 0;
    return out;
}

} // namespace datamunge::stats
