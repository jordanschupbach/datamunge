/// @file maximum_likelihood.cpp
/// @brief General maximum likelihood (wrappers over the C API in maximum_likelihood.h).

#include <datamunge/stats/maximum_likelihood.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/maximum_likelihood.h>

namespace datamunge::stats {

namespace {

using Matrix = linalg::DenseMatrix<double>;

/// @brief The C++ callbacks behind the C trampolines, with a reusable parameter vector.
struct Callbacks {
    const ObservationLogLikelihood& loglik; ///< Per-observation log likelihood.
    const ObservationScore& score;          ///< Optional analytic score.
    std::vector<double> theta;              ///< Parameters passed to the callbacks.
};

datamunge_status loglik_trampoline(void* user, const double* theta, std::size_t p, std::size_t i, double* out) {
    return base::guard([&] {
        auto& c = *static_cast<Callbacks*>(user);
        c.theta.assign(theta, theta + p);
        *out = c.loglik(c.theta, i);
    });
}

datamunge_status score_trampoline(void* user, const double* theta, std::size_t p, std::size_t i, double* out) {
    return base::guard([&]() -> datamunge_status {
        auto& c = *static_cast<Callbacks*>(user);
        c.theta.assign(theta, theta + p);
        const auto g = c.score(c.theta, i);
        if (g.size() != p)
            return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                   "maximum_likelihood: score must have one entry per parameter");
        for (std::size_t j = 0; j < p; ++j)
            out[j] = g[j];
        return DATAMUNGE_OK;
    });
}

template <class F>
MaximumLikelihoodFit run(F&& call, std::size_t n, std::size_t p, const ObservationLogLikelihood& log_likelihood,
                         const MaximumLikelihoodOptions& options, const ObservationScore& score) {
    Callbacks callbacks{log_likelihood, score, std::vector<double>(p)};
    const datamunge_stats_MaximumLikelihoodOptions o{options.lower.data(),   options.lower.size(),
                                                     options.upper.data(),   options.upper.size(),
                                                     options.max_iterations, options.gradient_tolerance,
                                                     options.relative_step};
    datamunge_stats_MaximumLikelihoodFit c{};
    base::check(call(n, log_likelihood ? loglik_trampoline : nullptr, score ? score_trampoline : nullptr,
                     static_cast<void*>(&callbacks), &o, &c));
    struct Release {
        datamunge_stats_MaximumLikelihoodFit* f;
        ~Release() { datamunge_stats_MaximumLikelihoodFit_clear(f); }
    } release{&c};
    const auto square = [&](const double* m) { return Matrix(p, p, std::vector<double>(m, m + p * p)); };
    MaximumLikelihoodFit fit;
    fit.estimate.assign(c.estimate, c.estimate + p);
    fit.log_likelihood = c.log_likelihood;
    fit.score_contributions = Matrix(n, p, std::vector<double>(c.score_contributions, c.score_contributions + n * p));
    fit.observed_information = square(c.observed_information);
    fit.outer_product = square(c.outer_product);
    fit.covariance = square(c.covariance);
    fit.robust_covariance = square(c.robust_covariance);
    fit.standard_errors.assign(c.standard_errors, c.standard_errors + p);
    fit.at_bound.assign(c.at_bound, c.at_bound + p);
    fit.iterations = c.iterations;
    fit.converged = c.converged != 0;
    return fit;
}

} // namespace

MaximumLikelihoodFit maximum_likelihood(std::size_t n, const std::vector<double>& start,
                                        const ObservationLogLikelihood& log_likelihood,
                                        const MaximumLikelihoodOptions& options, const ObservationScore& score) {
    return run(
        [&](std::size_t m, auto ll, auto sc, void* user, const auto* o, auto* out) {
            return datamunge_stats_maximum_likelihood(m, start.data(), start.size(), ll, sc, user, o, out);
        },
        n, start.size(), log_likelihood, options, score);
}

MaximumLikelihoodFit evaluate_likelihood(std::size_t n, const std::vector<double>& theta,
                                         const ObservationLogLikelihood& log_likelihood,
                                         const MaximumLikelihoodOptions& options, const ObservationScore& score) {
    return run(
        [&](std::size_t m, auto ll, auto sc, void* user, const auto* o, auto* out) {
            return datamunge_stats_evaluate_likelihood(m, theta.data(), theta.size(), ll, sc, user, o, out);
        },
        n, theta.size(), log_likelihood, options, score);
}

} // namespace datamunge::stats
