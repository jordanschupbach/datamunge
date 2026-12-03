/// @file network_meta_analysis.cpp
/// @brief Network meta-analysis (wrapper over the C API in network_meta_analysis.h).
#include <datamunge/stats/network_meta_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/network_meta_analysis.h>

namespace datamunge::stats {
namespace {

/// @brief Dense matrix of doubles.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Owns a C result until it has been converted.
struct Owned {
    datamunge_stats_NetworkMetaAnalysis value{}; ///< C result.
    ~Owned() { datamunge_stats_NetworkMetaAnalysis_clear(&value); }
};

/// @brief Copies a row-major t x t array into a dense matrix.
Matrix matrix(const double* data, std::size_t t) {
    Matrix m(t, t);
    for (std::size_t i = 0; i < t * t; ++i)
        m.data()[i] = data[i];
    return m;
}

/// @brief Converts one block of C estimates.
NetworkEstimates convert(const datamunge_stats_NetworkEstimates& c) {
    const std::size_t t = c.treatments;
    NetworkEstimates e;
    e.estimate = matrix(c.estimate, t);
    e.standard_error = matrix(c.standard_error, t);
    e.lower = matrix(c.lower, t);
    e.upper = matrix(c.upper, t);
    e.p_value = matrix(c.p_value, t);
    e.p_scores.assign(c.p_scores, c.p_scores + t);
    return e;
}

} // namespace

NetworkStudy network_study_from_arms(const std::vector<std::size_t>& treatments, const std::vector<double>& estimates,
                                     const std::vector<double>& variances) {
    const std::size_t m = treatments.size();
    const std::size_t k = m >= 2 ? m - 1 : 0;
    std::vector<double> effects(k);
    Matrix covariance(k, k);
    base::check(datamunge_stats_network_study_from_arms(treatments.data(), m, estimates.data(), estimates.size(),
                                                        variances.data(), variances.size(), effects.data(),
                                                        covariance.data().data()));
    NetworkStudy s;
    s.treatments = treatments;
    s.effects = std::move(effects);
    s.covariance = std::move(covariance);
    return s;
}

NetworkMetaAnalysis network_meta_analysis(const std::vector<NetworkStudy>& studies, const NetworkMetaOptions& options) {
    std::vector<datamunge_stats_NetworkStudy> c(studies.size());
    for (std::size_t k = 0; k < studies.size(); ++k)
        c[k] = {studies[k].treatments.data(), studies[k].treatments.size(), studies[k].effects.data(),
                studies[k].effects.size(), cview(studies[k].covariance)};
    datamunge_stats_NetworkMetaOptions o{options.reference,
        options.estimator == NetworkTauEstimator::reml ? DATAMUNGE_STATS_NETWORK_TAU_REML
                                                       : DATAMUNGE_STATS_NETWORK_TAU_DERSIMONIAN_LAIRD,
        options.confidence, options.larger_is_better ? 1 : 0, options.max_iterations, options.tolerance};
    Owned r;
    base::check(datamunge_stats_network_meta_analysis(c.data(), c.size(), &o, &r.value));
    const auto& v = r.value;
    NetworkMetaAnalysis out;
    out.treatments = v.treatments;
    out.studies = v.studies;
    out.contrasts = v.contrasts;
    out.designs = v.designs;
    out.common = convert(v.common);
    out.random = convert(v.random);
    out.q = v.q;
    out.q_df = v.q_df;
    out.q_p_value = v.q_p_value;
    out.q_within = v.q_within;
    out.q_within_df = v.q_within_df;
    out.q_within_p_value = v.q_within_p_value;
    out.q_between = v.q_between;
    out.q_between_df = v.q_between_df;
    out.q_between_p_value = v.q_between_p_value;
    out.tau2 = v.tau2;
    out.tau = v.tau;
    out.i2 = v.i2;
    out.iterations = v.iterations;
    out.converged = v.converged != 0;
    return out;
}

NetworkRanking network_rankings(const NetworkEstimates& estimates, bool larger_is_better, std::size_t draws,
                                std::uint64_t seed) {
    const std::size_t t = estimates.estimate.rows();
    NetworkRanking out;
    out.draws = draws;
    if (t >= 2) {
        out.probability = Matrix(t, t);
        out.cumulative = Matrix(t, t);
        out.sucra.assign(t, 0.0);
        out.mean_rank.assign(t, 0.0);
    }
    base::check(datamunge_stats_network_rankings(
        cview(estimates.estimate), cview(estimates.standard_error), larger_is_better ? 1 : 0, draws, seed,
        datamunge_mat_f64_of(out.probability.data().data(), out.probability.rows(), out.probability.cols()),
        datamunge_mat_f64_of(out.cumulative.data().data(), out.cumulative.rows(), out.cumulative.cols()),
        out.sucra.data(), out.mean_rank.data()));
    return out;
}

} // namespace datamunge::stats
