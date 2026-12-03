/// @file fine_gray.cpp
/// @brief C++ wrappers over the C Fine–Gray regression (stats/fine_gray.h).

#include <datamunge/stats/fine_gray.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/fine_gray.h>

namespace datamunge::stats {

double FineGrayFit::predict_incidence(double time, const std::vector<double>& covariates) const {
    datamunge_stats_FineGrayFit view{};
    view.p                          = coefficients.size();
    view.coefficients               = const_cast<double*>(coefficients.data());
    view.event_times                = const_cast<double*>(event_times.data());
    view.baseline_cumulative_hazard = const_cast<double*>(baseline_cumulative_hazard.data());
    view.n_events = event_times.size() < baseline_cumulative_hazard.size() ? event_times.size()
                                                                           : baseline_cumulative_hazard.size();
    double out;
    base::check(datamunge_stats_FineGrayFit_predict_incidence(&view, time, covariates.data(), covariates.size(), &out));
    return out;
}

FineGrayFit fit_fine_gray(const std::vector<CompetingRiskObservation>& observations,
                          const linalg::DenseMatrix<double>& covariates, const FineGrayOptions& options) {
    std::vector<datamunge_stats_CompetingRiskObservation> obs(observations.size());
    for (std::size_t i = 0; i < observations.size(); ++i) obs[i] = {observations[i].time, observations[i].cause};
    datamunge_stats_FineGrayOptions o{options.cause,      options.censoring_groups.data(),
                                      options.censoring_groups.size(), options.confidence,
                                      options.max_iterations, options.tolerance};
    datamunge_stats_FineGrayFit r{};
    base::check(datamunge_stats_fit_fine_gray(obs.data(), obs.size(),
                                              datamunge_cmat_f64_of(covariates.data().data(), covariates.rows(),
                                                                    covariates.cols()),
                                              &o, &r));
    struct Release {
        datamunge_stats_FineGrayFit* r;
        ~Release() { datamunge_stats_FineGrayFit_clear(r); }
    } release{&r};
    const std::size_t p = r.p;
    const auto vec = [](const double* d, std::size_t k) { return std::vector<double>(d, d + k); };
    const auto mat = [](const double* d, std::size_t k) {
        linalg::DenseMatrix<double> m(k, k);
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < k; ++j) m(i, j) = d[i * k + j];
        return m;
    };
    FineGrayFit fit;
    fit.coefficients               = vec(r.coefficients, p);
    fit.standard_errors            = vec(r.standard_errors, p);
    fit.covariance                 = mat(r.covariance, p);
    fit.information                = mat(r.information, p);
    fit.hazard_ratios              = vec(r.hazard_ratios, p);
    fit.hazard_ratio_lower         = vec(r.hazard_ratio_lower, p);
    fit.hazard_ratio_upper         = vec(r.hazard_ratio_upper, p);
    fit.p_values                   = vec(r.p_values, p);
    fit.log_likelihood             = r.log_likelihood;
    fit.null_log_likelihood        = r.null_log_likelihood;
    fit.event_times                = vec(r.event_times, r.n_events);
    fit.baseline_cumulative_hazard = vec(r.baseline_cumulative_hazard, r.n_events);
    fit.iterations                 = r.iterations;
    fit.converged                  = r.converged != 0;
    return fit;
}

} // namespace datamunge::stats
