/// @file psis_loo.cpp
/// @brief Generalized Pareto tail fitting, PSIS weights, PSIS-LOO and paired model comparison
///        (wrappers over datamunge/bayes/psis_loo.h).
#include <datamunge/bayes/psis_loo.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/psis_loo.h>

namespace datamunge::bayes {
/// @brief Conversions to the C row-pointer form.
namespace {

/// @brief Row pointers and lengths of a matrix stored as nested vectors.
struct Rows {
    std::vector<const double*> data; ///< Row pointers.
    std::vector<std::size_t> sizes;  ///< Row lengths.

    explicit Rows(const std::vector<std::vector<double>>& m) {
        data.reserve(m.size());
        sizes.reserve(m.size());
        for (const auto& row : m) {
            data.push_back(row.data());
            sizes.push_back(row.size());
        }
    }
};

std::vector<datamunge_bayes_PsisLooPoint> points(const PsisLooResult& r) {
    std::vector<datamunge_bayes_PsisLooPoint> out;
    out.reserve(r.pointwise.size());
    for (const auto& p : r.pointwise) out.push_back({p.elpd, p.effective_parameters, p.pareto_k, p.effective_sample_size});
    return out;
}

} // namespace

ParetoSmoothedWeights pareto_smoothed_importance_sampling(const std::vector<double>& log_ratios,
                                                          double relative_efficiency) {
    datamunge_bayes_ParetoSmoothedWeights c{};
    base::check(datamunge_bayes_pareto_smoothed_importance_sampling(log_ratios.data(), log_ratios.size(),
                                                                    relative_efficiency, &c));
    const struct Release {
        datamunge_bayes_ParetoSmoothedWeights* p; ///< Weights to release.
        ~Release() { datamunge_bayes_ParetoSmoothedWeights_free(p); }
    } release{&c};
    ParetoSmoothedWeights out;
    out.log_weights.assign(c.log_weights, c.log_weights + c.size);
    out.pareto_k = c.pareto_k;
    out.tail_length = c.tail_length;
    out.effective_sample_size = c.effective_sample_size;
    out.pareto_sigma = c.pareto_sigma;
    out.tail_cutoff = c.tail_cutoff;
    return out;
}

double pareto_k_threshold(std::size_t draws) {
    double out = 0;
    base::check(datamunge_bayes_pareto_k_threshold(draws, &out));
    return out;
}

PsisLooResult psis_loo(const std::vector<std::vector<double>>& log_likelihood,
                       const std::vector<double>& relative_efficiency) {
    const Rows rows(log_likelihood);
    datamunge_bayes_PsisLooResult c{};
    base::check(datamunge_bayes_psis_loo(rows.data.data(), rows.sizes.data(), rows.data.size(),
                                         relative_efficiency.data(), relative_efficiency.size(), &c));
    const struct Release {
        datamunge_bayes_PsisLooResult* p; ///< Result to release.
        ~Release() { datamunge_bayes_PsisLooResult_free(p); }
    } release{&c};
    PsisLooResult out;
    out.elpd_loo = c.elpd_loo;
    out.se_elpd_loo = c.se_elpd_loo;
    out.p_loo = c.p_loo;
    out.se_p_loo = c.se_p_loo;
    out.looic = c.looic;
    out.se_looic = c.se_looic;
    out.lpd = c.lpd;
    out.k_threshold = c.k_threshold;
    out.high_k = c.high_k;
    out.pointwise.reserve(c.pointwise_size);
    for (std::size_t i = 0; i < c.pointwise_size; ++i) {
        const auto& p = c.pointwise[i];
        out.pointwise.push_back({p.elpd, p.effective_parameters, p.pareto_k, p.effective_sample_size});
    }
    return out;
}

LooComparison loo_compare(const PsisLooResult& first, const PsisLooResult& second) {
    const auto a = points(first);
    const auto b = points(second);
    datamunge_bayes_LooComparison c{};
    base::check(datamunge_bayes_loo_compare(a.data(), a.size(), b.data(), b.size(), &c));
    return {c.elpd_diff, c.se_diff};
}

std::vector<double> loo_pit(const std::vector<std::vector<double>>& log_likelihood,
                            const std::vector<std::vector<double>>& predictive_cdf,
                            const std::vector<double>& relative_efficiency) {
    const Rows ll(log_likelihood);
    const Rows cdf(predictive_cdf);
    double* pit = nullptr;
    std::size_t size = 0;
    base::check(datamunge_bayes_loo_pit(ll.data.data(), ll.sizes.data(), ll.data.size(), cdf.data.data(),
                                        cdf.sizes.data(), cdf.data.size(), relative_efficiency.data(),
                                        relative_efficiency.size(), &pit, &size));
    const base::CBuffer<double> owned(pit);
    return std::vector<double>(pit, pit + size);
}

} // namespace datamunge::bayes
