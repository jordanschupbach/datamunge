/// @file diagnostics.cpp
/// @brief Effective sample size, split R-hat, E-BFMI, posterior summaries and WAIC
///        (wrappers over datamunge/bayes/diagnostics.h).

#include <datamunge/bayes/diagnostics.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/diagnostics.h>

#include <memory>

namespace datamunge::bayes {

/// @brief Conversions to the C row-pointer form.
namespace {

/// @brief Row pointers and lengths of nested vectors.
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

/// @brief Releases library-allocated memory.
struct Free {
    void operator()(void* p) const noexcept { datamunge_free(p); }
};

} // namespace

std::vector<double> draws_of(const std::vector<std::vector<double>>& samples, const std::size_t index) {
    const Rows rows(samples);
    std::vector<double> out(samples.size());
    base::check(datamunge_bayes_draws_of(rows.data.data(), rows.sizes.data(), rows.data.size(), index, out.data()));
    return out;
}

std::vector<double> draws_mean(const std::vector<std::vector<double>>& samples) {
    const Rows rows(samples);
    std::vector<double> m(samples.empty() ? 0 : samples.front().size());
    base::check(datamunge_bayes_draws_mean(rows.data.data(), rows.sizes.data(), rows.data.size(), m.data()));
    return m;
}

std::vector<std::vector<double>> draws_covariance(const std::vector<std::vector<double>>& samples) {
    const Rows rows(samples);
    double* raw = nullptr;
    std::size_t d = 0;
    base::check(datamunge_bayes_draws_covariance(rows.data.data(), rows.sizes.data(), rows.data.size(), &raw, &d));
    const std::unique_ptr<double, Free> owned(raw);
    std::vector<std::vector<double>> c(d);
    for (std::size_t i = 0; i < d; ++i) c[i].assign(raw + i * d, raw + (i + 1) * d);
    return c;
}

std::vector<std::vector<double>> chains_of(const std::vector<NUTSResult>& chains, const std::size_t index) {
    std::vector<std::vector<double>> out;
    out.reserve(chains.size());
    for (const auto& c : chains) out.push_back(draws_of(c.samples, index));
    return out;
}

double effective_sample_size(const std::vector<std::vector<double>>& chains) {
    const Rows rows(chains);
    double out = 0.0;
    base::check(datamunge_bayes_effective_sample_size(rows.data.data(), rows.sizes.data(), rows.data.size(), &out));
    return out;
}

double split_rhat(const std::vector<std::vector<double>>& chains) {
    const Rows rows(chains);
    double out = 0.0;
    base::check(datamunge_bayes_split_rhat(rows.data.data(), rows.sizes.data(), rows.data.size(), &out));
    return out;
}

RankNormalizedRhat rank_normalized_rhat(const std::vector<std::vector<double>>& chains) {
    const Rows rows(chains);
    datamunge_bayes_RankNormalizedRhat out{};
    base::check(datamunge_bayes_rank_normalized_rhat(rows.data.data(), rows.sizes.data(), rows.data.size(), &out));
    return {out.rank_normalized, out.folded, out.maximum};
}

BulkTailEffectiveSampleSize bulk_tail_effective_sample_size(
    const std::vector<std::vector<double>>& chains, double tail_probability) {
    const Rows rows(chains);
    datamunge_bayes_BulkTailEffectiveSampleSize out{};
    base::check(datamunge_bayes_bulk_tail_effective_sample_size(rows.data.data(), rows.sizes.data(),
                                                                rows.data.size(), tail_probability, &out));
    return {out.bulk, out.lower_tail, out.upper_tail, out.tail};
}

double energy_bfmi(const std::vector<double>& energy) {
    double out = 0.0;
    base::check(datamunge_bayes_energy_bfmi(energy.data(), energy.size(), &out));
    return out;
}

PosteriorSummary summarize_draws(const std::vector<std::vector<double>>& chains) {
    const Rows rows(chains);
    datamunge_bayes_PosteriorSummary c{};
    base::check(datamunge_bayes_summarize_draws(rows.data.data(), rows.sizes.data(), rows.data.size(), &c));
    PosteriorSummary s;
    s.mean = c.mean;
    s.sd = c.sd;
    s.q05 = c.q05;
    s.q50 = c.q50;
    s.q95 = c.q95;
    s.mcse = c.mcse;
    s.ess = c.ess;
    s.rhat = c.rhat;
    return s;
}

DensityHistogram posterior_histogram(const std::vector<double>& draws, const double lo, const double hi,
                                     const std::size_t bins) {
    datamunge_bayes_DensityHistogram c{};
    base::check(datamunge_bayes_posterior_histogram(draws.data(), draws.size(), lo, hi, bins, &c));
    const std::unique_ptr<datamunge_bayes_DensityHistogram, decltype(&datamunge_bayes_DensityHistogram_free)> guard(
        &c, &datamunge_bayes_DensityHistogram_free);
    DensityHistogram out;
    out.centers.assign(c.centers, c.centers + c.bins);
    out.density.assign(c.density, c.density + c.bins);
    out.width = c.width;
    return out;
}

WaicResult waic(const std::vector<std::vector<double>>& log_likelihood) {
    const Rows rows(log_likelihood);
    datamunge_bayes_WaicResult c{};
    base::check(datamunge_bayes_waic(rows.data.data(), rows.sizes.data(), rows.data.size(), &c));
    const std::unique_ptr<datamunge_bayes_WaicResult, decltype(&datamunge_bayes_WaicResult_free)> guard(
        &c, &datamunge_bayes_WaicResult_free);
    WaicResult result{};
    result.log_predictive_density = c.log_predictive_density;
    result.effective_parameters = c.effective_parameters;
    result.elpd = c.elpd;
    result.waic = c.waic;
    result.pointwise.reserve(c.pointwise_size);
    for (std::size_t i = 0; i < c.pointwise_size; ++i)
        result.pointwise.push_back(
            {c.pointwise[i].log_predictive_density, c.pointwise[i].effective_parameters, c.pointwise[i].elpd});
    return result;
}

std::array<double, 2> highest_density_interval(std::vector<double> draws, double mass) {
    std::array<double, 2> out{};
    base::check(datamunge_bayes_highest_density_interval(draws.data(), draws.size(), mass, out.data()));
    return out;
}

double quantile_effective_sample_size(const std::vector<std::vector<double>>& chains, double p) {
    const Rows rows(chains);
    double out = 0.0;
    base::check(
        datamunge_bayes_quantile_effective_sample_size(rows.data.data(), rows.sizes.data(), rows.data.size(), p, &out));
    return out;
}

double local_effective_sample_size(const std::vector<std::vector<double>>& chains, double p1, double p2) {
    const Rows rows(chains);
    double out = 0.0;
    base::check(datamunge_bayes_local_effective_sample_size(rows.data.data(), rows.sizes.data(), rows.data.size(), p1,
                                                            p2, &out));
    return out;
}

} // namespace datamunge::bayes
