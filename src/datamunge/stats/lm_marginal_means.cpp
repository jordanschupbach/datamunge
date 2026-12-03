/// @file lm_marginal_means.cpp
/// @brief Marginal means and contrasts for a fitted linear model (C++ wrapper over
///        datamunge/stats/lm_marginal_means.h): grid model matrix and group labels stay here.

#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/lm_marginal_means.h>

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Conversion of the C summaries.
namespace {

/// @brief Copies one family of C estimates and its covariance.
/// @param estimates C estimates.
/// @param covariance Row-major count x count covariance.
/// @return The C++ family.
MarginalInference inference_of(const std::vector<datamunge_stats_MarginalEstimate>& estimates,
                               const std::vector<double>& covariance) {
    const auto count = estimates.size();
    MarginalInference result{{}, linalg::DenseMatrix<double>(count, count)};
    result.estimates.reserve(count);
    for (const auto& e : estimates) result.estimates.push_back({e.estimate, e.standard_error, e.lower, e.upper});
    for (std::size_t i = 0; i < count; ++i)
        for (std::size_t j = 0; j < count; ++j) result.covariance(i, j) = covariance[i * count + j];
    return result;
}

} // namespace

MarginalMeansResult LM::estimated_marginal_means(const dstruct::DataFrame& grid,
                                                const MarginalMeansOptions& options) const {
    const auto n = grid.nrows();
    if (n == 0 || (!options.groups.empty() && options.groups.size() != n) ||
        (!options.weights.empty() && options.weights.size() != n) ||
        !(options.confidence_level > 0 && options.confidence_level < 1))
        throw std::invalid_argument("LM::estimated_marginal_means: invalid grid or interval options");
    if (!std::ranges::all_of(options.weights, [](double x) { return x >= 0 && std::isfinite(x); }) ||
        !std::ranges::all_of(options.contrasts.data(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("LM::estimated_marginal_means: invalid weight or contrast coefficient");

    design_.validate_categorical_levels(grid, "LM::estimated_marginal_means");
    const auto model = design_.build_matrix(grid, /*require_response=*/false);
    if (model.X.rows() != n || !std::ranges::all_of(model.X.data(), [](double x) { return std::isfinite(x); }))
        throw std::invalid_argument("LM::estimated_marginal_means: missing or nonfinite grid predictor");
    MarginalMeansResult result;
    std::map<std::string, std::size_t> group_indices;
    std::vector<std::size_t> groups(n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::string label = options.groups.empty() ? std::string{} : options.groups[i];
        const auto [position, inserted] = group_indices.try_emplace(label, result.groups.size());
        if (inserted)
            result.groups.push_back(label);
        groups[i] = position->second;
    }
    const auto group_count = result.groups.size();
    const auto& contrasts = options.contrasts;
    const auto p = model.X.cols();
    std::vector<datamunge_stats_MarginalEstimate> means(group_count), comparisons(contrasts.rows());
    std::vector<double> means_covariance(group_count * group_count),
        contrast_covariance(contrasts.rows() * contrasts.rows());
    base::check(datamunge_stats_lm_marginal_means(
        model.X.data().data(), n, p, groups.data(), group_count,
        options.weights.empty() ? nullptr : options.weights.data(), contrasts.data().data(), contrasts.rows(),
        contrasts.cols(), coefficients_.data(), covariance_.data().data(), degrees_of_freedom_,
        options.confidence_level, options.simultaneous ? 1 : 0, means.data(), means_covariance.data(),
        comparisons.data(), contrast_covariance.data()));
    result.means = inference_of(means, means_covariance);
    result.contrasts = inference_of(comparisons, contrast_covariance);
    return result;
}

} // namespace datamunge::stats
