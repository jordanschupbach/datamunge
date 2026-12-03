/// @file cluster_covariance.cpp
/// @brief C++ helper over the C implementation (datamunge/stats/cluster_covariance.h).

#include "cluster_covariance.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/cluster_covariance.h>
#include <datamunge/stats/lm.hpp>

#include <stdexcept>

namespace datamunge::stats {

ClusterCovarianceResult detail::cluster_covariance_from_scores(
    const std::vector<std::vector<long double>>& scores, const std::vector<std::vector<std::int64_t>>& labels,
    std::size_t residual_df, bool finite_sample_adjustment) {
    for (const auto& dimension : labels)
        if (dimension.size() != scores.size())
            throw std::invalid_argument("LM cluster covariance: labels must match the fitted rows");
    const std::size_t n = scores.size(), rank = scores.empty() ? 0 : scores.front().size();
    std::vector<long double> flat(n * rank);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < rank; ++j) flat[i * rank + j] = scores[i][j];
    std::vector<const std::int64_t*> label_rows;
    label_rows.reserve(labels.size());
    for (const auto& dimension : labels) label_rows.push_back(dimension.data());

    /// @brief Owns the C result.
    struct Owner {
        datamunge_stats_ClusterCovarianceResult r{}; ///< The result.
        ~Owner() { datamunge_stats_ClusterCovarianceResult_free(&r); }
    } owner;
    base::check(datamunge_stats_cluster_covariance_from_scores(flat.data(), n, rank, label_rows.data(), labels.size(),
                                                               residual_df, finite_sample_adjustment ? 1 : 0,
                                                               &owner.r));
    const auto& r = owner.r;
    ClusterCovarianceResult result;
    result.covariance = linalg::DenseMatrix<double>(r.rank, r.rank);
    for (std::size_t i = 0; i < r.rank; ++i)
        for (std::size_t j = 0; j < r.rank; ++j) result.covariance(i, j) = r.covariance[i * r.rank + j];
    result.components.reserve(r.ncomponents);
    for (std::size_t c = 0; c < r.ncomponents; ++c) {
        const auto& comp      = r.components[c];
        auto&       component = result.components.emplace_back();
        component.dimensions.assign(comp.dimensions, comp.dimensions + comp.ndimensions);
        component.multiplier = comp.multiplier;
        component.groups.reserve(comp.ngroups);
        for (std::size_t g = 0; g < comp.ngroups; ++g)
            component.groups.push_back({std::vector<std::int64_t>(comp.groups[g].labels,
                                                                  comp.groups[g].labels + comp.ndimensions),
                                        comp.groups[g].observations});
    }
    return result;
}

} // namespace datamunge::stats
