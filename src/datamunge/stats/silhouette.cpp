/// @file silhouette.cpp
/// @brief Silhouette analysis (wrapper over the C API in silhouette.h).

#include <datamunge/stats/silhouette.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/silhouette.h>

namespace datamunge::stats {

SilhouetteResult silhouette_analysis(const linalg::DenseMatrix<double>& dissimilarities,
    const std::vector<std::size_t>& labels) {
    datamunge_stats_SilhouetteResult out{};
    base::check(datamunge_stats_silhouette_analysis(
        datamunge_cmat_f64_of(dissimilarities.data().data(), dissimilarities.rows(), dissimilarities.cols()),
        labels.data(), labels.size(), &out));
    struct Release {
        datamunge_stats_SilhouetteResult* r;
        ~Release() { datamunge_stats_SilhouetteResult_free(r); }
    } release{&out};
    SilhouetteResult result;
    result.observations.reserve(out.observation_count);
    result.clusters.reserve(out.cluster_count);
    for (std::size_t i = 0; i < out.observation_count; ++i) {
        const auto& o = out.observations[i];
        result.observations.push_back({o.cluster, o.neighbor, o.within_mean, o.neighbor_mean, o.width});
    }
    for (std::size_t j = 0; j < out.cluster_count; ++j) {
        const auto& c = out.clusters[j];
        result.clusters.push_back({c.label, c.count, c.mean_width});
    }
    result.mean_width = out.mean_width;
    return result;
}

} // namespace datamunge::stats
