/// @file hdbscan.cpp
/// @brief HDBSCAN clustering (wrapper over the C API in hdbscan.h).

#include <datamunge/stats/hdbscan.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/hdbscan.h>

namespace datamunge::stats {

HdbscanFit fit_hdbscan(const linalg::DenseMatrix<double>& observations, const HdbscanOptions& options) {
    const datamunge_stats_HdbscanOptions o{options.min_cluster_size, options.min_samples,
                                           options.allow_single_cluster ? 1 : 0};
    datamunge_stats_HdbscanFit c{};
    base::check(datamunge_stats_fit_hdbscan(
        datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()), &o, &c));
    struct Release {
        datamunge_stats_HdbscanFit* p;
        ~Release() { datamunge_stats_HdbscanFit_clear(p); }
    } release{&c};
    HdbscanFit fit;
    fit.labels.assign(c.labels, c.labels + c.n);
    fit.core_distances.assign(c.core_distances, c.core_distances + c.n);
    fit.minimum_spanning_tree.reserve(c.mst_count);
    for (std::size_t i = 0; i < c.mst_count; ++i) {
        const auto& e = c.minimum_spanning_tree[i];
        fit.minimum_spanning_tree.push_back({e.first, e.second, e.distance});
    }
    fit.condensed_tree.reserve(c.condensed_count);
    for (std::size_t i = 0; i < c.condensed_count; ++i) {
        const auto& e = c.condensed_tree[i];
        fit.condensed_tree.push_back({e.parent, e.child, e.lambda, e.child_size});
    }
    fit.clusters.reserve(c.cluster_count);
    for (std::size_t i = 0; i < c.cluster_count; ++i) {
        const auto& k = c.clusters[i];
        fit.clusters.push_back({k.id, k.birth_size, k.birth_lambda, k.stability, k.selected != 0});
    }
    return fit;
}

} // namespace datamunge::stats
