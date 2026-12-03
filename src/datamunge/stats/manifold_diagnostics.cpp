/// @file manifold_diagnostics.cpp
/// @brief Manifold diagnostics (wrappers over the C API in manifold_diagnostics.h).
#include <datamunge/stats/manifold_diagnostics.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/manifold_diagnostics.h>

namespace datamunge::stats {

ManifoldDistanceScales manifold_distance_scales(const linalg::DenseMatrix<double>& x, std::size_t neighbor) {
    datamunge_stats_ManifoldDistanceScales c{};
    base::check(datamunge_stats_manifold_distance_scales(datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                                                         neighbor, &c));
    return {c.upper_median_squared, c.mean_squared, c.upper_median_neighbor_squared};
}

EmbeddingSeparation embedding_separation(const linalg::DenseMatrix<double>& x, const std::vector<std::string>& labels) {
    std::vector<datamunge_text> texts;
    texts.reserve(labels.size());
    for (const auto& l : labels)
        texts.push_back(base::text(l));
    datamunge_stats_EmbeddingSeparation c{};
    base::check(datamunge_stats_embedding_separation(datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                                                     texts.data(), texts.size(), &c));
    return {c.within, c.between, c.ratio};
}

} // namespace datamunge::stats
