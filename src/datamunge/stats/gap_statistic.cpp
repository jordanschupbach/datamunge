/// @file gap_statistic.cpp
/// @brief Gap statistic (wrapper over datamunge/stats/gap_statistic.h).

#include <datamunge/stats/gap_statistic.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gap_statistic.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief C conversions and the partitioner trampoline.
namespace {

/// @brief The C options of @p o.
datamunge_stats_GapStatisticOptions c_options(const GapStatisticOptions& o) {
    return {o.max_clusters, o.reference_samples, o.seed, static_cast<int>(o.reference)};
}

/// @brief Calls a GapPartitioner on a C dataset (exceptions cross via base::guard).
datamunge_status partition_trampoline(void* user, const double* observations, std::size_t rows,
    std::size_t cols, std::size_t clusters, std::size_t* labels, std::size_t* count) {
    return base::guard([&] {
        const auto& partition = *static_cast<const GapPartitioner*>(user);
        linalg::DenseMatrix<double> data(rows,cols);
        std::copy_n(observations,rows*cols,data.data().data());
        const auto result = partition(data,clusters);
        std::copy_n(result.begin(),std::min(result.size(),rows),labels);
        *count = result.size();
    });
}

/// @brief Copies a C table into the C++ result and releases it.
GapStatisticResult take(datamunge_stats_GapStatisticResult& r) {
    const base::CBuffer<datamunge_stats_GapStatisticEntry> owned(r.entries);
    GapStatisticResult result;
    result.entries.reserve(r.count);
    for (std::size_t i = 0; i < r.count; ++i) {
        const auto& e = r.entries[i];
        result.entries.push_back({e.clusters,e.log_dispersion,e.reference_mean_log_dispersion,e.gap,
            e.simulation_error});
    }
    result.selected_clusters = r.selected_clusters;
    return result;
}

} // namespace

GapStatisticResult gap_statistic(const linalg::DenseMatrix<double>& observations,
    const GapStatisticOptions& options, const KMeansOptions& clustering) {
    const auto o = c_options(options);
    const datamunge_stats_KMeansOptions k{clustering.n_clusters, clustering.max_iterations, clustering.n_init,
                                          clustering.tolerance, clustering.seed};
    datamunge_stats_GapStatisticResult r{};
    base::check(datamunge_stats_gap_statistic_kmeans(observations.data().data(),observations.rows(),
        observations.cols(),&o,&k,&r));
    return take(r);
}

GapStatisticResult gap_statistic(const linalg::DenseMatrix<double>& observations,
    const GapPartitioner& partition, const GapStatisticOptions& options) {
    const auto o = c_options(options);
    datamunge_stats_GapStatisticResult r{};
    base::check(datamunge_stats_gap_statistic(observations.data().data(),observations.rows(),observations.cols(),
        partition ? &partition_trampoline : nullptr,const_cast<GapPartitioner*>(&partition),&o,&r));
    return take(r);
}

} // namespace datamunge::stats
