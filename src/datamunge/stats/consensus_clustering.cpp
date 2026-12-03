/// @file consensus_clustering.cpp
/// @brief Consensus clustering (wrapper over datamunge/stats/consensus_clustering.h).

#include <datamunge/stats/consensus_clustering.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/consensus_clustering.h>

#include <algorithm>
#include <utility>

namespace datamunge::stats {
/// @brief C conversions and the partitioner trampoline.
namespace {

/// @brief The C options of @p o.
datamunge_stats_ConsensusClusteringOptions c_options(const ConsensusClusteringOptions& o) {
    return {o.clusters, o.subsamples, o.sample_fraction, o.seed};
}

/// @brief Calls a ConsensusPartitioner on a C subsample (exceptions cross via base::guard).
datamunge_status partition_trampoline(void* user, const double* observations, std::size_t rows,
    std::size_t cols, std::size_t clusters, std::size_t* labels, std::size_t* count) {
    return base::guard([&] {
        const auto& partition = *static_cast<const ConsensusPartitioner*>(user);
        linalg::DenseMatrix<double> sample(rows,cols);
        std::copy_n(observations,rows*cols,sample.data().data());
        const auto result = partition(sample,clusters);
        std::copy_n(result.begin(),std::min(result.size(),rows),labels);
        *count = result.size();
    });
}

/// @brief Moves a C result into the C++ matrices (released either way).
ConsensusClusteringResult take(datamunge_stats_ConsensusClusteringResult& r) {
    struct Release {
        datamunge_stats_ConsensusClusteringResult* r;
        ~Release() { datamunge_stats_ConsensusClusteringResult_free(r); }
    } release{&r};
    const auto n = r.n, cells = n*n;
    return {linalg::DenseMatrix<std::uint64_t>(n,n,std::vector<std::uint64_t>(r.co_sampled,r.co_sampled+cells)),
        linalg::DenseMatrix<std::uint64_t>(n,n,std::vector<std::uint64_t>(r.co_assigned,r.co_assigned+cells)),
        linalg::DenseMatrix<double>(n,n,std::vector<double>(r.probability,r.probability+cells)),
        r.sample_size};
}

} // namespace

ConsensusClusteringResult consensus_clustering(const linalg::DenseMatrix<double>& observations,
    const ConsensusClusteringOptions& options, const KMeansOptions& clustering) {
    const auto o = c_options(options);
    const datamunge_stats_KMeansOptions k{clustering.n_clusters, clustering.max_iterations, clustering.n_init,
                                          clustering.tolerance, clustering.seed};
    datamunge_stats_ConsensusClusteringResult r{};
    base::check(datamunge_stats_consensus_clustering_kmeans(observations.data().data(),observations.rows(),
        observations.cols(),&o,&k,&r));
    return take(r);
}

ConsensusClusteringResult consensus_clustering(const linalg::DenseMatrix<double>& observations,
    const ConsensusPartitioner& partition, const ConsensusClusteringOptions& options) {
    const auto o = c_options(options);
    datamunge_stats_ConsensusClusteringResult r{};
    base::check(datamunge_stats_consensus_clustering(observations.data().data(),observations.rows(),
        observations.cols(),partition ? &partition_trampoline : nullptr,
        const_cast<ConsensusPartitioner*>(&partition),&o,&r));
    return take(r);
}

} // namespace datamunge::stats
