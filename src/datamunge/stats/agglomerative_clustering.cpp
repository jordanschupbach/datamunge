/// @file agglomerative_clustering.cpp
/// @brief DataFrame and value adapters for native agglomerative clustering.

#include <datamunge/stats/agglomerative_clustering.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/stats/agglomerative_clustering.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Compatibility adapters for the C++ agglomerative model.
namespace {

/// @brief Converts a C++ linkage, preserving the legacy fallback for unknown enum values.
datamunge_stats_LinkageCriterion native_linkage(LinkageCriterion linkage) {
    switch (linkage) {
        case LinkageCriterion::Single: return DATAMUNGE_STATS_LINKAGE_SINGLE;
        case LinkageCriterion::Complete: return DATAMUNGE_STATS_LINKAGE_COMPLETE;
        case LinkageCriterion::Average: return DATAMUNGE_STATS_LINKAGE_AVERAGE;
        case LinkageCriterion::Ward: return DATAMUNGE_STATS_LINKAGE_WARD;
    }
    return DATAMUNGE_STATS_LINKAGE_UNKNOWN;
}

/// @brief Converts the C++ options before validating the fit in C.
datamunge_stats_AgglomerativeClusteringOptions native_options(const AgglomerativeClusteringOptions& options) {
    const auto metric = options.metric == DistanceMetric::Euclidean
        ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
    return {options.n_clusters, native_linkage(options.linkage), metric};
}

} // namespace

AgglomerativeClustering::AgglomerativeClustering(const dstruct::DataFrame& data,
                                                  const std::vector<std::string>& feature_columns,
                                                  AgglomerativeClusteringOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void AgglomerativeClustering::fit(const dstruct::DataFrame& data) {
    if (feature_columns_.empty()) throw std::invalid_argument("AgglomerativeClustering: feature_columns must not be empty");
    const auto options = native_options(options_);
    base::check(datamunge_stats_AgglomerativeClusteringOptions_validate(options));
    for (const auto& col : feature_columns_) {
        if (!data.has_column(col)) throw std::invalid_argument("AgglomerativeClustering: column '" + col + "' not found");
        if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("AgglomerativeClustering: column '" + col + "' must be numeric");
    }

    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        bool ok = true;
        for (const auto& col : feature_columns_) {
            if (data.is_null(col, i)) {
                ok = false;
                break;
            }
        }
        if (ok) rows.push_back(i);
    }
    const std::size_t n = rows.size();
    const std::size_t d = feature_columns_.size();
    if (options_.n_clusters == 0 || options_.n_clusters > n)
        throw std::invalid_argument("AgglomerativeClustering: n_clusters out of range");
    if (n < 2) throw std::invalid_argument("AgglomerativeClustering: need at least 2 complete observations");

    linalg::DenseMatrix<double> X(n, d, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j) X(i, j) = data.double_at(feature_columns_[j], rows[i]);

    std::vector<datamunge_stats_AgglomerativeClustering_Merge> native_merges(n - 1);
    labels_.resize(n);
    base::check(datamunge_stats_fit_agglomerative_clustering(datamunge_cmat_f64_of(X.data().data(), n, d),
        options, native_merges.data(), native_merges.size(), datamunge_vec_sz_of(labels_.data(), labels_.size())));
    merges_.clear();
    merges_.reserve(native_merges.size());
    for (const auto& merge : native_merges)
        merges_.push_back({merge.cluster_a, merge.cluster_b, merge.distance, merge.size});
    observations_ = n;
}

std::vector<std::size_t> AgglomerativeClustering::cut(const std::size_t n_clusters) const {
    const std::size_t n = observations_;
    if (n_clusters == 0 || n_clusters > n)
        throw std::invalid_argument("AgglomerativeClustering::cut: n_clusters out of range");
    std::vector<datamunge_stats_AgglomerativeClustering_Merge> native_merges;
    native_merges.reserve(n - n_clusters);
    for (std::size_t i = 0; i < n - n_clusters; ++i) {
        const auto& merge = merges_[i];
        native_merges.push_back({merge.cluster_a, merge.cluster_b, merge.distance, merge.size});
    }
    std::vector<std::size_t> labels(n);
    base::check(datamunge_stats_AgglomerativeClustering_cut(native_merges.data(), native_merges.size(),
        n, n_clusters, datamunge_vec_sz_of(labels.data(), labels.size())));
    return labels;
}

std::string AgglomerativeClustering::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void AgglomerativeClustering::print_summary() const { print_summary(std::cout); }

void AgglomerativeClustering::print_summary(std::ostream& os) const {
    os << "Agglomerative clustering (" << datamunge_stats_LinkageCriterion_name(native_linkage(options_.linkage)) << " linkage) with " << options_.n_clusters
       << " clusters\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Number of obs: " << observations_ << "\n\n";

    std::vector<std::size_t> counts(options_.n_clusters, 0);
    for (const auto l : labels_) ++counts[l];
    os << "Cluster sizes:\n";
    for (std::size_t c = 0; c < options_.n_clusters; ++c) os << "  cluster " << c << ": " << counts[c] << " points\n";

    os << "\nLast few merges (lowest to highest distance overall; showing the tail nearest the requested cut):\n";
    os << std::fixed << std::setprecision(4);
    const std::size_t show = std::min<std::size_t>(5, merges_.size());
    for (std::size_t i = merges_.size() - show; i < merges_.size(); ++i)
        os << "  merge " << i << ": clusters " << merges_[i].cluster_a << " + " << merges_[i].cluster_b
           << " -> size " << merges_[i].size << " at distance " << merges_[i].distance << "\n";
}

} // namespace datamunge::stats
