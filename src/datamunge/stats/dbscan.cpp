/// @file dbscan.cpp
/// @brief DataFrame adaptation and stream formatting for native density clustering.

#include <datamunge/stats/dbscan.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/stats/dbscan.h>

#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

DBSCAN::DBSCAN(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, DBSCANOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

void DBSCAN::fit(const dstruct::DataFrame& data) {
    if (feature_columns_.empty()) throw std::invalid_argument("DBSCAN: feature_columns must not be empty");
    const auto metric = options_.metric == DistanceMetric::Euclidean
        ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
    const datamunge_stats_DBSCANOptions options{options_.eps, options_.min_samples, metric};
    base::check(datamunge_stats_DBSCANOptions_validate(options));
    for (const auto& col : feature_columns_) {
        if (!data.has_column(col)) throw std::invalid_argument("DBSCAN: column '" + col + "' not found");
        if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("DBSCAN: column '" + col + "' must be numeric");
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
    if (n == 0) throw std::invalid_argument("DBSCAN: no complete observations to fit");

    linalg::DenseMatrix<double> X(n, d, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < d; ++j) X(i, j) = data.double_at(feature_columns_[j], rows[i]);

    labels_.resize(n);
    datamunge_stats_DBSCANFit result{};
    base::check(datamunge_stats_fit_dbscan(datamunge_cmat_f64_of(X.data().data(), n, d), options,
                                          labels_.data(), labels_.size(), &result));
    observations_ = n;
    n_clusters_ = result.n_clusters;
    n_noise_ = result.n_noise;
}

std::string DBSCAN::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void DBSCAN::print_summary() const { print_summary(std::cout); }

void DBSCAN::print_summary(std::ostream& os) const {
    os << "DBSCAN clustering (eps=" << options_.eps << ", min_samples=" << options_.min_samples << ")\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Number of obs: " << observations_ << "\n";
    os << "Clusters found: " << n_clusters_ << "\n";
    os << "Noise points: " << n_noise_ << "\n\n";

    std::vector<std::size_t> counts(n_clusters_, 0);
    for (const auto l : labels_)
        if (l >= 0) ++counts[static_cast<std::size_t>(l)];
    os << "Cluster sizes:\n";
    for (std::size_t c = 0; c < n_clusters_; ++c) os << "  cluster " << c << ": " << counts[c] << " points\n";
}

} // namespace datamunge::stats
