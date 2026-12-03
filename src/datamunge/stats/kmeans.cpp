/// @file kmeans.cpp
/// @brief C++ wrapper over the C k-means fit (datamunge/stats/kmeans.h); summaries stay C++.
#include <datamunge/stats/kmeans.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/kmeans.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

KMeans::KMeans(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, KMeansOptions options)
    : feature_columns_(feature_columns), options_(options) {
    fit(data);
}

namespace {
/// @brief C view of the options.
datamunge_stats_KMeansOptions c_options(const KMeansOptions& o) {
    return {o.n_clusters, o.max_iterations, o.n_init, o.tolerance, o.seed};
}
} // namespace

void KMeans::fit(const dstruct::DataFrame& data) {
    const auto o = c_options(options_);
    base::check(datamunge_stats_kmeans_check(feature_columns_.size(), &o));
    for (const auto& col : feature_columns_) {
        if (!data.has_column(col)) throw std::invalid_argument("KMeans: column '" + col + "' not found");
        if (data.column_type(col) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("KMeans: column '" + col + "' must be numeric");
    }
    std::vector<const double*> values;
    std::vector<const std::uint8_t*> valid;
    for (const auto& col : feature_columns_) {
        const auto& c = data.get_column(col);
        values.push_back(c.values().data());
        valid.push_back(c.validity().data());
    }
    struct Guard {
        datamunge_stats_KMeansResult r{};
        ~Guard() { datamunge_stats_KMeansResult_free(&r); }
    } g;
    base::check(datamunge_stats_kmeans_fit(values.data(), valid.data(), feature_columns_.size(), data.nrows(), &o, &g.r));
    centers_ = linalg::DenseMatrix<double>(g.r.center_rows, g.r.center_cols);
    std::copy(g.r.centers, g.r.centers + g.r.center_rows * g.r.center_cols, centers_.data().begin());
    labels_.assign(g.r.labels, g.r.labels + g.r.label_count);
    inertia_ = g.r.inertia;
    iterations_used_ = g.r.iterations;
    observations_ = g.r.observations;
}

std::vector<std::size_t> KMeans::predict(const dstruct::DataFrame& newdata) const {
    for (const auto& col : feature_columns_)
        if (!newdata.has_column(col)) throw std::invalid_argument("KMeans::predict: column '" + col + "' not found");

    const std::size_t n = newdata.nrows();
    const std::size_t d = feature_columns_.size();
    linalg::DenseMatrix<double> X(n, d, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < d; ++j) {
            if (newdata.is_null(feature_columns_[j], i))
                throw std::invalid_argument("KMeans::predict: null value in feature column '" + feature_columns_[j] + "'");
            X(i, j) = newdata.double_at(feature_columns_[j], i);
        }
    }

    std::vector<std::size_t> result(n);
    const datamunge_cmat_f64 cv{centers_.data().data(), centers_.rows(), centers_.cols(),
                                static_cast<std::ptrdiff_t>(centers_.cols()), 1};
    const datamunge_cmat_f64 xv{X.data().data(), n, d, static_cast<std::ptrdiff_t>(d), 1};
    base::check(datamunge_stats_kmeans_predict(cv, xv, result.data()));
    return result;
}

std::string KMeans::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void KMeans::print_summary() const { print_summary(std::cout); }

void KMeans::print_summary(std::ostream& os) const {
    os << "K-means clustering with " << options_.n_clusters << " clusters\n";
    os << "Features: ";
    for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << feature_columns_[j];
    os << "\n";
    os << "Number of obs: " << observations_ << "\n";
    os << std::fixed << std::setprecision(4);
    os << "Inertia (within-cluster sum of squares): " << inertia_ << "\n";
    os << "Iterations used (best run): " << iterations_used_ << "\n\n";

    std::vector<std::size_t> counts(options_.n_clusters, 0);
    for (const auto l : labels_) ++counts[l];
    os << "Cluster sizes:\n";
    for (std::size_t c = 0; c < options_.n_clusters; ++c) os << "  cluster " << c << ": " << counts[c] << " points\n";

    os << "\nCluster centers:\n";
    for (std::size_t c = 0; c < options_.n_clusters; ++c) {
        os << "  " << c << ": [";
        for (std::size_t j = 0; j < feature_columns_.size(); ++j) os << (j ? ", " : "") << centers_(c, j);
        os << "]\n";
    }
}

} // namespace datamunge::stats
