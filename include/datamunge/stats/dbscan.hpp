/// @file dbscan.hpp
/// @brief DataFrame interface to native density-based clustering.

#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/stats/knn_classifier.hpp> // DistanceMetric

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief DBSCAN radius, density threshold and distance. See DBSCAN for an example.
struct DBSCANOptions {
    double eps{0.5};                                 ///< Inclusive radius in feature units.
    std::size_t min_samples{5};                      ///< Core neighbourhood size, including the point itself.
    DistanceMetric metric{DistanceMetric::Euclidean}; ///< Distance in the original feature coordinates.
};

/// @brief Density-based spatial clustering (Ester et al. 1996) fit from a DataFrame and a
///        list of numeric feature columns. Rows with a null value in any feature column are
///        dropped before fitting. Unlike KMeans/AgglomerativeClustering, the number of
///        clusters is discovered automatically from the density structure, and points in
///        low-density regions are labeled as noise rather than forced into a cluster.
/// @par Example
/// @code
/// dm::dstruct::DataFrame data;
/// data.add_column("x", std::vector<double>{0, 0.25, 10});
/// const dm::stats::DBSCAN model(data, {"x"}, {0.5, 2});
/// // model.labels() is {0, 0, -1}
/// @endcode
/// @par References
/// - M. Ester, H.-P. Kriegel, J. Sander and X. Xu (1996). A density-based algorithm for discovering
///   clusters in large spatial databases with noise. KDD-96, 226–231.
class DBSCAN {
public:
    /// @brief Fits the model immediately. See DBSCAN for an example.
    /// @param data Training data. Rows with null features are skipped.
    /// @param feature_columns Nonempty list of numeric column names.
    /// @param options Density settings (by default, radius 0.5, five samples and Euclidean distance).
    /// @throws std::invalid_argument An option or column is invalid, or every observation is incomplete.
    /// @throws std::length_error The fit is too large to represent.
    /// @throws std::bad_alloc Allocation fails.
    DBSCAN(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns, DBSCANOptions options = {});

    /// @brief Returns the selected columns in feature order.
    /// @return Column names borrowed from this model.
    [[nodiscard]] const std::vector<std::string>& feature_names() const { return feature_columns_; }
    /// @brief Counts rows with no missing feature values.
    /// @return Number of fitted rows.
    [[nodiscard]] std::size_t observations() const { return observations_; }
    /// @brief Counts the clusters discovered by DBSCAN.
    /// @return Number of clusters, excluding noise.
    [[nodiscard]] std::size_t n_clusters() const { return n_clusters_; }
    /// @brief Counts observations assigned to noise.
    /// @return Number of fitted rows with label -1.
    [[nodiscard]] std::size_t n_noise() const { return n_noise_; }

    /// @brief Cluster index (0-based) assigned to each fitted row, or -1 for noise, in the
    ///        same order as the (null-dropped) training data.
    /// @return Labels borrowed from this model.
    [[nodiscard]] const std::vector<int>& labels() const { return labels_; }

    /// @brief Formats options, feature names, and counts of clusters and noise.
    /// @return The formatted report, including the size of each cluster.
    /// @throws std::bad_alloc Allocation fails.
    /// @par Example
    /// @code
    /// const auto report = model.summary(); // model from the DBSCAN example
    /// // report contains "Clusters found: 1"
    /// @endcode
    [[nodiscard]] std::string summary() const;

    /// @brief Writes the report returned by summary() using the stream's formatting.
    /// @param os Destination stream.
    /// @throws std::bad_alloc Allocation fails.
    /// @throws std::ios_base::failure A stream error occurs with exceptions enabled.
    /// @see summary()
    void                      print_summary(std::ostream& os) const;

    /// @brief Writes the report to standard output. See the stream overload.
    void                      print_summary() const;

private:
    /// @brief Packs complete rows for the C kernel and records its results.
    /// @param data Training frame containing the selected features.
    void fit(const dstruct::DataFrame& data);

    std::vector<std::string> feature_columns_; ///< Column names in feature order.
    DBSCANOptions options_;                    ///< Fitted radius, threshold and metric.

    std::vector<int> labels_;     ///< Input-order assignments for complete observations.
    std::size_t observations_{0}; ///< Number of complete rows.
    std::size_t n_clusters_{0};   ///< Number of discovered clusters.
    std::size_t n_noise_{0};      ///< Number of rows labelled noise.
};

} // namespace datamunge::stats
