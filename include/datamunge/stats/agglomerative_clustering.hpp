/// @file agglomerative_clustering.hpp
/// @brief DataFrame interface for agglomerative clustering and tree cuts.

#pragma once

#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/stats/knn_classifier.hpp> // DistanceMetric

#include <cstddef>
#include <iosfwd>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief How distances are updated between clusters after a merge.
enum class LinkageCriterion {
    Single,   ///< Least distance among pairs of members.
    Complete, ///< Greatest distance among pairs of members.
    Average,  ///< Mean distance across pairs of members.
    Ward      ///< Uses squared Euclidean distances to minimize the increase in within-cluster SSE.
};

/// @brief Linkage, metric and initial cut settings. See AgglomerativeClustering for an example.
struct AgglomerativeClusteringOptions {
    std::size_t n_clusters{2};                        ///< Number of clusters at the fitted cut.
    LinkageCriterion linkage{LinkageCriterion::Ward}; ///< Distance-update rule.

    /// @brief Ward linkage is only defined for Euclidean distance; other linkages accept either.
    DistanceMetric metric{DistanceMetric::Euclidean};
};

/// @brief Agglomerative (bottom-up) hierarchical clustering fit from a DataFrame and a list
///        of numeric feature columns. Rows with a null value in any feature column are
///        dropped before fitting. The full merge history (dendrogram) is always built, so
///        the fitted model can be re-cut at a different cluster count without refitting.
///        Equal distances use ascending pairs of cluster IDs.
/// @par Example
/// @code
/// dm::dstruct::DataFrame data;
/// data.add_column("x", std::vector<double>{0, 2, 8, 10});
/// const dm::stats::AgglomerativeClustering model(data, {"x"});
/// std::println("{}", model.labels()); // [0, 0, 1, 1]
/// @endcode
/// @par References
/// - Lance and Williams (1967), A general theory of classificatory sorting strategies:
///   1. Hierarchical systems. The Computer Journal 9(4), 373–380.
/// @see AgglomerativeClusteringOptions
class AgglomerativeClustering {
public:
    /// @brief A step of the hierarchy. The j-th merge creates node observations() + j.
    /// @see AgglomerativeClustering::merge_history()
    struct Merge {
        std::size_t cluster_a; ///< First child, numbered least in a fitted pair.
        std::size_t cluster_b; ///< Second child.
        double distance;      ///< Linkage height of the merge.
        std::size_t size;      ///< Number of original points in the merged cluster.
    };

    /// @brief Fits from complete rows and computes the initial cut. See AgglomerativeClustering for an example.
    /// @param data Training frame.
    /// @param feature_columns Nonempty list of numeric columns.
    /// @param options Initial cluster count, linkage and metric (defaults to two-cluster Euclidean Ward).
    /// @throws std::invalid_argument Invalid features or options, fewer than two complete rows, or no eligible merge pair.
    /// @throws std::length_error The distance workspace is too large.
    /// @throws std::bad_alloc Allocation fails.
    AgglomerativeClustering(const dstruct::DataFrame& data, const std::vector<std::string>& feature_columns,
                            AgglomerativeClusteringOptions options = {});

    /// @brief Gets the names of selected features.
    /// @return Names borrowed from the fitted model.
    [[nodiscard]] const std::vector<std::string>& feature_names() const { return feature_columns_; }

    /// @brief Counts complete observations used in the fit.
    /// @return Number of rows used.
    [[nodiscard]] std::size_t observations() const { return observations_; }

    /// @brief Cluster index (0-based, first appearance order) assigned to each fitted row at
    ///        options.n_clusters, in the same order as the (null-dropped) training data.
    /// @return Fitted labels borrowed from the model.
    [[nodiscard]] const std::vector<std::size_t>& labels() const { return labels_; }

    /// @brief The full sequence of merges performed while building the dendrogram (length
    ///        observations() - 1), in increasing order of merge distance.
    /// @return Merge records borrowed from the model.
    [[nodiscard]] const std::vector<Merge>& merge_history() const { return merges_; }

    /// @brief Re-cuts the already-built dendrogram to produce @p n_clusters clusters,
    ///        without refitting.
    /// @param n_clusters Number of clusters, between one and observations().
    /// @return New labels numbered in first appearance order, in fitted row order.
    /// @throws std::invalid_argument The requested count is out of range.
    /// @throws std::bad_alloc Allocation fails.
    /// @par Example
    /// @code
    /// std::println("{}", model.cut(3)); // [0, 0, 1, 2], using the fitted model above
    /// @endcode
    [[nodiscard]] std::vector<std::size_t> cut(std::size_t n_clusters) const;

    /// @brief Formats the fitted options, feature names, cluster sizes and latest merges.
    /// @return The formatted report.
    /// @throws std::bad_alloc Allocation fails.
    /// @par Example
    /// @code
    /// const auto report = model.summary(); // starts with "Agglomerative clustering (ward linkage)"
    /// @endcode
    [[nodiscard]] std::string summary() const;
    /// @brief Writes the report with merge distances printed to four decimal places.
    /// @param os Output stream. The fixed format and precision remain set after printing.
    /// @throws std::bad_alloc Allocation fails.
    /// @throws std::ios_base::failure The stream reports an error with exceptions enabled.
    /// @see summary()
    void                      print_summary(std::ostream& os) const;
    /// @brief Writes the report to standard output. See the stream overload.
    void                      print_summary() const;

private:
    /// @brief Extracts complete numeric rows and records the native fit.
    /// @param data Training frame.
    void fit(const dstruct::DataFrame& data);

    std::vector<std::string> feature_columns_; ///< Numeric columns in fitting order.
    AgglomerativeClusteringOptions options_;   ///< Settings for the fitted model.

    std::vector<Merge> merges_;     ///< Complete merge history.
    std::vector<std::size_t> labels_; ///< Labels at the initial cut.
    std::size_t observations_{0};   ///< Number of complete rows.
};

} // namespace datamunge::stats
