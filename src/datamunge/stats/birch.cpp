/// @file birch.cpp
/// @brief BIRCH wrappers over the C implementation (birch.h).
#include <datamunge/stats/birch.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/birch.hpp>

namespace datamunge::stats::birch_detail {
/// @brief An immutable C snapshot shared by copies of a Birch.
struct Node {
    /// @brief Owned C tree.
    base::Handle<datamunge_stats_Birch, datamunge_stats_Birch_free> tree;
};
} // namespace datamunge::stats::birch_detail

namespace datamunge::stats {
namespace {
/// @brief Converts and releases C summaries.
/// @param s The C summaries (released).
/// @return C++ features.
std::vector<BirchFeature> take(datamunge_stats_BirchSummaries& s) {
    std::vector<BirchFeature> out(s.size);
    for (std::size_t i = 0; i < s.size; ++i)
        out[i] = {s.counts[i], std::vector<double>(s.centroids + i * s.dimensions, s.centroids + (i + 1) * s.dimensions),
                  s.radii[i]};
    datamunge_stats_BirchSummaries_free(&s);
    return out;
}
/// @brief C options of @p o.
/// @param o C++ options.
/// @return The same fields.
datamunge_stats_BirchOptions c_options(const BirchOptions& o) { return {o.threshold, o.branching_factor}; }
/// @brief A new empty snapshot.
/// @param dimensions Feature width.
/// @param options Tree options.
/// @return The owning node.
std::shared_ptr<birch_detail::Node> empty_tree(std::size_t dimensions, const BirchOptions& options) {
    const auto c = c_options(options);
    auto node = std::make_shared<birch_detail::Node>();
    datamunge_stats_Birch* tree = nullptr;
    base::check(datamunge_stats_Birch_create(dimensions, &c, &tree));
    node->tree.reset(tree);
    return node;
}
} // namespace

Birch::Birch(std::size_t dimensions, const BirchOptions& options)
    : dimensions_(dimensions), options_(options), root_(empty_tree(dimensions, options)) {}

void Birch::partial_fit(const linalg::DenseMatrix<double>& observations) {
    // A moved-from object starts over from an empty tree.
    std::shared_ptr<birch_detail::Node> node = root_ ? std::make_shared<birch_detail::Node>()
                                                     : empty_tree(dimensions_, options_);
    datamunge_stats_Birch* copy = node->tree.get();
    if (root_) {
        base::check(datamunge_stats_Birch_clone(root_->tree.get(), &copy));
        node->tree.reset(copy);
    }
    base::check(datamunge_stats_Birch_partial_fit(
        copy, datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols())));
    root_ = std::move(node);
}

std::size_t Birch::observations() const noexcept {
    return root_ ? datamunge_stats_Birch_observations(root_->tree.get()) : 0;
}

std::size_t Birch::height() const noexcept { return root_ ? datamunge_stats_Birch_height(root_->tree.get()) : 0; }

std::vector<BirchFeature> Birch::leaf_summaries() const {
    if (!root_) return {};
    datamunge_stats_BirchSummaries s{};
    base::check(datamunge_stats_Birch_leaf_summaries(root_->tree.get(), &s));
    return take(s);
}

std::vector<BirchTreeEntry> Birch::tree_entries() const {
    if (!root_) return {};
    datamunge_stats_BirchTreeEntries e{};
    base::check(datamunge_stats_Birch_tree_entries(root_->tree.get(), &e));
    const base::CBuffer<datamunge_stats_BirchTreeEntry> structure(e.entries);
    const auto features = take(e.features);
    std::vector<BirchTreeEntry> out(features.size());
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = {features[i], e.entries[i].depth, e.entries[i].parent, e.entries[i].leaf != 0,
                  e.entries[i].leaf_index};
    return out;
}

BirchPartition Birch::cluster_leaves(std::size_t clusters) const {
    if (!root_) throw std::invalid_argument("BIRCH: cluster count is outside the leaf count");
    datamunge_stats_BirchPartition p{};
    base::check(datamunge_stats_Birch_cluster_leaves(root_->tree.get(), clusters, &p));
    const base::CBuffer<std::size_t> labels(p.leaf_labels);
    BirchPartition result;
    result.leaf_labels.assign(p.leaf_labels, p.leaf_labels + p.leaves.size);
    result.leaves   = take(p.leaves);
    result.clusters = take(p.clusters);
    return result;
}

std::vector<std::size_t> BirchPartition::predict(const linalg::DenseMatrix<double>& observations) const {
    std::vector<const double*> centroids(leaves.size());
    std::vector<std::size_t>   sizes(leaves.size());
    for (std::size_t i = 0; i < leaves.size(); ++i) {
        centroids[i] = leaves[i].centroid.data();
        sizes[i]     = leaves[i].centroid.size();
    }
    std::vector<std::size_t> result(observations.rows());
    base::check(datamunge_stats_birch_predict(
        centroids.data(), sizes.data(), leaves.size(), leaf_labels.data(), leaf_labels.size(), clusters.size(),
        datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()), result.data()));
    return result;
}

} // namespace datamunge::stats
