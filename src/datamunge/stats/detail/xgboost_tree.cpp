/// @file xgboost_tree.cpp
/// @brief Exact-gain XGBoost regression tree (wrapper over the C API in xgboost_tree.h).

#include <datamunge/stats/detail/xgboost_tree.hpp>

namespace datamunge::stats::detail {

namespace {

datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

XGBoostTree::XGBoostTree(const XGBoostTree& other) {
    if (!other.handle_) return;
    datamunge_stats_XGBoostTree* t = nullptr;
    base::check(datamunge_stats_XGBoostTree_clone(other.handle_.get(), &t));
    handle_.reset(t);
}

XGBoostTree& XGBoostTree::operator=(const XGBoostTree& other) {
    if (this != &other) *this = XGBoostTree(other);
    return *this;
}

void XGBoostTree::fit(const linalg::DenseMatrix<double>& X, const std::vector<double>& gradient,
                      const std::vector<double>& hessian, XGBoostTreeOptions options) {
    if (!handle_) {
        datamunge_stats_XGBoostTree* t = nullptr;
        base::check(datamunge_stats_XGBoostTree_create(&t));
        handle_.reset(t);
    }
    std::vector<std::size_t> columns, sizes;
    sizes.reserve(options.interaction_groups.size());
    for (const auto& g : options.interaction_groups) {
        columns.insert(columns.end(), g.begin(), g.end());
        sizes.push_back(g.size());
    }
    const datamunge_stats_XGBoostTreeOptions o{options.max_depth,
                                               options.lambda,
                                               options.alpha,
                                               options.gamma,
                                               options.min_child_weight,
                                               options.min_samples_leaf,
                                               options.colsample_bytree,
                                               options.seed,
                                               options.monotone.data(),
                                               options.monotone.size(),
                                               columns.data(),
                                               sizes.data(),
                                               sizes.size()};
    base::check(datamunge_stats_XGBoostTree_fit(handle_.get(), view(X), gradient.data(), gradient.size(),
                                                hessian.data(), hessian.size(), &o));
}

std::vector<double> XGBoostTree::predict(const linalg::DenseMatrix<double>& X) const {
    std::vector<double> result(X.rows());
    base::check(datamunge_stats_XGBoostTree_predict(handle_.get(), view(X), result.data()));
    return result;
}

std::vector<BinaryTreeNode> XGBoostTree::tree_nodes() const {
    const std::size_t count = datamunge_stats_XGBoostTree_node_count(handle_.get());
    std::vector<datamunge_stats_BinaryTreeNode> c(count);
    datamunge_stats_XGBoostTree_tree_nodes(handle_.get(), c.data());
    std::vector<BinaryTreeNode> out;
    out.reserve(count);
    for (const auto& n : c)
        out.push_back({.leaf = n.leaf != 0, .feature = n.feature, .threshold = n.threshold, .left = n.left,
                       .right = n.right, .depth = n.depth, .samples = n.samples, .value = n.value,
                       .impurity = n.impurity, .class_counts = {}});
    return out;
}

std::vector<double> XGBoostTree::feature_splits(std::size_t p) const {
    std::vector<double> out(p);
    base::check(datamunge_stats_XGBoostTree_feature_statistic(handle_.get(), p, 1, out.data()));
    return out;
}

std::vector<double> XGBoostTree::feature_cover(std::size_t p) const {
    std::vector<double> out(p);
    base::check(datamunge_stats_XGBoostTree_feature_statistic(handle_.get(), p, 2, out.data()));
    return out;
}

std::vector<double> XGBoostTree::feature_gain(std::size_t p) const {
    std::vector<double> out(p);
    base::check(datamunge_stats_XGBoostTree_feature_statistic(handle_.get(), p, 0, out.data()));
    return out;
}

} // namespace datamunge::stats::detail
