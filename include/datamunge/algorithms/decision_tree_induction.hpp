#pragma once

/// \file decision_tree_induction.hpp
/// \brief Classic top-down decision-tree induction: ID3 (categorical attributes,
///        information gain) and C4.5 (continuous attributes, gain ratio).
///
/// A decision tree classifies by asking a sequence of attribute tests, one per node,
/// until it reaches a leaf carrying a class label. The classic induction algorithms
/// grow the tree *greedily and top-down*, at each node choosing the attribute test
/// that best separates the classes by an information-theoretic criterion:
///
///   - *ID3* (Quinlan 1986) handles *categorical* attributes and splits a node into
///     one branch per attribute value, choosing the attribute of maximum
///     *information gain* \f$\mathrm{Gain}(S,A)=H(S)-\sum_v \frac{|S_v|}{|S|}H(S_v)\f$,
///     where \f$H\f$ is the class entropy. It recurses until a node is pure or no
///     attributes remain; this implementation also stops at nonpositive gain.
///   - *C4.5* (Quinlan 1993) extends ID3 to *continuous* attributes via binary
///     threshold splits \f$x_a \le t\f$, and replaces information gain with *gain
///     ratio* -- gain normalized by the split's own entropy -- to reduce ID3's bias
///     toward many-valued attributes.
///
/// The continuous learner is a restricted unpruned C4.5-inspired variant; see
/// c45_train() for the omitted selection rules and missing-value machinery.
/// Both use a flat node array so the returned tree is copyable and
/// self-contained.

#include <datamunge/algorithms/decision_tree_induction.h>
#include <datamunge/base/bridge.hpp>
#include <algorithm> // kept for includers that rely on these transitively
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <vector>
#include <utility>

namespace datamunge::algorithms {

/// @brief One owned node of a categorical ID3 or continuous C4.5-style tree.
/// Internal nodes keep the local majority label for unseen categorical values.
/// Class ties choose the smallest integer label. Indices refer to DecisionTree::nodes.
/// @par Example
/// @code
/// dm::algorithms::DecisionTreeNode n;
/// n.prediction = 7; // a leaf predicting class 7
/// @endcode
/// @see DecisionTree, id3_train(), c45_train()
struct DecisionTreeNode {
  bool               leaf       = true; ///< Leaf vs internal node.
  int                prediction = 0;    ///< Class label (leaf) or majority fallback.
  std::size_t        feature    = 0;    ///< Split attribute (internal).
  double             threshold  = 0.0;  ///< C4.5 continuous split point (x <= threshold -> left).
  std::map<int, int> children;          ///< ID3: attribute value -> child node index.
  int                left  = -1;        ///< C4.5 child index for values at or below threshold.
  int                right = -1;        ///< C4.5 child index for values above threshold.
};

/// @brief Owned flat node array, with root zero and an empty array for empty training data.
/// Copies are independent; prediction borrows the tree without mutation. Do not mix
/// categorical and continuous prediction functions: no runtime model-kind tag is stored.
/// @par Example
/// @code
/// const auto t=dm::algorithms::id3_train({{0},{1}}, {3,7});
/// std::print("{}\n",t.nodes.size()); // 3
/// @endcode
/// @see DecisionTreeNode, id3_predict(), c45_predict()
struct DecisionTree {
  std::vector<DecisionTreeNode> nodes; ///< Root-first nodes; children hold array indices.
};

/// @brief Private conversions between the C++ tree types and the C views.
namespace dti_detail {
/// @brief Compressed-row copy of a nested feature matrix.
/// @tparam T Element type.
template<class T> struct Matrix {
  std::vector<std::size_t> offsets; ///< Row offsets.
  std::vector<T> values; ///< Values.
  datamunge_algorithms_TreeFeatures layout{}; ///< The C layout.
  /// @brief Copies @p f.
  /// @param f The rows.
  explicit Matrix(const std::vector<std::vector<T>>& f) {
    offsets.reserve(f.size()+1);offsets.push_back(0);
    for(const auto& r:f) {values.insert(values.end(),r.begin(),r.end());offsets.push_back(values.size());}
    layout.rows=f.size();layout.offsets=offsets.data();
  }
};
/// @brief C view of a C++ tree.
struct TreeView {
  std::vector<datamunge_algorithms_DecisionTreeNode> nodes; ///< Nodes.
  std::vector<int> values; ///< Branch values.
  std::vector<int> children; ///< Branch nodes.
  datamunge_algorithms_DecisionTree c{}; ///< The view.
  /// @brief Views @p t.
  /// @param t The tree.
  explicit TreeView(const DecisionTree& t) {
    nodes.reserve(t.nodes.size());
    for(const auto& n:t.nodes) {
      nodes.push_back({n.leaf,n.prediction,n.feature,n.threshold,values.size(),n.children.size(),n.left,n.right});
      for(const auto& [v,id]:n.children) {values.push_back(v);children.push_back(id);}
    }
    c.nodes=nodes.data();c.node_count=nodes.size();c.child_values=values.data();c.child_nodes=children.data();
    c.child_total=values.size();
  }
};
/// @brief Converts a library-built C tree (not released).
/// @param t The C tree.
/// @return The C++ tree.
inline DecisionTree convert(const datamunge_algorithms_DecisionTree& t) {
  DecisionTree out;out.nodes.reserve(t.node_count);
  for(std::size_t i=0;i<t.node_count;++i) {
    const auto& n=t.nodes[i];DecisionTreeNode d;
    d.leaf=n.leaf;d.prediction=n.prediction;d.feature=n.feature;d.threshold=n.threshold;d.left=n.left;d.right=n.right;
    for(std::size_t k=0;k<n.child_count;++k) d.children.emplace_hint(d.children.end(),t.child_values[n.child_begin+k],t.child_nodes[n.child_begin+k]);
    out.nodes.push_back(std::move(d));
  }
  return out;
}
/// @brief Converts and releases a library-built C tree.
/// @param t The C tree.
/// @return The C++ tree.
inline DecisionTree take(datamunge_algorithms_DecisionTree& t) {
  struct Owner {datamunge_algorithms_DecisionTree* p;~Owner(){datamunge_algorithms_DecisionTree_free(p);}} owner{&t};
  return convert(t);
}
} // namespace dti_detail

/// @brief Shared entropy and majority primitives for tree induction.
namespace detail {

/// @brief Shannon entropy in bits on selected class labels; empty rows give zero.
/// @param labels Borrowed class labels.
/// @param rows Valid row indices into labels.
/// @return Nonnegative empirical entropy, with zero-count classes omitted.
/// @par References
/// - J. R. Quinlan (1986), Induction of decision trees. https://doi.org/10.1007/BF00116251
inline double class_entropy(const std::vector<int>& labels, const std::vector<std::size_t>& rows) {
  double h=0.0;
  base::check(datamunge_algorithms_tree_class_entropy(labels.data(),rows.data(),rows.size(),&h));
  return h;
}

/// @brief Most frequent label, with the smallest integer breaking ties.
/// @param labels Borrowed class labels.
/// @param rows Valid indices; empty rows give the default label zero.
/// @return Majority class or zero for no rows.
inline int majority_class(const std::vector<int>& labels, const std::vector<std::size_t>& rows) {
  int best=0;
  base::check(datamunge_algorithms_tree_majority_class(labels.data(),rows.data(),rows.size(),&best));
  return best;
}

/// @brief Whether all selected labels agree (also true for zero or one row).
/// @param labels Borrowed class labels.
/// @param rows Valid indices into labels.
/// @return True for a homogeneous or empty selection.
inline bool pure(const std::vector<int>& labels, const std::vector<std::size_t>& rows) {
  return datamunge_algorithms_tree_pure(labels.data(),rows.data(),rows.size());
}

} // namespace detail

/// @brief Greedy multiway ID3 induction over integer-coded categorical attributes.
/// Features are categories, never ordered thresholds. Each path uses a feature at
/// most once. Stop at purity, exhaustion of features, the depth cap, or nonpositive
/// best information gain. Root depth is zero; max_depth=1 permits only a root split.
/// Equal computed gains choose the lowest feature index; majority ties choose the
/// smallest class label. No pruning, missing-value inference or gain-ratio correction
/// is performed. Empty aligned inputs return an empty tree; rows of width zero give
/// a majority leaf. Borrows inputs, owns result, no shared mutable state.
/// Work is O(n*d*h*log(n)) as an upper bound with ordered maps, h<=d; recursive row
/// partitions can use O(n*h) storage in addition to the returned nodes.
/// @param features Rectangular n-by-d matrix of arbitrary integer categories.
/// @param labels Exactly n arbitrary integer class labels.
/// @param max_depth Maximum split depth; zero (default) means unlimited.
/// @return Owned categorical tree, with local majority fallbacks at all nodes.
/// @throws std::invalid_argument Ragged rows or labels/features length mismatch.
/// @throws std::length_error Node count cannot fit the integer child-index type.
/// @par Example
/// @code
/// const auto t=dm::algorithms::id3_train({{0},{0},{1},{1}}, {0,0,1,1});
/// std::print("{}\n",dm::algorithms::id3_predict(t,{1})); // 1
/// @endcode
/// @par References
/// - J. R. Quinlan (1986), Induction of decision trees, Machine Learning 1, 81-106.
///   https://doi.org/10.1007/BF00116251
/// @see id3_predict(), c45_train()
inline DecisionTree id3_train(
    const std::vector<std::vector<int>>& features,
    const std::vector<int>&              labels,
    std::size_t                          max_depth = 0) {
  const dti_detail::Matrix<int> m(features);
  datamunge_algorithms_DecisionTree t{};
  base::check(datamunge_algorithms_id3_train(&m.layout,m.values.data(),labels.data(),labels.size(),max_depth,&t));
  return dti_detail::take(t);
}

/// @brief Predict a class by categorical traversal, falling back on an unseen value.
/// Reads only visited features; extra query values are ignored. A leaf-only tree
/// accepts an empty query. Checks visited indices and limits visits to the node
/// count, rejecting cycles; unvisited malformed branches are not inspected.
/// Work O(h*log(b)), b the largest visited branch count, with O(1) extra storage.
/// @param tree Borrowed categorical tree from id3_train(), nonempty.
/// @param x Integer categories with every visited feature present.
/// @return Leaf label, or current node majority when the category has no branch.
/// @throws std::invalid_argument Empty tree, invalid visited index, cycle or short query.
/// @par Example
/// @code
/// const auto t=dm::algorithms::id3_train({{0},{0},{1}}, {2,2,7});
/// std::print("{}\n",dm::algorithms::id3_predict(t,{99})); // 2
/// @endcode
/// @see id3_train(), DecisionTree
inline int id3_predict(const DecisionTree& tree, const std::vector<int>& x) {
  dti_detail::TreeView v(tree);int out=0;
  base::check(datamunge_algorithms_id3_predict(&v.c,x.data(),x.size(),&out));
  return out;
}

/// @brief Growth controls for the restricted continuous gain-ratio learner.
/// Root depth is zero. A zero depth cap is unlimited; min_samples is a node-size
/// stopping rule, not a minimum child size. Zero/one both allow any impure node.
/// max_candidates bounds the whole call before an excess candidate is partitioned;
/// zero means unlimited. No partial model is returned on any exception.
/// @par Example
/// @code
/// dm::algorithms::C45Options options;
/// options.max_depth=1;
/// std::print("{}\n",options.min_samples); // 2
/// @endcode
/// @see c45_train_trace(), c45_train()
struct C45Options {
  std::size_t max_depth=0; ///< Maximum split depth; zero is unlimited.
  std::size_t min_samples=2; ///< Search only nodes with at least this many rows.
  std::size_t max_candidates=0; ///< Whole-call candidate budget; zero is unlimited.
};

/// @brief Reason a continuous-tree node stopped, or confirmation that it split.
/// Reasons are checked in declaration order; no-positive-gain includes no features
/// or no distinct feature values. This is training provenance, not a prediction.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train_trace({{0.0},{1.0}}, {7,7});
/// std::print("{}\n",t.nodes[0].reason==dm::algorithms::C45StopReason::pure); // true
/// @endcode
/// @see C45NodeTrace
enum class C45StopReason {
  pure, ///< All node labels agree.
  too_small, ///< Impure node has fewer than min_samples rows.
  depth_limit, ///< Impure, sufficiently large node has reached max_depth.
  no_positive_gain, ///< No candidate has a strictly positive computed ratio.
  split ///< The selected candidate produced two nonempty child nodes.
};

/// @brief One actually evaluated continuous threshold, with entropy in bits.
/// Candidates appear in node preorder, then increasing feature and distinct-value
/// boundary order. Threshold is a finite separating midpoint, falling back to the
/// lower value if rounding reaches the upper value. selected marks the first strict
/// positive maximum ratio at this node. The records belong to their owning trace.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train_trace({{0.0},{2.0}}, {0,1});
/// std::print("{} {}\n",t.candidates[0].threshold,t.candidates[0].gain); // 1 1
/// @endcode
/// @par References
/// - J. R. Quinlan (1996), Improved Use of Continuous Attributes in C4.5.
///   https://arxiv.org/abs/cs/9603103 (the unpenalized threshold variant only).
/// @see C45Trace
struct C45Candidate {
  std::size_t node=0; ///< Owning tree/trace node index.
  std::size_t feature=0; ///< Zero-based numeric feature.
  double lower=0; ///< Lower distinct observed value of the boundary.
  double upper=0; ///< Upper distinct observed value of the boundary.
  double threshold=0; ///< Finite test cutoff satisfying lower <= threshold < upper.
  std::size_t left_count=0; ///< Rows at or below threshold.
  std::size_t right_count=0; ///< Rows above threshold.
  double conditional_entropy=0; ///< Child-size-weighted class entropy, in bits.
  double gain=0; ///< Parent entropy minus conditional entropy, in bits.
  double split_info=0; ///< Binary partition entropy, in bits, strictly positive.
  double ratio=0; ///< Computed gain divided by split_info; not clamped.
  bool selected=false; ///< Whether this candidate supplied the actual split.
};

/// @brief Actual selected rows, depth, entropy and stopping reason of one node.
/// Vector position equals the corresponding DecisionTree node id. rows preserves
/// original input order, with owned indices; labels and feature values are not
/// copied. candidate_begin/count delimit this node's records in C45Trace::candidates.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train_trace({{0.0},{2.0}}, {0,1});
/// std::print("{} {}\n",t.nodes[0].rows,t.nodes[0].entropy); // [0, 1] 1
/// @endcode
/// @see C45Trace, C45StopReason
struct C45NodeTrace {
  std::size_t depth=0; ///< Root-zero depth of the actual node.
  std::vector<std::size_t> rows; ///< Owned original row indices reaching the node.
  double entropy=0; ///< Class entropy of rows, in bits, including stopped nodes.
  C45StopReason reason=C45StopReason::pure; ///< First applicable stopping rule, or split.
  std::size_t candidate_begin=0; ///< First candidate index for this node.
  std::size_t candidate_count=0; ///< Number of actually evaluated candidates here.
};

/// @brief Owned continuous model and actual training provenance from a shared kernel.
/// No training is replayed. Ordinary c45_train() omits row/candidate records. Input
/// values/labels are borrowed only during the call and are never mutated. Empty
/// aligned inputs give empty vectors. Trace storage includes O(n*h) row indices and
/// one record per evaluated candidate, h the largest reached depth.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train_trace({{0.0},{2.0}}, {0,1});
/// std::print("{} {}\n",t.tree.nodes.size(),t.candidate_count); // 3 1
/// @endcode
/// @see c45_train_trace(), C45Candidate
struct C45Trace {
  DecisionTree tree; ///< Owned model; same result as ordinary training with these controls.
  C45Options options; ///< Effective growth and whole-call budget controls.
  std::vector<C45NodeTrace> nodes; ///< Actual node-preorder provenance.
  std::vector<C45Candidate> candidates; ///< Actual feature/boundary evaluations.
  std::size_t candidate_count=0; ///< Number of threshold evaluations across all nodes.
  std::size_t candidate_row_tests=0; ///< Actual row/threshold tests during candidate evaluation only.
};

/// @brief Private C4.5 conversion.
namespace dti_detail {
/// @brief Runs the C4.5 kernel.
/// @param features Rows.
/// @param labels Labels.
/// @param options Controls.
/// @param record Whether to record provenance.
/// @return The trace.
inline C45Trace c45(const std::vector<std::vector<double>>& features,const std::vector<int>& labels,C45Options options,bool record) {
  const Matrix<double> m(features);datamunge_algorithms_C45Trace t{};
  base::check(datamunge_algorithms_c45_train_trace(&m.layout,m.values.data(),labels.data(),labels.size(),
      {options.max_depth,options.min_samples,options.max_candidates},record,&t));
  struct Owner {datamunge_algorithms_C45Trace* p;~Owner(){datamunge_algorithms_C45Trace_free(p);}} owner{&t};
  C45Trace out;out.tree=convert(t.tree);
  out.options={t.options.max_depth,t.options.min_samples,t.options.max_candidates};
  out.nodes.reserve(t.node_count);
  for(std::size_t i=0;i<t.node_count;++i) {
    const auto& n=t.nodes[i];C45NodeTrace d;
    d.depth=n.depth;d.rows.assign(t.rows+n.row_begin,t.rows+n.row_begin+n.row_count);d.entropy=n.entropy;
    d.reason=static_cast<C45StopReason>(n.reason);d.candidate_begin=n.candidate_begin;d.candidate_count=n.candidate_count;
    out.nodes.push_back(std::move(d));
  }
  out.candidates.reserve(t.candidates_size);
  for(std::size_t i=0;i<t.candidates_size;++i) {
    const auto& c=t.candidates[i];
    out.candidates.push_back({c.node,c.feature,c.lower,c.upper,c.threshold,c.left_count,c.right_count,
                              c.conditional_entropy,c.gain,c.split_info,c.ratio,c.selected});
  }
  out.candidate_count=t.candidate_count;out.candidate_row_tests=t.candidate_row_tests;
  return out;
}
} // namespace dti_detail

/// @brief Continuous binary tree using maximum information-gain ratio, inspired by C4.5.
/// Restricted unpruned threshold variant: no average-gain filter, MDL penalty,
/// categorical tests or missing-value inference. Each feature considers all adjacent
/// sorted distinct boundaries. Midpoints avoid overflow; if rounding reaches the upper
/// value, the lower value is used so both children are nonempty. First strict positive
/// maximum wins (lowest feature, then earliest boundary); no tolerance is applied.
/// Label ties choose the smallest integer. Purity, min_samples, max_depth or no positive
/// computed ratio stop growth. Root depth is zero; min_samples limits the parent size,
/// not child size. Empty aligned inputs return no nodes; width-zero rows give a majority
/// leaf. Inputs are checked, borrowed and unchanged; result owns storage, no shared state.
/// Construction uses an explicit stack. Work at a searched node of m rows and d features
/// is O(d*m*m*log(m)) with current ordered-map entropy calculations; sum this over nodes.
/// Temporary partition storage is O(n) excluding sorting/maps and the O(n)-node model.
/// @param features Rectangular n-by-d finite continuous matrix, possibly empty or width zero.
/// @param labels Exactly n arbitrary integer labels.
/// @param max_depth Maximum split depth; zero (default) means unlimited.
/// @param min_samples Minimum node rows before search; default two; zero/one are allowed.
/// @return Owned binary threshold tree, not a complete C4.5 implementation.
/// @throws std::invalid_argument Ragged/nonfinite features or mismatched labels.
/// @throws std::length_error Node count cannot fit the integer child-index type.
/// @throws std::overflow_error Actual work counters exceed size_t.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train({{0.0},{1.0},{8.0},{9.0}}, {0,0,1,1});
/// std::print("{}\n",dm::algorithms::c45_predict(t,{7.0})); // 1
/// @endcode
/// @par References
/// - J. R. Quinlan (1996), Improved Use of Continuous Attributes in C4.5,
///   Journal of Artificial Intelligence Research 4, 77-90. https://arxiv.org/abs/cs/9603103
/// @see c45_predict(), c45_train_trace(), id3_train()
inline DecisionTree c45_train(
    const std::vector<std::vector<double>>& features,const std::vector<int>& labels,
    std::size_t max_depth=0,std::size_t min_samples=2) {
  return dti_detail::c45(features,labels,{max_depth,min_samples,0},false).tree;
}

/// @brief Train the restricted gain-ratio variant and retain actual candidates and rows.
/// Uses the same kernel as c45_train(); no candidate search or model is replayed.
/// The whole-call budget counts only thresholds actually evaluated, including zero-
/// gain candidates. It is checked before excess partition work; exceptions return no
/// partial model. Trace records own indices and scalar statistics, not copies of inputs.
/// Recording adds O(n*h+c) storage for row memberships and c candidates, with h reached
/// depth; training complexity and finite-input rules match c45_train(). No pruning,
/// average-gain eligibility filter or MDL threshold penalty is added by tracing.
/// @param features Borrowed rectangular finite numeric matrix, empty/width zero allowed.
/// @param labels Borrowed aligned integer class labels.
/// @param options Growth controls and optional whole-call candidate budget; defaults unrestricted.
/// @return Owned model, actual node/candidate records and checked work counters.
/// @throws std::invalid_argument Ragged/nonfinite features or mismatched labels.
/// @throws std::length_error Candidate budget exceeded or node indices cannot fit int.
/// @throws std::overflow_error Actual work counters exceed size_t.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train_trace({{0.0},{2.0}}, {0,1}, {1,2,1});
/// std::print("{} {}\n",t.candidate_count,t.candidate_row_tests); // 1 2
/// @endcode
/// @par References
/// - J. R. Quinlan (1996), Improved Use of Continuous Attributes in C4.5.
///   https://arxiv.org/abs/cs/9603103 (restricted unpenalized variant).
/// @see c45_train(), C45Trace, C45Options
inline C45Trace c45_train_trace(
    const std::vector<std::vector<double>>& features,const std::vector<int>& labels,C45Options options={}) {
  return dti_detail::c45(features,labels,options,true);
}

/// @brief Follow checked continuous threshold tests to a leaf without mutating inputs.
/// O(visited depth) work, O(1) extra storage. Validate only the visited path: bad indices,
/// nonfinite thresholds/tested query values, categorical internal nodes, short queries
/// and cycles throw. Unvisited malformed branches and unused query values are ignored;
/// a leaf accepts an empty query. No runtime model-kind tag exists for leaf-only models.
/// @param tree Borrowed nonempty continuous tree, normally from c45_train().
/// @param x Numeric query containing every visited feature; extra values are ignored.
/// @return Reached leaf label.
/// @throws std::invalid_argument Empty tree, invalid visited node/test/query, or cycle.
/// @par Example
/// @code
/// const auto t=dm::algorithms::c45_train({{0.0},{9.0}}, {3,8});
/// std::print("{}\n",dm::algorithms::c45_predict(t,{1.0})); // 3
/// @endcode
/// @see c45_train(), c45_train_trace()
inline int c45_predict(const DecisionTree& tree,const std::vector<double>& x) {
  dti_detail::TreeView v(tree);int out=0;
  base::check(datamunge_algorithms_c45_predict(&v.c,x.data(),x.size(),&out));
  return out;
}

} // namespace datamunge::algorithms
