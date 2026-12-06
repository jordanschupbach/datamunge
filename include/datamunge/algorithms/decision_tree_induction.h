/** @file decision_tree_induction.h
 *  @brief Greedy top-down decision-tree induction: multiway ID3 on categorical attributes by
 *         information gain, and a restricted C4.5-style learner on continuous attributes by gain
 *         ratio with complete candidate traces.
 *
 *  Feature matrices are compressed rows: row i holds values[offsets[i] .. offsets[i+1]); every row
 *  must have the width of row 0.
 *
 *  C++: datamunge/algorithms/decision_tree_induction.hpp wraps this API (datamunge::algorithms::
 *  id3_train, id3_predict, c45_train, c45_train_trace, c45_predict, detail::class_entropy, ...).
 *
 *  References: J. R. Quinlan (1986), Induction of decision trees, Machine Learning 1, 81-106;
 *  J. R. Quinlan (1993), C4.5: Programs for Machine Learning.
 */
#ifndef DATAMUNGE_ALGORITHMS_DECISION_TREE_INDUCTION_H
#define DATAMUNGE_ALGORITHMS_DECISION_TREE_INDUCTION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One tree node. ID3 nodes use the child_* range; C4.5 nodes use threshold/left/right. */
typedef struct datamunge_algorithms_DecisionTreeNode {
  bool leaf;          /**< Leaf vs internal node. */
  int prediction;     /**< Class label (leaf) or majority fallback. */
  size_t feature;     /**< Split attribute (internal). */
  double threshold;   /**< C4.5 split point (x <= threshold goes left). */
  size_t child_begin; /**< First entry of this node's ID3 branches in the tree's child arrays. */
  size_t child_count; /**< Number of ID3 branches (ascending attribute values). */
  int left;           /**< C4.5 child at or below threshold (-1 if none). */
  int right;          /**< C4.5 child above threshold (-1 if none). */
} datamunge_algorithms_DecisionTreeNode;

/** @brief Flat tree with root zero. Library-built trees are released with
 *  datamunge_algorithms_DecisionTree_free(); prediction also accepts caller-built views. */
typedef struct datamunge_algorithms_DecisionTree {
  datamunge_algorithms_DecisionTreeNode* nodes; /**< Nodes, root first. */
  size_t node_count;                            /**< Number of nodes. */
  int* child_values;                            /**< ID3 branch attribute values. */
  int* child_nodes;                             /**< ID3 branch node indices. */
  size_t child_total;                           /**< Number of branch entries. */
} datamunge_algorithms_DecisionTree;

/** @brief Feature matrix as compressed rows. */
typedef struct datamunge_algorithms_TreeFeatures {
  size_t rows;           /**< Number of rows. */
  const size_t* offsets; /**< rows+1 offsets into the values. */
} datamunge_algorithms_TreeFeatures;

/** @brief C4.5 growth controls. */
typedef struct datamunge_algorithms_C45Options {
  size_t max_depth;      /**< Maximum split depth; zero is unlimited. */
  size_t min_samples;    /**< Search only nodes with at least this many rows. */
  size_t max_candidates; /**< Whole-call candidate budget; zero is unlimited. */
} datamunge_algorithms_C45Options;

/** @brief Why a C4.5 node stopped, or that it split. */
typedef enum datamunge_algorithms_C45StopReason {
  DATAMUNGE_ALGORITHMS_C45_PURE = 0,             /**< All labels agree. */
  DATAMUNGE_ALGORITHMS_C45_TOO_SMALL = 1,        /**< Fewer than min_samples rows. */
  DATAMUNGE_ALGORITHMS_C45_DEPTH_LIMIT = 2,      /**< Reached max_depth. */
  DATAMUNGE_ALGORITHMS_C45_NO_POSITIVE_GAIN = 3, /**< No positive gain ratio. */
  DATAMUNGE_ALGORITHMS_C45_SPLIT = 4             /**< Split into two children. */
} datamunge_algorithms_C45StopReason;

/** @brief One evaluated threshold. */
typedef struct datamunge_algorithms_C45Candidate {
  size_t node;                /**< Node index. */
  size_t feature;             /**< Feature. */
  double lower;               /**< Lower distinct value of the boundary. */
  double upper;               /**< Upper distinct value. */
  double threshold;           /**< Cutoff, lower <= threshold < upper. */
  size_t left_count;          /**< Rows at or below threshold. */
  size_t right_count;         /**< Rows above threshold. */
  double conditional_entropy; /**< Weighted child entropy (bits). */
  double gain;                /**< Information gain (bits). */
  double split_info;          /**< Split entropy (bits). */
  double ratio;               /**< gain / split_info. */
  bool selected;              /**< Whether this candidate split the node. */
} datamunge_algorithms_C45Candidate;

/** @brief Provenance of one node. */
typedef struct datamunge_algorithms_C45NodeTrace {
  size_t depth;                              /**< Root-zero depth. */
  size_t row_begin;                          /**< First entry of the node's rows in the trace row pool. */
  size_t row_count;                          /**< Number of rows. */
  double entropy;                            /**< Class entropy (bits). */
  datamunge_algorithms_C45StopReason reason; /**< Stop reason or split. */
  size_t candidate_begin;                    /**< First candidate of the node. */
  size_t candidate_count;                    /**< Candidates evaluated here. */
} datamunge_algorithms_C45NodeTrace;

/** @brief Complete C4.5 trace. Release with datamunge_algorithms_C45Trace_free(). */
typedef struct datamunge_algorithms_C45Trace {
  datamunge_algorithms_DecisionTree tree;          /**< Model. */
  datamunge_algorithms_C45Options options;         /**< Controls. */
  datamunge_algorithms_C45NodeTrace* nodes;        /**< Node preorder provenance. */
  size_t node_count;                               /**< Number of node records. */
  size_t* rows;                                    /**< Row pool. */
  size_t row_total;                                /**< Entries in the row pool. */
  datamunge_algorithms_C45Candidate* candidates;   /**< Evaluations. */
  size_t candidates_size;                          /**< Number of evaluations. */
  size_t candidate_count;                          /**< Threshold evaluations. */
  size_t candidate_row_tests;                      /**< Row tests during evaluation. */
} datamunge_algorithms_C45Trace;

/** @brief Shannon entropy (bits) of labels[rows[0..n)]; zero for no rows.
 *  @param labels Class labels.
 *  @param rows Row indices.
 *  @param n Number of rows.
 *  @param out Receives the entropy.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tree_class_entropy(const int* labels, const size_t* rows, size_t n,
                                                                         double* out);

/** @brief Most frequent label of labels[rows[0..n)], smallest label on ties, zero for no rows.
 *  @param labels Class labels.
 *  @param rows Row indices.
 *  @param n Number of rows.
 *  @param out Receives the label.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_tree_majority_class(const int* labels, const size_t* rows, size_t n,
                                                                          int* out);

/** @brief Whether all labels[rows[0..n)] agree.
 *  @param labels Class labels.
 *  @param rows Row indices.
 *  @param n Number of rows.
 *  @return True for a homogeneous or empty selection. */
DATAMUNGE_C_API bool datamunge_algorithms_tree_pure(const int* labels, const size_t* rows, size_t n);

/** @brief Greedy multiway ID3 induction on integer categories.
 *  @param features Row layout.
 *  @param values Category values.
 *  @param labels Class labels.
 *  @param label_count Number of labels (must equal the row count).
 *  @param max_depth Maximum split depth; zero is unlimited.
 *  @param out Receives the tree (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("id3_train: label count mismatch",
 *          "id3_train: ragged features"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_train(const datamunge_algorithms_TreeFeatures* features,
                                                                const int* values, const int* labels,
                                                                size_t label_count, size_t max_depth,
                                                                datamunge_algorithms_DecisionTree* out);

/** @brief Releases a library-built tree and zeroes it (NULL is ignored).
 *  @param tree The tree. */
DATAMUNGE_C_API void datamunge_algorithms_DecisionTree_free(datamunge_algorithms_DecisionTree* tree);

/** @brief Categorical prediction (majority fallback on an unseen value).
 *  @param tree The tree.
 *  @param x Query categories.
 *  @param x_size Number of query values.
 *  @param out Receives the class.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("id3_predict: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_predict(const datamunge_algorithms_DecisionTree* tree,
                                                                  const int* x, size_t x_size, int* out);

/** @brief Observe one visited node in ID3 query order.
 *  @param context Caller context.
 *  @param index Visited node index.
 *  @param node Borrowed node, valid for the duration of the callback.
 *  @param value Tested category, or -1 at a leaf.
 *  @param unseen True when the query stops at an absent categorical branch.
 *  @return DATAMUNGE_OK to continue or an error to abort. */
typedef datamunge_status (*datamunge_algorithms_ID3Visit)(
    void* context, size_t index, const datamunge_algorithms_DecisionTreeNode* node, int value, bool unseen);

/** @brief Predict with an optional visitor for the same sequence of tests and stops.
 *  @param tree Borrowed tree.
 *  @param x Query categories.
 *  @param x_size Number of query values.
 *  @param visitor Optional callback, called once per visited node.
 *  @param context Caller context.
 *  @param prediction Receives the final prediction.
 *  @param fallback If non-NULL, receives whether the query stopped at an unseen branch.
 *  @return As datamunge_algorithms_id3_predict(), or a status returned by the visitor. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_id3_predict_visit(
    const datamunge_algorithms_DecisionTree* tree, const int* x, size_t x_size,
    datamunge_algorithms_ID3Visit visitor, void* context, int* prediction, bool* fallback);

/** @brief C4.5-style continuous training with every candidate recorded.
 *  @param features Row layout.
 *  @param values Finite feature values.
 *  @param labels Class labels.
 *  @param label_count Number of labels.
 *  @param options Controls.
 *  @param record Whether to record node and candidate provenance (otherwise only the tree and counts).
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("c45_train: label count mismatch", "c45_train: ragged
 *          features", "c45_train: nonfinite feature"); DATAMUNGE_LENGTH_ERROR ("c45_train: candidate budget
 *          exceeded", "c45_train: too many nodes"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_c45_train_trace(const datamunge_algorithms_TreeFeatures* features,
                                                                      const double* values, const int* labels,
                                                                      size_t label_count,
                                                                      datamunge_algorithms_C45Options options,
                                                                      bool record, datamunge_algorithms_C45Trace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_C45Trace_free(datamunge_algorithms_C45Trace* trace);

/** @brief Continuous prediction.
 *  @param tree The tree.
 *  @param x Query values.
 *  @param x_size Number of query values.
 *  @param out Receives the class.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("c45_predict: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_c45_predict(const datamunge_algorithms_DecisionTree* tree,
                                                                  const double* x, size_t x_size, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_DECISION_TREE_INDUCTION_H */
