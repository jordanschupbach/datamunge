/** @file decision_tree_induction_test.c
 *  @brief The C ID3 and C4.5 kernels: primitives, training, traces, prediction and errors. */
#include <datamunge/algorithms/decision_tree_induction.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const int labels[4] = {0, 0, 1, 1};
  const size_t rows[4] = {0, 1, 2, 3};
  double h = 0;
  CHECK_OK(datamunge_algorithms_tree_class_entropy(labels, rows, 4, &h));
  CHECK(h == 1.0);
  CHECK_OK(datamunge_algorithms_tree_class_entropy(labels, rows, 0, &h));
  CHECK(h == 0.0);
  int maj = 9;
  CHECK_OK(datamunge_algorithms_tree_majority_class(labels, rows, 4, &maj));
  CHECK(maj == 0);
  CHECK(datamunge_algorithms_tree_pure(labels, rows, 2) && !datamunge_algorithms_tree_pure(labels, rows, 3));

  /* ID3: feature 1 decides the class; feature 0 is noise. */
  const size_t off[5] = {0, 2, 4, 6, 8};
  const int cat[8] = {0, 5, 1, 5, 0, 7, 1, 7};
  const datamunge_algorithms_TreeFeatures layout = {4, off};
  datamunge_algorithms_DecisionTree t;
  CHECK_OK(datamunge_algorithms_id3_train(&layout, cat, labels, 4, 0, &t));
  CHECK(t.node_count == 3 && !t.nodes[0].leaf && t.nodes[0].feature == 1 && t.nodes[0].child_count == 2);
  CHECK(t.child_values[0] == 5 && t.child_values[1] == 7 && t.nodes[2].prediction == 1);
  const int q[2] = {0, 7}, unseen[2] = {0, 6};
  int y = -1;
  CHECK_OK(datamunge_algorithms_id3_predict(&t, q, 2, &y));
  CHECK(y == 1);
  CHECK_OK(datamunge_algorithms_id3_predict(&t, unseen, 2, &y));
  CHECK(y == 0);
  CHECK_STATUS(datamunge_algorithms_id3_predict(&t, q, 1, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "id3_predict: short query");
  datamunge_algorithms_DecisionTree_free(&t);
  CHECK(t.nodes == NULL);
  CHECK_STATUS(datamunge_algorithms_id3_train(&layout, cat, labels, 3, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "id3_train: label count mismatch");
  const size_t ragged[5] = {0, 2, 3, 5, 7};
  const datamunge_algorithms_TreeFeatures bad = {4, ragged};
  CHECK_STATUS(datamunge_algorithms_id3_train(&bad, cat, labels, 4, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "id3_train: ragged features");

  /* C4.5 on one continuous feature. */
  const size_t off1[5] = {0, 1, 2, 3, 4};
  const double x[4] = {1, 2, 3, 4};
  const datamunge_algorithms_TreeFeatures col = {4, off1};
  const datamunge_algorithms_C45Options opts = {0, 2, 0};
  datamunge_algorithms_C45Trace tr;
  CHECK_OK(datamunge_algorithms_c45_train_trace(&col, x, labels, 4, opts, true, &tr));
  CHECK(tr.tree.node_count == 3 && tr.tree.nodes[0].threshold == 2.5 && tr.tree.nodes[0].left == 1);
  CHECK(tr.candidate_count == 3 && tr.candidate_row_tests == 12 && tr.candidates_size == 3 && tr.candidates[1].selected);
  CHECK(tr.node_count == 3 && tr.nodes[0].reason == DATAMUNGE_ALGORITHMS_C45_SPLIT && tr.nodes[1].row_count == 2);
  CHECK(tr.rows[tr.nodes[2].row_begin] == 2 && tr.candidates[1].ratio == 1.0);
  const double probe[1] = {3.5};
  CHECK_OK(datamunge_algorithms_c45_predict(&tr.tree, probe, 1, &y));
  CHECK(y == 1);
  const double nan_probe[1] = {NAN};
  CHECK_STATUS(datamunge_algorithms_c45_predict(&tr.tree, nan_probe, 1, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "c45_predict: invalid continuous test/query");
  datamunge_algorithms_C45Trace_free(&tr);

  const datamunge_algorithms_C45Options tight = {0, 2, 2};
  CHECK_STATUS(datamunge_algorithms_c45_train_trace(&col, x, labels, 4, tight, false, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "c45_train: candidate budget exceeded");
  CHECK(tr.tree.nodes == NULL);
  const double bad_x[4] = {1, INFINITY, 3, 4};
  CHECK_STATUS(datamunge_algorithms_c45_train_trace(&col, bad_x, labels, 4, opts, false, &tr), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "c45_train: nonfinite feature");
  return check_finish();
}
