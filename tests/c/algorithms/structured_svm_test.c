/* C tests for datamunge/algorithms/structured_svm.h */
#include <datamunge/algorithms/structured_svm.h>

#include "../check.h"

int main(void) {
  /* Three separated clusters in 2-D. */
  double pts[9][2] = {{0, 0}, {0.5, 0.2}, {0.2, 0.4}, {6, 0}, {6.3, 0.4}, {5.8, -0.3}, {3, 6}, {3.2, 6.4}, {2.7, 5.9}};
  const double* rows[9];
  size_t sizes[9], i;
  int y[9] = {0, 0, 0, 1, 1, 1, 2, 2, 2};
  for (i = 0; i < 9; ++i) {
    rows[i] = pts[i];
    sizes[i] = 2;
  }
  datamunge_algorithms_StructuredSVMRows X = {rows, sizes, 9};
  datamunge_algorithms_StructuredSVMParameters p = datamunge_algorithms_StructuredSVMParameters_default();
  CHECK(p.lambda == .01 && p.epochs == 50 && p.seed == 0);
  p.epochs = 30;
  datamunge_algorithms_StructuredSVMRun r;
  CHECK_OK(datamunge_algorithms_structured_svm_run(X, y, 9, 3, &p, NULL, &r));
  CHECK(r.num_classes == 3 && r.dim == 2 && r.updates == 270 && r.epoch_count == 31);
  CHECK(r.epochs[0].objective.value == 1.0 && r.epochs[0].objective.regularizer == 0); /* zero model: hinge 1 */
  CHECK(r.epochs[30].objective.correct == 9);
  CHECK(r.shrink_assignments == 270 * 9 && r.steps == NULL);

  const double* wrows[3] = {r.weights, r.weights + 3, r.weights + 6};
  size_t wsizes[3] = {3, 3, 3};
  datamunge_algorithms_StructuredSVMModelView m = {{wrows, wsizes, 3}, 3, 2};
  size_t cls = 9;
  const double q0[2] = {0, 0}, q1[2] = {6, 0}, q2[2] = {3, 6};
  CHECK_OK(datamunge_algorithms_structured_svm_predict(&m, q0, 2, &cls));
  CHECK(cls == 0);
  CHECK_OK(datamunge_algorithms_structured_svm_predict(&m, q1, 2, &cls));
  CHECK(cls == 1);
  CHECK_OK(datamunge_algorithms_structured_svm_predict(&m, q2, 2, &cls));
  CHECK(cls == 2);
  double s = 0;
  CHECK_OK(datamunge_algorithms_StructuredSVMModel_score(&m, 1, q1, 2, &s));
  CHECK_NEAR(s, r.weights[3] * 6 + r.weights[5], 1e-12);
  datamunge_algorithms_StructuredSVMObjective obj;
  CHECK_OK(datamunge_algorithms_structured_svm_objective(&m, X, y, 9, p.lambda, &obj));
  CHECK(obj.value == r.epochs[30].objective.value && obj.correct == 9);
  CHECK_STATUS(datamunge_algorithms_structured_svm_predict(&m, q0, 1, &cls), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: feature width");
  wsizes[1] = 2;
  CHECK_STATUS(datamunge_algorithms_structured_svm_predict(&m, q0, 2, &cls), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: weight shape");
  datamunge_algorithms_StructuredSVMRun_free(&r);

  p.epochs = 2;
  CHECK_OK(datamunge_algorithms_structured_svm_trace(X, y, 9, 3, &p, NULL, &r));
  CHECK(r.step_count == 18 && r.steps[0].iteration == 1 && r.steps[17].after[8] == r.weights[8]);
  CHECK(r.steps[0].rate == 1 / p.lambda && r.steps[0].shrink == 0);
  datamunge_algorithms_StructuredSVMRun_free(&r);
  datamunge_algorithms_StructuredSVMRun_free(NULL);

  CHECK_STATUS(datamunge_algorithms_structured_svm_run(X, y, 0, 3, &p, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: lambda/data shape");
  CHECK_STATUS(datamunge_algorithms_structured_svm_run(X, y, 9, 0, &p, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: classes");
  y[4] = 3;
  CHECK_STATUS(datamunge_algorithms_structured_svm_run(X, y, 9, 3, &p, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: feature/label shape");
  y[4] = 1;
  datamunge_algorithms_StructuredSVMOptions o = datamunge_algorithms_StructuredSVMOptions_default();
  o.max_selected_operations = 100;
  CHECK_STATUS(datamunge_algorithms_structured_svm_run(X, y, 9, 3, &p, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "multiclass SVM: actual work");
  X.count = 0;
  CHECK_OK(datamunge_algorithms_structured_svm_run(X, y, 0, 3, &p, NULL, &r));
  CHECK(r.num_classes == 0 && r.epoch_count == 0);
  return check_finish();
}
