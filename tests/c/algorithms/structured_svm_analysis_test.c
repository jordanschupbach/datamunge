/** @file structured_svm_analysis_test.c
 *  @brief C tests for the SVM cohort and decision-grid helpers. */
#include <datamunge/algorithms/structured_svm_analysis.h>
#include <math.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_StructuredSVMCohort c;
  CHECK_OK(datamunge_algorithms_structured_svm_example_cohort(60, 3, &c));
  CHECK(c.rows == 180 && c.labels[0] == 0 && c.labels[60] == 1 && c.labels[179] == 2);
  double mean[3][2] = {{0, 0}, {0, 0}, {0, 0}};
  for (size_t i = 0; i < c.rows; ++i) {
    mean[c.labels[i]][0] += c.features[2 * i] / 60;
    mean[c.labels[i]][1] += c.features[2 * i + 1] / 60;
  }
  CHECK_NEAR(mean[0][0], 0, 0.3);
  CHECK_NEAR(mean[1][0], 6, 0.3);
  CHECK_NEAR(mean[2][1], 6, 0.3);
  datamunge_algorithms_StructuredSVMCohort d;
  CHECK_OK(datamunge_algorithms_structured_svm_example_cohort(60, 3, &d));
  CHECK(d.features[17] == c.features[17]);
  datamunge_algorithms_StructuredSVMCohort_free(&d);
  datamunge_algorithms_StructuredSVMCohort_free(&c);
  CHECK(c.features == NULL);
  CHECK_OK(datamunge_algorithms_structured_svm_example_cohort(0, 3, &c));
  CHECK(c.rows == 0);
  datamunge_algorithms_StructuredSVMCohort_free(&c);
  CHECK_STATUS(datamunge_algorithms_structured_svm_example_cohort(100001, 3, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SVM cohort count");

  /* class 0 scores x, class 1 scores -x: split at x = 0 (ties go to class 0). */
  const double w0[3] = {1, 0, 0}, w1[3] = {-1, 0, 0};
  const double* rows[2] = {w0, w1};
  const size_t sizes[2] = {3, 3};
  datamunge_algorithms_StructuredSVMModelView m = {{rows, sizes, 2}, 2, 2};
  datamunge_algorithms_StructuredSVMRegions r;
  CHECK_OK(datamunge_algorithms_structured_svm_regions(&m, -1, 1, 3, &r));
  CHECK(r.num_classes == 2 && r.points == 9 && r.counts[0] == 6 && r.counts[1] == 3);
  CHECK(r.x[0] == 0 && r.y[0] == -1 && r.x[5] == 1 && r.y[5] == 1);
  CHECK(r.x[6] == -1 && r.y[6] == -1 && r.y[8] == 1);
  datamunge_algorithms_StructuredSVMRegions_free(&r);
  datamunge_algorithms_StructuredSVMRegions_free(NULL);
  CHECK_STATUS(datamunge_algorithms_structured_svm_regions(&m, 1, 1, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SVM two-dimensional grid");
  CHECK_STATUS(datamunge_algorithms_structured_svm_regions(&m, 0, NAN, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_structured_svm_regions(&m, 0, 1, 1001, &r), DATAMUNGE_INVALID_ARGUMENT);
  m.dim = 3;
  CHECK_STATUS(datamunge_algorithms_structured_svm_regions(&m, 0, 1, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
