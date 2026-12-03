/** @file rvm_test.c
 *  @brief C tests of relevance vector machine training and prediction. */
#include "../check.h"

#include <datamunge/algorithms/rvm.h>

#include <math.h>

int main(void) {
  double inputs[41], targets[41], grid[201], truth[201], y = 0;
  const double* rows[41];
  size_t sizes[41], i;
  const double* cov_rows[42];
  size_t cov_sizes[42];
  datamunge_algorithms_RVMOptions o = datamunge_algorithms_RVMOptions_default();
  datamunge_algorithms_RVMRun run = {0};
  datamunge_algorithms_RVMModelView view;
  datamunge_algorithms_RVMPrediction p;
  const double* centers[41];

  datamunge_algorithms_rvm_sine_example(inputs, targets, grid, truth);
  CHECK_NEAR(inputs[40], 2 * 3.141592653589793, 1e-15);
  CHECK_NEAR(truth[50], 1.0, 1e-15);
  for (i = 0; i < 41; ++i) {
    rows[i] = &inputs[i];
    sizes[i] = 1;
  }
  CHECK(o.max_iterations == 200 && o.prune_threshold == 1e9 && o.max_samples == 256);

  CHECK_OK(datamunge_algorithms_rvm_train(rows, sizes, 41, targets, 41, &o, 1, &run));
  CHECK(run.basis_size == 42 && run.sample_count == 41 && run.dimension == 1);
  CHECK(run.num_relevance_vectors > 0 && run.num_relevance_vectors < 41);
  CHECK(run.step_count == run.iterations && run.steps[0].iteration == 1);
  CHECK(run.posterior_solves == run.iterations + 1);
  CHECK(run.beta > 0);

  for (i = 0; i < 41; ++i) centers[i] = run.centers + i;
  view.centers = centers;
  view.center_sizes = sizes;
  view.center_count = 41;
  view.weights = run.weights;
  view.weight_count = 42;
  view.relevant = run.relevant;
  view.relevant_count = 41;
  view.gamma = run.gamma;
  view.beta = run.beta;
  view.num_relevance_vectors = run.num_relevance_vectors;
  CHECK_OK(datamunge_algorithms_rvm_predict(&view, &grid[50], 1, &y));
  CHECK_NEAR(y, 1.0, 0.05);
  for (i = 0; i < 42; ++i) {
    cov_rows[i] = run.covariance + i * 42;
    cov_sizes[i] = 42;
  }
  CHECK_OK(datamunge_algorithms_rvm_predictive(&view, cov_rows, cov_sizes, 42, &grid[50], 1, &p));
  CHECK_NEAR(p.mean, y, 0);
  CHECK(p.latent_variance >= 0 && p.noise_variance > 0);
  CHECK_NEAR(p.variance, p.latent_variance + p.noise_variance, 1e-15);
  CHECK_STATUS(datamunge_algorithms_rvm_predictive(&view, cov_rows, cov_sizes, 41, &grid[50], 1, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RVM: covariance shape");
  view.num_relevance_vectors += 1;
  CHECK_STATUS(datamunge_algorithms_rvm_predict(&view, &grid[50], 1, &y), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RVM: active count");
  datamunge_algorithms_RVMRun_clear(&run);
  CHECK(run.weights == NULL && run.steps == NULL);

  o.max_samples = 10;
  CHECK_STATUS(datamunge_algorithms_rvm_train(rows, sizes, 41, targets, 41, &o, 0, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RVM: complete geometry/update policy");
  o = datamunge_algorithms_RVMOptions_default();
  o.max_trace_entries = 100;
  CHECK_STATUS(datamunge_algorithms_rvm_train(rows, sizes, 41, targets, 41, &o, 1, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RVM: trace policy");
  o.gamma = -1;
  CHECK_STATUS(datamunge_algorithms_rvm_train(rows, sizes, 41, targets, 41, &o, 0, &run), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RVM: inputs/controls");
  CHECK(run.weights == NULL);
  datamunge_algorithms_RVMRun_clear(NULL);
  return check_finish();
}
