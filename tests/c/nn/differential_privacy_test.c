#include <datamunge/nn/differential_privacy.h>
#include <float.h>
#include <limits.h>

#include "../check.h"

/** @brief Check all three native routes against the explicit per-example gradient. */
static void check_norms(int64_t t) {
  const int64_t n = 3, in = 3, out = 4;
  const int64_t xs[] = {n, t, in}, ds[] = {n, t, out};
  double        x[72], dy[96], result[3];
  for (int64_t i = 0; i < n * t * in; ++i)
    x[i] = (double)(i % 11 - 4) / 8;
  for (int64_t i = 0; i < n * t * out; ++i)
    dy[i] = (double)(i % 13 - 7) / 16;
  datamunge_nn_DenseGradNormPlan plan;
  CHECK_OK(datamunge_nn_dense_grad_norm_plan(xs, 3, ds, 3, &plan));
  CHECK(plan.batch == n && plan.positions == t && plan.inputs == in && plan.outputs == out);
  CHECK(
      plan.route == (t == 1   ? DATAMUNGE_NN_DENSE_GRAD_OUTER
                     : t <= 3 ? DATAMUNGE_NN_DENSE_GRAD_GRAM
                              : DATAMUNGE_NN_DENSE_GRAD_DIRECT));
  for (int bias = 0; bias < 2; ++bias) {
    CHECK_OK(datamunge_nn_dense_per_example_grad_norms(&plan, x, dy, bias != 0, result));
    for (int64_t sample = 0; sample < n; ++sample) {
      double squares = 0;
      for (int64_t i = 0; i < in + bias; ++i) {
        for (int64_t j = 0; j < out; ++j) {
          double gradient = 0;
          for (int64_t k = 0; k < t; ++k)
            gradient +=
                (i == in ? 1 : x[(sample * t + k) * in + i]) * dy[(sample * t + k) * out + j];
          squares += gradient * gradient;
        }
      }
      CHECK_NEAR(result[sample], sqrt(squares), 1e-13);
    }
  }
}

/** @brief Check geometry diagnostics and bias-only gradients with zero input channels. */
static void check_geometry(void) {
  datamunge_nn_DenseGradNormPlan plan;
  const int64_t                  xs[] = {1, 2, 0}, ds[] = {1, 2, 2};
  CHECK_STATUS(datamunge_nn_dense_grad_norm_plan(xs, 1, ds, 3, &plan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dense_per_example_grad_norms: inputs need rank >= 2");
  CHECK_STATUS(datamunge_nn_dense_grad_norm_plan(xs, 2, ds, 3, &plan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dense_per_example_grad_norms: x and dy ranks differ");
  CHECK_STATUS(
      datamunge_nn_dense_grad_norm_plan(xs, 3, (const int64_t[]){1, 3, 2}, 3, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dense_per_example_grad_norms: leading axes differ");
  CHECK_OK(datamunge_nn_dense_grad_norm_plan(xs, 3, ds, 3, &plan));
  double result = 0;
  CHECK_OK(datamunge_nn_dense_per_example_grad_norms(
      &plan, NULL, (double[]){1, 2, 3, 1}, true, &result));
  CHECK(result == 5);
  CHECK_OK(datamunge_nn_dense_per_example_grad_norms(
      &plan, NULL, (double[]){1, 2, 3, 1}, false, &result));
  CHECK(result == 0);
  CHECK_OK(
      datamunge_nn_dense_grad_norm_plan((int64_t[]){3, 0, 2}, 3, (int64_t[]){3, 0, 4}, 3, &plan));
  double zero[3] = {1, 2, 3};
  CHECK_OK(datamunge_nn_dense_per_example_grad_norms(&plan, NULL, NULL, true, zero));
  CHECK(zero[0] == 0 && zero[1] == 0 && zero[2] == 0);
}

/** @brief Check floating clipping and tensor-compatible integer threshold conversion. */
static void check_clipping(void) {
  const double norms[]    = {0, 0.75, 2, INFINITY, NAN};
  double       factors[5] = {0};
  CHECK_OK(datamunge_nn_clip_factors(norms, 5, DATAMUNGE_NN_FLOAT64, 1, factors));
  CHECK(
      factors[0] == 1 && factors[1] == 1 && factors[2] == .5 && factors[3] == 0 && factors[4] == 1);
  CHECK_STATUS(
      datamunge_nn_clip_factors(norms, 5, DATAMUNGE_NN_FLOAT64, 0, factors),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "clip_factors: max_norm must be positive");
  const int32_t integers[]   = {0, 2, 3};
  float         converted[3] = {0};
  CHECK_OK(datamunge_nn_clip_factors(integers, 3, DATAMUNGE_NN_INT32, 1.5, converted));
  CHECK(converted[0] == 1.5f && converted[1] == .75f && converted[2] == .5f);
  CHECK_STATUS(
      datamunge_nn_clip_factors(integers, 3, DATAMUNGE_NN_INT32, 0x1p31, converted),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "full: scalar outside integral dtype range");
  const uint8_t bools[] = {0, 1};
  CHECK_OK(datamunge_nn_clip_factors(bools, 2, DATAMUNGE_NN_BOOL, .5, converted));
  CHECK(converted[0] == .5f && converted[1] == .5f);
}

/** @brief Check the order-two formula, composition and unrepresentable privacy loss. */
static void check_accountant(void) {
  double rdp = 0;
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(1.0, 2.0, 7, &rdp));
  CHECK(rdp == 7.0 / 8.0);
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(.3, INFINITY, 7, &rdp));
  CHECK(rdp == 0);
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(0.0, DBL_MIN, 7, &rdp));
  CHECK(rdp == 0);
  const double q = .021, sigma = 1.23;
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(q, sigma, 2, &rdp));
  CHECK_NEAR(rdp, log1p(q * q * expm1(1 / (sigma * sigma))), 1e-15);
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(.5, DBL_MIN, 2, &rdp));
  CHECK(isinf(rdp) && rdp > 0);
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(.5, 1e-154, 28, &rdp));
  CHECK(isinf(rdp) && rdp > 0);
  CHECK_STATUS(
      datamunge_nn_rdp_subsampled_gaussian(.5, 1, INT64_MAX, &rdp), DATAMUNGE_LENGTH_ERROR);
  datamunge_nn_DpEpsilon normal = {0}, more_steps = {0};
  CHECK_OK(datamunge_nn_dp_sgd_epsilon(.025, 1.5, 100, 1e-6, 400, &normal));
  CHECK_OK(datamunge_nn_dp_sgd_epsilon(.025, 1.5, 200, 1e-6, 400, &more_steps));
  CHECK(normal.order > 1 && normal.epsilon > 0 && more_steps.epsilon > normal.epsilon);
  CHECK_OK(datamunge_nn_rdp_subsampled_gaussian(.025, 1.5, normal.order, &rdp));
  CHECK_NEAR(normal.epsilon, 100 * rdp - log(1e-6) / (double)(normal.order - 1), 1e-15);
  CHECK_OK(datamunge_nn_dp_sgd_epsilon(.5, DBL_MIN, 3, 1e-6, 10, &normal));
  CHECK(isinf(normal.epsilon) && normal.order == 0);
  CHECK_OK(datamunge_nn_dp_sgd_epsilon(.5, DBL_MIN, 0, 1e-6, 10, &normal));
  CHECK_NEAR(normal.epsilon, -log(1e-6) / 9, 1e-15);
  CHECK(normal.order == 10);
}

int main(void) {
  check_norms(1);
  check_norms(3);
  check_norms(7);
  check_geometry();
  check_clipping();
  check_accountant();
  return check_finish();
}
