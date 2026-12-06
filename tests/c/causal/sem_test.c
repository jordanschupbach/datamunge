/** @file sem_test.c
 *  @brief Fits a native SEM and checks interventions, seed draws and counterfactuals. */
#include <datamunge/causal/sem.h>

#include "../check.h"

#include <math.h>

/** @brief Counts disturbance requests and supplies a fixed standard-normal value. */
static datamunge_status zero_normal(void* data, double* out) {
  size_t* count = data;
  ++*count;
  *out = 0;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_causal_DagEdge edges[] = {{0, 1}, {1, 2}, {0, 2}};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(3, edges, 3, &graph));
  if (!graph) return check_finish();
  double observations[24];
  for (size_t i = 0; i < 8; ++i) {
    const double x = i & 1 ? 1 : -1, e = i & 2 ? 1 : -1, f = i & 4 ? 1 : -1;
    observations[3 * i] = x;
    observations[3 * i + 1] = 2 * x + e;
    observations[3 * i + 2] = 3 * x + 4 * observations[3 * i + 1] + f;
  }
  double b[9], a[3], variance[3];
  const datamunge_mat_f64 b_out = datamunge_mat_f64_of(b, 3, 3);
  const datamunge_vec_f64 a_out = datamunge_vec_f64_of(a, 3), var_out = datamunge_vec_f64_of(variance, 3);
  CHECK_STATUS(datamunge_causal_fit_linear_sem(graph, datamunge_cmat_f64_of(observations, 1, 3),
      b_out, a_out, var_out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SEM equations require residual degrees of freedom");
  CHECK_OK(datamunge_causal_fit_linear_sem(graph, datamunge_cmat_f64_of(observations, 8, 3),
      b_out, a_out, var_out));
  CHECK_NEAR(b[3], 2.0, 1e-12);
  CHECK_NEAR(b[6], 3.0, 1e-12);
  CHECK_NEAR(b[7], 4.0, 1e-12);
  CHECK(b[1] == 0 && b[2] == 0);
  CHECK_NEAR(variance[2], 1.0, 1e-12);
  const datamunge_causal_LinearSEM model = {graph, datamunge_cmat_f64_of(b, 3, 3),
      datamunge_cvec_f64_of(a, 3), datamunge_cvec_f64_of(variance, 3)};

  double result;
  CHECK_OK(datamunge_causal_LinearSEM_total_effect(&model, 0, 2, &result));
  CHECK_NEAR(result, 11.0, 1e-12);
  CHECK_STATUS(datamunge_causal_LinearSEM_total_effect(&model, 2, 2, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SEM effect requires two distinct valid nodes");

  double mean[3], cov[9];
  const datamunge_vec_f64 mean_out = datamunge_vec_f64_of(mean, 3);
  const datamunge_mat_f64 cov_out = datamunge_mat_f64_of(cov, 3, 3);
  CHECK_OK(datamunge_causal_LinearSEM_moments(&model, NULL, 0, mean_out, cov_out));
  CHECK_NEAR(cov[2], 11.0, 1e-12);
  CHECK_NEAR(cov[8], 138.0, 1e-12);
  const datamunge_causal_SEMIntervention fixed[] = {{0, 2.0}};
  CHECK_OK(datamunge_causal_LinearSEM_moments(&model, fixed, 1, mean_out, cov_out));
  CHECK_NEAR(mean[2], 22.0, 1e-12);
  CHECK_NEAR(cov[8], 17.0, 1e-12);
  CHECK(cov[0] == 0 && cov[1] == 0 && cov[2] == 0);
  CHECK_STATUS(datamunge_causal_LinearSEM_moments(&model, (const datamunge_causal_SEMIntervention[]){{0, 0}, {0, 1}}, 2,
      mean_out, cov_out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SEM interventions must specify distinct nodes and finite values");

  double changed[3];
  CHECK_OK(datamunge_causal_LinearSEM_counterfactual(&model, datamunge_cvec_f64_of(observations, 3),
      fixed, 1, datamunge_vec_f64_of(changed, 3)));
  CHECK(changed[0] == 2);
  CHECK_NEAR(changed[1], 3.0, 1e-12);
  CHECK_NEAR(changed[2], 17.0, 1e-12);
  const double bad[] = {0, 0, INFINITY};
  CHECK_STATUS(datamunge_causal_LinearSEM_counterfactual(&model, datamunge_cvec_f64_of(bad, 3),
      fixed, 1, datamunge_vec_f64_of(changed, 3)), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SEM observation must be finite");

  double draws[6], same[6];
  CHECK_OK(datamunge_causal_LinearSEM_sample(&model, 52, fixed, 1, datamunge_mat_f64_of(draws, 2, 3)));
  const datamunge_mat_f64 strided = {same, 2, 3, 1, 2};
  CHECK_OK(datamunge_causal_LinearSEM_sample(&model, 52, fixed, 1, strided));
  for (size_t r = 0; r < 2; ++r)
    for (size_t v = 0; v < 3; ++v)
      CHECK(draws[3 * r + v] == same[r + 2 * v]);
  CHECK(draws[0] == 2 && draws[3] == 2);
  CHECK(draws[1] != draws[4]);
  size_t count = 0;
  CHECK_OK(datamunge_causal_LinearSEM_sample_from(&model, zero_normal, &count, fixed, 1,
      datamunge_mat_f64_of(draws, 2, 3)));
  CHECK(count == 4);
  CHECK_NEAR(draws[2], 22.0, 1e-12);

  /* The seeded sampler emits the legacy GNU C++ stream in topological order. */
  const double zero_slopes[9] = {0}, zero_intercepts[3] = {0}, unit_variances[] = {1, 1, 1};
  const datamunge_causal_LinearSEM standard = {graph, datamunge_cmat_f64_of(zero_slopes, 3, 3),
      datamunge_cvec_f64_of(zero_intercepts, 3), datamunge_cvec_f64_of(unit_variances, 3)};
  CHECK_OK(datamunge_causal_LinearSEM_sample(&standard, 52, fixed, 1, datamunge_mat_f64_of(draws, 2, 3)));
  CHECK_NEAR(draws[1], 0x1.eefe88b9434e6p-3, 1e-14);
  CHECK_NEAR(draws[2], -0x1.6dcd620177309p-2, 1e-14);
  CHECK_NEAR(draws[4], -0x1.1b0544ae10986p-2, 1e-14);
  CHECK_NEAR(draws[5], -0x1.ec1056c90dd0dp+0, 1e-14);
  datamunge_causal_DAG_free(graph);
  return check_finish();
}
