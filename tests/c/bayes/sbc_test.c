/** @file sbc_test.c
 *  @brief C tests for simulation-based calibration. */
#include <datamunge/bayes/sbc.h>
#include <math.h>
#include "../check.h"

/* Conjugate normal model: theta ~ N(0, 1), y | theta ~ N(theta, 1), posterior N(y / 2, 1 / 2). */
typedef struct Model {
  double theta, y;
  double draws[9];
  const double* rows[9];
  size_t sizes[9];
  int fail_every, calls;
} Model;

static datamunge_status prior(datamunge_random_Source* rng, void* user, const double** theta, size_t* dim) {
  Model* m = (Model*)user;
  DATAMUNGE_TRY(datamunge_random_normal(rng, &m->theta));
  *theta = &m->theta;
  *dim = 1;
  return DATAMUNGE_OK;
}

static datamunge_status simulate(const double* theta, size_t dim, datamunge_random_Source* rng, void* user,
                                 const double** data, size_t* size) {
  Model* m = (Model*)user;
  (void)dim;
  double e;
  DATAMUNGE_TRY(datamunge_random_normal(rng, &e));
  m->y = theta[0] + e;
  *data = &m->y;
  *size = 1;
  return DATAMUNGE_OK;
}

static datamunge_status fit(const double* data, size_t size, datamunge_random_Source* rng, void* user,
                            const double* const** rows, const size_t** row_sizes, size_t* count, bool* failed) {
  Model* m = (Model*)user;
  (void)size;
  if (m->fail_every && ++m->calls % m->fail_every == 0) {
    *failed = true;
    return DATAMUNGE_OK;
  }
  for (int k = 0; k < 9; ++k) {
    double e;
    DATAMUNGE_TRY(datamunge_random_normal(rng, &e));
    m->draws[k] = data[0] / 2 + e * sqrt(0.5);
    m->rows[k] = &m->draws[k];
    m->sizes[k] = 1;
  }
  *rows = m->rows;
  *row_sizes = m->sizes;
  *count = 9;
  return DATAMUNGE_OK;
}

int main(void) {
  Model m = {0};
  datamunge_bayes_SbcOptions o = datamunge_bayes_SbcOptions_default();
  CHECK(o.replications == 1000 && o.bins == 20 && o.ecdf_simulations == 2000 && o.seed == 1);
  o.replications = 400;
  o.ecdf_simulations = 300;
  datamunge_bayes_SbcResult r;
  CHECK_OK(datamunge_bayes_simulation_based_calibration(prior, simulate, fit, &m, &o, &r));
  CHECK(r.parameter_count == 1 && r.posterior_draws == 9 && r.failures == 0);
  CHECK(r.parameters[0].rank_count == 400 && r.parameters[0].bins == 10);
  size_t total = 0;
  for (size_t b = 0; b < r.parameters[0].bins; ++b) total += r.parameters[0].histogram[b];
  CHECK(total == 400);
  CHECK(r.parameters[0].chi_squared_p_value > 0.001);
  CHECK(fabs(r.parameters[0].mean_rank_fraction - 0.5) < 0.06);
  CHECK(r.parameters[0].ecdf_p_value > 0.001 && r.parameters[0].ecdf_p_value <= 1);
  datamunge_bayes_SbcResult_free(&r);
  CHECK(r.parameters == NULL);

  m.fail_every = 4;
  m.calls = 0;
  o.replications = 40;
  CHECK_OK(datamunge_bayes_simulation_based_calibration(prior, simulate, fit, &m, &o, &r));
  CHECK(r.failures == 10 && r.parameters[0].rank_count == 30);
  datamunge_bayes_SbcResult_free(&r);
  m.fail_every = 1;
  CHECK_STATUS(datamunge_bayes_simulation_based_calibration(prior, simulate, fit, &m, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "simulation_based_calibration: too few successful fits");
  o.bins = 1;
  CHECK_STATUS(datamunge_bayes_simulation_based_calibration(prior, simulate, fit, &m, &o, &r), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_bayes_EcdfBand band;
  CHECK_OK(datamunge_bayes_uniform_ecdf_band(50, 0, 0.05, 200, 7, &band));
  CHECK(band.count == 50 && band.z[0] == 1.0 / 51);
  CHECK(band.gamma > 0 && band.gamma < 0.05);
  CHECK(band.lower[25] < 0 && band.upper[25] > 0);
  datamunge_bayes_EcdfBand_free(&band);
  datamunge_bayes_EcdfBand_free(NULL);
  CHECK_STATUS(datamunge_bayes_uniform_ecdf_band(0, 0, 0.05, 200, 7, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_uniform_ecdf_band(5, 0, 0.05, 9, 7, &band), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "uniform_ecdf_band: need at least 10 simulations");
  return check_finish();
}
