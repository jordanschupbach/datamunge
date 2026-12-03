/* C tests for datamunge/filter/particle_filter.h. */
#include <datamunge/filter/particle_filter.h>

#include "../check.h"
#include "nonlinear_test_util.h"

int main(void) {
  test_fn f = {1.0, 0, 0, -1}, h = {1.0, 0, 0, -1};
  const double Q = 0.01, x0 = 0.0, P0 = 1.0, R = 0.5;
  datamunge_filter_ParticleFilter k, c;
  double mean = 0, var = 0;
  CHECK_OK(datamunge_filter_ParticleFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 1, 1, &R, 1, 1, &x0, 1, &P0, 1, 1,
                                                4000, 7, &k));
  CHECK(k.count == 4000 && k.weights[0] == 1.0 / 4000 && k.weighted_weights == NULL);
  CHECK(datamunge_filter_ParticleFilter_effective_sample_size(&k) == 4000.0);
  CHECK_OK(datamunge_filter_ParticleFilter_state(&k, &mean));
  CHECK_OK(datamunge_filter_ParticleFilter_covariance(&k, &var));
  CHECK_NEAR(mean, 0.0, 0.1);
  CHECK_NEAR(var, 1.0, 0.1);
  CHECK_OK(datamunge_filter_ParticleFilter_predict(&k));
  {
    const double z = 2.0;
    double wsum = 0;
    CHECK_OK(datamunge_filter_ParticleFilter_update(&k, &z, 1));
    for (size_t i = 0; i < k.count; ++i) wsum += k.weighted_weights[i];
    CHECK_NEAR(wsum, 1.0, 1e-9);
    CHECK(datamunge_filter_ParticleFilter_effective_sample_size(&k) < 4000.0);
    CHECK(k.weights[5] == 1.0 / 4000);
    CHECK_OK(datamunge_filter_ParticleFilter_state(&k, &mean));
    CHECK_NEAR(mean, 2.0 * 1.01 / 1.51, 0.1);
  }
  CHECK_OK(datamunge_filter_ParticleFilter_clone(&k, &c));
  CHECK(c.weighted_weights != NULL && c.weighted_weights[3] == k.weighted_weights[3]);
  {
    const double z2[2] = {1, 2};
    CHECK_STATUS(datamunge_filter_ParticleFilter_update(&k, z2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParticleFilter::update: z size must match h(x)'s output size");
    h.out_size = 2; /* now R (1 x 1) does not fit the residual */
    CHECK_STATUS(datamunge_filter_ParticleFilter_update(&k, z2, 2), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "DenseMatrix::operator*: cols != rhs.rows");
  }
  {
    const double z = 1.0;
    CHECK_STATUS(datamunge_filter_ParticleFilter_update(&k, &z, 1), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "ParticleFilter::update: z size must match h(x)'s output size");
  }
  h.fail_at = h.calls + 1;
  {
    const double z = 1.0;
    CHECK_STATUS(datamunge_filter_ParticleFilter_update(&c, &z, 1), DATAMUNGE_DOMAIN_ERROR);
  }
  datamunge_filter_ParticleFilter_free(&c);
  datamunge_filter_ParticleFilter_free(&k);
  CHECK_STATUS(datamunge_filter_ParticleFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 1, 1, &R, 1, 1, &x0, 1, &P0, 1,
                                                    1, 1, 7, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ParticleFilter: num_particles must be at least 2");
  CHECK_STATUS(datamunge_filter_ParticleFilter_init(test_fn_vf(&f), test_fn_vf(&h), &Q, 2, 1, &R, 1, 1, &x0, 1, &P0, 1,
                                                    1, 3, 7, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ParticleFilter: Q must be n x n where n = x0.size()");
  return check_finish();
}
