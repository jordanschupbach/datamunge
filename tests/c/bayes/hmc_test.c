/** @file hmc_test.c
 *  @brief The C HMC API: Gaussian sampling moments, reproducibility, proposals, the closed-form
 *         acceptance and errors. */
#include <datamunge/bayes/hmc.h>
#include <math.h>

#include "../check.h"

typedef struct Normal {
  double mu, prec, g[4];
} Normal;

static datamunge_status evaluate(void* self, const double* x, size_t n, double* value) {
  const Normal* s = (const Normal*)self;
  double v = 0;
  for (size_t i = 0; i < n; ++i) v -= 0.5 * s->prec * (x[i] - s->mu) * (x[i] - s->mu);
  *value = v;
  return DATAMUNGE_OK;
}
static datamunge_status gradient(void* self, const double* x, size_t n, const double** out, size_t* size) {
  Normal* s = (Normal*)self;
  for (size_t i = 0; i < n; ++i) s->g[i] = -s->prec * (x[i] - s->mu);
  *out = s->g;
  *size = n;
  return DATAMUNGE_OK;
}

int main(void) {
  Normal s = {2.0, 4.0, {0}};
  const datamunge_optim_DifferentiableFunction f = {&s, evaluate, gradient};
  datamunge_bayes_HMCOptions o = datamunge_bayes_HMCOptions_default();
  CHECK(o.num_samples == 1000 && o.num_warmup == 1000 && o.num_leapfrog_steps == 10 && o.seed == 42);
  o.num_samples = 4000;
  o.num_warmup = 500;
  const double x0[2] = {0, 0};
  datamunge_bayes_HMCResult r;
  CHECK_OK(datamunge_bayes_hmc_sample(&o, &f, x0, 2, &r));
  CHECK(r.sample_count == 4000 && r.dim == 2);
  double mean = 0, sq = 0;
  for (size_t i = 0; i < r.sample_count; ++i) {
    mean += r.samples[2 * i];
    sq += r.samples[2 * i] * r.samples[2 * i];
  }
  mean /= 4000;
  sq = sq / 4000 - mean * mean;
  CHECK_NEAR(mean, 2.0, 0.05);
  CHECK_NEAR(sq, 0.25, 0.04);
  CHECK(r.accept_rate > 0.5 && r.accept_rate <= 1.0 && r.final_step_size > 0);
  datamunge_bayes_HMCResult r2;
  CHECK_OK(datamunge_bayes_hmc_sample(&o, &f, x0, 2, &r2));
  CHECK(r2.samples[7] == r.samples[7] && r2.accept_rate == r.accept_rate);
  datamunge_bayes_HMCResult_free(&r);
  datamunge_bayes_HMCResult_free(&r2);
  CHECK(r.samples == NULL);

  /* Proposals conserve energy to O(h^2) and are reversible. */
  const double q[1] = {1.0}, p[1] = {0.5};
  double q1[1], p1[1], dh = 1;
  CHECK_OK(datamunge_bayes_hmc_proposal(&f, q, 1, p, 1, 0.01, 50, q1, p1, &dh));
  CHECK(fabs(dh) < 1e-3);
  double q2[1], p2[1], back[1] = {-p1[0]};
  CHECK_OK(datamunge_bayes_hmc_proposal(&f, q1, 1, back, 1, 0.01, 50, q2, p2, &dh));
  CHECK_NEAR(q2[0], 1.0, 1e-12);
  CHECK_NEAR(-p2[0], 0.5, 1e-12);
  CHECK_STATUS(datamunge_bayes_hmc_proposal(&f, q, 1, p, 1, 0.0, 5, q1, p1, &dh), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "HMC proposal requires finite position, momentum and step size");
  CHECK_STATUS(datamunge_bayes_hmc_proposal(&f, q, 0, p, 0, 0.1, 5, q1, p1, &dh), DATAMUNGE_INVALID_ARGUMENT);

  /* Small steps accept almost always; the instability limit h >= 2 sd gives near zero. */
  double a = 0;
  CHECK_OK(datamunge_bayes_leapfrog_gaussian_acceptance(0.01, 10, 1.0, 4096, &a));
  CHECK(a > 0.9999 && a <= 1.0);
  CHECK_OK(datamunge_bayes_leapfrog_gaussian_acceptance(2.5, 40, 1.0, 4096, &a));
  CHECK(a < 0.05);
  CHECK_STATUS(datamunge_bayes_leapfrog_gaussian_acceptance(0.1, 10, 1.0, 7, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "leapfrog_gaussian_acceptance: arguments must be positive (angles >= 8)");
  datamunge_bayes_HMCResult_free(NULL);
  return check_finish();
}
