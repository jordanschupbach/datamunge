/** @file nuts_test.c
 *  @brief The C NUTS API: Gaussian moments, diagnostics shapes, reproducibility, chains and
 *         errors. */
#include <datamunge/bayes/nuts.h>
#include <math.h>

#include "../check.h"

typedef struct Normal {
  double mu, prec, g[4];
  int fail_after, calls;
} Normal;

static datamunge_status evaluate(void* self, const double* x, size_t n, double* value) {
  Normal* s = (Normal*)self;
  if (s->fail_after && ++s->calls > s->fail_after) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "density failed");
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
  Normal s = {-1.0, 1.0, {0}, 0, 0};
  const datamunge_optim_DifferentiableFunction f = {&s, evaluate, gradient};
  datamunge_bayes_NUTSOptions o = datamunge_bayes_NUTSOptions_default();
  CHECK(o.max_tree_depth == 10 && o.max_delta_error == 1000.0 && o.seed == 42);
  o.num_samples = 3000;
  o.num_warmup = 500;
  const double x0[2] = {3, 3};
  datamunge_bayes_NUTSResult r;
  CHECK_OK(datamunge_bayes_nuts_sample(&o, &f, x0, 2, &r));
  CHECK(r.sample_count == 3000 && r.warmup_count == 500 && r.dim == 2);
  double mean = 0, sq = 0;
  for (size_t i = 0; i < r.sample_count; ++i) {
    mean += r.samples[2 * i + 1];
    sq += r.samples[2 * i + 1] * r.samples[2 * i + 1];
  }
  mean /= 3000;
  sq = sq / 3000 - mean * mean;
  CHECK_NEAR(mean, -1.0, 0.1);
  CHECK_NEAR(sq, 1.0, 0.15);
  CHECK(r.accept_rate > 0.5 && r.num_divergences == 0 && r.final_step_size > 0);
  for (size_t i = 0; i < r.sample_count; ++i) {
    CHECK(r.tree_depth[i] >= 1 && r.tree_depth[i] <= 10 && r.n_leapfrog[i] >= 1 && r.divergent[i] == 0);
    if (r.n_leapfrog[i] > (1 << r.tree_depth[i]) - 1) CHECK(0);
  }
  CHECK(r.warmup_step_size[0] == 0.1);

  /* Chains: chain 0 reproduces the single run; chain 1 differs. */
  datamunge_bayes_NUTSResult c[2];
  CHECK_OK(datamunge_bayes_nuts_sample_chains(&o, &f, x0, 2, 2, c));
  CHECK(c[0].samples[100] == r.samples[100] && c[0].energy[5] == r.energy[5]);
  CHECK(c[1].samples[100] != r.samples[100]);
  datamunge_bayes_NUTSResult_free(&c[0]);
  datamunge_bayes_NUTSResult_free(&c[1]);
  datamunge_bayes_NUTSResult_free(&r);
  CHECK(r.samples == NULL);
  CHECK_STATUS(datamunge_bayes_nuts_sample_chains(&o, &f, x0, 2, 0, c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NUTS::sample_chains: num_chains must be at least 1");

  /* A failing density aborts and releases everything. */
  s.fail_after = 200;
  CHECK_STATUS(datamunge_bayes_nuts_sample(&o, &f, x0, 2, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "density failed");
  CHECK(r.samples == NULL);
  datamunge_bayes_NUTSResult_free(NULL);
  return check_finish();
}
