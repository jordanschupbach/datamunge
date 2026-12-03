/* C tests for the private src/datamunge/stats/likelihood_bfgs.h. */
#include "../../../src/datamunge/stats/likelihood_bfgs.h"

#include "../check.h"

#include <math.h>

/* Concave quadratic -sum a_j (p_j - c_j)^2. */
typedef struct {
  long double a[3], c[3];
  int evaluations, accepted, fail_at;
} Quad;

static datamunge_status quad_eval(void* user, const long double* p, size_t d, int slot, long double* value,
                                  long double* score, int* has_score) {
  Quad* q = (Quad*)user;
  (void)slot;
  if (q->evaluations++ == q->fail_at) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "objective failed");
  *value = 0;
  for (size_t j = 0; j < d; ++j) {
    const long double z = p[j] - q->c[j];
    *value -= q->a[j] * z * z;
    score[j] = -2 * q->a[j] * z;
  }
  *has_score = d > 0;
  return DATAMUNGE_OK;
}

static datamunge_status quad_accept(void* user) {
  ++((Quad*)user)->accepted;
  return DATAMUNGE_OK;
}

int main(void) {
  const long double x[] = {1, -3, 2};
  CHECK(datamunge_stats_likelihood_score_norm(x, 3) == 3.0L);
  CHECK(datamunge_stats_likelihood_score_norm(x, 0) == 0.0L);

  Quad q = {{1, 2, 0.5}, {1, -2, 3}, 0, 0, -1};
  datamunge_stats_LikelihoodObjective obj = {quad_eval, quad_accept, &q};
  long double p[3] = {0, 0, 0};
  datamunge_stats_LikelihoodStatus st = DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE;
  CHECK_OK(datamunge_stats_maximize_likelihood(p, 3, 200, 1e-10L, &obj, &st));
  CHECK(st == DATAMUNGE_STATS_LIKELIHOOD_CONVERGED);
  CHECK_NEAR((double)p[0], 1.0, 1e-9);
  CHECK_NEAR((double)p[1], -2.0, 1e-9);
  CHECK_NEAR((double)p[2], 3.0, 1e-9);
  CHECK(q.accepted > 0);
  /* Iteration limit 0: stops at the start unless already converged. */
  long double p0[3] = {0, 0, 0};
  q.evaluations = 0;
  CHECK_OK(datamunge_stats_maximize_likelihood(p0, 3, 0, 1e-10L, &obj, &st));
  CHECK(st == DATAMUNGE_STATS_LIKELIHOOD_ITERATION_LIMIT && q.evaluations == 1 && p0[0] == 0);
  /* d = 0: empty score, numerical failure after one evaluation. */
  CHECK_OK(datamunge_stats_maximize_likelihood(NULL, 0, 10, 1e-10L, &obj, &st));
  CHECK(st == DATAMUNGE_STATS_LIKELIHOOD_NUMERICAL_FAILURE);
  /* A failing callback stops the search with its status. */
  long double p1[3] = {0, 0, 0};
  q.evaluations = 0;
  q.fail_at = 2;
  CHECK_STATUS(datamunge_stats_maximize_likelihood(p1, 3, 50, 1e-10L, &obj, &st), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "objective failed");

  /* BFGS update satisfies the secant condition H y = s for y = old_score - score. */
  long double m[4] = {1, 0, 0, 1};
  const long double ob[] = {0, 0}, b[] = {1, 0.5}, os[] = {2, 1}, s[] = {0, 0};
  CHECK_OK(datamunge_stats_update_likelihood_metric(m, 2, 2, ob, b, os, s, 2));
  const long double y0 = 2, y1 = 1;
  CHECK_NEAR((double)(m[0] * y0 + m[1] * y1), 1.0, 1e-15);
  CHECK_NEAR((double)(m[2] * y0 + m[3] * y1), 0.5, 1e-15);
  CHECK(m[1] == m[2]);
  /* Nonpositive curvature: unchanged. */
  long double n[4] = {1, 0, 0, 1};
  const long double bneg[] = {-1, 0};
  CHECK_OK(datamunge_stats_update_likelihood_metric(n, 2, 2, ob, bneg, os, s, 2));
  CHECK(n[0] == 1 && n[1] == 0 && n[2] == 0 && n[3] == 1);
  CHECK_STATUS(datamunge_stats_update_likelihood_metric(n, 1, 1, ob, b, os, s, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DenseMatrix::operator*(vector): x.size() != cols");
  return check_finish();
}
