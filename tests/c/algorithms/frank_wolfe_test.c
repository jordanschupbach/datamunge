/** @file frank_wolfe_test.c
 *  @brief C tests for datamunge/algorithms/frank_wolfe.h. */
#include <datamunge/algorithms/frank_wolfe.h>
#include <math.h>

#include "../check.h"

/* f(x) = |x - c|^2 / 2 over the simplex, c = (0.2, 0.3, 0.5) lies inside it. */
static const double C3[3] = {0.2, 0.3, 0.5};

static datamunge_status f_quad(void* ctx, const double* x, size_t n, double* out) {
  (void)ctx;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += 0.5 * (x[i] - C3[i]) * (x[i] - C3[i]);
  *out = s;
  return DATAMUNGE_OK;
}

static datamunge_status g_quad(void* ctx, const double* x, size_t n, double* out) {
  int* calls = (int*)ctx;
  ++*calls;
  for (size_t i = 0; i < n; ++i) out[i] = x[i] - C3[i];
  return DATAMUNGE_OK;
}

static datamunge_status lmo_simplex(void* ctx, const double* g, size_t n, double* out) {
  (void)ctx;
  datamunge_algorithms_simplex_lmo(g, n, out);
  return DATAMUNGE_OK;
}

static datamunge_status f_fail(void* ctx, const double* x, size_t n, double* out) {
  (void)ctx;
  (void)x;
  (void)n;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "objective failed");
}

int main(void) {
  const double atoms[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  const double weights[3] = {1.0 / 3, 1.0 / 3, 1.0 / 3};
  int calls = 0;
  datamunge_algorithms_FrankWolfeOptions o = datamunge_algorithms_frank_wolfe_default_options();
  CHECK(o.max_iter == 1000 && o.line_search_iters == 60 && !o.record_path);
  datamunge_algorithms_FrankWolfeResult r;
  o.max_iter = 20;
  o.tolerance = -INFINITY;
  o.record_path = true;
  CHECK_OK(datamunge_algorithms_frank_wolfe(f_quad, g_quad, lmo_simplex, &calls, atoms + 0, 1, 3, weights, 1, &o, &r));
  /* Started at a vertex: weights must stay convex and the gap trace has K + 1 entries. */
  CHECK(r.iterations == 20 && r.record_count == 21 && r.path_count == 21 && calls == 21);
  double wsum = 0;
  for (size_t a = 0; a < r.atom_count; ++a) wsum += r.weights[a];
  CHECK(fabs(wsum - 1) < 1e-12 && r.moves[0] == DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_FORWARD);
  CHECK(r.objective[20] < r.objective[0]);
  datamunge_algorithms_FrankWolfeResult_free(&r);

  /* Away steps with line search converge to the interior optimum. */
  o = datamunge_algorithms_frank_wolfe_default_options();
  o.variant = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_AWAY_STEP;
  o.step = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_LINE_SEARCH;
  o.tolerance = 1e-10;
  CHECK_OK(datamunge_algorithms_frank_wolfe(f_quad, g_quad, lmo_simplex, &calls, atoms, 3, 3, weights, 3, &o, &r));
  CHECK(r.converged && fabs(r.x[0] - 0.2) < 1e-6 && fabs(r.x[2] - 0.5) < 1e-6);
  datamunge_algorithms_FrankWolfeResult_free(&r);

  o.step = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_STANDARD;
  CHECK_STATUS(datamunge_algorithms_frank_wolfe(f_quad, g_quad, lmo_simplex, &calls, atoms, 3, 3, weights, 3, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  o.step = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_SHORT_STEP;
  CHECK_STATUS(datamunge_algorithms_frank_wolfe(f_quad, g_quad, lmo_simplex, &calls, atoms, 3, 3, weights, 3, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "frank_wolfe: ShortStep needs a positive lipschitz constant");
  CHECK_STATUS(datamunge_algorithms_frank_wolfe(f_quad, g_quad, lmo_simplex, &calls, atoms, 3, 3, weights, 2, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_algorithms_frank_wolfe_default_options();
  CHECK_STATUS(datamunge_algorithms_frank_wolfe(f_fail, g_quad, lmo_simplex, &calls, atoms, 3, 3, weights, 3, &o, &r),
               DATAMUNGE_DOMAIN_ERROR);

  const double g[3] = {0.5, -2, 1};
  double s[3];
  datamunge_algorithms_l1_ball_lmo(g, 3, 2, s);
  CHECK(s[0] == 0 && s[1] == 2 && s[2] == 0);
  datamunge_algorithms_simplex_lmo(g, 3, s);
  CHECK(s[1] == 1 && s[0] == 0);
  const double v0[3] = {1, 1, 1}, v1[3] = {0, 1, 0};
  const double* vs[2] = {v0, v1};
  size_t best = 9;
  CHECK_OK(datamunge_algorithms_vertex_lmo(g, 3, vs, 2, &best));
  CHECK(best == 1);
  CHECK_STATUS(datamunge_algorithms_vertex_lmo(g, 3, vs, 0, &best), DATAMUNGE_INVALID_ARGUMENT);

  /* Two well separated clusters: NPMLE and EM put the weight near -2 and 2. */
  const double data[8] = {-2.1, -1.9, -2.0, -2.05, 2.0, 1.95, 2.1, 2.02};
  const double grid[5] = {-2, -1, 0, 1, 2};
  datamunge_algorithms_MixingWeightsFit fit;
  o = datamunge_algorithms_frank_wolfe_default_options();
  o.variant = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_PAIRWISE;
  o.step = DATAMUNGE_ALGORITHMS_FRANK_WOLFE_SHORT_STEP;
  o.lipschitz = 50;
  o.tolerance = 1e-9;
  CHECK_OK(datamunge_algorithms_gaussian_location_npmle(data, 8, grid, 5, 0.3, &o, &fit));
  CHECK(fit.converged && fit.weights[0] + fit.weights[4] > 0.99 && fit.support[0] == 5 && fit.support[fit.record_count - 1] == 2 &&
        fit.record_count == (size_t)fit.iterations + 1);
  const double ll = fit.log_likelihood;
  datamunge_algorithms_MixingWeightsFit_free(&fit);
  CHECK_OK(datamunge_algorithms_gaussian_location_em(data, 8, grid, 5, 0.3, 500, 1e-9, &fit));
  CHECK(fit.converged && fabs(fit.log_likelihood - ll) < 1e-6 && fit.weights[0] > 0.45);
  datamunge_algorithms_MixingWeightsFit_free(&fit);
  CHECK_STATUS(datamunge_algorithms_gaussian_location_em(data, 8, grid, 5, 0, 5, 0, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gaussian mixing weights: sigma must be positive");
  CHECK_STATUS(datamunge_algorithms_gaussian_location_npmle(data, 0, grid, 5, 1, &o, &fit), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
