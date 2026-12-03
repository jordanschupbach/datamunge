/* C tests for datamunge/algorithms/stone_sip.h */
#include <datamunge/algorithms/stone_sip.h>

#include "../check.h"

static datamunge_algorithms_StoneGridView view_of(const datamunge_algorithms_StoneGrid* g) {
  datamunge_algorithms_StoneGridView v;
  v.nx = g->nx;
  v.ny = g->ny;
  v.Ap = g->Ap; v.Ap_size = g->n;
  v.Aw = g->Aw; v.Aw_size = g->n;
  v.Ae = g->Ae; v.Ae_size = g->n;
  v.As = g->As; v.As_size = g->n;
  v.An = g->An; v.An_size = g->n;
  v.b = g->b;   v.b_size = g->n;
  return v;
}

int main(void) {
  datamunge_algorithms_StoneGrid g;
  CHECK_OK(datamunge_algorithms_stone_poisson_example(8, 6, 1, &g));
  CHECK(g.n == 48 && g.Ap[0] == 4 && g.Aw[0] == 0 && g.Aw[1] == -1 && g.An[47] == 0);
  {
    size_t p, ok = 1;
    for (p = 0; p < g.n; ++p) ok &= g.known[p] >= -1 && g.known[p] < 1;
    CHECK(ok);
  }
  datamunge_algorithms_StoneGridView v = view_of(&g);
  datamunge_algorithms_StoneRun r;
  CHECK_OK(datamunge_algorithms_stone_sip_run(&v, NULL, &r));
  CHECK(r.converged && r.residual <= 1e-10 && r.iterations > 0);
  {
    size_t p;
    double err = 0;
    for (p = 0; p < g.n; ++p) err = fmax(err, fabs(r.x[p] - g.known[p]));
    CHECK(err < 1e-9);
  }
  CHECK(r.factorized_cells == 48 && r.correction_assignments == 48 * (size_t)r.iterations);
  CHECK(r.triangular_cells == 96 * (size_t)r.iterations);
  CHECK(r.factors == NULL && r.history == NULL);
  datamunge_algorithms_StoneRun_free(&r);

  datamunge_algorithms_StoneOptions o = datamunge_algorithms_StoneOptions_default();
  CHECK(o.alpha == .92 && o.max_iterations == 2000);
  o.max_iterations = 3;
  CHECK_OK(datamunge_algorithms_stone_sip_trace(&v, &o, &r));
  CHECK(r.iterations == 3 && r.history_count == 4 && r.factor_count == 48);
  CHECK(r.history[0].iteration == 0 && r.history[0].residual == r.initial_residual && r.history[0].x[5] == 0);
  CHECK(r.history[3].residual == r.residual && r.history[3].x[7] == r.x[7]);
  CHECK(r.factors[0].west_denominator == 1 && r.factors[0].first_fill == 0);
  datamunge_algorithms_StoneRun_free(&r);
  datamunge_algorithms_StoneRun_free(NULL);

  o.max_history_values = 10;
  CHECK_STATUS(datamunge_algorithms_stone_sip_trace(&v, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SIP: history");
  o = datamunge_algorithms_StoneOptions_default();
  o.max_grid_visits = 100;
  CHECK_STATUS(datamunge_algorithms_stone_sip_run(&v, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SIP: actual grid visits");
  o = datamunge_algorithms_StoneOptions_default();
  o.alpha = 1;
  CHECK_STATUS(datamunge_algorithms_stone_sip_run(&v, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIP: controls");
  v.b_size = 3;
  CHECK_STATUS(datamunge_algorithms_stone_sip_run(&v, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIP: complete vectors");
  v.b_size = g.n;
  g.Aw[0] = 1;
  CHECK_STATUS(datamunge_algorithms_stone_sip_run(&v, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIP: boundary coefficients");
  g.Aw[0] = 0;
  g.Ap[0] = 0;
  CHECK_STATUS(datamunge_algorithms_stone_sip_run(&v, NULL, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "SIP: zero incomplete pivot");
  datamunge_algorithms_StoneGrid_free(&g);
  CHECK(g.Ap == NULL);
  CHECK_STATUS(datamunge_algorithms_stone_poisson_example(0, 3, 1, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SIP: fixture dimensions");
  CHECK_STATUS(datamunge_algorithms_stone_poisson_example(2000, 600, 1, &g), DATAMUNGE_LENGTH_ERROR);

  /* 0 x 0 grid: empty system, residual 0, converged immediately. */
  datamunge_algorithms_StoneGridView e;
  memset(&e, 0, sizeof e);
  CHECK_OK(datamunge_algorithms_stone_sip_run(&e, NULL, &r));
  CHECK(r.converged && r.residual == 0 && r.iterations == 0);
  datamunge_algorithms_StoneRun_free(&r);
  return check_finish();
}
