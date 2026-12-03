/* C tests for optim/analysis (fixtures, traces and post-run diagnostics). */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/analysis.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

/* Objective sum x_j^2 for trace sampling; fails on x0 > 100. */
static datamunge_status square_eval(void* self, const double* x, size_t n, double* value) {
  double s = 0;
  (void)self;
  if (n && x[0] > 100) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "too far");
  for (size_t j = 0; j < n; ++j) s += x[j] * x[j];
  *value = s;
  return DATAMUNGE_OK;
}

/* Residuals of y = 2x at x = 0, 1, 2 for parameter p (r_i = p*x_i - y_i), optional bad Jacobian. */
typedef struct Line {
  double r[3];
  double j[6];
  size_t cols;
} Line;
static datamunge_status line_res(void* self, const double* p, size_t n, const double** out, size_t* size) {
  Line* l = (Line*)self;
  (void)n;
  for (int i = 0; i < 3; ++i) l->r[i] = p[0] * i - 2.0 * i;
  *out = l->r;
  *size = 3;
  return DATAMUNGE_OK;
}
static datamunge_status line_jac(void* self, const double* p, size_t n, const double** out, size_t* rows,
                                 size_t* cols) {
  Line* l = (Line*)self;
  (void)p;
  (void)n;
  for (int i = 0; i < 6; ++i) l->j[i] = 0;
  for (size_t i = 0; i < 3; ++i) l->j[i * l->cols] = (double)i;
  *out = l->j;
  *rows = 3;
  *cols = l->cols;
  return DATAMUNGE_OK;
}

/* Proximal fixture over an L1 view. */
static datamunge_status l1_eval(void* self, const double* x, size_t n, double* value) {
  return datamunge_optim_L1LeastSquaresObjective_evaluate((const datamunge_optim_L1LeastSquaresObjective*)self, x, n,
                                                          value);
}
static double l1_buf[8];
static datamunge_status l1_grad(void* self, const double* x, size_t n, const double** out, size_t* size) {
  DATAMUNGE_TRY(
      datamunge_optim_L1LeastSquaresObjective_gradient((const datamunge_optim_L1LeastSquaresObjective*)self, x, n, l1_buf));
  *out = l1_buf;
  *size = n;
  return DATAMUNGE_OK;
}
static double l1_pbuf[8];
static datamunge_status l1_prox(void* self, const double* x, size_t n, double step, const double** out,
                                size_t* size) {
  DATAMUNGE_TRY(datamunge_optim_L1LeastSquaresObjective_proximal((const datamunge_optim_L1LeastSquaresObjective*)self,
                                                                 x, n, step, l1_pbuf));
  *out = l1_pbuf;
  *size = n;
  return DATAMUNGE_OK;
}

static void test_helpers(void) {
  const double v[2] = {3, 4};
  CHECK(datamunge_optim_analysis_norm(v, 2) == 5);
  CHECK(datamunge_optim_analysis_half_sse(v, 2) == 12.5);
  CHECK(datamunge_optim_analysis_norm(v, 0) == 0);
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_optim_analysis_check_point(bad, 2, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "optimization fixture: nonfinite coordinates");
  CHECK_STATUS(datamunge_optim_analysis_check_point(v, 2, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "optimization fixture: coordinate shape");
  CHECK_STATUS(datamunge_optim_analysis_check_point(v, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  char buf[32];
  datamunge_optim_analysis_format_compact(1234567.0, buf, sizeof buf);
  CHECK_STR(buf, "1.23457e+06");
  datamunge_optim_analysis_format_compact(0.25, buf, sizeof buf);
  CHECK_STR(buf, "0.25");
}

static void test_trace(void) {
  datamunge_optim_OptimizationTrace* t = NULL;
  CHECK(datamunge_optim_OptimizationTrace_calls(NULL) == 0);
  CHECK_OK(datamunge_optim_OptimizationTrace_create(&t));
  const double a[2] = {1, 2}, b[2] = {3, 0}, c[3] = {1, 1, 1};
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("value"), a, 2, 5, NAN, 0, NAN));
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("term_gradient"), b, 2, NAN, 3, 1, 0));
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("gradient"), b, 2, NAN, 4, 2, NAN));
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("value"), b, 2, 9, NAN, 0, NAN));
  CHECK_STATUS(datamunge_optim_OptimizationTrace_record(t, T("value"), c, 3, 1, NAN, 0, NAN),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trace coordinate dimensions differ");
  CHECK(datamunge_optim_OptimizationTrace_calls(t) == 4);
  CHECK(datamunge_optim_OptimizationTrace_dimension(t) == 2);
  CHECK(datamunge_optim_OptimizationTrace_term_cost(t, 3) == 3);
  CHECK(datamunge_optim_OptimizationTrace_component(t, 1) == 0);
  CHECK(datamunge_optim_OptimizationTrace_point(t, 1)[0] == 3);

  datamunge_optim_TraceTable tab;
  CHECK_OK(datamunge_optim_OptimizationTrace_values(t, &tab));
  CHECK(tab.rows == 2 && tab.dimension == 2);
  CHECK(tab.event[0] == 1 && tab.event[1] == 4);
  CHECK(tab.value[1] == 9);
  CHECK(tab.x[0 * 2 + 1] == 3 && tab.x[1 * 2 + 0] == 2); /* column-major */
  datamunge_optim_TraceTable_free(&tab);
  CHECK(tab.rows == 0 && tab.event == NULL);

  datamunge_optim_ArbitraryFunction sq = {NULL, square_eval};
  CHECK_OK(datamunge_optim_OptimizationTrace_sample(t, sq, T("gradient"), &tab));
  CHECK(tab.rows == 1 && tab.value[0] == 9 && tab.gradient_norm[0] == 4 && tab.term_gradients[0] == 3);
  datamunge_optim_TraceTable_free(&tab);
  CHECK_OK(datamunge_optim_OptimizationTrace_requests(t, &tab));
  CHECK(tab.rows == 4 && isnan(tab.component[0]));
  datamunge_optim_TraceTable_free(&tab);

  datamunge_text* kinds = NULL;
  double* counts = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_optim_OptimizationTrace_counts(t, &kinds, &counts, &n));
  CHECK(n == 4);
  CHECK(kinds[0].size == 8 && memcmp(kinds[0].data, "gradient", 8) == 0 && counts[0] == 1);
  CHECK(kinds[1].size == 13 && counts[1] == 1);
  CHECK(kinds[2].size == 5 && counts[2] == 2);
  CHECK(kinds[3].size == 25 && counts[3] == 3);
  datamunge_free(kinds);
  datamunge_free(counts);

  datamunge_optim_OptimizationTrace* copy = NULL;
  CHECK_OK(datamunge_optim_OptimizationTrace_clone(t, &copy));
  datamunge_optim_OptimizationTrace_free(t);
  CHECK(datamunge_optim_OptimizationTrace_calls(copy) == 4);
  const double far[2] = {200, 0};
  CHECK_OK(datamunge_optim_OptimizationTrace_record(copy, T("value"), far, 2, 1, NAN, 0, NAN));
  CHECK_STATUS(datamunge_optim_OptimizationTrace_sample(copy, sq, T("value"), &tab), DATAMUNGE_RUNTIME_ERROR);
  CHECK(tab.rows == 0);
  datamunge_optim_OptimizationTrace_free(copy);

  CHECK_OK(datamunge_optim_OptimizationTrace_counts(NULL, &kinds, &counts, &n));
  CHECK(n == 1 && counts[0] == 0);
  datamunge_free(kinds);
  datamunge_free(counts);
}

static void test_fixtures(void) {
  /* Quadratic: H = diag(2,8). */
  const double d[2] = {2, 8}, centre[2] = {0, 0}, x[2] = {1, 1};
  double h[4], g[2], v = 0;
  CHECK_OK(datamunge_optim_QuadraticObjective_build(d, 2, centre, 2, 0, 0, h));
  const datamunge_optim_QuadraticObjective q = {2, centre, h};
  CHECK_OK(datamunge_optim_QuadraticObjective_evaluate(&q, x, 2, &v));
  CHECK(v == 5);
  CHECK_OK(datamunge_optim_QuadraticObjective_gradient(&q, x, 2, g));
  CHECK(g[0] == 2 && g[1] == 8);
  const double zero[1] = {0};
  CHECK_STATUS(datamunge_optim_QuadraticObjective_build(zero, 1, zero, 1, 0, 0, h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quadratic curvature must be positive");
  CHECK_STATUS(datamunge_optim_QuadraticObjective_build(d, 2, centre, 2, -1, 0, h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quadratic coupling/angle");
  /* Rotation keeps the trace. */
  CHECK_OK(datamunge_optim_QuadraticObjective_build(d, 2, centre, 2, 1, .3, h));
  CHECK_NEAR(h[0] + h[3], 12, 1e-14);
  CHECK_NEAR(h[1], h[2], 1e-15);

  datamunge_optim_SmoothBenchmark sb;
  CHECK_OK(datamunge_optim_SmoothBenchmark_parse(T("rosenbrock"), &sb));
  const double one[2] = {1, 1}, origin[2] = {0, 0};
  CHECK_OK(datamunge_optim_SmoothBenchmark_evaluate(sb, one, 2, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_optim_SmoothBenchmark_gradient(sb, origin, 2, g));
  CHECK(g[0] == -2 && g[1] == 0);
  CHECK_OK(datamunge_optim_SmoothBenchmark_parse(T("rastrigin"), &sb));
  CHECK_OK(datamunge_optim_SmoothBenchmark_evaluate(sb, origin, 2, &v));
  CHECK(v == 0);
  CHECK_STATUS(datamunge_optim_SmoothBenchmark_parse(T("nope"), &sb), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unknown smooth benchmark");
  CHECK_STATUS(datamunge_optim_SmoothBenchmark_evaluate(DATAMUNGE_OPTIM_SMOOTH_BUMPY, origin, 1, &v),
               DATAMUNGE_INVALID_ARGUMENT);

  /* Equality: target (2,0), sum 1 -> optimum (1.5,-.5), multiplier .5. */
  const double target[2] = {2, 0}, opt[2] = {1.5, -.5};
  const datamunge_optim_EqualityQuadratic eq = {2, target, 1};
  CHECK_OK(datamunge_optim_EqualityQuadratic_validate(&eq));
  CHECK_OK(datamunge_optim_EqualityQuadratic_evaluate(&eq, opt, 2, &v));
  CHECK(v == .25);
  double o[2];
  datamunge_optim_EqualityQuadratic_optimum(&eq, o);
  CHECK(o[0] == 1.5 && o[1] == -.5);
  datamunge_optim_EqualityDiagnostics ed;
  CHECK_OK(datamunge_optim_EqualityQuadratic_diagnostics(&eq, opt, 2, &ed));
  CHECK(ed.feasibility == 0 && ed.stationarity == 0 && ed.distance == 0 && ed.multiplier == .5);
  const datamunge_optim_EqualityQuadratic eqbad = {2, target, INFINITY};
  CHECK_STATUS(datamunge_optim_EqualityQuadratic_validate(&eqbad), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonfinite equality total");

  /* Nonnegative: target (-1,2). */
  const double nt[2] = {-1, 2}, z0[1] = {0};
  const datamunge_optim_NonnegativeQuadratic nq = {2, nt};
  datamunge_optim_NonnegativeQuadratic_optimum(&nq, o);
  CHECK(o[0] == 0 && o[1] == 2);
  datamunge_optim_NonnegativeDiagnostics nd;
  CHECK_OK(datamunge_optim_NonnegativeQuadratic_diagnostics(&nq, o, 2, &nd));
  CHECK(nd.feasibility == 0 && nd.stationarity == 0 && nd.complementarity == 0 && nd.distance == 0);
  const datamunge_optim_NonnegativeQuadratic nz = {1, z0};
  CHECK_OK(datamunge_optim_NonnegativeQuadratic_barrier_optimum(&nz, 4, o));
  CHECK(o[0] == 2);
  CHECK_STATUS(datamunge_optim_NonnegativeQuadratic_barrier_optimum(&nz, 0, o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid barrier weight");
}

static void test_least_squares(void) {
  const double r0[1] = {1}, r1[1] = {2};
  const double* rows[2] = {r0, r1};
  const size_t sizes[2] = {1, 1};
  const double y[2] = {1, 3};
  CHECK_OK(datamunge_optim_LeastSquaresObjective_validate(rows, sizes, 2, y, 2));
  CHECK_STATUS(datamunge_optim_LeastSquaresObjective_validate(rows, sizes, 2, y, 1), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_optim_LeastSquaresObjective ls = {2, 1, rows, y};
  double v = 0, g[1];
  const double x0[1] = {0};
  CHECK_OK(datamunge_optim_LeastSquaresObjective_evaluate(&ls, x0, 1, &v));
  CHECK(v == 5); /* .5*(1 + 9) */
  CHECK_OK(datamunge_optim_LeastSquaresObjective_gradient(&ls, x0, 1, g));
  CHECK(g[0] == -7);
  CHECK_STATUS(datamunge_optim_LeastSquaresObjective_gradient_term(&ls, x0, 1, 2, g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "least squares component index");
  CHECK_OK(datamunge_optim_LeastSquaresObjective_mean_loss_lipschitz(&ls, &v));
  CHECK_NEAR(v, 2.5, 1e-14);

  /* L1 on identity design, y = (3,-1), lambda .5. */
  const double e0[2] = {1, 0}, e1[2] = {0, 1};
  const double* id[2] = {e0, e1};
  const double y2[2] = {3, -1};
  const datamunge_optim_L1LeastSquaresObjective l1 = {{2, 2, id, y2}, .5, true};
  const double p[2] = {2, -.2};
  double out[2];
  CHECK_OK(datamunge_optim_L1LeastSquaresObjective_proximal(&l1, p, 2, 1, out));
  CHECK(out[0] == 1.5 && out[1] == 0);
  CHECK_STATUS(datamunge_optim_L1LeastSquaresObjective_proximal(&l1, p, 2, 0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "positive finite proximal step required");
  CHECK_STATUS(datamunge_optim_L1LeastSquaresObjective_validate_lambda(-1), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_optim_ProximalFunction pf = {(void*)&l1, l1_eval, l1_grad, l1_prox};
  const double opt[2] = {2, 0};
  CHECK_OK(datamunge_optim_proximal_mapping_norm(pf, opt, 2, 1, &v));
  CHECK_NEAR(v, 0, 1e-15);
  CHECK_STATUS(datamunge_optim_proximal_mapping_norm(pf, opt, 2, -1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "positive mapping step required");
}

static void test_curves(void) {
  double *x = NULL, *y = NULL, *truth = NULL;
  CHECK_OK(datamunge_optim_optimization_curve_data(T("exponential"), 30, 42, &x, &y, &truth));
  CHECK(x[0] == 0 && x[29] == 5 && truth[0] == 2.5);
  for (int i = 0; i < 30; ++i) CHECK(fabs(y[i] - truth[i]) < .3);
  datamunge_optim_CurveResidual cr = {30, x, y, DATAMUNGE_OPTIM_CURVE_EXPONENTIAL};
  CHECK_OK(datamunge_optim_CurveResidual_validate(&cr));
  const double par[2] = {2.5, .7};
  double pred[30], jac[60];
  CHECK_OK(datamunge_optim_CurveResidual_predict(&cr, par, 2, pred));
  CHECK(pred[0] == 2.5);
  CHECK_OK(datamunge_optim_CurveResidual_jacobian(&cr, par, 2, jac));
  CHECK(jac[0] == 1 && jac[1] == 0);
  CHECK_STATUS(datamunge_optim_CurveResidual_predict(&cr, par, 3, pred), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(truth);
  CHECK_STATUS(datamunge_optim_optimization_curve_data(T("logistic"), 2, 42, &x, &y, &truth),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid curve recipe");
  datamunge_optim_CurveModel m;
  CHECK_STATUS(datamunge_optim_CurveModel_parse(T("cubic"), "unknown curve family", &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unknown curve family");
  CHECK(datamunge_optim_CurveModel_parameters(DATAMUNGE_OPTIM_CURVE_LOGISTIC) == 3);

  /* Residual diagnostics on an exact linear model. */
  Line l;
  l.cols = 1;
  datamunge_optim_ResidualFunction rf = {&l, line_res, line_jac};
  const double p2[1] = {2}, p3[1] = {3};
  double err[1], v = 1;
  CHECK_OK(datamunge_optim_check_residual_jacobian(rf, p2, 1, 1e-6, err));
  CHECK(err[0] < 1e-8);
  CHECK_OK(datamunge_optim_residual_gradient_norm(rf, p2, 1, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_optim_residual_gradient_norm(rf, p3, 1, &v));
  CHECK(v == 5); /* J'r = 0*0 + 1*1 + 2*2 */
  l.cols = 2;
  CHECK_STATUS(datamunge_optim_check_residual_jacobian(rf, p2, 1, 1e-6, err), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "residual Jacobian columns");
  CHECK_STATUS(datamunge_optim_residual_gradient_norm(rf, p2, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "residual gradient columns");
  CHECK_STATUS(datamunge_optim_check_residual_jacobian(rf, p2, 0, 1e-6, err), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid derivative check step");
}

static void test_comparison(void) {
  datamunge_optim_OptimizationTrace* t = NULL;
  CHECK_OK(datamunge_optim_OptimizationTrace_create(&t));
  const double a[1] = {1}, b[1] = {.1};
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("value"), a, 1, 1, NAN, 0, NAN));
  CHECK_OK(datamunge_optim_OptimizationTrace_record(t, T("value"), b, 1, .01, NAN, 0, NAN));
  const datamunge_optim_OptimizationTrace* traces[1] = {t};
  const datamunge_text labels[2] = {{"GD", 2}, {"x", 1}};
  datamunge_optim_ArbitraryFunction sq = {NULL, square_eval};
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder pb = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_optim_optimization_comparison(&pb, sq, traces, 1, labels, 2, T("value"), 0, false, false),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "optimization labels mismatch");
  CHECK_STATUS(datamunge_optim_optimization_comparison(&pb, sq, traces, 1, labels, 1, T("gradient"), 0, false, false),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "no finite optimization samples");
  CHECK_OK(datamunge_optim_optimization_comparison(&pb, sq, traces, 1, labels, 1, T("value"), 0, true, false));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 1 && view.n_legend == 1);
  CHECK(view.title.size == 20 && memcmp(view.title.data, "Best evaluated trial", 20) == 0);
  CHECK_NEAR(view.series[0].y[1], -2, 1e-12);
  CHECK_NEAR(view.settings->y_min, -2.1, 1e-12);
  CHECK_NEAR(view.settings->y_max, 1, 1e-12);
  datamunge_plot_RPlot_free(plot);
  datamunge_optim_OptimizationTrace_free(t);
}

int main(void) {
  test_helpers();
  test_trace();
  test_fixtures();
  test_least_squares();
  test_curves();
  test_comparison();
  return check_finish();
}
