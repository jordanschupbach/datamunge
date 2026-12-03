/* C tests for fda/adaptive_pspline.h. */
#include "../check.h"

#include <datamunge/fda/adaptive_pspline.h>

#include <math.h>
#include <string.h>

#define N 120

static double xs[N], ys[N], vxs[N], vys[N];

/* A smooth curve plus a jump at 0.7: refinement should target the right half. */
static void make_data(void) {
  int i;
  for (i = 0; i < N; ++i) {
    xs[i] = (i + 0.5) / N;
    ys[i] = sin(3 * xs[i]) + (xs[i] > 0.7 ? 1.5 : 0.0);
    vxs[i] = (i + 0.25) / N;
    vys[i] = sin(3 * vxs[i]) + (vxs[i] > 0.7 ? 1.5 : 0.0);
  }
}

static datamunge_fda_BSplineBasisView view_of(const datamunge_fda_AdaptiveSplineFit* f) {
  datamunge_fda_BSplineBasisView v;
  v.degree = f->degree, v.knots = f->knots, v.knot_count = f->knot_count, v.basis_size = f->basis_size;
  return v;
}

static void test_defaults(void) {
  const datamunge_fda_AdaptiveSplineOptions o = datamunge_fda_AdaptiveSplineOptions_default();
  CHECK(o.degree == 3 && o.root_basis == 7 && o.max_depth == 4 && o.max_splits == 8);
  CHECK(o.min_child_observations == 12 && o.lambda == 0 && o.lower == 0 && o.upper == 1 && !o.truncated);
}

static void test_hierarchical(void) {
  datamunge_fda_AdaptiveSplineOptions o = datamunge_fda_AdaptiveSplineOptions_default();
  datamunge_fda_AdaptiveSplineFit f, g;
  const int splits[] = {0, 2};
  const int bad[] = {0, 0};
  double pred[3], d[3];
  const double at[3] = {0.1, 0.5, 2.0};
  datamunge_fda_BSplineBasisView b;
  CHECK_OK(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N, &o, splits, 2, &f));
  CHECK(f.n_cells == 5 && f.cells[0].split && f.cells[2].split && !f.cells[1].split);
  CHECK(f.cells[3].parent == 2 && f.cells[3].depth == 2 && f.cells[3].lower == 0.5 && f.cells[3].upper == 0.75);
  CHECK(f.n_splits == 2 && f.n_path == 1 && f.path[0].refined_cell == -1);
  CHECK(f.n_coefficients == f.basis_size && f.knot_count == f.basis_size + f.degree + 1);
  CHECK(f.parameters > 7 && f.parameters <= (int)f.basis_size);
  CHECK(f.training_mse >= 0 && f.training_mse < 0.05 && isnan(f.validation_mse));
  b = view_of(&f);
  CHECK_OK(datamunge_fda_adaptive_spline_predict(&b, f.coefficients, f.n_coefficients, at, 3, pred));
  CHECK_NEAR(pred[0], sin(0.3), 0.05);
  CHECK(isfinite(pred[2])); /* clamped to the domain */
  CHECK_OK(datamunge_fda_adaptive_spline_derivative(&b, f.coefficients, f.n_coefficients, at, 2, 1, d));
  CHECK_NEAR(d[0], 3 * cos(0.3), 0.5);
  CHECK_STATUS(datamunge_fda_adaptive_spline_derivative(&b, f.coefficients, f.n_coefficients, at, 2, 4, d),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: invalid derivative order or coefficients");
  CHECK_STATUS(datamunge_fda_adaptive_spline_predict(&b, f.coefficients, 2, at, 3, pred), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: coefficient size mismatch");
  {
    const double nan_x = NAN;
    CHECK_STATUS(datamunge_fda_adaptive_spline_predict(&b, f.coefficients, f.n_coefficients, &nan_x, 1, pred),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "adaptive spline: nonfinite prediction coordinate");
  }
  /* Truncated and penalized variants fit the same space dimension. */
  o.truncated = true;
  o.lambda = 1e-4;
  CHECK_OK(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N, &o, splits, 2, &g));
  CHECK(g.parameters == f.parameters && g.roughness > 0);
  datamunge_fda_AdaptiveSplineFit_clear(&g);
  datamunge_fda_AdaptiveSplineFit_clear(&f);
  CHECK(f.knots == NULL && f.coefficients == NULL);
  CHECK_STATUS(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N, &o, bad, 2, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: invalid leaf split sequence");
  o.degree = 0;
  CHECK_STATUS(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N, &o, NULL, 0, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: invalid controls or finest basis exceeds 1024");
  o.degree = 3;
  CHECK_STATUS(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N - 1, &o, NULL, 0, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: paired nonempty data required");
}

static void test_adaptive(void) {
  datamunge_fda_AdaptiveSplineOptions o = datamunge_fda_AdaptiveSplineOptions_default();
  datamunge_fda_AdaptiveSplineFit f;
  size_t i, selected = 0;
  o.max_splits = 4;
  CHECK_OK(datamunge_fda_fit_adaptive_pspline(xs, N, ys, N, vxs, N, vys, N, &o, &f));
  CHECK(f.n_path >= 2 && f.path[0].refined_cell == -1);
  CHECK(f.n_candidates > 0 && f.fit_evaluations == 1 + (int)f.n_candidates);
  for (i = 0; i < f.n_candidates; ++i) selected += f.candidates[i].selected;
  CHECK(selected == f.n_path - 1);
  CHECK(isfinite(f.validation_mse) && f.validation_mse <= f.path[0].validation_mse);
  CHECK(f.n_tuning == 0);
  datamunge_fda_AdaptiveSplineFit_clear(&f);
  {
    const double out_of_domain = 2.0;
    CHECK_STATUS(datamunge_fda_fit_adaptive_pspline(&out_of_domain, 1, ys, 1, vxs, N, vys, N, &o, &f),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "adaptive spline: nonfinite or out-of-domain training data");
  }
}

static void test_joint(void) {
  datamunge_fda_JointAdaptiveSplineOptions j;
  datamunge_fda_AdaptiveSplineFit f;
  const double lambdas[] = {0, 1e-4, 1e-1};
  const double negative[] = {-1};
  size_t i, selected = 0;
  memset(&j, 0, sizeof j);
  j.spline = datamunge_fda_AdaptiveSplineOptions_default();
  j.spline.max_splits = 3;
  j.lambdas = lambdas, j.n_lambdas = 3, j.lambda_refinements = 1, j.curvature_priority = true;
  CHECK_OK(datamunge_fda_fit_joint_adaptive_pspline(xs, N, ys, N, vxs, N, vys, N, &j, &f));
  CHECK(f.n_tuning >= 3 && f.n_path >= 1);
  for (i = 0; i < f.n_tuning; ++i) selected += f.tuning[i].selected;
  CHECK(selected == f.n_path);
  CHECK(f.fit_evaluations >= (int)f.n_tuning);
  for (i = 0; i < f.n_candidates; ++i) CHECK(f.candidates[i].mean_curvature_squared >= 0);
  datamunge_fda_AdaptiveSplineFit_clear(&f);
  j.n_lambdas = 0;
  CHECK_STATUS(datamunge_fda_fit_joint_adaptive_pspline(xs, N, ys, N, vxs, N, vys, N, &j, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: invalid joint search controls");
  j.lambdas = negative, j.n_lambdas = 1;
  CHECK_STATUS(datamunge_fda_fit_joint_adaptive_pspline(xs, N, ys, N, vxs, N, vys, N, &j, &f),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "adaptive spline: invalid lambda seed");
}

static void test_mesh_plot(void) {
  datamunge_fda_AdaptiveSplineOptions o = datamunge_fda_AdaptiveSplineOptions_default();
  datamunge_fda_AdaptiveSplineFit f;
  const int splits[] = {0, 2};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_fda_fit_hierarchical_pspline(xs, N, ys, N, &o, splits, 2, &f));
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  pb = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_fda_adaptive_spline_mesh_plot(&pb, f.cells, f.n_cells, o.lower, o.upper,
                                                   datamunge_text_of("Mesh")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 2 * f.n_cells);
  CHECK(v.settings->has_y_limits && v.settings->y_min == -2.5);
  CHECK(!v.settings->show_grid);
  CHECK(v.title.size == 4 && memcmp(v.title.data, "Mesh", 4) == 0);
  datamunge_plot_RPlot_free(plot);
  datamunge_fda_AdaptiveSplineFit_clear(&f);
}

int main(void) {
  make_data();
  test_defaults();
  test_hierarchical();
  test_adaptive();
  test_joint();
  test_mesh_plot();
  return check_finish();
}
