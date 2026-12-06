#include <datamunge/stats/margin_plots.h>

#include "../check.h"

/** @brief Owns three plot builders for checking both one- and multi-panel figures. */
typedef struct Panels {
  datamunge_plot_RPlot* owned[3]; /**< Native plots. */
  datamunge_plot_PlotBuilder b[3]; /**< Builder views of the owned plots. */
} Panels;

/** @brief Constructs empty figures and reports construction failure. */
static int init(Panels* p) {
  for (size_t i = 0; i < 3; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&p->owned[i]));
    if (!p->owned[i]) return 0;
    p->b[i] = datamunge_plot_RPlot_builder(p->owned[i]);
  }
  return 1;
}

/** @brief Frees initialized figures. */
static void finish(Panels* p) {
  for (size_t i = 0; i < 3; ++i) datamunge_plot_RPlot_free(p->owned[i]);
}

/** @brief Reads a title from a native scene. */
static datamunge_plot_PlotView scene(const Panels* panels, size_t i) {
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(panels->owned[i], &view);
  return view;
}

/** @brief Checks margin contours, sign handling and support annotations. */
static void margin(void) {
  const double x[] = {-2, -1, 1, 2}, y[] = {-1, 1, 1, -1};
  const double grid[] = {-3, 0, 3}, f[] = {-2, 0, 2};
  const datamunge_cvec_f64 decisions[] = {
      datamunge_cvec_f64_of(f, 3), datamunge_cvec_f64_of(f, 3), datamunge_cvec_f64_of(f, 3)};
  const int32_t signs[] = {-1, -1, 1, 1};
  const uint8_t support[] = {0, 1, 1, 0};
  const double point_f[] = {-2, -0.5, 0.5, 2};
  datamunge_stats_MarginPlot m = {.grid_x = datamunge_cvec_f64_of(grid, 3), .grid_y = datamunge_cvec_f64_of(grid, 3),
      .decision = decisions, .decision_rows = 3, .x = datamunge_cvec_f64_of(x, 4), .y = datamunge_cvec_f64_of(y, 4),
      .sign = datamunge_cvec_i32_of(signs, 4), .support = datamunge_cvec_u8_of(support, 4),
      .point_f = datamunge_cvec_f64_of(point_f, 4), .negative_name = datamunge_text_of("low"), .positive_name = datamunge_text_of("high")};
  Panels p = {0};
  if (init(&p)) {
    CHECK_OK(datamunge_stats_plot_margin(p.b, &m));
    const datamunge_plot_PlotView v = scene(&p, 0);
    CHECK_STR(v.subtitle.data, "2 support vectors; 2 points inside the margin");
    CHECK(v.n_series >= 9 && v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
    m.decision_rows = 2;
    CHECK_STATUS(datamunge_stats_plot_margin(p.b + 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  }
  finish(&p);
}

/** @brief Supplies a repeatable held-out error with a support-vector tie-break. */
static datamunge_status svm_fit(void* user, double cost, double gamma, size_t fold,
    datamunge_cvec_sz train, datamunge_cvec_sz test, double* error, size_t* support) {
  size_t* count = user;
  ++*count;
  CHECK(fold < 3 && train.size + test.size == 9);
  for (size_t i = 1; i < train.size; ++i) CHECK(train.data[i - 1] < train.data[i]);
  for (size_t i = 0; i < test.size; ++i)
    for (size_t j = 0; j < train.size; ++j) CHECK(train.data[j] != test.data[i]);
  *error = gamma == 0.5 ? 0.25 : 0.5;
  *support = (size_t)cost;
  return DATAMUNGE_OK;
}

/** @brief Supplies a synthetic validation curve with lower error at larger k. */
static datamunge_status knn_fit(void* user, double k, const size_t* train, size_t nt, const size_t* test, size_t nv, double out[2]) {
  (void)user;
  CHECK(train && test && nt + nv == 9);
  out[0] = 1.0 / (2.0 * k);
  out[1] = 1.0 / k;
  return DATAMUNGE_OK;
}

/** @brief Checks fold scheduling, cell selection and validation figures. */
static void validation(void) {
  const double costs[] = {8, 2}, gammas[] = {1, 0.5};
  double acc[4], se[4], support[4];
  datamunge_stats_SVMGrid grid = {datamunge_cvec_f64_of(costs, 2), datamunge_cvec_f64_of(gammas, 2),
      datamunge_mat_f64_of(acc, 2, 2), datamunge_mat_f64_of(se, 2, 2), datamunge_mat_f64_of(support, 2, 2), 0, 0};
  size_t calls = 0;
  CHECK_OK(datamunge_stats_svm_grid_search(9, 3, 42, svm_fit, &calls, &grid));
  CHECK(calls == 12 && grid.best_gamma == 1 && grid.best_cost == 1);
  CHECK(acc[0] == 0.5 && acc[3] == 0.75 && support[3] == 2 && se[3] == 0);
  CHECK_STATUS(datamunge_stats_svm_grid_search(9, 1, 42, svm_fit, &calls, &grid), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_cvec_f64 a[] = {datamunge_cvec_f64_of(acc, 2), datamunge_cvec_f64_of(acc + 2, 2)};
  const datamunge_cvec_f64 s[] = {datamunge_cvec_f64_of(support, 2), datamunge_cvec_f64_of(support + 2, 2)};
  const datamunge_stats_SVMGridView view = {grid.costs, grid.gammas, a, 2, s, 2, grid.best_gamma, grid.best_cost};
  Panels p = {0};
  if (init(&p)) {
    CHECK_OK(datamunge_stats_plot_svm_grid(p.b, p.b + 1, &view));
    CHECK_STR(scene(&p, 0).title.data, "Cross-validated accuracy");
    CHECK_CONTAINS(scene(&p, 1).subtitle.data, "chosen: C = 2, gamma = 0.5");
  }
  finish(&p);

  const double ks[] = {1, 4};
  datamunge_stats_ValidationCurve curve = {0};
  CHECK_OK(datamunge_stats_knn_validation_curve(9, datamunge_cvec_f64_of(ks, 2), 3, 42, knn_fit, NULL, &curve));
  if (curve.valid_mean) {
    CHECK(curve.count == 2 && curve.best == 1);
    CHECK(curve.valid_mean[0] == 1.0 && curve.valid_mean[1] == 0.25);
  }
  datamunge_stats_ValidationCurve_free(&curve);
  const double bad[] = {1, INFINITY};
  CHECK_STATUS(datamunge_stats_knn_values_check(datamunge_cvec_f64_of(bad, 2)), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Checks class-grouped kernels, highlighted neighbors and normalized weights. */
static void geometry(void) {
  const double x[] = {0, 1, 2, 4}, y[] = {0, 0, 1, 2};
  const double K[] = {1, 2, 3, 4, 2, 1, 4, 3, 3, 4, 1, 2, 4, 3, 2, 1};
  const datamunge_text labels[] = {datamunge_text_of("z"), datamunge_text_of("a"), datamunge_text_of("z"), datamunge_text_of("a")};
  const size_t neighbors[] = {0, 1, 3};
  const double distances[] = {0.0, 0.5, 2};
  const datamunge_stats_NeighborPlot in = {.x = datamunge_cvec_f64_of(x, 4), .y = datamunge_cvec_f64_of(y, 4),
      .labels = labels, .label_count = 4, .neighbors = datamunge_cvec_sz_of(neighbors, 3),
      .distances = datamunge_cvec_f64_of(distances, 3), .x_scale = 1, .y_scale = 1, .weighted = true};
  Panels p = {0};
  if (init(&p)) {
    CHECK_OK(datamunge_stats_plot_kernel_matrix(p.b, datamunge_cmat_f64_of(K, 4, 4), labels, 4, datamunge_text_of("K")));
    const datamunge_plot_PlotView v = scene(&p, 0);
    CHECK_STR(v.subtitle.data, "mean within class 3, between classes 3");
    CHECK(v.n_x_tick_labels == 2);
    if (v.n_x_tick_labels == 2) CHECK_STR(v.x_tick_labels[0].data, "z");
    CHECK_OK(datamunge_stats_plot_neighbors(p.b + 1, p.b + 2, &in));
    CHECK_STR(scene(&p, 2).subtitle.data, "predicted z (share 1)");
  }
  finish(&p);

  const int32_t signs[] = {-1, -1, 1, 1};
  const datamunge_text names[] = {datamunge_text_of("x"), datamunge_text_of("y"), datamunge_text_of("-"), datamunge_text_of("+")};
  const datamunge_stats_LinearBoundary b = {datamunge_text_of("one"), 1.0, 0.0, -1.5};
  const double w[] = {3, 4};
  const datamunge_stats_LinearWeights m = {datamunge_text_of("model"), datamunge_cvec_f64_of(w, 2)};
  p = (Panels){0};
  if (init(&p)) {
    CHECK_OK(datamunge_stats_plot_linear_boundary(p.b, in.x, in.y, datamunge_cvec_i32_of(signs, 4), &b, 1, names));
    CHECK_STR(scene(&p, 0).subtitle.data, "training errors: one 0");
    CHECK_OK(datamunge_stats_plot_linear_weights(p.b + 1, names, 2, &m, 1, true));
    CHECK_STR(scene(&p, 1).subtitle.data, "unit-length weights");
  }
  finish(&p);
}

/** @brief Checks true last update, endpoint thinning and final direction settling. */
static void online(void) {
  const uint8_t updates[] = {1, 0, 1, 0, 0};
  const double first[] = {1, 0}, final[] = {2, 2};
  const datamunge_cvec_f64 w[] = {datamunge_cvec_f64_of(first, 2), datamunge_cvec_f64_of(first, 2),
      datamunge_cvec_f64_of(final, 2), datamunge_cvec_f64_of(final, 2), datamunge_cvec_f64_of(final, 2)};
  const datamunge_stats_OnlineLearningPlot in = {datamunge_cvec_u8_of(updates, 5), w, 5, NULL, 0, 2, 2};
  Panels p = {0};
  if (init(&p)) {
    CHECK_OK(datamunge_stats_plot_online_learning(p.b, p.b + 1, p.b + 2, &in));
    CHECK_STR(scene(&p, 0).subtitle.data, "2 mistakes; last at example 3 (epoch 2)");
    const datamunge_plot_PlotView v = scene(&p, 2);
    CHECK_STR(v.subtitle.data, "cosine ≥ 0.99 from example 3 on");
    CHECK(v.n_series == 1 && v.series[0].nx == 3);
    if (v.n_series == 1 && v.series[0].nx == 3)
      CHECK(v.series[0].x[0] == 1.0 && v.series[0].x[2] == 5.0);
  }
  finish(&p);
}

int main(void) {
  margin();
  validation();
  geometry();
  online();
  return check_finish();
}
