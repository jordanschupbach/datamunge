/* Tests for embedding_plots.h: annotated embeddings, Shepard diagrams, neighbour graphs,
 * Procrustes alignment, spectra and diffusion-map figures. */
#include <datamunge/stats/embedding_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

static void test_annotated(void) {
  const double e[8] = {0, 0, 0.1, 0, 5, 5, 5.1, 5};
  const datamunge_text groups[4] = {{"a", 1}, {"a", 1}, {"b", 1}, {"b", 1}};
  const double values[4] = {1, 2, 3, 4};
  const size_t bad_label[1] = {7};
  datamunge_stats_EmbeddingPlotOptions o = datamunge_stats_EmbeddingPlotOptions_default();
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  o.groups = groups, o.n_groups = 4, o.hulls = true;
  CHECK_OK(datamunge_stats_plot_embedding_annotated(&b, datamunge_cmat_f64_of(e, 4, 2), &o));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "2 groups; mean silhouette 0.986 in the embedding"));
  CHECK(text_is(v.title, "Embedding"));
  CHECK(text_is(v.x_label, "dimension 1"));
  CHECK(v.n_series == 2);
  CHECK(text_is(v.series[0].label, "a (2)"));
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  o = datamunge_stats_EmbeddingPlotOptions_default();
  o.values = values, o.n_values = 4, o.value_label = datamunge_text_of("v");
  CHECK_OK(datamunge_stats_plot_embedding_annotated(&b, datamunge_cmat_f64_of(e, 4, 2), &o));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "colour: v from 1 to 4"));
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  o = datamunge_stats_EmbeddingPlotOptions_default();
  o.column_y = 2;
  CHECK_STATUS(datamunge_stats_plot_embedding_annotated(&b, datamunge_cmat_f64_of(e, 4, 2), &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_embedding_annotated: embedding column out of range");
  o = datamunge_stats_EmbeddingPlotOptions_default();
  o.label_points = bad_label, o.n_label_points = 1;
  CHECK_STATUS(datamunge_stats_plot_embedding_annotated(&b, datamunge_cmat_f64_of(e, 4, 2), &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_embedding_annotated: labelled points need point_labels and valid indices");
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(p);
}

static void test_shepard(void) {
  const double x[3] = {0, 1, 3}, y[3] = {0, 2, 6}, s[3] = {0, 3, 1};
  datamunge_stats_ShepardDiagram d;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  datamunge_stats_NamedEmbedding embs[2];
  datamunge_plot_RPlot* panels[2];
  datamunge_plot_PlotBuilder pb[2];
  datamunge_plot_PlotBuilder* pp[2];
  memset(&d, 0, sizeof d);
  CHECK_OK(datamunge_stats_shepard_diagram(datamunge_cmat_f64_of(x, 3, 1), datamunge_cmat_f64_of(y, 3, 1), &d));
  CHECK(d.count == 3);
  CHECK(d.data_distance[2] == 2.0 && d.embedded_distance[2] == 4.0);
  CHECK(d.stress1 == 0.0);
  CHECK(d.spearman == 1.0);
  datamunge_stats_ShepardDiagram_free(&d);
  CHECK(d.data_distance == NULL);
  CHECK_STATUS(datamunge_stats_shepard_diagram(datamunge_cmat_f64_of(x, 2, 1), datamunge_cmat_f64_of(y, 2, 1), &d),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shepard_diagram: need at least three rows");

  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_shepard_diagram(&b, datamunge_cmat_f64_of(x, 3, 1), datamunge_cmat_f64_of(y, 3, 1),
                                                datamunge_text_of("Shepard diagram")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "stress-1 0; Spearman 1; 3 pairs"));
  datamunge_plot_RPlot_free(p);

  embs[0].name = datamunge_text_of("same"), embs[0].embedding = datamunge_cmat_f64_of(x, 3, 1);
  embs[1].name = datamunge_text_of("swap"), embs[1].embedding = datamunge_cmat_f64_of(s, 3, 1);
  panels[0] = fresh(&pb[0]), panels[1] = fresh(&pb[1]);
  pp[0] = &pb[0], pp[1] = &pb[1];
  CHECK_OK(datamunge_stats_plot_shepard_comparison(pp, datamunge_cmat_f64_of(x, 3, 1), embs, 2));
  datamunge_plot_RPlot_view(panels[1], &v);
  CHECK(text_is(v.title, "swap"));
  CHECK(text_is(v.subtitle, "stress-1 0.378; Spearman -1; 3 pairs"));
  datamunge_plot_RPlot_free(panels[0]);
  datamunge_plot_RPlot_free(panels[1]);
  CHECK_STATUS(datamunge_stats_plot_shepard_comparison(pp, datamunge_cmat_f64_of(x, 3, 1), embs, 0),
               DATAMUNGE_INVALID_ARGUMENT);
}

static void test_distances_and_fit(void) {
  const double pts[4] = {0, 0, 3, 4};
  const double X[6] = {0, 0, 1, 0, 0, 2}, Y[3] = {0, 1, 2};
  double D[4], R[9], rv[2], s1[2];
  size_t dim[2];
  datamunge_cmat_f64 embs[2];
  CHECK_OK(datamunge_stats_euclidean_distances(datamunge_cmat_f64_of(pts, 2, 2), D));
  CHECK(D[0] == 0 && D[1] == 5 && D[2] == 5 && D[3] == 0);
  CHECK_OK(datamunge_stats_euclidean_distances(datamunge_cmat_f64_of(X, 3, 2), R));
  embs[0] = datamunge_cmat_f64_of(Y, 3, 1), embs[1] = datamunge_cmat_f64_of(X, 3, 2);
  CHECK_OK(datamunge_stats_dimension_fit(datamunge_cmat_f64_of(R, 3, 3), embs, 2, dim, rv, s1));
  CHECK(dim[0] == 1 && dim[1] == 2);
  CHECK_NEAR(rv[0], 0.887, 5e-4);
  CHECK(rv[1] == 0.0 && s1[1] == 0.0);
  CHECK_STATUS(datamunge_stats_dimension_fit(datamunge_cmat_f64_of(R, 3, 3), embs, 0, dim, rv, s1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dimension_fit: no embeddings");
}

static void test_dimension_selection(void) {
  const size_t d[2] = {1, 2};
  const double rv[2] = {0.2, 0.01}, st[2] = {0.3, 0.05};
  datamunge_stats_NamedDimensionFit f;
  datamunge_plot_PlotBuilder b0, b1;
  datamunge_plot_RPlot *p0 = fresh(&b0), *p1 = fresh(&b1);
  datamunge_plot_PlotView v;
  f.name = datamunge_text_of("m"), f.dimension = d, f.n_dimension = 2, f.residual_variance = rv, f.n_residual_variance = 2;
  f.stress1 = st, f.n_stress1 = 2;
  CHECK_OK(datamunge_stats_plot_dimension_selection(&b0, &b1, &f, 1, 0.05));
  datamunge_plot_RPlot_view(p0, &v);
  CHECK(text_is(v.subtitle, "below 0.05: m: d = 2"));
  CHECK(v.n_x_tick_labels == 2 && text_is(v.x_tick_labels[1], "2"));
  datamunge_plot_RPlot_free(p0);
  datamunge_plot_RPlot_free(p1);
}

static void test_neighbour_graph(void) {
  const double P[4] = {0.0, 1.0, 10.0, 11.0};
  const double V[8] = {0, 0, 1, 0, 2, 0, 30, 0};
  datamunge_stats_NeighbourGraph g;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  memset(&g, 0, sizeof g);
  CHECK_OK(datamunge_stats_neighbour_graph(datamunge_cmat_f64_of(P, 4, 1), 1, &g));
  CHECK(g.edge_count == 2 && g.components == 2);
  CHECK(g.edges[0] == 0 && g.edges[1] == 1 && g.edges[2] == 2 && g.edges[3] == 3);
  datamunge_stats_NeighbourGraph_free(&g);
  CHECK_STATUS(datamunge_stats_neighbour_graph(datamunge_cmat_f64_of(P, 4, 1), 4, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "neighbour_graph: k must satisfy 1 <= k < n");

  CHECK_OK(datamunge_stats_neighbour_graph(datamunge_cmat_f64_of(V, 4, 2), 1, &g));
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_neighbour_graph(&b, datamunge_cmat_f64_of(V, 4, 2), &g, NULL));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "3 edges (k = 1), 1 component(s); 1 long edge(s) (> 4\xc3\x97 median)"));
  datamunge_plot_RPlot_free(p);
  datamunge_stats_NeighbourGraph_free(&g);
}

static void test_procrustes(void) {
  const double R[6] = {0, 0, 1, 0, 0, 1}, E[6] = {0, 0, 0, 2, -2, 0};
  double aligned[6];
  datamunge_stats_Procrustes2D t;
  int i;
  CHECK_OK(datamunge_stats_procrustes_2d(datamunge_cmat_f64_of(E, 3, 2), datamunge_cmat_f64_of(R, 3, 2), aligned, &t));
  CHECK_NEAR(t.rotation_degrees, -90.0, 1e-9);
  CHECK(!t.reflected);
  CHECK_NEAR(t.scale, 0.5, 1e-12);
  CHECK_NEAR(t.residual, 0.0, 1e-12);
  CHECK_NEAR(t.size_ratio, 0.5, 1e-12);
  for (i = 0; i < 6; ++i) CHECK_NEAR(aligned[i], R[i], 1e-12);
  CHECK_STATUS(datamunge_stats_procrustes_2d(datamunge_cmat_f64_of(E, 3, 1), datamunge_cmat_f64_of(R, 3, 2), aligned, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "procrustes_2d: need at least two rows and two columns");
}

static void test_grid_and_trace(void) {
  const double A[8] = {0, 0, 1, 0, 5, 5, 6, 5}, B[8] = {0, 0, 0, 1, -5, 5, -5, 6};
  const datamunge_text groups[4] = {{"x", 1}, {"x", 1}, {"y", 1}, {"y", 1}};
  const size_t iter[3] = {0, 10, 20};
  const double loss[3] = {4, 2, 1.5};
  datamunge_stats_NamedEmbedding embs[2];
  datamunge_stats_EmbeddingGridOptions o = datamunge_stats_EmbeddingGridOptions_default();
  datamunge_stats_OptimizationTraceView t;
  datamunge_plot_PlotBuilder pb[2];
  datamunge_plot_PlotBuilder* pp[2];
  datamunge_plot_RPlot* panels[2];
  datamunge_plot_PlotView v;
  embs[0].name = datamunge_text_of("a"), embs[0].embedding = datamunge_cmat_f64_of(A, 4, 2);
  embs[1].name = datamunge_text_of("b"), embs[1].embedding = datamunge_cmat_f64_of(B, 4, 2);
  o.groups = groups, o.n_groups = 4;
  panels[0] = fresh(&pb[0]), panels[1] = fresh(&pb[1]);
  pp[0] = &pb[0], pp[1] = &pb[1];
  CHECK_OK(datamunge_stats_plot_embedding_grid(pp, embs, 2, &o));
  datamunge_plot_RPlot_view(panels[1], &v);
  CHECK(text_is(v.subtitle, "silhouette 0.859; m\xc2\xb2 = 0"));
  datamunge_plot_RPlot_free(panels[0]);
  datamunge_plot_RPlot_free(panels[1]);

  memset(&t, 0, sizeof t);
  t.loss_name = datamunge_text_of("loss");
  t.iteration = iter, t.n_iteration = 3, t.loss = loss, t.n_loss = 3, t.phase_change = 10;
  panels[0] = fresh(&pb[0]);
  CHECK_OK(datamunge_stats_plot_optimization_trace(pp, &t, NULL, 0));
  datamunge_plot_RPlot_view(panels[0], &v);
  CHECK(text_is(v.subtitle, "loss: 4 at step 0, 2 at step 10, 1.5 at step 20"));
  datamunge_plot_RPlot_free(panels[0]);
  t.n_loss = 2;
  CHECK_STATUS(datamunge_stats_plot_optimization_trace(pp, &t, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_optimization_trace: need aligned, non-empty iteration and loss");
}

static datamunge_status sum_projector(void* user, datamunge_cmat_f64 pts, double** scores, size_t* rows, size_t* cols) {
  size_t i;
  double* out = datamunge_alloc(pts.rows * sizeof(double));
  (void)user;
  if (!out) return DATAMUNGE_NO_MEMORY;
  for (i = 0; i < pts.rows; ++i) out[i] = datamunge_cmat_f64_get(pts, i, 0) + datamunge_cmat_f64_get(pts, i, 1);
  *scores = out, *rows = pts.rows, *cols = 1;
  return DATAMUNGE_OK;
}

static void test_spectra(void) {
  const double ev[4] = {3, 1, 0, -1e-12}, dev[3] = {0.9, 0.8, 0.5}, times[2] = {1, 10};
  const double x[2] = {0, 1}, y[2] = {0, 1}, psi[6] = {-1, 1, 0, -2, 1, 1}, ev2[2] = {0.9, 0.45}, t2[2] = {0, 2};
  const size_t comps[1] = {0}, bad[1] = {3};
  datamunge_plot_PlotBuilder b, pb[2];
  datamunge_plot_PlotBuilder* pp[2];
  datamunge_plot_RPlot *p = fresh(&b), *panels[2];
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_stats_plot_eigen_spectrum(&b, ev, 4, 4, 1, datamunge_text_of("Eigenvalue spectrum")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "first 1 explain 75%; 2 of 4 eigenvalues positive"));
  datamunge_plot_RPlot_free(p);

  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_diffusion_decay(&b, dev, 3, times, 2, 0.2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "\xce\xb4 = 0.2: t = 1 keeps 3; t = 10 keeps 2"));
  CHECK_STATUS(datamunge_stats_plot_diffusion_decay(&b, dev, 3, times, 2, 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_diffusion_decay: delta must be in (0, 1)");
  datamunge_plot_RPlot_free(p);

  panels[0] = fresh(&pb[0]);
  pp[0] = &pb[0], pp[1] = &pb[1];
  CHECK_OK(datamunge_stats_plot_projection_contours(pp, sum_projector, NULL, x, 2, y, 2, comps, 1, NULL, 0, 50));
  datamunge_plot_RPlot_view(panels[0], &v);
  CHECK(text_is(v.title, "component 1"));
  CHECK(text_is(v.subtitle, "range -0.2 to 2.2 over the window"));
  CHECK_STATUS(datamunge_stats_plot_projection_contours(pp, sum_projector, NULL, x, 2, y, 2, bad, 1, NULL, 0, 5),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_projection_contours: component out of range");
  datamunge_plot_RPlot_free(panels[0]);

  panels[0] = fresh(&pb[0]), panels[1] = fresh(&pb[1]);
  CHECK_OK(datamunge_stats_plot_diffusion_coordinates(pp, datamunge_cmat_f64_of(psi, 3, 2), ev2, 2, t2, 2, NULL, 0, NULL, 0,
                                                      datamunge_text_of("")));
  datamunge_plot_RPlot_view(panels[1], &v);
  CHECK(text_is(v.subtitle, "axis 2 / axis 1 scale 0.25"));
  CHECK(text_is(v.title, "t = 2"));
  datamunge_plot_RPlot_free(panels[0]);
  datamunge_plot_RPlot_free(panels[1]);
}

static void test_quality_and_coranking(void) {
  const double X[6] = {0, 1, 2, 3, 4, 5}, Y[6] = {0, 1, 2, 3, 5, 4};
  const double Q[4] = {2, 0, 0, 1};
  datamunge_stats_NamedEmbedding embs[2];
  datamunge_plot_PlotBuilder b0, b1;
  datamunge_plot_RPlot *p0 = fresh(&b0), *p1 = fresh(&b1);
  datamunge_plot_PlotView v;
  embs[0].name = datamunge_text_of("same"), embs[0].embedding = datamunge_cmat_f64_of(X, 6, 1);
  embs[1].name = datamunge_text_of("swap"), embs[1].embedding = datamunge_cmat_f64_of(Y, 6, 1);
  CHECK_OK(datamunge_stats_plot_neighbourhood_quality(&b0, &b1, datamunge_cmat_f64_of(X, 6, 1), embs, 2, 2, 2));
  datamunge_plot_RPlot_view(p0, &v);
  CHECK(text_is(v.subtitle, "at k = 2: same best (1)"));
  datamunge_plot_RPlot_free(p0);
  datamunge_plot_RPlot_free(p1);

  p0 = fresh(&b0);
  CHECK_OK(datamunge_stats_plot_co_ranking(&b0, datamunge_cmat_f64_of(Q, 2, 2), 2, datamunge_text_of("Co-ranking matrix")));
  datamunge_plot_RPlot_view(p0, &v);
  CHECK(text_is(v.subtitle, "within rank 2: 100.0% on the diagonal, 0.0% intrusions, 0.0% extrusions"));
  CHECK_STATUS(datamunge_stats_plot_co_ranking(&b0, datamunge_cmat_f64_of(Q, 2, 2), 3, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_co_ranking: max_rank out of range");
  datamunge_plot_RPlot_free(p0);
}

int main(void) {
  test_annotated();
  test_shepard();
  test_distances_and_fit();
  test_dimension_selection();
  test_neighbour_graph();
  test_procrustes();
  test_grid_and_trace();
  test_spectra();
  test_quality_and_coranking();
  return check_finish();
}
