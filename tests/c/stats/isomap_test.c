/** @file isomap_test.c
 *  @brief Checks native graph geometry, fitting, diagnostics and plot construction.
 */
#include <datamunge/stats/isomap.h>

#include "../check.h"

static void square(void) {
  const double x[] = {0, 1, 1, 0}, y[] = {0, 0, 1, 1};
  const double* values[] = {x, y};
  datamunge_stats_IsomapGraph graph = {0};
  CHECK_OK(datamunge_stats_isomap_graph(values, NULL, 2, 4, 2, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN, &graph));
  if (!graph.adjacency) return;
  CHECK(graph.rows == 4 && graph.components == 1);
  CHECK(graph.neighbors[0] == 1 && graph.neighbors[1] == 3 && isinf(graph.adjacency[2]));
  datamunge_cvec_sz rows[4];
  for (size_t i = 0; i < 4; ++i) rows[i] = datamunge_cvec_sz_of(graph.neighbors + 2 * i, 2);
  const datamunge_stats_IsomapGraphView view = {
      datamunge_cmat_f64_of(graph.feature_values, 4, 2), datamunge_cmat_f64_of(graph.distances, 4, 4),
      datamunge_cmat_f64_of(graph.adjacency, 4, 4), datamunge_cvec_sz_of(graph.kept_rows, 4), rows,
      datamunge_cvec_sz_of(graph.component_labels, 4), 1, 2};
  datamunge_stats_IsomapGraphSummary summary;
  CHECK_OK(datamunge_stats_isomap_graph_summary(&view, &summary));
  CHECK(summary.edges == 4 && summary.min_degree == 2 && summary.longest == 1);
  datamunge_stats_IsomapEdge edges[4];
  CHECK_OK(datamunge_stats_isomap_edges(&view, edges, 4));
  CHECK(edges[0].row_i == 0 && edges[0].row_j == 1 && edges[0].mutual == 1);
  CHECK_STATUS(datamunge_stats_isomap_edges(&view, edges, 3), DATAMUNGE_LENGTH_ERROR);
  datamunge_stats_IsomapFit fit = {0};
  CHECK_OK(datamunge_stats_fit_isomap(view.adjacency, 1, 2, &fit));
  if (fit.embedding) {
    CHECK(fit.geodesic[2] == 2 && fit.geodesic[8] == 2);
    CHECK_NEAR(fit.goodness_of_fit, 1, 1e-12);
    CHECK_NEAR(fit.eigenvalues[3], -1, 1e-12);
    const datamunge_cmat_f64 geodesic = datamunge_cmat_f64_of(fit.geodesic, 4, 4);
    const datamunge_cmat_f64 embedding = datamunge_cmat_f64_of(fit.embedding, 4, 2);
    const datamunge_cvec_f64 eigen = datamunge_cvec_f64_of(fit.eigenvalues, 4);
    datamunge_stats_IsomapSpectrumRow spectrum[4];
    CHECK_OK(datamunge_stats_isomap_spectrum(eigen, spectrum));
    CHECK(spectrum[3].significant_negative == 1);
    datamunge_stats_IsomapDimensionRow diagnostics[2];
    CHECK_OK(datamunge_stats_isomap_dimension_diagnostics(geodesic, embedding, eigen, diagnostics));
    CHECK_NEAR(diagnostics[1].negative_mass, .2, 1e-12);
    CHECK(diagnostics[1].relative_error > 0);
    datamunge_stats_IsomapPair pairs[6];
    CHECK_OK(datamunge_stats_isomap_pairs(&view, geodesic, embedding, 0, pairs, 6));
    CHECK(pairs[1].geodesic == 2 && pairs[1].row_j == 2);
    CHECK_STATUS(datamunge_stats_isomap_pairs(&view, geodesic, embedding, 3, pairs, 6), DATAMUNGE_OUT_OF_RANGE);
    datamunge_stats_IsomapReference reference;
    CHECK_OK(datamunge_stats_isomap_reference(&view, geodesic, embedding, view.features, &reference));
    CHECK(reference.pairs == 6 && reference.max_edge_stretch == 1);
    CHECK_NEAR(reference.geodesic_correlation, 1, 1e-12);

    datamunge_plot_RPlot* plot = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    if (plot) {
      datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
      CHECK_OK(datamunge_stats_isomap_plot_graph(&builder, &view, 0, 1, datamunge_text_of("x"), datamunge_text_of("y")));
      datamunge_plot_PlotView scene;
      datamunge_plot_RPlot_view(plot, &scene);
      CHECK_STR(scene.title.data, "Union-kNN graph");
      CHECK(scene.n_series == 2);
    }
    datamunge_plot_RPlot_free(plot);
    plot = NULL;
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    if (plot) {
      datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
      CHECK_OK(datamunge_stats_isomap_plot_shepard(&builder, geodesic, embedding, 0));
      datamunge_plot_PlotView scene;
      datamunge_plot_RPlot_view(plot, &scene);
      CHECK(scene.n_series == 2 && scene.settings->x_max == scene.settings->y_max);
      CHECK_STR(scene.title.data, "Isomap Shepard plot");
    }
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_IsomapFit_clear(&fit);
  datamunge_stats_IsomapGraph_clear(&graph);
  CHECK(!fit.embedding && !graph.adjacency);
}

static void disconnected(void) {
  const double x[] = {0, 0, 1, NAN, 10, 11, 12};
  const uint8_t mask[] = {1, 1, 1, 0, 1, 1, 1};
  const double* values[] = {x};
  const uint8_t* valid[] = {mask};
  datamunge_stats_IsomapGraph graph = {0};
  CHECK_OK(datamunge_stats_isomap_graph(values, valid, 1, 7, 2, DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN, &graph));
  if (!graph.kept_rows) return;
  CHECK(graph.rows == 6 && graph.kept_rows[3] == 4);
  CHECK(graph.components == 2 && graph.component_sizes[0] == 3 && graph.component_sizes[1] == 3);
  CHECK(graph.adjacency[1] == 0 && isinf(graph.adjacency[3]));
  datamunge_stats_IsomapFit fit = {0};
  CHECK_STATUS(datamunge_stats_fit_isomap(datamunge_cmat_f64_of(graph.adjacency, 6, 6), 2, 1, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "disconnected (2 components)");
  datamunge_stats_IsomapGraph_clear(&graph);
}

int main(void) {
  square();
  disconnected();
  return check_finish();
}
