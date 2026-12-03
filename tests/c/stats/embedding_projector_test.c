/** @file embedding_projector_test.c
 *  @brief C tests of datamunge/stats/embedding_projector.h: neighbours, agreement, the PCA view
 *         and the projector figure. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/embedding_projector.h>
#include <math.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* Four points on a line, two clusters. */
  const double pts[5][2] = {{0, 0}, {1, 0}, {10, 1}, {11, 1}, {0.5, 0}};
  datamunge_cvec_f64 X[5];
  for (int i = 0; i < 5; ++i) X[i] = datamunge_cvec_f64_of(pts[i], 2);
  size_t nb[4];
  CHECK_OK(datamunge_stats_embedding_neighbours(X, 5, 0, 2, DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN, nb));
  CHECK(nb[0] == 4 && nb[1] == 1);
  /* Ties go to the lower index: 0 and 1 are both 0.5 from point 4. */
  CHECK_OK(datamunge_stats_embedding_neighbours(X, 5, 4, 2, DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN, nb));
  CHECK(nb[0] == 0 && nb[1] == 1);
  CHECK_STATUS(datamunge_stats_embedding_neighbours(X, 5, 0, 5, DATAMUNGE_STATS_EMBEDDING_COSINE, nb),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "embedding_neighbours: index or k out of range");
  /* The zero vector is maximally far in cosine distance. */
  CHECK_OK(datamunge_stats_embedding_neighbours(X, 5, 1, 4, DATAMUNGE_STATS_EMBEDDING_COSINE, nb));
  CHECK(nb[3] == 0);

  const datamunge_text groups[5] = {datamunge_text_of("a"), datamunge_text_of("a"), datamunge_text_of("b"),
                                    datamunge_text_of("b"), datamunge_text_of("a")};
  double share = 0;
  CHECK_OK(datamunge_stats_neighbour_agreement(X, 5, groups, 5, 1, DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN, &share));
  CHECK(share == 1.0);
  CHECK_STATUS(datamunge_stats_neighbour_agreement(X, 5, groups, 4, 1, DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN, &share),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "neighbour_agreement: one group per point");

  double x[5], y[5], explained = 0;
  CHECK_OK(datamunge_stats_pca_projection(X, 5, x, y, &explained));
  CHECK(explained > 0.99 && explained <= 1.0 + 1e-12);
  double sum = 0;
  for (int i = 0; i < 5; ++i) sum += x[i];
  CHECK_NEAR(sum, 0.0, 1e-12);
  CHECK(x[3] > x[0]); /* largest-magnitude axis entry made positive */
  CHECK_STATUS(datamunge_stats_pca_projection(X, 1, x, y, &explained), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pca_projection: need at least two points of dimension two");

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(plot);
  const size_t queries[1] = {2};
  datamunge_stats_EmbeddingProjectorOptions o;
  memset(&o, 0, sizeof o);
  o.groups = groups;
  o.ngroups = 5;
  o.queries = queries;
  o.nqueries = 1;
  o.k = 2;
  o.metric = DATAMUNGE_STATS_EMBEDDING_EUCLIDEAN;
  o.title = datamunge_text_of("Projector");
  CHECK_OK(datamunge_stats_plot_embedding_projector(&b, X, 5, &o));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 5); /* link segments, two groups, two query markers */
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_SEGMENT);
  CHECK(v.series[1].nx == 3 && v.series[2].nx == 2);
  CHECK(v.settings->has_x_limits && v.settings->has_y_limits);
  CHECK(v.subtitle.size > 4 && memcmp(v.subtitle.data, "PCA (", 5) == 0);
  CHECK(strstr(v.subtitle.data, "2-NN same group: 2-D") != NULL);
  CHECK(v.x_label.size == 11 && memcmp(v.x_label.data, "component 1", 11) == 0);
  datamunge_plot_RPlot_free(plot);

  o.k = 5;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_embedding_projector(&b, X, 5, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_embedding_projector: k must be in 1..N-1");
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
