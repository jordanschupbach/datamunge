/** @file hopcroft_karp_analysis.c
 *  @brief Hopcroft-Karp study graphs and matching plot (see hopcroft_karp_analysis.h). */
#include <datamunge/algorithms/hopcroft_karp.h>
#include <datamunge/algorithms/hopcroft_karp_analysis.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static const size_t kExample[16] = {0, 0, 0, 1, 1, 0, 2, 1, 2, 2, 3, 2, 3, 3, 4, 3};
static const size_t kCutoff[30] = {0, 4, 1, 0, 1, 1, 1, 4, 1, 5, 2, 0, 2, 2, 2, 3,
                                   3, 2, 3, 4, 4, 3, 5, 0, 5, 1, 5, 3, 5, 5};

const size_t* datamunge_algorithms_hopcroft_karp_example_graph(size_t* n_left, size_t* n_right, size_t* edge_count) {
  *n_left = 5;
  *n_right = 4;
  *edge_count = 8;
  return kExample;
}

const size_t* datamunge_algorithms_hopcroft_karp_cutoff_graph(size_t* n_left, size_t* n_right, size_t* edge_count) {
  *n_left = 6;
  *n_right = 6;
  *edge_count = 15;
  return kCutoff;
}

datamunge_status datamunge_algorithms_hopcroft_karp_chain_graph(size_t side_size, size_t max_vertices, size_t** edges,
                                                                size_t* edge_count) {
  *edges = NULL;
  *edge_count = 0;
  if (side_size > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matching chain vertex overflow");
  const size_t total = 2 * side_size;
  if (max_vertices && total > max_vertices) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matching chain vertex cap");
  if (side_size == 0) return DATAMUNGE_OK;
  const size_t count = total - 1;
  /* std::vector<std::pair<size_t, size_t>>::max_size() */
  if (count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matching chain edge count");
  size_t* e = (size_t*)datamunge_alloc(2 * count * sizeof(size_t));
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "matching chain edges");
  for (size_t u = 0; u + 1 < side_size; ++u) {
    /* Store both edges together to avoid incorrect lane pairing with GCC 15 at -O3. */
    const size_t row[] = {u, u, u, u + 1};
    memcpy(e + 4 * u, row, sizeof row);
  }
  e[2 * count - 2] = side_size - 1;
  e[2 * count - 1] = 0;
  *edges = e;
  *edge_count = count;
  return DATAMUNGE_OK;
}

/** @brief Opaque RGB colour. */
static datamunge_plot_RGB hk_rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

/** @brief Whether (u, v) is one of the edges (linear scan, as std::find). */
static int hk_has_edge(const size_t* edges, size_t edge_count, size_t u, size_t v) {
  for (size_t i = 0; i < edge_count; ++i)
    if (edges[2 * i] == u && edges[2 * i + 1] == v) return 1;
  return 0;
}

/** @brief A point layer of @p n points at x = @p x and y = 0, 1, ... */
static datamunge_status hk_column(datamunge_plot_PlotBuilder* p, size_t n, double x, const char* label,
                                  datamunge_plot_RGB color) {
  double* buf = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "matching plot");
  for (size_t i = 0; i < n; ++i) {
    buf[i] = x;
    buf[n + i] = (double)i;
  }
  const datamunge_status s = datamunge_plot_points(p, buf, n, buf + n, n, datamunge_text_of(label), color, 8.);
  datamunge_free(buf);
  return s;
}

datamunge_status datamunge_algorithms_hopcroft_karp_graph_plot(
    datamunge_plot_PlotBuilder* p, size_t n_left, size_t n_right, const size_t* edges, size_t edge_count,
    const size_t* match_left, size_t n_match_left, const size_t* match_right, size_t n_match_right,
    size_t matching_size, datamunge_text title, size_t max_vertices, size_t max_edges) {
  const size_t unmatched = DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED;
  for (size_t i = 0; i < edge_count; ++i)
    if (edges[2 * i] >= n_left || edges[2 * i + 1] >= n_right)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching plot endpoints");
  if (n_match_left != n_left || n_match_right != n_right)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching plot dimensions");
  size_t pairs = 0;
  for (size_t u = 0; u < n_left; ++u) {
    const size_t v = match_left[u];
    if (v == unmatched) continue;
    if (v >= n_right || match_right[v] != u || !hk_has_edge(edges, edge_count, u, v))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching plot left consistency");
    ++pairs;
  }
  for (size_t v = 0; v < n_right; ++v) {
    const size_t u = match_right[v];
    if (u != unmatched && (u >= n_left || match_left[u] != v))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching plot right consistency");
  }
  if (pairs != matching_size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matching plot cardinality");
  if (n_right > SIZE_MAX - n_left) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matching plot vertex overflow");
  const size_t total = n_left + n_right;
  if ((max_vertices && total > max_vertices) || (max_edges && edge_count > max_edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matching plot display cap");

  const double xs[2] = {0., 1.};
  int first = 1;
  for (size_t i = 0; i < edge_count; ++i) {
    const double ys[2] = {(double)edges[2 * i], (double)edges[2 * i + 1]};
    DATAMUNGE_TRY(datamunge_plot_line(p, xs, 2, ys, 2, datamunge_text_of(first ? "eligible" : ""),
                                      hk_rgb(203, 213, 225), 1.));
    first = 0;
  }
  first = 1;
  for (size_t u = 0; u < n_left; ++u)
    if (match_left[u] != unmatched) {
      const double ys[2] = {(double)u, (double)match_left[u]};
      DATAMUNGE_TRY(datamunge_plot_line(p, xs, 2, ys, 2, datamunge_text_of(first ? "matched" : ""),
                                        hk_rgb(37, 99, 235), 4.));
      first = 0;
    }
  if (n_left) DATAMUNGE_TRY(hk_column(p, n_left, 0., "left", hk_rgb(30, 41, 59)));
  if (n_right) DATAMUNGE_TRY(hk_column(p, n_right, 1., "right", hk_rgb(220, 38, 38)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("side: left=0, right=1")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("vertex index")));
  datamunge_plot_PlotSettings* st = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(st, -.3, 1.3));
  return datamunge_plot_PlotSettings_set_y_limits(st, -1., (double)(n_left < n_right ? n_right : n_left) + 2.);
}
