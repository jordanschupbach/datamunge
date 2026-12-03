/** @file birch_plots.c
 *  @brief BIRCH CF-tree drawing (C port of the C++ plot_birch_tree()). */

#include <datamunge/stats/birch_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

#define NONE SIZE_MAX

static double level_y(size_t d) { return -(double)d - 1.0; }

static int by_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : y < x ? 1 : 0;
}

datamunge_status datamunge_stats_plot_birch_tree(datamunge_plot_PlotBuilder* p,
                                                const datamunge_stats_BirchTreeEntry* e, const size_t* counts,
                                                size_t m, const size_t* labels, size_t n_labels) {
  static const datamunge_plot_RGB edge = {148, 163, 184, 1.0}, inner = {51, 65, 85, 1.0},
                                  grey = {148, 163, 184, 1.0}, inner_fill = {51, 65, 85, 0.8};
  size_t leaves = 0, depth = 0, total = 0, q = 0, i, d, biggest = 1, groups = 1, g, ng, ni = 0, ns = 0, nt;
  double *buf = NULL, *x, *sum, *cnt, *ix, *iy, *ir, *lx, *ly, *lr, *ty, rx = 0, rn = 0, scale, median;
  size_t* sizes = NULL;
  datamunge_text* tl = NULL;
  char* names = NULL;
  const datamunge_plot_RGB* pal;
  size_t npal;
  char sub[512], med[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], cluster[48];
  datamunge_status st = DATAMUNGE_OK;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_birch_tree: no entries");
  for (i = 0; i < m; ++i) {
    if (e[i].parent != NONE && e[i].parent >= i)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_birch_tree: parents must precede their children");
    leaves += e[i].leaf != 0, depth = depth < e[i].depth ? e[i].depth : depth;
    if (e[i].parent == NONE) total += counts[i];
  }
  if (n_labels != 0 && n_labels != leaves)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_birch_tree: one label per leaf subcluster");
  if (leaves == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_birch_tree: no leaf subclusters");
  for (i = 0; n_labels != 0 && i < m; ++i)
    if (e[i].leaf && e[i].leaf_index >= n_labels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_birch_tree: leaf index out of range");
  nt = depth + 2;
  buf = (double*)datamunge_alloc((9 * m + nt) * sizeof *buf);
  sizes = (size_t*)datamunge_alloc(m * sizeof *sizes);
  tl = (datamunge_text*)datamunge_alloc(nt * sizeof *tl);
  names = (char*)datamunge_alloc(nt * 32);
  if (!buf || !sizes || !tl || !names) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_birch_tree: out of memory");
    goto done;
  }
  x = buf, sum = x + m, cnt = sum + m, ix = cnt + m, iy = ix + m, ir = iy + m, lx = ir + m, ly = lx + m,
  lr = ly + m, ty = lr + m;
  /* x: leaves in order; inner entries at the mean of their children (children follow parents,
   * so go backwards). */
  for (i = 0; i < m; ++i) x[i] = sum[i] = cnt[i] = 0.0;
  for (i = 0; i < m; ++i)
    if (e[i].leaf) x[i] = (double)(q++);
  for (i = m; i-- > 0;) {
    if (!e[i].leaf) x[i] = cnt[i] > 0 ? sum[i] / cnt[i] : 0.0;
    if (e[i].parent != NONE) sum[e[i].parent] += x[i], cnt[e[i].parent] += 1;
  }
  for (i = 0; i < m; ++i)
    if (e[i].parent == NONE) rx += x[i], rn += 1;
  rx /= rn;
  for (i = 0; i < m; ++i) {
    double ex[2], ey[2];
    ex[0] = e[i].parent == NONE ? rx : x[e[i].parent], ex[1] = x[i];
    ey[0] = e[i].parent == NONE ? 0.0 : level_y(e[i].depth - 1), ey[1] = level_y(e[i].depth);
    CHECK(datamunge_plot_line(p, ex, 2, ey, 2, datamunge_text_of(""), edge, 1.0));
  }
  for (i = 0; i < m; ++i) biggest = biggest < counts[i] ? counts[i] : biggest;
  scale = (double)(total < biggest ? biggest : total);
  {
    const double r0 = 2.0 + 12.0 * sqrt((double)total / scale), y0 = 0.0;
    CHECK(datamunge_plot_bubbles(p, &rx, 1, &y0, 1, &r0, 1, datamunge_text_of("root"), inner));
  }
  for (i = 0; i < m; ++i)
    if (!e[i].leaf)
      ix[ni] = x[i], iy[ni] = level_y(e[i].depth), ir[ni] = 2.0 + 12.0 * sqrt((double)counts[i] / scale), ++ni;
  if (ni != 0) CHECK(datamunge_plot_bubbles(p, ix, ni, iy, ni, ir, ni, datamunge_text_of("inner entries"), inner_fill));
  npal = datamunge_plot_class_palette(&pal);
  for (i = 0; i < n_labels; ++i) groups = groups < labels[i] + 1 ? labels[i] + 1 : groups;
  ng = n_labels == 0 ? 1 : groups;
  for (g = 0; g < ng; ++g) {
    size_t nl = 0;
    for (i = 0; i < m; ++i)
      if (e[i].leaf && (n_labels == 0 || labels[e[i].leaf_index] == g))
        lx[nl] = x[i], ly[nl] = level_y(e[i].depth), lr[nl] = 2.0 + 12.0 * sqrt((double)counts[i] / scale), ++nl;
    if (nl != 0) {
      datamunge_text_snprintf(cluster, sizeof cluster, "cluster %zu", g + 1);
      CHECK(datamunge_plot_bubbles(p, lx, nl, ly, nl, lr, nl,
                                   datamunge_text_of(n_labels == 0 ? "leaf subclusters" : cluster),
                                   n_labels == 0 ? grey : pal[g % npal]));
    }
  }
  for (i = 0; i < m; ++i)
    if (e[i].leaf) sizes[ns++] = counts[i];
  qsort(sizes, ns, sizeof *sizes, by_size);
  median = ns % 2 ? (double)sizes[ns / 2] : 0.5 * (double)(sizes[ns / 2 - 1] + sizes[ns / 2]);
  ty[0] = 0.0, tl[0] = datamunge_text_of("root");
  for (d = 0; d <= depth; ++d) {
    char* s = names + 32 * (d + 1);
    ty[d + 1] = level_y(d);
    if (d == depth)
      tl[d + 1] = datamunge_text_of("leaf entries");
    else {
      datamunge_text_snprintf(s, 32, "level %zu", d + 1);
      tl[d + 1] = datamunge_text_of(s);
    }
  }
  CHECK(datamunge_plot_y_ticks(p, ty, nt, tl, nt));
  {
    const double zero = 0.0;
    const datamunge_text empty = datamunge_text_of("");
    CHECK(datamunge_plot_x_ticks(p, &zero, 1, &empty, 1));
  }
  datamunge_plot_settings(p)->show_grid = false;
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -1, (double)leaves));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), level_y(depth) - 0.6, 0.6));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("BIRCH cluster-feature tree")));
  datamunge_plot_format_value(median, 4, med, sizeof med);
  datamunge_text_snprintf(sub, sizeof sub,
                          "height %zu; %zu entries; %zu leaf subclusters holding %zu observations (largest %zu, "
                          "median %s)",
                          depth + 1, m, leaves, total, sizes[ns - 1], med);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("leaf subclusters, in tree order")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
done:
  datamunge_free(buf);
  datamunge_free(sizes);
  datamunge_free(tl);
  datamunge_free(names);
  return st;
}
