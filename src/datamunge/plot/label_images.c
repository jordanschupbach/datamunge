/** @file label_images.c
 *  @brief Validated one/two-panel discrete label-grid rendering (see label_images.h).
 */
#include <datamunge/plot/label_images.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Length of the decimal text of @p v (std::to_string(int).size()). */
static size_t int_digits(int v) {
  long long u = v;
  size_t n = v < 0 ? 2 : 1;
  if (u < 0) u = -u;
  while (u >= 10) {
    u /= 10;
    ++n;
  }
  return n;
}

static int compare_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

/** @brief Ordinal of @p v among the sorted distinct values @p keys. */
static size_t ordinal(const int* keys, size_t n, int v) {
  size_t lo = 0, len = n;
  while (len > 0) {
    const size_t half = len / 2;
    if (keys[lo + half] < v) {
      lo += half + 1;
      len -= half + 1;
    } else {
      len = half;
    }
  }
  return lo;
}

static int cell(const datamunge_cvec_i32* row, size_t c) { return row->data[(ptrdiff_t)c * row->stride]; }

static datamunge_status draw(const datamunge_plot_LabelImagePanel* panels, size_t count, bool show_labels,
                             const int* keys, size_t n_keys, bool categorical, datamunge_plot_Diagram* d) {
  /* Fixed eight-colour positive-ID cycle; background is handled separately. */
  static const datamunge_plot_RGB palette[8] = {{254, 202, 202, 1.0}, {191, 219, 254, 1.0}, {187, 247, 208, 1.0},
                                                {254, 240, 138, 1.0}, {233, 213, 255, 1.0}, {165, 243, 252, 1.0},
                                                {254, 215, 170, 1.0}, {251, 207, 232, 1.0}};
  static const datamunge_plot_RGB white = {255, 255, 255, 1.0}, ink = {15, 23, 42, 1.0};
  datamunge_plot_DiagramStroke stroke = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  double offset = 0;
  stroke.color.r = 148;
  stroke.color.g = 163;
  stroke.color.b = 184;
  stroke.width = .7;
  for (size_t p = 0; p < count; ++p) {
    const datamunge_plot_LabelImagePanel* panel = &panels[p];
    const size_t cols = panel->n_rows == 0 ? 0 : panel->rows[0].size;
    datamunge_plot_DiagramPoint at;
    at.x = offset + (cols ? (double)(cols - 1) / 2 : 0);
    at.y = 1.25;
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, panel->title, 20, ink));
    for (size_t r = 0; r < panel->n_rows; ++r)
      for (size_t c = 0; c < cols; ++c) {
        const int label = cell(&panel->rows[r], c);
        const double x = offset + (double)c, y = -(double)r;
        const datamunge_plot_RGB fill =
            label ? palette[(categorical ? ordinal(keys, n_keys, label) : (size_t)label - 1) % 8] : white;
        datamunge_plot_DiagramPoint q[4];
        q[0].x = x - .5;
        q[0].y = y - .5;
        q[1].x = x + .5;
        q[1].y = y - .5;
        q[2].x = x + .5;
        q[2].y = y + .5;
        q[3].x = x - .5;
        q[3].y = y + .5;
        DATAMUNGE_TRY(datamunge_plot_Diagram_polygon(d, q, 4, fill, &stroke));
        if (show_labels) {
          char text[16];
          const int n = datamunge_text_snprintf(text, sizeof text, "%d", label);
          at.x = x;
          at.y = y;
          DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, (datamunge_text){text, (size_t)n}, 14, ink));
        }
      }
    offset += (1. < (double)cols ? (double)cols : 1.) + 3;
  }
  return DATAMUNGE_OK;
}

/** @brief Validates and renders (the C++ render()). */
static datamunge_status render(const datamunge_plot_LabelImagePanel* panels, size_t count, bool show_labels,
                               size_t max_cells, bool categorical, datamunge_plot_Diagram** out) {
  size_t total = 0, digits = 1, n_keys = 0;
  int* keys = NULL;
  datamunge_plot_Diagram* d = NULL;
  datamunge_status st;
  double unit;
  for (size_t p = 0; p < count; ++p) {
    const datamunge_plot_LabelImagePanel* panel = &panels[p];
    const size_t cols = panel->n_rows == 0 ? 0 : panel->rows[0].size;
    for (size_t r = 0; r < panel->n_rows; ++r) {
      if (panel->rows[r].size != cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "label grids: ragged rows");
      for (size_t c = 0; c < cols; ++c) {
        const int label = cell(&panel->rows[r], c);
        size_t k;
        if (!categorical && label < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "label grids: negative label");
        k = int_digits(label);
        digits = digits < k ? k : digits;
      }
    }
    if (cols && panel->n_rows > (SIZE_MAX - total) / cols)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "label grids: shape sum overflow");
    total += panel->n_rows * cols;
  }
  if (max_cells && total > max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "label grids: complete cell cap");
  if (categorical && total) {
    /* Sorted distinct nonzero values (the C++ std::map keys). */
    if (total > SIZE_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    keys = (int*)datamunge_alloc(total * sizeof(int));
    if (!keys) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    for (size_t p = 0; p < count; ++p) {
      const size_t cols = panels[p].n_rows == 0 ? 0 : panels[p].rows[0].size;
      for (size_t r = 0; r < panels[p].n_rows; ++r)
        for (size_t c = 0; c < cols; ++c) {
          const int v = cell(&panels[p].rows[r], c);
          if (v) keys[n_keys++] = v;
        }
    }
    if (n_keys) qsort(keys, n_keys, sizeof(int), compare_int);
    {
      size_t kept = 0;
      for (size_t i = 0; i < n_keys; ++i)
        if (kept == 0 || keys[kept - 1] != keys[i]) keys[kept++] = keys[i];
      n_keys = kept;
    }
  }
  if (show_labels) {
    const double wide = 14. * (double)digits * .7 + 16;
    unit = 52. < wide ? wide : 52.;
  } else {
    unit = 52.;
  }
  st = datamunge_plot_Diagram_create(unit, 1100, &d);
  if (st == DATAMUNGE_OK) st = draw(panels, count, show_labels, keys, n_keys, categorical, d);
  datamunge_free(keys);
  if (st != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_diagram_label_images(const datamunge_plot_LabelImagePanel* panels, size_t n,
                                                    bool show_labels, size_t max_cells, datamunge_plot_Diagram** out) {
  if (n == 0 || n > 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "label grids: require one or two panels");
  return render(panels, n, show_labels, max_cells, false, out);
}

datamunge_status datamunge_plot_diagram_value_images(const datamunge_plot_ValueImagePanel* panels, size_t n,
                                                    bool show_values, size_t max_cells, datamunge_plot_Diagram** out) {
  if (n == 0 || n > 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "value grids: require one or two panels");
  return render(panels, n, show_values, max_cells, true, out);
}
