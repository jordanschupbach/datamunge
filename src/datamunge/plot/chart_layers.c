/** @file chart_layers.c
 *  @brief Statistical and geometric chart layers over a plot builder (chart_layers.h): a
 *         literal port of the C++ RPlot chart verbs, writing through the plot.h verbs.
 */
#include <datamunge/plot/chart_layers.h>

#include <datamunge/algorithms/marching_squares.h>
#include <datamunge/base/alloc.h>
#include <datamunge/stats/time_series.h>
#include <datamunge/vector.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/* ================================================================== helpers */

static const double kPi = 3.141592653589793238462643383279502884;

static datamunge_status bad(const char* message) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message);
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* std::min / std::max as libstdc++ defines their results. */
static double min_d(double a, double b) { return b < a ? b : a; }
static double max_d(double a, double b) { return a < b ? b : a; }
static size_t min_z(size_t a, size_t b) { return b < a ? b : a; }
static size_t max_z(size_t a, size_t b) { return a < b ? b : a; }

/* std::lerp for doubles, from the algorithm of P0811R3 ("Well-behaved interpolation for numbers
 * and pointers"): exact at t = 0 and t = 1, monotonic, and consistent when a and b differ in sign. */
static double lerp_d(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (x < b ? x : b);
}

/* std::midpoint for doubles, from the algorithm of P0811R3: (a + b) / 2 without overflow. */
static double midpoint_d(double a, double b) {
  const double lo = 2.2250738585072014e-308 * 2; /* DBL_MIN * 2 */
  const double hi = 1.7976931348623157e308 / 2;  /* DBL_MAX / 2 */
  const double abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static void* alloc_n(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

static datamunge_text empty_text(void) { return datamunge_text_n(NULL, 0); }

static datamunge_plot_RGB rgb(int r, int g, int b, double alpha) {
  datamunge_plot_RGB c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.alpha = alpha;
  return c;
}

/* A borrowed vector with a stride (contiguous arrays have stride 1). */
typedef struct vec {
  const double* d;
  size_t n;
  ptrdiff_t s;
} vec;

static vec V(const double* d, size_t n) {
  vec v;
  v.d = d;
  v.n = n;
  v.s = 1;
  return v;
}

static vec R(const datamunge_cvec_f64* r) {
  vec v;
  v.d = r->data;
  v.n = r->size;
  v.s = r->stride;
  return v;
}

static double at(vec v, size_t i) { return v.d[(ptrdiff_t)i * v.s]; }

/* Aligned, nonempty vectors of finite data coordinates. */
static datamunge_status require_coordinates(const vec* rows, size_t k) {
  const size_t size = rows[0].n;
  for (size_t r = 0; r < k; ++r) {
    bool ok = size != 0 && rows[r].n == size;
    if (ok && rows[r].s == 1) {
      const double* d = rows[r].d;
      for (size_t i = 0; ok && i < size; ++i) ok = isfinite(d[i]);
    } else {
      for (size_t i = 0; ok && i < rows[r].n; ++i) ok = isfinite(at(rows[r], i));
    }
    if (!ok) return bad("plot layer: expected matching nonempty finite coordinate vectors");
  }
  return DATAMUNGE_OK;
}

#define REQUIRE_COORDS(...)                                                  \
  do {                                                                       \
    const vec rows_[] = {__VA_ARGS__};                                       \
    DATAMUNGE_TRY(require_coordinates(rows_, sizeof rows_ / sizeof rows_[0])); \
  } while (0)

/* Strictly increasing values, at least `minimum` of them. */
static datamunge_status require_increasing(vec v, size_t minimum) {
  bool ok = v.n >= minimum;
  for (size_t i = 1; ok && i < v.n; ++i) ok = !(at(v, i - 1) >= at(v, i));
  return ok ? DATAMUNGE_OK : bad("plot layer: expected strictly increasing coordinates");
}

static datamunge_status require_positive(double size) {
  if (!(size > 0) || !isfinite(size)) return bad("plot layer: width must be positive and finite");
  return DATAMUNGE_OK;
}

/* A contiguous copy of a strided row, or the row itself when it is contiguous. */
static datamunge_status contiguous(vec v, const double** out, double** owned) {
  *owned = NULL;
  if (v.s == 1 || v.n == 0) {
    *out = v.d;
    return DATAMUNGE_OK;
  }
  double* c = (double*)alloc_n(v.n, sizeof *c);
  if (!c) return no_memory();
  for (size_t i = 0; i < v.n; ++i) c[i] = at(v, i);
  *out = c;
  *owned = c;
  return DATAMUNGE_OK;
}

/* A disconnected segment layer being built (C++ segment_layer + append_segment). */
typedef struct seg_layer {
  double* x;
  double* y;
  size_t n;
  size_t cap;
  datamunge_plot_RGB color;
  double stroke_width;
} seg_layer;

static datamunge_status seg_init(seg_layer* s, datamunge_plot_RGB color, double stroke_width) {
  memset(s, 0, sizeof *s);
  DATAMUNGE_TRY(require_positive(stroke_width));
  s->color = color;
  s->stroke_width = stroke_width;
  return DATAMUNGE_OK;
}

static void seg_free(seg_layer* s) {
  datamunge_free(s->x);
  datamunge_free(s->y);
  s->x = s->y = NULL;
  s->n = s->cap = 0;
}

static datamunge_status seg_append(seg_layer* s, double x0, double y0, double x1, double y1) {
  if (!(isfinite(x0) && isfinite(y0) && isfinite(x1) && isfinite(y1))) {
    return bad("plot layer: segment coordinates overflowed");
  }
  if (s->n + 2 > s->cap) {
    const size_t cap = s->cap ? s->cap * 2 : 16;
    if (cap > SIZE_MAX / sizeof(double)) return no_memory();
    double* nx = (double*)datamunge_realloc(s->x, cap * sizeof *nx);
    if (!nx) return no_memory();
    s->x = nx;
    double* ny = (double*)datamunge_realloc(s->y, cap * sizeof *ny);
    if (!ny) return no_memory();
    s->y = ny;
    s->cap = cap;
  }
  s->x[s->n] = x0;
  s->x[s->n + 1] = x1;
  s->y[s->n] = y0;
  s->y[s->n + 1] = y1;
  s->n += 2;
  return DATAMUNGE_OK;
}

static datamunge_status seg_add(datamunge_plot_PlotBuilder* p, const seg_layer* s) {
  datamunge_plot_DataSeriesView v = datamunge_plot_DataSeriesView_default();
  v.kind = DATAMUNGE_PLOT_KIND_SEGMENT;
  v.color = s->color;
  v.stroke_width = s->stroke_width;
  v.x = s->x;
  v.nx = s->n;
  v.y = s->y;
  v.ny = s->n;
  return p->vt->add_series(p->self, &v);
}

/* Validates the category/series matrix of grouped and stacked bars. */
static datamunge_status require_bar_groups(vec x, const datamunge_cvec_f64* values, size_t nvalues, size_t nlabels,
                                           double width) {
  DATAMUNGE_TRY(require_positive(width));
  if (nvalues == 0 || (nlabels != 0 && nlabels != nvalues)) {
    return bad("bar groups: expected one label per series or no labels");
  }
  for (size_t j = 0; j < nvalues; ++j) REQUIRE_COORDS(x, R(&values[j]));
  return DATAMUNGE_OK;
}

/* A series colour from the supplied palette (recycled) or the built-in six. */
static datamunge_plot_RGB bar_color(const datamunge_plot_RGB* colors, size_t ncolors, size_t index) {
  static const datamunge_plot_RGB defaults[6] = {{37, 99, 235, 1.0},  {234, 88, 12, 1.0},  {5, 150, 105, 1.0},
                                                 {124, 58, 237, 1.0}, {190, 24, 93, 1.0}, {71, 85, 105, 1.0}};
  return ncolors == 0 ? defaults[index % 6] : colors[index % ncolors];
}

/* Ascending stable merge sort of doubles by `<` (equal values keep their order). */
static void merge_sort_rec(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const double v = a[i];
      size_t j = i;
      while (j > 0 && v < a[j - 1]) {
        a[j] = a[j - 1];
        --j;
      }
      a[j] = v;
    }
    return;
  }
  const size_t h = n / 2;
  merge_sort_rec(a, tmp, h);
  merge_sort_rec(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/* Sorted copy of a sample (stable). */
static datamunge_status sorted_copy(const double* data, size_t n, double** out) {
  double* a = (double*)alloc_n(n, sizeof *a);
  double* tmp = (double*)alloc_n(n, sizeof *tmp);
  if (!a || !tmp) {
    datamunge_free(a);
    datamunge_free(tmp);
    return no_memory();
  }
  if (n) memcpy(a, data, n * sizeof *a);
  merge_sort_rec(a, tmp, n);
  datamunge_free(tmp);
  *out = a;
  return DATAMUNGE_OK;
}

/* Stable merge sort of indices by descending key (std::stable_sort with key[a] > key[b]). */
static void index_sort_desc(size_t* a, size_t* tmp, size_t n, const double* key) {
  if (n < 2) return;
  const size_t h = n / 2;
  index_sort_desc(a, tmp, h, key);
  index_sort_desc(a + h, tmp, n - h, key);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = key[a[j]] > key[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/* Writes v in decimal (std::to_string) to d (room for 20 digits); returns the length. */
static size_t decimal(char* d, size_t v) {
  char tmp[24];
  size_t n = 0;
  do {
    tmp[n++] = (char)('0' + v % 10);
    v /= 10;
  } while (v != 0);
  for (size_t i = 0; i < n; ++i) d[i] = tmp[n - 1 - i];
  return n;
}

/* Single rectangles (rectangles({l}, {b}, {r}, {t}, "", color), with its checks and messages)
   over one prepared polygon view. */
typedef struct {
  datamunge_plot_DataSeriesView view;
  double xs[4], ys[4];
} rect_layer;

static void rect_init(rect_layer* r) {
  r->view = datamunge_plot_DataSeriesView_default();
  r->view.kind = DATAMUNGE_PLOT_KIND_POLYGON;
  r->view.x = r->xs;
  r->view.nx = 4;
  r->view.y = r->ys;
  r->view.ny = 4;
  r->view.filled = true;
}

static datamunge_status one_rectangle(datamunge_plot_PlotBuilder* p, rect_layer* r, double l, double b, double rt,
                                      double t, datamunge_plot_RGB color) {
  if (!isfinite(l) || !isfinite(b) || !isfinite(rt) || !isfinite(t)) {
    return bad("plot layer: expected matching nonempty finite coordinate vectors");
  }
  if (l > rt || b > t) return bad("rectangles: lower bound exceeds upper bound");
  r->xs[0] = l, r->xs[1] = rt, r->xs[2] = rt, r->xs[3] = l;
  r->ys[0] = b, r->ys[1] = b, r->ys[2] = t, r->ys[3] = t;
  r->view.color = color;
  return p->vt->add_series(p->self, &r->view);
}

/* ================================================================== verbs */

datamunge_status datamunge_plot_steps(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                      size_t ny, datamunge_text label, datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(x, nx), V(y, ny));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 1));
  DATAMUNGE_TRY(require_positive(stroke_width));
  const size_t m = 2 * nx - 1;
  double* px = (double*)alloc_n(m, sizeof *px);
  double* py = (double*)alloc_n(m, sizeof *py);
  datamunge_status st = DATAMUNGE_OK;
  if (!px || !py) {
    st = no_memory();
  } else {
    px[0] = x[0];
    py[0] = y[0];
    for (size_t i = 1; i < nx; ++i) {
      px[2 * i - 1] = x[i];
      px[2 * i] = x[i];
      py[2 * i - 1] = y[i - 1];
      py[2 * i] = y[i];
    }
    st = datamunge_plot_line(p, px, m, py, m, label, color, stroke_width);
  }
  datamunge_free(px);
  datamunge_free(py);
  return st;
}

datamunge_status datamunge_plot_stems(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                      size_t ny, double baseline, datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(x, nx), V(y, ny));
  seg_layer s;
  DATAMUNGE_TRY(seg_init(&s, color, stroke_width));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) st = seg_append(&s, x[i], baseline, x[i], y[i]);
  if (st == DATAMUNGE_OK) st = seg_add(p, &s);
  seg_free(&s);
  return st;
}

datamunge_status datamunge_plot_lollipop(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                         size_t ny, double baseline, datamunge_plot_RGB color, double marker_size) {
  DATAMUNGE_TRY(require_positive(marker_size));
  DATAMUNGE_TRY(datamunge_plot_stems(p, x, nx, y, ny, baseline, color, 1.5));
  return datamunge_plot_points(p, x, nx, y, ny, empty_text(), color, marker_size);
}

datamunge_status datamunge_plot_area(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                     size_t ny, double baseline, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(x, nx), V(y, ny));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 2));
  if (!isfinite(baseline)) return bad("area: baseline must be finite");
  const size_t m = nx + 2;
  double* px = (double*)alloc_n(m, sizeof *px);
  double* py = (double*)alloc_n(m, sizeof *py);
  datamunge_status st = DATAMUNGE_OK;
  if (!px || !py) {
    st = no_memory();
  } else {
    memcpy(px, x, nx * sizeof *px);
    memcpy(py, y, ny * sizeof *py);
    px[nx] = x[nx - 1];
    px[nx + 1] = x[0];
    py[nx] = baseline;
    py[nx + 1] = baseline;
    st = datamunge_plot_polygon(p, px, m, py, m, color, true);
  }
  datamunge_free(px);
  datamunge_free(py);
  return st;
}

datamunge_status datamunge_plot_ribbon_outline(const double* x, size_t nx, const double* lower, size_t nlower,
                                               const double* upper, size_t nupper, double* out_x, double* out_y) {
  REQUIRE_COORDS(V(x, nx), V(lower, nlower), V(upper, nupper));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 2));
  for (size_t i = 0; i < nx; ++i) {
    if (lower[i] > upper[i]) return bad("ribbon: lower exceeds upper");
  }
  for (size_t i = 0; i < nx; ++i) {
    out_x[i] = x[i];
    out_y[i] = upper[i];
    out_x[nx + i] = x[nx - 1 - i];
    out_y[nx + i] = lower[nx - 1 - i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_ribbon(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* lower,
                                       size_t nlower, const double* upper, size_t nupper, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(x, nx), V(lower, nlower), V(upper, nupper));
  if (nx > SIZE_MAX / 2) return no_memory();
  const size_t m = 2 * nx;
  double* px = (double*)alloc_n(m, sizeof *px);
  double* py = (double*)alloc_n(m, sizeof *py);
  datamunge_status st = DATAMUNGE_OK;
  if (!px || !py) {
    st = no_memory();
  } else {
    st = datamunge_plot_ribbon_outline(x, nx, lower, nlower, upper, nupper, px, py);
    if (st == DATAMUNGE_OK) st = datamunge_plot_polygon(p, px, m, py, m, color, true);
  }
  datamunge_free(px);
  datamunge_free(py);
  return st;
}

datamunge_status datamunge_plot_error_bars(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                           const double* lower, size_t nlower, const double* upper, size_t nupper,
                                           double cap_width, datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(x, nx), V(lower, nlower), V(upper, nupper));
  if (!(cap_width >= 0) || !isfinite(cap_width)) return bad("error bars: cap width must be finite and nonnegative");
  seg_layer s;
  DATAMUNGE_TRY(seg_init(&s, color, stroke_width));
  const double half = cap_width / 2;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    if (lower[i] > upper[i]) {
      st = bad("error bars: lower exceeds upper");
      break;
    }
    st = seg_append(&s, x[i], lower[i], x[i], upper[i]);
    if (st == DATAMUNGE_OK && cap_width > 0) {
      st = seg_append(&s, x[i] - half, lower[i], x[i] + half, lower[i]);
      if (st == DATAMUNGE_OK) st = seg_append(&s, x[i] - half, upper[i], x[i] + half, upper[i]);
    }
  }
  if (st == DATAMUNGE_OK) st = seg_add(p, &s);
  seg_free(&s);
  return st;
}

/* The layers of rectangles() after its validation: one filled polygon per rectangle, the label
   on the first. */
static datamunge_status emit_rectangles(datamunge_plot_PlotBuilder* p, const double* left, const double* bottom,
                                        const double* right, const double* top, size_t n, datamunge_text label,
                                        datamunge_plot_RGB color) {
  double xs[4], ys[4];
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_POLYGON;
  s.x = xs;
  s.nx = 4;
  s.y = ys;
  s.ny = 4;
  s.color = color;
  s.filled = true;
  p->vt->reserve_series(p->self, n);
  for (size_t i = 0; i < n; ++i) {
    xs[0] = left[i], xs[1] = right[i], xs[2] = right[i], xs[3] = left[i];
    ys[0] = bottom[i], ys[1] = bottom[i], ys[2] = top[i], ys[3] = top[i];
    s.label = i == 0 ? label : empty_text();
    DATAMUNGE_TRY(p->vt->add_series(p->self, &s));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_rectangles(datamunge_plot_PlotBuilder* p, const double* left, size_t nleft,
                                           const double* bottom, size_t nbottom, const double* right, size_t nright,
                                           const double* top, size_t ntop, datamunge_text label,
                                           datamunge_plot_RGB color) {
  const size_t n = nleft;
  if (n == 0 || nbottom != n || nright != n || ntop != n) {
    return bad("plot layer: expected matching nonempty finite coordinate vectors");
  }
  /* One pass: every value finite (checked first, as before), then lower <= upper everywhere. */
  bool finite = true, ordered = true;
  for (size_t i = 0; i < n; ++i) {
    finite &= isfinite(left[i]) & isfinite(bottom[i]) & isfinite(right[i]) & isfinite(top[i]);
    ordered &= !(left[i] > right[i]) & !(bottom[i] > top[i]);
  }
  if (!finite) return bad("plot layer: expected matching nonempty finite coordinate vectors");
  if (!ordered) return bad("rectangles: lower bound exceeds upper bound");
  return emit_rectangles(p, left, bottom, right, top, nleft, label, color);
}

datamunge_status datamunge_plot_horizontal_bars(datamunge_plot_PlotBuilder* p, const double* positions,
                                                size_t npositions, const double* values, size_t nvalues,
                                                datamunge_text label, datamunge_plot_RGB color, double bar_height) {
  REQUIRE_COORDS(V(positions, npositions), V(values, nvalues));
  DATAMUNGE_TRY(require_positive(bar_height));
  const size_t n = npositions;
  double* buf = (double*)alloc_n(n, 4 * sizeof *buf);
  if (!buf) return no_memory();
  double *left = buf, *right = buf + n, *bottom = buf + 2 * n, *top = buf + 3 * n;
  for (size_t i = 0; i < n; ++i) {
    left[i] = min_d(0.0, values[i]);
    right[i] = max_d(0.0, values[i]);
    bottom[i] = positions[i] - bar_height / 2;
    top[i] = positions[i] + bar_height / 2;
  }
  const datamunge_status st = datamunge_plot_rectangles(p, left, n, bottom, n, right, n, top, n, label, color);
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_plot_grouped_bars(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                             const datamunge_cvec_f64* values, size_t nvalues,
                                             const datamunge_text* labels, size_t nlabels,
                                             const datamunge_plot_RGB* colors, size_t ncolors, double group_width) {
  DATAMUNGE_TRY(require_bar_groups(V(x, nx), values, nvalues, nlabels, group_width));
  const double width = group_width / (double)nvalues;
  DATAMUNGE_TRY(require_positive(width));
  for (size_t i = 0; i < nx; ++i) {
    const double center = x[i];
    if (!isfinite(center - group_width / 2) || !isfinite(center + group_width / 2)) {
      return bad("grouped bars: group bounds overflowed");
    }
  }
  double* positions = (double*)alloc_n(nx, sizeof *positions);
  if (!positions) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < nvalues && st == DATAMUNGE_OK; ++j) {
    const double offset = ((double)j + .5) * width - group_width / 2;
    for (size_t i = 0; i < nx; ++i) positions[i] = x[i] + offset;
    const double* row = NULL;
    double* owned = NULL;
    st = contiguous(R(&values[j]), &row, &owned);
    if (st != DATAMUNGE_OK) break;
    st = datamunge_plot_bars(p, positions, nx, row, values[j].size, nlabels == 0 ? empty_text() : labels[j],
                             bar_color(colors, ncolors, j), width);
    datamunge_free(owned);
  }
  datamunge_free(positions);
  return st;
}

datamunge_status datamunge_plot_stacked_bars(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                             const datamunge_cvec_f64* values, size_t nvalues,
                                             const datamunge_text* labels, size_t nlabels,
                                             const datamunge_plot_RGB* colors, size_t ncolors, double bar_width) {
  DATAMUNGE_TRY(require_bar_groups(V(x, nx), values, nvalues, nlabels, bar_width));
  if (nvalues > SIZE_MAX / 2 || nx > SIZE_MAX / (2 * nvalues + 4)) return no_memory();
  double* buf = (double*)alloc_n(nx * (2 * nvalues + 4), sizeof *buf);
  if (!buf) return no_memory();
  double *left = buf, *right = buf + nx, *positive = buf + 2 * nx, *negative = buf + 3 * nx;
  double* bottom = buf + 4 * nx;           /* nvalues rows of nx */
  double* top = bottom + nvalues * nx;     /* nvalues rows of nx */
  for (size_t i = 0; i < nx; ++i) {
    left[i] = x[i] - bar_width / 2;
    right[i] = x[i] + bar_width / 2;
    positive[i] = 0.0;
    negative[i] = 0.0;
  }
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < nvalues && st == DATAMUNGE_OK; ++j) {
    const vec row = R(&values[j]);
    for (size_t i = 0; i < nx; ++i) {
      const double value = at(row, i);
      double* total = value < 0 ? &negative[i] : &positive[i];
      const double previous = *total;
      *total += value;
      bottom[j * nx + i] = min_d(previous, *total);
      top[j * nx + i] = max_d(previous, *total);
    }
    const vec rows[4] = {V(left, nx), V(right, nx), V(bottom + j * nx, nx), V(top + j * nx, nx)};
    st = require_coordinates(rows, 4);
  }
  if (st == DATAMUNGE_OK) p->vt->reserve_series(p->self, nvalues * nx);
  for (size_t j = 0; j < nvalues && st == DATAMUNGE_OK; ++j) {
    /* rectangles() without its checks: the loop above validated these four rows, and
       left <= right (x -+ width / 2) and bottom <= top (min, max) hold for finite values. */
    st = emit_rectangles(p, left, bottom + j * nx, right, top + j * nx, nx, nlabels == 0 ? empty_text() : labels[j],
                         bar_color(colors, ncolors, j));
  }
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_plot_waterfall(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                          const double* changes, size_t nchanges, double bar_width,
                                          datamunge_plot_RGB increase, datamunge_plot_RGB decrease) {
  REQUIRE_COORDS(V(x, nx), V(changes, nchanges));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 1));
  DATAMUNGE_TRY(require_positive(bar_width));
  double* buf = (double*)alloc_n(nx, 4 * sizeof *buf);
  if (!buf) return no_memory();
  double *left = buf, *right = buf + nx, *bottom = buf + 2 * nx, *top = buf + 3 * nx;
  double total = 0;
  for (size_t i = 0; i < nx; ++i) {
    const double next = total + changes[i];
    left[i] = x[i] - bar_width / 2;
    right[i] = x[i] + bar_width / 2;
    bottom[i] = min_d(total, next);
    top[i] = max_d(total, next);
    total = next;
  }
  const vec rows[4] = {V(left, nx), V(right, nx), V(bottom, nx), V(top, nx)};
  datamunge_status st = require_coordinates(rows, 4);
  rect_layer rl;
  rect_init(&rl);
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    st = one_rectangle(p, &rl, left[i], bottom[i], right[i], top[i], changes[i] < 0 ? decrease : increase);
  }
  datamunge_free(buf);
  return st;
}

datamunge_status datamunge_plot_ecdf(datamunge_plot_PlotBuilder* p, const double* sample, size_t n,
                                     datamunge_text label, datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(sample, n));
  DATAMUNGE_TRY(require_positive(stroke_width));
  double* sorted = NULL;
  DATAMUNGE_TRY(sorted_copy(sample, n, &sorted));
  double* x = (double*)alloc_n(n, 2 * sizeof *x);
  double* y = (double*)alloc_n(n, 2 * sizeof *y);
  datamunge_status st = DATAMUNGE_OK;
  if (!x || !y) {
    st = no_memory();
  } else {
    size_t m = 0;
    double previous = 0;
    for (size_t first = 0; first < n;) {
      size_t last = first + 1;
      while (last < n && !(sorted[first] < sorted[last])) ++last; /* std::upper_bound */
      const double cumulative = (double)last / (double)n;
      x[m] = sorted[first];
      x[m + 1] = sorted[first];
      y[m] = previous;
      y[m + 1] = cumulative;
      m += 2;
      previous = cumulative;
      first = last;
    }
    st = datamunge_plot_line(p, x, m, y, m, label, color, stroke_width);
  }
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(sorted);
  return st;
}

datamunge_status datamunge_plot_rug(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, double bottom,
                                    double top, datamunge_plot_RGB color) {
  if (bottom == top) return bad("rug: tick endpoints must differ");
  double* tops = (double*)alloc_n(nx, sizeof *tops);
  if (!tops) return no_memory();
  for (size_t i = 0; i < nx; ++i) tops[i] = top;
  const datamunge_status st = datamunge_plot_stems(p, x, nx, tops, nx, bottom, color, 1.0);
  datamunge_free(tops);
  return st;
}

datamunge_status datamunge_plot_bubbles(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                        size_t ny, const double* radii, size_t nradii, datamunge_text label,
                                        datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(x, nx), V(y, ny), V(radii, nradii));
  for (size_t i = 0; i < nradii; ++i) {
    if (radii[i] < 0) return bad("bubbles: radii must be nonnegative");
  }
  for (size_t i = 0; i < nx; ++i) {
    if (radii[i] > 0) {
      DATAMUNGE_TRY(datamunge_plot_points(p, &x[i], 1, &y[i], 1, label, color, radii[i]));
      label = empty_text();
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_arrows(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                       size_t ny, const double* dx, size_t ndx, const double* dy, size_t ndy,
                                       double head_fraction, datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(x, nx), V(y, ny), V(dx, ndx), V(dy, ndy));
  if (!(head_fraction >= 0 && head_fraction <= 1)) return bad("arrows: head fraction must be in [0, 1]");
  seg_layer s;
  DATAMUNGE_TRY(seg_init(&s, color, stroke_width));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    if (dx[i] == 0 && dy[i] == 0) continue;
    const double end_x = x[i] + dx[i];
    const double end_y = y[i] + dy[i];
    st = seg_append(&s, x[i], y[i], end_x, end_y);
    if (st != DATAMUNGE_OK || head_fraction == 0) continue;
    const double back_x = end_x - dx[i] * head_fraction;
    const double back_y = end_y - dy[i] * head_fraction;
    const double side_x = dy[i] * head_fraction / 2;
    const double side_y = dx[i] * head_fraction / 2;
    st = seg_append(&s, end_x, end_y, back_x + side_x, back_y - side_y);
    if (st == DATAMUNGE_OK) st = seg_append(&s, end_x, end_y, back_x - side_x, back_y + side_y);
  }
  if (st == DATAMUNGE_OK && s.n != 0) st = seg_add(p, &s);
  seg_free(&s);
  return st;
}

/* Data coordinate of a fractional grid index along an increasing axis. */
static double map_axis(const double* axis, size_t n, double index) {
  const size_t lo = min_z((size_t)index, n - 2);
  return lerp_d(axis[lo], axis[lo + 1], index - (double)lo);
}

datamunge_status datamunge_plot_contour(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                        size_t ny, const datamunge_cvec_f64* z, size_t nz, double level,
                                        datamunge_plot_RGB color, double stroke_width) {
  REQUIRE_COORDS(V(x, nx));
  REQUIRE_COORDS(V(y, ny));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 2));
  DATAMUNGE_TRY(require_increasing(V(y, ny), 2));
  bool shape_ok = nz == ny;
  for (size_t j = 0; shape_ok && j < nz; ++j) shape_ok = z[j].size == nx;
  if (!shape_ok) return bad("contour: grid must have y rows of x samples");
  seg_layer s;
  DATAMUNGE_TRY(seg_init(&s, color, stroke_width));
  if (nz > SIZE_MAX / nx) return no_memory();
  double* grid = (double*)alloc_n(nz * nx, sizeof *grid);
  if (!grid) return no_memory();
  for (size_t j = 0; j < nz; ++j) {
    for (size_t i = 0; i < nx; ++i) grid[j * nx + i] = at(R(&z[j]), i);
  }
  datamunge_algorithms_MarchingSquaresAnalysis a;
  memset(&a, 0, sizeof a);
  datamunge_status st = datamunge_algorithms_marching_squares_analyze(
      grid, nz, nx, level, DATAMUNGE_ALGORITHMS_MARCHING_ABOVE_DISCONNECTED, &a);
  datamunge_free(grid);
  for (size_t k = 0; k < a.segment_count && st == DATAMUNGE_OK; ++k) {
    const double* e = a.segments[k].v;
    st = seg_append(&s, map_axis(x, nx, e[0]), map_axis(y, ny, e[1]), map_axis(x, nx, e[2]), map_axis(y, ny, e[3]));
  }
  datamunge_algorithms_MarchingSquaresAnalysis_free(&a);
  if (st == DATAMUNGE_OK && s.n != 0) st = seg_add(p, &s);
  seg_free(&s);
  return st;
}

/* Aligned quotes with bodies inside their low/high and finite candle bounds. */
static datamunge_status validate_quotes(const double* x, size_t nx, const double* open, size_t nopen,
                                        const double* high, size_t nhigh, const double* low, size_t nlow,
                                        const double* close, size_t nclose, double width) {
  REQUIRE_COORDS(V(x, nx), V(open, nopen), V(high, nhigh), V(low, nlow), V(close, nclose));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 1));
  DATAMUNGE_TRY(require_positive(width));
  for (size_t i = 0; i < nx; ++i) {
    if (low[i] > min_d(open[i], close[i]) || high[i] < max_d(open[i], close[i]) || !isfinite(x[i] - width / 2) ||
        !isfinite(x[i] + width / 2)) {
      return bad("financial chart: quote lies outside its low/high or has invalid bounds");
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_candlesticks(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                             const double* open, size_t nopen, const double* high, size_t nhigh,
                                             const double* low, size_t nlow, const double* close, size_t nclose,
                                             double width, datamunge_plot_RGB rising, datamunge_plot_RGB falling) {
  DATAMUNGE_TRY(validate_quotes(x, nx, open, nopen, high, nhigh, low, nlow, close, nclose, width));
  seg_layer up, down;
  DATAMUNGE_TRY(seg_init(&up, rising, 1.5));
  DATAMUNGE_TRY(seg_init(&down, falling, 1.5));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    seg_layer* wicks = close[i] < open[i] ? &down : &up;
    st = seg_append(wicks, x[i], low[i], x[i], high[i]);
    if (st == DATAMUNGE_OK && close[i] == open[i]) {
      st = seg_append(wicks, x[i] - width / 2, open[i], x[i] + width / 2, open[i]);
    }
  }
  if (st == DATAMUNGE_OK && up.n != 0) st = seg_add(p, &up);
  if (st == DATAMUNGE_OK && down.n != 0) st = seg_add(p, &down);
  seg_free(&up);
  seg_free(&down);
  rect_layer rl;
  rect_init(&rl);
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    if (close[i] == open[i]) continue;
    st = one_rectangle(p, &rl, x[i] - width / 2, min_d(open[i], close[i]), x[i] + width / 2, max_d(open[i], close[i]),
                       close[i] < open[i] ? falling : rising);
  }
  return st;
}

datamunge_status datamunge_plot_ohlc(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* open,
                                     size_t nopen, const double* high, size_t nhigh, const double* low, size_t nlow,
                                     const double* close, size_t nclose, double width, datamunge_plot_RGB rising,
                                     datamunge_plot_RGB falling) {
  DATAMUNGE_TRY(validate_quotes(x, nx, open, nopen, high, nhigh, low, nlow, close, nclose, width));
  seg_layer up, down;
  DATAMUNGE_TRY(seg_init(&up, rising, 2.0));
  DATAMUNGE_TRY(seg_init(&down, falling, 2.0));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    seg_layer* strokes = close[i] < open[i] ? &down : &up;
    st = seg_append(strokes, x[i], low[i], x[i], high[i]);
    if (st == DATAMUNGE_OK) st = seg_append(strokes, x[i] - width / 2, open[i], x[i], open[i]);
    if (st == DATAMUNGE_OK) st = seg_append(strokes, x[i], close[i], x[i] + width / 2, close[i]);
  }
  if (st == DATAMUNGE_OK && up.n != 0) st = seg_add(p, &up);
  if (st == DATAMUNGE_OK && down.n != 0) st = seg_add(p, &down);
  seg_free(&up);
  seg_free(&down);
  return st;
}

datamunge_status datamunge_plot_dumbbell(datamunge_plot_PlotBuilder* p, const double* positions, size_t npositions,
                                         const double* start, size_t nstart, const double* end, size_t nend,
                                         datamunge_plot_RGB first, datamunge_plot_RGB second) {
  REQUIRE_COORDS(V(positions, npositions), V(start, nstart), V(end, nend));
  DATAMUNGE_TRY(datamunge_plot_segments(p, start, nstart, positions, npositions, end, nend, positions, npositions,
                                        rgb(100, 116, 139, 1.0), 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(p, start, nstart, positions, npositions, empty_text(), first, 4.0));
  return datamunge_plot_points(p, end, nend, positions, npositions, empty_text(), second, 4.0);
}

datamunge_status datamunge_plot_dot_stack(datamunge_plot_PlotBuilder* p, const double* sample, size_t n,
                                          datamunge_plot_RGB color, double marker_size) {
  REQUIRE_COORDS(V(sample, n));
  DATAMUNGE_TRY(require_positive(marker_size));
  double* sorted = NULL;
  DATAMUNGE_TRY(sorted_copy(sample, n, &sorted));
  double* height = (double*)alloc_n(n, sizeof *height);
  datamunge_status st = DATAMUNGE_OK;
  if (!height) {
    st = no_memory();
  } else {
    for (size_t i = 0; i < n; ++i) height[i] = 1.0;
    for (size_t i = 1; i < n; ++i) {
      if (sorted[i] == sorted[i - 1]) height[i] = height[i - 1] + 1;
    }
    st = datamunge_plot_points(p, sorted, n, height, n, empty_text(), color, marker_size);
  }
  datamunge_free(height);
  datamunge_free(sorted);
  return st;
}

datamunge_status datamunge_plot_population_pyramid(datamunge_plot_PlotBuilder* p, const double* positions,
                                                   size_t npositions, const double* left, size_t nleft,
                                                   const double* right, size_t nright, datamunge_text left_label,
                                                   datamunge_text right_label, double bar_height) {
  REQUIRE_COORDS(V(positions, npositions), V(left, nleft), V(right, nright));
  for (size_t i = 0; i < nleft; ++i) {
    if (left[i] < 0) return bad("population pyramid: counts must be nonnegative");
  }
  for (size_t i = 0; i < nright; ++i) {
    if (right[i] < 0) return bad("population pyramid: counts must be nonnegative");
  }
  double* negative = (double*)alloc_n(nleft, sizeof *negative);
  if (!negative) return no_memory();
  for (size_t i = 0; i < nleft; ++i) negative[i] = -left[i];
  datamunge_status st = datamunge_plot_horizontal_bars(p, positions, npositions, negative, nleft, left_label,
                                                       rgb(37, 99, 235, 1.0), bar_height);
  datamunge_free(negative);
  DATAMUNGE_TRY(st);
  return datamunge_plot_horizontal_bars(p, positions, npositions, right, nright, right_label, rgb(234, 88, 12, 1.0),
                                        bar_height);
}

datamunge_status datamunge_plot_frequency_polygon(datamunge_plot_PlotBuilder* p, const double* sample, size_t n,
                                                  size_t bins, datamunge_plot_RGB color) {
  datamunge_plot_RPlot* histogram = NULL;
  DATAMUNGE_TRY(datamunge_plot_RPlot_create(&histogram));
  datamunge_plot_PlotBuilder hb = datamunge_plot_RPlot_builder(histogram);
  datamunge_status st = datamunge_plot_hist(&hb, sample, n, bins, empty_text(), rgb(96, 165, 250, 1.0));
  double* x = NULL;
  double* y = NULL;
  size_t m = 0;
  if (st == DATAMUNGE_OK) {
    datamunge_plot_DataSeriesView bars;
    hb.vt->series_at(hb.self, 0, &bars);
    m = bars.nx + 2;
    x = (double*)alloc_n(m, sizeof *x);
    y = (double*)alloc_n(bars.ny + 2, sizeof *y);
    if (!x || !y) {
      st = no_memory();
    } else {
      x[0] = bars.x[0] - bars.bar_width;
      memcpy(x + 1, bars.x, bars.nx * sizeof *x);
      x[m - 1] = bars.x[bars.nx - 1] + bars.bar_width;
      y[0] = 0;
      memcpy(y + 1, bars.y, bars.ny * sizeof *y);
      y[bars.ny + 1] = 0;
      const vec rows[2] = {V(x, m), V(y, bars.ny + 2)};
      st = require_coordinates(rows, 2);
      if (st == DATAMUNGE_OK) st = datamunge_plot_line(p, x, m, y, bars.ny + 2, empty_text(), color, 2.0);
    }
  }
  datamunge_free(x);
  datamunge_free(y);
  datamunge_plot_RPlot_free(histogram);
  return st;
}

/* qqplot's `size` quantiles of a sorted sample. */
static void qq_quantiles(const double* sorted, size_t n, size_t size, double* out) {
  for (size_t i = 0; i + 1 < size; ++i) {
    const double position = ((double)i / (double)(size - 1)) * (double)(n - 1);
    const size_t j = (size_t)position;
    out[i] = lerp_d(sorted[j], sorted[min_z(j + 1, n - 1)], position - (double)j);
  }
  out[size - 1] = sorted[n - 1];
}

datamunge_status datamunge_plot_qqplot(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                       size_t ny, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(x, nx));
  REQUIRE_COORDS(V(y, ny));
  const size_t size = min_z(nx, ny);
  if (size < 2) return bad("qqplot: need at least two values per sample");
  double *sx = NULL, *sy = NULL;
  DATAMUNGE_TRY(sorted_copy(x, nx, &sx));
  datamunge_status st = sorted_copy(y, ny, &sy);
  double* qx = NULL;
  double* qy = NULL;
  if (st == DATAMUNGE_OK) {
    qx = (double*)alloc_n(size, sizeof *qx);
    qy = (double*)alloc_n(size, sizeof *qy);
    if (!qx || !qy) st = no_memory();
  }
  if (st == DATAMUNGE_OK) {
    qq_quantiles(sx, nx, size, qx);
    qq_quantiles(sy, ny, size, qy);
    st = datamunge_plot_points(p, qx, size, qy, size, empty_text(), color, 4.0);
  }
  datamunge_free(qx);
  datamunge_free(qy);
  datamunge_free(sx);
  datamunge_free(sy);
  return st;
}

datamunge_status datamunge_plot_bland_altman(datamunge_plot_PlotBuilder* p, const double* first, size_t nfirst,
                                             const double* second, size_t nsecond, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(first, nfirst), V(second, nsecond));
  if (nfirst < 2) return bad("Bland\xE2\x80\x93" "Altman: need at least two pairs");
  const size_t n = nfirst;
  double* means = (double*)alloc_n(n, sizeof *means);
  double* differences = (double*)alloc_n(n, sizeof *differences);
  datamunge_status st = DATAMUNGE_OK;
  if (!means || !differences) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    means[i] = midpoint_d(first[i], second[i]);
    differences[i] = first[i] - second[i];
  }
  {
    const vec rows[2] = {V(means, n), V(differences, n)};
    st = require_coordinates(rows, 2);
    if (st != DATAMUNGE_OK) goto done;
  }
  {
    const double bias = datamunge_vector_mean(differences, n);
    const double spread = 1.96 * datamunge_vector_sd(differences, n);
    const double lower = bias - spread;
    const double upper = bias + spread;
    if (!isfinite(lower) || !isfinite(upper)) {
      st = bad("Bland\xE2\x80\x93" "Altman: agreement limits are not finite");
      goto done;
    }
    /* std::ranges::minmax: the first smallest and the last largest. */
    double lo = differences[0], hi = differences[0];
    for (size_t i = 1; i < n; ++i) {
      if (differences[i] < lo) lo = differences[i];
      if (!(differences[i] < hi)) hi = differences[i];
    }
    if (min_d(lo, lower) < max_d(hi, upper)) {
      st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), min_d(lo, lower), max_d(hi, upper));
      if (st != DATAMUNGE_OK) goto done;
    }
    st = datamunge_plot_points(p, means, n, differences, n, empty_text(), color, 4.0);
    if (st == DATAMUNGE_OK) st = datamunge_plot_abline(p, bias, 0.0, rgb(0, 0, 0, 1.0), 1.0);
    if (st == DATAMUNGE_OK) st = datamunge_plot_abline(p, lower, 0.0, rgb(100, 116, 139, 1.0), 1.0);
    if (st == DATAMUNGE_OK) st = datamunge_plot_abline(p, upper, 0.0, rgb(100, 116, 139, 1.0), 1.0);
  }
done:
  datamunge_free(means);
  datamunge_free(differences);
  return st;
}

datamunge_status datamunge_plot_autocorrelation(datamunge_plot_PlotBuilder* p, const double* sample, size_t n,
                                                size_t max_lag, bool partial, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(sample, n));
  double* values = NULL;
  const size_t count = partial ? max_lag : max_lag + 1;
  DATAMUNGE_TRY(partial ? datamunge_stats_pacf(sample, n, max_lag, &values)
                        : datamunge_stats_acf(sample, n, max_lag, &values));
  double* lags = (double*)alloc_n(count, sizeof *lags);
  datamunge_status st = DATAMUNGE_OK;
  if (!lags) {
    st = no_memory();
  } else {
    for (size_t i = 0; i < count; ++i) lags[i] = (partial ? 1.0 : 0.0) + (double)i; /* std::iota */
    st = datamunge_plot_stems(p, lags, count, values, count, 0, color, 2.0);
  }
  datamunge_free(lags);
  datamunge_free(values);
  return st;
}

datamunge_status datamunge_plot_forest(datamunge_plot_PlotBuilder* p, const double* positions, size_t npositions,
                                       const double* estimate, size_t nestimate, const double* lower, size_t nlower,
                                       const double* upper, size_t nupper, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(positions, npositions), V(estimate, nestimate), V(lower, nlower), V(upper, nupper));
  for (size_t i = 0; i < npositions; ++i) {
    if (estimate[i] < lower[i] || estimate[i] > upper[i]) return bad("forest: estimate must lie within its interval");
  }
  DATAMUNGE_TRY(
      datamunge_plot_segments(p, lower, nlower, positions, npositions, upper, nupper, positions, npositions, color, 2.0));
  return datamunge_plot_points(p, estimate, nestimate, positions, npositions, empty_text(), color, 4.0);
}

datamunge_status datamunge_plot_pareto(datamunge_plot_PlotBuilder* p, const double* counts, size_t n,
                                       const datamunge_text* labels, size_t nlabels, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(counts, n));
  double total = 0.0;
  double smallest = counts[0];
  for (size_t i = 0; i < n; ++i) total = total + counts[i];
  for (size_t i = 1; i < n; ++i) {
    if (counts[i] < smallest) smallest = counts[i];
  }
  if (!(total > 0.0) || !isfinite(total) || smallest < 0.0 || (nlabels != 0 && nlabels != n)) {
    return bad("pareto: expected nonnegative weights, positive total and one label per category");
  }
  size_t* order = (size_t*)alloc_n(n, sizeof *order);
  size_t* tmp = (size_t*)alloc_n(n, sizeof *tmp);
  double* buf = (double*)alloc_n(n, 3 * sizeof *buf);
  datamunge_text* names = (datamunge_text*)alloc_n(n, sizeof *names);
  char* digits = (char*)alloc_n(n, 24);
  datamunge_status st = DATAMUNGE_OK;
  if (!order || !tmp || !buf || !names || !digits) {
    st = no_memory();
  } else {
    for (size_t i = 0; i < n; ++i) order[i] = i;
    index_sort_desc(order, tmp, n, counts);
    double *x = buf, *share = buf + n, *cumulative = buf + 2 * n;
    double running = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const size_t index = order[k];
      x[k] = (double)k;
      share[k] = 100 * (counts[index] / total);
      running += counts[index];
      cumulative[k] = 100 * (running / total);
      if (nlabels == 0) {
        char* d = digits + 24 * k;
        names[k] = datamunge_text_n(d, decimal(d, index + 1));
      } else {
        names[k] = labels[index];
      }
    }
    cumulative[n - 1] = 100.0;
    st = datamunge_plot_bars(p, x, n, share, n, empty_text(), color, 0.8);
    if (st == DATAMUNGE_OK) st = datamunge_plot_line(p, x, n, cumulative, n, empty_text(), rgb(234, 88, 12, 1.0), 2.0);
    if (st == DATAMUNGE_OK) st = datamunge_plot_x_tick_labels(p, names, n);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 100);
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Percent"));
  }
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(buf);
  datamunge_free(names);
  datamunge_free(digits);
  return st;
}

datamunge_status datamunge_plot_stacked_area(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                             const datamunge_cvec_f64* values, size_t nvalues,
                                             const datamunge_plot_RGB* colors, size_t ncolors) {
  DATAMUNGE_TRY(require_bar_groups(V(x, nx), values, nvalues, 0, 1.0));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 2));
  if (nx > SIZE_MAX / (nvalues + 5)) return no_memory();
  double* zero = (double*)alloc_n(nx * (nvalues + 5), sizeof *zero);
  if (!zero) return no_memory();
  double* boundaries = zero + nx;               /* nvalues rows of nx */
  double* outline = boundaries + nvalues * nx; /* one ribbon's 2nx x then 2nx y, reused */
  for (size_t i = 0; i < nx; ++i) zero[i] = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < nvalues && st == DATAMUNGE_OK; ++j) {
    const vec row = R(&values[j]);
    const double* lower = j == 0 ? zero : boundaries + (j - 1) * nx;
    double* b = boundaries + j * nx;
    for (size_t i = 0; i < nx; ++i) b[i] = at(row, i);
    for (size_t i = 0; i < nx; ++i) {
      b[i] += lower[i];
      if (at(row, i) < 0 || !isfinite(b[i])) {
        st = bad("stacked area: heights must be nonnegative and cumulative bounds finite");
        break;
      }
    }
  }
  for (size_t j = 0; j < nvalues && st == DATAMUNGE_OK; ++j) {
    /* ribbon(), with one outline buffer for all the bands. */
    st = datamunge_plot_ribbon_outline(x, nx, j == 0 ? zero : boundaries + (j - 1) * nx, nx, boundaries + j * nx, nx,
                                       outline, outline + 2 * nx);
    if (st == DATAMUNGE_OK) {
      st = datamunge_plot_polygon(p, outline, 2 * nx, outline + 2 * nx, 2 * nx, bar_color(colors, ncolors, j), true);
    }
  }
  datamunge_free(zero);
  return st;
}

datamunge_status datamunge_plot_parallel_coordinates(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* rows,
                                                     size_t nrows, const datamunge_text* labels, size_t nlabels,
                                                     datamunge_plot_RGB color) {
  if (nrows == 0 || rows[0].size < 2 || (nlabels != 0 && nlabels != rows[0].size)) {
    return bad("parallel coordinates: need two or more axes with matching labels");
  }
  const size_t size = rows[0].size;
  for (size_t r = 0; r < nrows; ++r) {
    bool ok = rows[r].size == size;
    for (size_t i = 0; ok && i < rows[r].size; ++i) {
      const double value = at(R(&rows[r]), i);
      ok = value >= 0 && value <= 1;
    }
    if (!ok) return bad("parallel coordinates: each row must have one normalized value per axis");
  }
  double* buf = (double*)alloc_n(size, 3 * sizeof *buf);
  if (!buf) return no_memory();
  double *axes = buf, *zero = buf + size, *one = buf + 2 * size;
  for (size_t i = 0; i < size; ++i) {
    axes[i] = (double)i;
    zero[i] = 0.0;
    one[i] = 1.0;
  }
  datamunge_status st =
      datamunge_plot_segments(p, axes, size, zero, size, axes, size, one, size, rgb(148, 163, 184, 1.0), 1.0);
  for (size_t r = 0; r < nrows && st == DATAMUNGE_OK; ++r) {
    const double* row = NULL;
    double* owned = NULL;
    st = contiguous(R(&rows[r]), &row, &owned);
    if (st == DATAMUNGE_OK) st = datamunge_plot_line(p, axes, size, row, size, empty_text(), color, 2.0);
    datamunge_free(owned);
  }
  datamunge_free(buf);
  if (st == DATAMUNGE_OK && nlabels != 0) st = datamunge_plot_x_tick_labels(p, labels, nlabels);
  if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1);
  if (st == DATAMUNGE_OK) datamunge_plot_settings(p)->show_grid = false;
  return st;
}

datamunge_status datamunge_plot_ternary(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* values,
                                        size_t nvalues, const datamunge_text* labels, size_t nlabels,
                                        datamunge_plot_RGB color) {
  if (nvalues == 0 || (nlabels != 0 && nlabels != 3)) {
    return bad("ternary: need triples and either three labels or none");
  }
  const double height = sqrt(3.0) / 2.0;
  double* x = (double*)alloc_n(nvalues, sizeof *x);
  double* y = (double*)alloc_n(nvalues, sizeof *y);
  datamunge_status st = DATAMUNGE_OK;
  if (!x || !y) {
    st = no_memory();
    goto done;
  }
  for (size_t r = 0; r < nvalues; ++r) {
    const vec row = R(&values[r]);
    st = require_coordinates(&row, 1);
    if (st != DATAMUNGE_OK) goto done;
    double total = 0.0, smallest = at(row, 0);
    for (size_t i = 0; i < row.n; ++i) total = total + at(row, i);
    for (size_t i = 1; i < row.n; ++i) {
      if (at(row, i) < smallest) smallest = at(row, i);
    }
    if (row.n != 3 || smallest < 0 || !(total > 0) || !isfinite(total)) {
      st = bad("ternary: each row must have three nonnegative values and a positive finite sum");
      goto done;
    }
    x[r] = at(row, 1) / total + 0.5 * (at(row, 2) / total);
    y[r] = height * (at(row, 2) / total);
  }
  {
    const double tx[3] = {0, 1, 0.5};
    const double ty[3] = {0, 0, height};
    st = datamunge_plot_polygon(p, tx, 3, ty, 3, rgb(71, 85, 105, 1.0), false);
  }
  if (st == DATAMUNGE_OK) st = datamunge_plot_points(p, x, nvalues, y, nvalues, empty_text(), color, 4.0);
  if (st == DATAMUNGE_OK && nlabels != 0) {
    const datamunge_plot_RGB ink = rgb(17, 24, 39, 1.0);
    st = datamunge_plot_text(p, -.04, -.05, labels[0], ink, 14.0, 0.5);
    if (st == DATAMUNGE_OK) st = datamunge_plot_text(p, 1.04, -.05, labels[1], ink, 14.0, 0.5);
    if (st == DATAMUNGE_OK) st = datamunge_plot_text(p, .5, height + .05, labels[2], ink, 14.0, 0.5);
  }
done:
  datamunge_free(x);
  datamunge_free(y);
  return st;
}

datamunge_status datamunge_plot_wireframe(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                          size_t ny, const datamunge_cvec_f64* z, size_t nz,
                                          datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(x, nx));
  REQUIRE_COORDS(V(y, ny));
  DATAMUNGE_TRY(require_increasing(V(x, nx), 2));
  DATAMUNGE_TRY(require_increasing(V(y, ny), 2));
  if (nz != ny) return bad("wireframe: expected one grid row per y coordinate");
  for (size_t j = 0; j < nz; ++j) REQUIRE_COORDS(V(x, nx), R(&z[j]));
  seg_layer edges;
  DATAMUNGE_TRY(seg_init(&edges, color, 1.0));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t j = 0; j < ny && st == DATAMUNGE_OK; ++j) {
    const vec row = R(&z[j]);
    for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
      const double px = x[i] - .5 * y[j];
      const double py = at(row, i) + .5 * y[j];
      if (i > 0) st = seg_append(&edges, x[i - 1] - .5 * y[j], at(row, i - 1) + .5 * y[j], px, py);
      if (st == DATAMUNGE_OK && j > 0) {
        st = seg_append(&edges, x[i] - .5 * y[j - 1], at(R(&z[j - 1]), i) + .5 * y[j - 1], px, py);
      }
    }
  }
  if (st == DATAMUNGE_OK) st = seg_add(p, &edges);
  seg_free(&edges);
  return st;
}

/* A range of weights [first, last) and its rectangle. */
typedef struct tile {
  size_t first, last;
  double left, bottom, right, top;
} tile;

datamunge_status datamunge_plot_treemap(datamunge_plot_PlotBuilder* p, const double* weights, size_t n,
                                        const datamunge_text* labels, size_t nlabels,
                                        const datamunge_plot_RGB* colors, size_t ncolors) {
  REQUIRE_COORDS(V(weights, n));
  double smallest = weights[0];
  for (size_t i = 1; i < n; ++i) {
    if (weights[i] < smallest) smallest = weights[i];
  }
  if ((nlabels != 0 && nlabels != n) || smallest <= 0) {
    return bad("treemap: expected positive weights and matching optional labels");
  }
  double* prefix = (double*)alloc_n(n + 1, sizeof *prefix);
  tile* pending = (tile*)alloc_n(n + 1, sizeof *pending);
  tile* leaves = (tile*)alloc_n(n, sizeof *leaves);
  datamunge_status st = DATAMUNGE_OK;
  if (!prefix || !pending || !leaves) {
    st = no_memory();
    goto done;
  }
  prefix[0] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double sum = prefix[i] + weights[i];
    if (!isfinite(sum) || sum <= prefix[i]) {
      st = bad("treemap: weights cannot be resolved at the supplied scale");
      goto done;
    }
    prefix[i + 1] = sum;
  }
  {
    size_t npending = 1;
    pending[0].first = 0;
    pending[0].last = n;
    pending[0].left = 0.0;
    pending[0].bottom = 0.0;
    pending[0].right = 1.0;
    pending[0].top = 1.0;
    while (npending != 0) {
      const tile t = pending[--npending];
      if (t.last - t.first == 1) {
        if (!(t.right > t.left && t.top > t.bottom)) {
          st = bad("treemap: tile is below coordinate resolution");
          goto done;
        }
        leaves[t.first] = t;
        continue;
      }
      const double mid = midpoint_d(prefix[t.first], prefix[t.last]);
      const size_t begin = t.first + 1, end = t.last;
      size_t lo = begin, hi = end; /* std::lower_bound(begin, end, mid) */
      while (lo < hi) {
        const size_t m = lo + (hi - lo) / 2;
        if (prefix[m] < mid) {
          lo = m + 1;
        } else {
          hi = m;
        }
      }
      size_t cut = lo;
      if (cut == end || (cut != begin && mid - prefix[cut - 1] <= prefix[cut] - mid)) --cut;
      const size_t split = cut;
      const double ratio = (prefix[cut] - prefix[t.first]) / (prefix[t.last] - prefix[t.first]);
      tile a = t, b = t;
      a.last = b.first = split;
      if (t.right - t.left >= t.top - t.bottom) {
        a.right = b.left = lerp_d(t.left, t.right, ratio);
      } else {
        a.top = b.bottom = lerp_d(t.bottom, t.top, ratio);
      }
      pending[npending++] = b;
      pending[npending++] = a;
    }
  }
  {
    rect_layer rl;
    rect_init(&rl);
    for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
      const tile* t = &leaves[i];
      st = one_rectangle(p, &rl, t->left, t->bottom, t->right, t->top, bar_color(colors, ncolors, t->first));
    }
  }
  for (size_t i = 0; i < nlabels && st == DATAMUNGE_OK; ++i) {
    const tile* t = &leaves[i];
    st = datamunge_plot_text(p, midpoint_d(t->left, t->right), midpoint_d(t->bottom, t->top), labels[i],
                             rgb(255, 255, 255, 1.0), 14.0, 0.5);
  }
  if (st == DATAMUNGE_OK) {
    datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
    s->hide_axes = true;
    st = datamunge_plot_PlotSettings_set_x_limits(s, 0, 1);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(s, 0, 1);
  }
done:
  datamunge_free(prefix);
  datamunge_free(pending);
  datamunge_free(leaves);
  return st;
}

datamunge_status datamunge_plot_arc_diagram(datamunge_plot_PlotBuilder* p, const double* positions,
                                            size_t npositions, const size_t* from, size_t nfrom, const size_t* to,
                                            size_t nto, datamunge_plot_RGB color) {
  REQUIRE_COORDS(V(positions, npositions));
  DATAMUNGE_TRY(require_increasing(V(positions, npositions), 1));
  if (nfrom != nto) return bad("arc diagram: mismatched edge vectors");
  seg_layer arcs;
  DATAMUNGE_TRY(seg_init(&arcs, color, 1.5));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nfrom && st == DATAMUNGE_OK; ++i) {
    if (from[i] >= npositions || to[i] >= npositions || from[i] == to[i]) {
      st = bad("arc diagram: invalid edge endpoint");
      break;
    }
    const double left = positions[min_z(from[i], to[i])];
    const double right = positions[max_z(from[i], to[i])];
    const double center = midpoint_d(left, right);
    const double radius = right - center;
    double px = left, py = 0.0;
    for (int j = 1; j < 24 && st == DATAMUNGE_OK; ++j) {
      const double angle = kPi * (1.0 - j / 24.0);
      const double ax = center + radius * cos(angle);
      const double ay = radius * sin(angle);
      st = seg_append(&arcs, px, py, ax, ay);
      px = ax;
      py = ay;
    }
    if (st == DATAMUNGE_OK) st = seg_append(&arcs, px, py, right, 0.0);
  }
  if (st == DATAMUNGE_OK && arcs.n != 0) st = seg_add(p, &arcs);
  seg_free(&arcs);
  DATAMUNGE_TRY(st);
  double* zeros = (double*)alloc_n(npositions, sizeof *zeros);
  if (!zeros) return no_memory();
  for (size_t i = 0; i < npositions; ++i) zeros[i] = 0.0;
  st = datamunge_plot_points(p, positions, npositions, zeros, npositions, empty_text(), color, 4.0);
  datamunge_free(zeros);
  return st;
}

datamunge_status datamunge_plot_choropleth(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* x, size_t nx,
                                           const datamunge_cvec_f64* y, size_t ny, const double* values,
                                           size_t nvalues, const datamunge_plot_RGB* palette, size_t npalette) {
  REQUIRE_COORDS(V(values, nvalues));
  if (nx != nvalues || ny != nvalues) return bad("choropleth: expected a coordinate ring for each value");
  for (size_t i = 0; i < nx; ++i) {
    REQUIRE_COORDS(R(&x[i]), R(&y[i]));
    if (x[i].size < 3) return bad("choropleth: rings need at least three vertices");
  }
  double lo = values[0], hi = values[0]; /* std::ranges::minmax */
  for (size_t i = 1; i < nvalues; ++i) {
    if (values[i] < lo) lo = values[i];
    if (!(values[i] < hi)) hi = values[i];
  }
  if (!isfinite(hi - lo)) return bad("choropleth: color scale overflows");
  datamunge_plot_RGB* colors = (datamunge_plot_RGB*)alloc_n(nvalues, sizeof *colors);
  if (!colors) return no_memory();
  datamunge_status st = datamunge_plot_value_colors(values, nvalues, palette, npalette, NAN, NAN, colors);
  for (size_t i = 0; i < nvalues && st == DATAMUNGE_OK; ++i) {
    const double *rx = NULL, *ry = NULL;
    double *ox = NULL, *oy = NULL;
    st = contiguous(R(&x[i]), &rx, &ox);
    if (st == DATAMUNGE_OK) st = contiguous(R(&y[i]), &ry, &oy);
    if (st == DATAMUNGE_OK) st = datamunge_plot_polygon(p, rx, x[i].size, ry, y[i].size, colors[i], true);
    datamunge_free(ox);
    datamunge_free(oy);
  }
  datamunge_free(colors);
  return st;
}

datamunge_status datamunge_plot_radar(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                      const datamunge_text* labels, size_t nlabels, datamunge_plot_RGB color) {
  bool normalized = true;
  for (size_t i = 0; normalized && i < n; ++i) normalized = values[i] >= 0 && values[i] <= 1;
  if (n < 3 || (nlabels != 0 && nlabels != n) || !normalized) {
    return bad("radar: need at least three normalized values and matching optional labels");
  }
  double* buf = (double*)alloc_n(n, 5 * sizeof *buf);
  if (!buf) return no_memory();
  double *unit_x = buf, *unit_y = buf + n, *zero = buf + 2 * n, *px = buf + 3 * n, *py = buf + 4 * n;
  for (size_t i = 0; i < n; ++i) {
    const double angle = 2 * kPi * ((double)i / (double)n);
    unit_x[i] = sin(angle);
    unit_y[i] = cos(angle);
    zero[i] = 0.0;
  }
  const datamunge_plot_RGB grey = rgb(148, 163, 184, 1.0);
  datamunge_status st = datamunge_plot_segments(p, zero, n, zero, n, unit_x, n, unit_y, n, grey, 1.0);
  static const double radii[4] = {.25, .5, .75, 1.0};
  for (size_t k = 0; k < 4 && st == DATAMUNGE_OK; ++k) {
    for (size_t i = 0; i < n; ++i) {
      px[i] = unit_x[i] * radii[k];
      py[i] = unit_y[i] * radii[k];
    }
    st = datamunge_plot_polygon(p, px, n, py, n, grey, false);
  }
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      px[i] = unit_x[i] * values[i];
      py[i] = unit_y[i] * values[i];
    }
    st = datamunge_plot_polygon(p, px, n, py, n, color, false);
  }
  for (size_t i = 0; i < nlabels && st == DATAMUNGE_OK; ++i) {
    st = datamunge_plot_text(p, 1.14 * unit_x[i], 1.14 * unit_y[i], labels[i], rgb(17, 24, 39, 1.0), 14.0, 0.5);
  }
  datamunge_free(buf);
  if (st == DATAMUNGE_OK) {
    datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
    s->hide_axes = true;
    st = datamunge_plot_PlotSettings_set_x_limits(s, -1.32, 1.32);
    if (st == DATAMUNGE_OK) st = datamunge_plot_PlotSettings_set_y_limits(s, -1.32, 1.32);
  }
  return st;
}
