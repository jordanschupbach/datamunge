/** @file de_boor.c
 *  @brief Validated B-spline span selection, shared de Boor recurrence and geometric diagnostics. */
#include <datamunge/geometry/de_boor.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Convex blend without an overflowing opposite-sign difference. */
static double blend(double a, double b, double weight) {
  if (weight == 0) return a;
  if (weight == 1) return b;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return (1 - weight) * a + weight * b;
  return a + weight * (b - a);
}

/** @brief (t - lo) / (hi - lo) clamped to [0, 1], finite even for an overflowing width. */
static double knot_weight(double t, double lo, double hi) {
  if (t == lo) return 0;
  if (t == hi) return 1;
  const double width = hi - lo;
  const double value = isfinite(width) ? (t - lo) / width : (t * .5 - lo * .5) / (hi * .5 - lo * .5);
  const double v = value < 0.0 ? 0.0 : value; /* std::clamp(value, 0, 1) */
  return 1.0 < v ? 1.0 : v;
}

datamunge_status datamunge_geometry_DeBoorSpline_check(const datamunge_geometry_DeBoorSpline* s) {
  const int degree = s->degree;
  if (degree < 0 || s->ncontrol == 0 || (size_t)degree >= s->ncontrol)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: require 0 <= degree < control count");
  const size_t p = (size_t)degree;
  if (s->nknots < s->ncontrol || s->nknots - s->ncontrol != p + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: knot count must equal control count + degree + 1");
  size_t multiplicity = 0;
  const double* k = s->knots;
  for (size_t i = 0; i < s->nknots; ++i) {
    if (!isfinite(k[i]) || (i && k[i] < k[i - 1]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: knots must be finite and nondecreasing");
    multiplicity = (i && k[i] == k[i - 1]) ? multiplicity + 1 : 1;
    if (multiplicity > p + 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: knot multiplicity exceeds degree + 1");
  }
  const size_t n = s->ncontrol;
  if (!(k[p] < k[p + 1]) || !(k[n - 1] < k[n]) || !(k[p] < k[n]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: require a positive domain and nonempty end spans");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(s->control[i].x) || !isfinite(s->control[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: control coordinates must be finite");
  return DATAMUNGE_OK;
}

void datamunge_geometry_DeBoorSpline_domain(const datamunge_geometry_DeBoorSpline* s, double* lo, double* hi) {
  *lo = s->knots[(size_t)s->degree];
  *hi = s->knots[s->ncontrol];
}

datamunge_status datamunge_geometry_DeBoorSpline_find_span(const datamunge_geometry_DeBoorSpline* s, double t,
                                                           size_t* span) {
  double lo, hi;
  datamunge_geometry_DeBoorSpline_domain(s, &lo, &hi);
  if (!isfinite(t) || t < lo || t > hi)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline: parameter must be finite and within the domain");
  if (t == hi) {
    *span = s->ncontrol - 1;
    return DATAMUNGE_OK;
  }
  /* First knot in [degree, ncontrol] greater than t (upper bound), minus one. */
  size_t first = (size_t)s->degree, count = s->ncontrol + 1 - first;
  while (count > 0) {
    const size_t half = count / 2;
    if (!(t < s->knots[first + half])) {
      first += half + 1;
      count -= half + 1;
    } else {
      count = half;
    }
  }
  *span = first - 1;
  return DATAMUNGE_OK;
}

/** @brief The recurrence on span @p span; @p steps (when non-NULL) receives every record. */
static datamunge_status evaluate_span(const datamunge_geometry_DeBoorSpline* s, double t, size_t span,
                                      datamunge_geometry_DeBoorStep* steps, datamunge_geometry_Point2D* out) {
  const size_t p = (size_t)s->degree;
  if (p + 1 > SIZE_MAX / sizeof(datamunge_geometry_Point2D)) return DATAMUNGE_NO_MEMORY;
  datamunge_geometry_Point2D* work = (datamunge_geometry_Point2D*)datamunge_alloc((p + 1) * sizeof *work);
  if (!work) return DATAMUNGE_NO_MEMORY;
  memcpy(work, s->control + (span - p), (p + 1) * sizeof *work);
  size_t k = 0;
  if (steps) {
    for (size_t j = 0; j <= p; ++j) {
      datamunge_geometry_DeBoorStep st = {0, j, span - p + j, NAN, NAN, NAN, work[j]};
      steps[k++] = st;
    }
  }
  for (size_t round = 1; round <= p; ++round)
    for (size_t j = p + 1; j-- > round;) {
      const size_t i = span - p + j;
      const double left = s->knots[i], right = s->knots[i + p - round + 1];
      const double alpha = knot_weight(t, left, right);
      const datamunge_geometry_Point2D next = {blend(work[j - 1].x, work[j].x, alpha),
                                               blend(work[j - 1].y, work[j].y, alpha)};
      work[j] = next;
      if (steps) {
        datamunge_geometry_DeBoorStep st = {round, j, i, left, right, alpha, work[j]};
        steps[k++] = st;
      }
    }
  *out = work[p];
  datamunge_free(work);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_DeBoorSpline_evaluate(const datamunge_geometry_DeBoorSpline* s, double t,
                                                          datamunge_geometry_Point2D* out) {
  size_t span = 0;
  DATAMUNGE_TRY(datamunge_geometry_DeBoorSpline_find_span(s, t, &span));
  return evaluate_span(s, t, span, NULL, out);
}

void datamunge_geometry_DeBoorTrace_free(datamunge_geometry_DeBoorTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_geometry_DeBoorSpline_trace(const datamunge_geometry_DeBoorSpline* s, double t,
                                                       datamunge_geometry_DeBoorTrace* out) {
  memset(out, 0, sizeof *out);
  size_t span = 0;
  DATAMUNGE_TRY(datamunge_geometry_DeBoorSpline_find_span(s, t, &span));
  const size_t p = (size_t)s->degree;
  const size_t nsteps = (p + 1) + p * (p + 1) / 2;
  datamunge_geometry_DeBoorStep* steps = (datamunge_geometry_DeBoorStep*)datamunge_alloc(nsteps * sizeof *steps);
  if (!steps) return DATAMUNGE_NO_MEMORY;
  datamunge_geometry_Point2D point;
  const datamunge_status st = evaluate_span(s, t, span, steps, &point);
  if (st != DATAMUNGE_OK) {
    datamunge_free(steps);
    return st;
  }
  out->degree = s->degree;
  out->span = span;
  out->parameter = t;
  out->point = point;
  out->steps = steps;
  out->nsteps = nsteps;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_DeBoorSpline_sample(const datamunge_geometry_DeBoorSpline* s, int samples,
                                                        datamunge_geometry_Point2D** out) {
  *out = NULL;
  if (samples < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DeBoorSpline::sample: samples must be at least two");
  double lo, hi;
  datamunge_geometry_DeBoorSpline_domain(s, &lo, &hi);
  datamunge_geometry_Point2D* r =
      (datamunge_geometry_Point2D*)datamunge_alloc((size_t)samples * sizeof(datamunge_geometry_Point2D));
  if (!r) return DATAMUNGE_NO_MEMORY;
  for (int i = 0; i < samples; ++i) {
    const double t = blend(lo, hi, (double)i / (samples - 1));
    const datamunge_status st = datamunge_geometry_DeBoorSpline_evaluate(s, t, &r[i]);
    if (st != DATAMUNGE_OK) {
      datamunge_free(r);
      return st;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_DeBoorSpline_sample_table(const datamunge_geometry_DeBoorSpline* s,
                                                              const double* parameters, size_t n, double* span,
                                                              double* first_control, double* x, double* y) {
  for (size_t i = 0; i < n; ++i) {
    size_t k = 0;
    datamunge_geometry_Point2D point;
    DATAMUNGE_TRY(datamunge_geometry_DeBoorSpline_find_span(s, parameters[i], &k));
    DATAMUNGE_TRY(evaluate_span(s, parameters[i], k, NULL, &point));
    span[i] = (double)k;
    first_control[i] = (double)(k - (size_t)s->degree);
    x[i] = point.x;
    y[i] = point.y;
  }
  return DATAMUNGE_OK;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_geometry_DeBoorSpline_plot_curve(datamunge_plot_PlotBuilder* p,
                                                            const datamunge_geometry_DeBoorSpline* s,
                                                            int samples_per_span) {
  if (samples_per_span < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "DeBoorSpline::plot_curve: samples per span must be at least two");
  const size_t n = s->ncontrol, m = (size_t)samples_per_span;
  const size_t most = n < m ? m : n;
  double* buf = (double*)datamunge_alloc(2 * most * sizeof(double));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  double* x = buf;
  double* y = buf + most;
  for (size_t i = 0; i < n; ++i) {
    x[i] = s->control[i].x;
    y[i] = s->control[i].y;
  }
  datamunge_status st = DATAMUNGE_OK;
  if (n > 1) st = datamunge_plot_line(p, x, n, y, n, datamunge_text_of("Control polygon"), rgb(145, 145, 145), 1.5);
  if (st == DATAMUNGE_OK) st = datamunge_plot_points(p, x, n, y, n, datamunge_text_of("Controls"), rgb(110, 110, 110), 4);
  bool first = true;
  for (size_t k = (size_t)s->degree; k < n && st == DATAMUNGE_OK; ++k) {
    const double lo = s->knots[k], hi = s->knots[k + 1];
    if (lo == hi) continue;
    for (size_t j = 0; j < m && st == DATAMUNGE_OK; ++j) {
      const double t = blend(lo, hi, (double)(int)j / (samples_per_span - 1));
      datamunge_geometry_Point2D point;
      st = evaluate_span(s, t, k, NULL, &point);
      x[j] = point.x;
      y[j] = point.y;
    }
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_line(p, x, m, y, m, datamunge_text_of(first ? "Spline" : ""), rgb(37, 99, 235), 3);
    first = false;
  }
  datamunge_free(buf);
  if (st != DATAMUNGE_OK) return st;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("B-spline and its control polygon")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}

datamunge_status datamunge_geometry_DeBoorTrace_plot(datamunge_plot_PlotBuilder* p, int degree, double parameter,
                                                     const datamunge_geometry_DeBoorStep* steps, size_t nsteps) {
  const datamunge_plot_RGB colours[4] = {rgb(110, 110, 110), rgb(220, 90, 35), rgb(25, 145, 105), rgb(37, 99, 235)};
  double* buf = (double*)datamunge_alloc((2 * nsteps + 1) * sizeof(double));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  double* x = buf;
  double* y = buf + nsteps;
  datamunge_status st = DATAMUNGE_OK;
  char label[32];
  for (int r = 0; r <= degree && st == DATAMUNGE_OK; ++r) {
    size_t c = 0;
    for (size_t k = 0; k < nsteps; ++k)
      if (steps[k].round == (size_t)r) {
        x[c] = steps[k].point.x;
        y[c] = steps[k].point.y;
        ++c;
      }
    if (c == 0) continue;
    const datamunge_plot_RGB colour = colours[(size_t)r % 4];
    if (r == 0)
      datamunge_text_snprintf(label, sizeof label, "Active controls");
    else
      datamunge_text_snprintf(label, sizeof label, "Round %d", r);
    if (c > 1) st = datamunge_plot_line(p, x, c, y, c, datamunge_text_of(label), colour, 2);
    if (st == DATAMUNGE_OK) st = datamunge_plot_points(p, x, c, y, c, datamunge_text_of(c == 1 ? label : ""), colour, 4);
  }
  datamunge_free(buf);
  if (st != DATAMUNGE_OK) return st;
  datamunge_text_buffer title;
  memset(&title, 0, sizeof title);
  datamunge_text_appendf(&title, "de Boor construction, t = %f", parameter);
  char* text = NULL;
  st = datamunge_text_take(&title, &text);
  if (st != DATAMUNGE_OK) return st;
  st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(text));
  datamunge_free(text);
  DATAMUNGE_TRY(st);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}
