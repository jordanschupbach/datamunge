/** @file de_casteljau.c
 *  @brief Checked weighted-blend kernel with optional rows or subdivision diagonals (see de_casteljau.h). */
#include <datamunge/algorithms/de_casteljau.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_PlanarPoint dc_point;

/** @brief Checked product. */
static datamunge_status dc_multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "de Casteljau count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Optional inclusive ceiling. */
static datamunge_status dc_cap(size_t count, size_t limit) {
  if (limit && count > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "de Casteljau complete resource cap exceeded");
  return DATAMUNGE_OK;
}

/** @brief Finite parameter and controls. */
static datamunge_status dc_validate(const dc_point* control, size_t n, double t) {
  if (!isfinite(t)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "de Casteljau parameter must be finite");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(control[i].x) || !isfinite(control[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "de Casteljau controls must be finite");
  return DATAMUNGE_OK;
}

/** @brief std::lerp for double, per the P0811R3 reference algorithm. */
static double dc_lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Evaluates in the work buffer @p p (holding a copy of the controls); records rows or diagonals.
 *  @p rows receives m(m+1)/2 points when non-NULL; @p left/@p right receive m points when non-NULL. */
static datamunge_status dc_evaluate(dc_point* p, size_t n, double t, dc_point* rows, size_t* offsets, dc_point* left,
                                    dc_point* right, size_t* blends_out, dc_point* out) {
  const dc_point zero = {0.0, 0.0};
  if (!n) {
    *out = zero;
    return DATAMUNGE_OK;
  }
  size_t blends = 0, at = 0, level = 0;
  if (rows) {
    memcpy(rows, p, n * sizeof *p);
    offsets[0] = 0;
    at = n;
    offsets[++level] = at;
  }
  if (left) {
    left[0] = p[0];
    right[0] = p[n - 1];
  }
  const double one_minus = 1.0 - t;
  size_t k = 1;
  for (size_t active = n; active > 1;) {
    --active;
    for (size_t i = 0; i < active; ++i) {
      p[i].x = one_minus * p[i].x + t * p[i + 1].x;
      p[i].y = one_minus * p[i].y + t * p[i + 1].y;
      if (!isfinite(p[i].x) || !isfinite(p[i].y))
        return datamunge_error(DATAMUNGE_OVERFLOW, "de Casteljau nonfinite weighted blend");
      if (rows || left) ++blends;
    }
    if (rows) {
      memcpy(rows + at, p, active * sizeof *p);
      at += active;
      offsets[++level] = at;
    }
    if (left) {
      left[k] = p[0];
      right[k] = p[active - 1];
      ++k;
    }
  }
  if (left)
    for (size_t i = 0, j = n - 1; i < j; ++i, --j) {
      const dc_point tmp = right[i];
      right[i] = right[j];
      right[j] = tmp;
    }
  if (blends_out) *blends_out = blends;
  *out = p[0];
  return DATAMUNGE_OK;
}

/** @brief Allocates a work copy of the controls. */
static datamunge_status dc_copy(const dc_point* control, size_t n, dc_point** out) {
  *out = datamunge_alloc((n ? n : 1) * sizeof(dc_point));
  if (!*out) return DATAMUNGE_NO_MEMORY;
  if (n) memcpy(*out, control, n * sizeof(dc_point));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_de_casteljau_shape(size_t m, datamunge_algorithms_DeCasteljauShape* out) {
  memset(out, 0, sizeof *out);
  if (!m) return DATAMUNGE_OK;
  if (m == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "de Casteljau triangle dimension overflow");
  size_t stored = 0, blends = 0, coords = 0;
  DATAMUNGE_TRY(m % 2 ? dc_multiply(m, (m + 1) / 2, &stored) : dc_multiply(m / 2, m + 1, &stored));
  DATAMUNGE_TRY(m % 2 ? dc_multiply(m, (m - 1) / 2, &blends) : dc_multiply(m / 2, m - 1, &blends));
  DATAMUNGE_TRY(dc_multiply(2, blends, &coords));
  out->control_points = m;
  out->stored_points = stored;
  out->point_blends = blends;
  out->coordinate_blends = coords;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_de_casteljau(const dc_point* control, size_t n, double t, dc_point* out) {
  DATAMUNGE_TRY(dc_validate(control, n, t));
  if (!n) return dc_evaluate(NULL, 0, t, NULL, NULL, NULL, NULL, NULL, out);
  dc_point* p = NULL;
  DATAMUNGE_TRY(dc_copy(control, n, &p));
  const datamunge_status s = dc_evaluate(p, n, t, NULL, NULL, NULL, NULL, NULL, out);
  datamunge_free(p);
  return s;
}

datamunge_status datamunge_algorithms_de_casteljau_trace(const dc_point* control, size_t n, double t, size_t max_points,
                                                         datamunge_algorithms_DeCasteljauTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(dc_validate(control, n, t));
  datamunge_algorithms_DeCasteljauShape shape;
  DATAMUNGE_TRY(datamunge_algorithms_de_casteljau_shape(n, &shape));
  DATAMUNGE_TRY(dc_cap(shape.stored_points, max_points));
  out->parameter = t;
  out->shape = shape;
  if (!n) return DATAMUNGE_OK;
  if (shape.stored_points > (size_t)PTRDIFF_MAX / sizeof(dc_point))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  dc_point* p = NULL;
  DATAMUNGE_TRY(dc_copy(control, n, &p));
  out->points = datamunge_alloc(shape.stored_points * sizeof(dc_point));
  out->level_offsets = datamunge_alloc((n + 1) * sizeof(size_t));
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  if (out->points && out->level_offsets) {
    out->level_count = n;
    s = dc_evaluate(p, n, t, out->points, out->level_offsets, NULL, NULL, &out->point_blends, &out->point);
  }
  datamunge_free(p);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DeCasteljauTrace_free(out);
  return s;
}

void datamunge_algorithms_DeCasteljauTrace_free(datamunge_algorithms_DeCasteljauTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->points);
  datamunge_free(trace->level_offsets);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_de_casteljau_subdivide(const dc_point* control, size_t n, double t, size_t max_points,
                                                             datamunge_algorithms_BezierSubdivision* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(dc_validate(control, n, t));
  if (!n || t < 0 || t > 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bezier subdivision requires controls and a unit parameter");
  datamunge_algorithms_DeCasteljauShape shape;
  DATAMUNGE_TRY(datamunge_algorithms_de_casteljau_shape(n, &shape));
  size_t total = 0;
  DATAMUNGE_TRY(dc_multiply(2, n, &total));
  DATAMUNGE_TRY(dc_cap(total, max_points));
  dc_point* p = NULL;
  DATAMUNGE_TRY(dc_copy(control, n, &p));
  out->parameter = t;
  out->left = datamunge_alloc(n * sizeof(dc_point));
  out->right = datamunge_alloc(n * sizeof(dc_point));
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  dc_point value;
  if (out->left && out->right) {
    out->count = n;
    s = dc_evaluate(p, n, t, NULL, NULL, out->left, out->right, &out->point_blends, &value);
  }
  datamunge_free(p);
  if (s != DATAMUNGE_OK) datamunge_algorithms_BezierSubdivision_free(out);
  return s;
}

void datamunge_algorithms_BezierSubdivision_free(datamunge_algorithms_BezierSubdivision* split) {
  if (!split) return;
  datamunge_free(split->left);
  datamunge_free(split->right);
  memset(split, 0, sizeof *split);
}

datamunge_status datamunge_algorithms_de_casteljau_sample(const dc_point* control, size_t n, size_t segments, double first,
                                                          double last, size_t max_points, size_t max_blends,
                                                          dc_point** out, size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  DATAMUNGE_TRY(dc_validate(control, n, first));
  if (!isfinite(last) || !segments)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Bezier sampling requires finite bounds and positive segments");
  if (segments == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Bezier sample count overflow");
  const size_t count = segments + 1;
  datamunge_algorithms_DeCasteljauShape shape;
  DATAMUNGE_TRY(datamunge_algorithms_de_casteljau_shape(n, &shape));
  size_t blends = 0;
  DATAMUNGE_TRY(dc_cap(count, max_points));
  DATAMUNGE_TRY(dc_multiply(count, shape.point_blends, &blends));
  DATAMUNGE_TRY(dc_cap(blends, max_blends));
  if (count > (size_t)PTRDIFF_MAX / sizeof(dc_point))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  dc_point* result = datamunge_alloc(count * sizeof(dc_point));
  dc_point* p = NULL;
  if (!result || dc_copy(control, n, &p) != DATAMUNGE_OK) {
    datamunge_free(result);
    return DATAMUNGE_NO_MEMORY;
  }
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < count && s == DATAMUNGE_OK; ++i) {
    const double t = i == 0 ? first : (i == segments ? last : dc_lerp(first, last, (double)i / (double)segments));
    if (n) memcpy(p, control, n * sizeof(dc_point));
    s = dc_evaluate(p, n, t, NULL, NULL, NULL, NULL, NULL, &result[i]);
  }
  datamunge_free(p);
  if (s != DATAMUNGE_OK) {
    datamunge_free(result);
    return s;
  }
  *out = result;
  *out_count = count;
  return DATAMUNGE_OK;
}
