/** @file cohen_sutherland.c
 *  @brief Cohen-Sutherland clipping with long double intersections against the original segment. */
#include <datamunge/algorithms/cohen_sutherland.h>

#include <float.h>
#include <math.h>
#include <string.h>

typedef long double Real;

static datamunge_status validate(const double* c, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(c[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cohen-Sutherland requires finite coordinates");
  if (c[n - 4] > c[n - 2] || c[n - 3] > c[n - 1])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cohen-Sutherland requires ordered rectangle bounds");
  return DATAMUNGE_OK;
}

static uint8_t code(Real x, Real y, const Real box[4]) {
  uint8_t result = 0;
  if (x < box[0]) result |= 1;
  else if (x > box[2]) result |= 2;
  if (y < box[1]) result |= 4;
  else if (y > box[3]) result |= 8;
  return result;
}

static datamunge_status overflow(const char* message) { return datamunge_error(DATAMUNGE_OVERFLOW, "%s", message); }

static Real clamp(Real v, Real lo, Real hi) { return v < lo ? lo : (hi < v ? hi : v); }
static Real min2(Real a, Real b) { return b < a ? b : a; }
static Real max2(Real a, Real b) { return a < b ? b : a; }

/* Linear interpolation as specified by P0811R3 (exact at the ends, monotonic, consistent). */
static Real lerp(Real a, Real b, Real t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const Real x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

static datamunge_status intersection(Real a, Real b, Real edge, Real free_a, Real free_b, Real* out) {
  const char* const msg = "Cohen-Sutherland working arithmetic overflow";
  const Real numerator = edge - a;
  if (!isfinite(numerator)) return overflow(msg);
  const Real denominator = b - a;
  if (!isfinite(denominator)) return overflow(msg);
  if (denominator == 0) return overflow("Cohen-Sutherland lost crossing denominator");
  const Real t = numerator / denominator;
  if (!isfinite(t)) return overflow(msg);
  if (t < 0 || t > 1) return overflow("Cohen-Sutherland crossing ratio outside segment");
  /* Keep the small boundary term separate from large endpoint coordinates. */
  const Real p = free_a * b, q = free_b * a, delta = free_b - free_a, term = edge * delta;
  const Real determinant = p - q, sum = determinant + term;
  const bool underflow = (p == 0 && free_a != 0 && b != 0) || (q == 0 && free_b != 0 && a != 0) ||
                         (term == 0 && edge != 0 && delta != 0);
  Real value;
  if (isfinite(p) && isfinite(q) && isfinite(delta) && isfinite(term) && isfinite(determinant) && isfinite(sum) &&
      !underflow)
    value = sum / denominator;
  else
    value = lerp(free_a, free_b, t);
  if (!isfinite(value)) return overflow(msg);
  *out = clamp(value, min2(free_a, free_b), max2(free_a, free_b));
  return DATAMUNGE_OK;
}

static datamunge_status narrow(Real value, double* out) {
  if (fabsl(value) > (Real)DBL_MAX) return overflow("Cohen-Sutherland result exceeds double");
  const double result = (double)value;
  if (!isfinite(result)) return overflow("Cohen-Sutherland result is nonfinite");
  *out = result;
  return DATAMUNGE_OK;
}

static datamunge_status clip(const double input[8], datamunge_algorithms_CohenSutherlandTrace* result, bool record) {
  memset(result, 0, sizeof *result);
  DATAMUNGE_TRY(validate(input, 8));
  Real x0 = input[0], y0 = input[1], x1 = input[2], y1 = input[3];
  const Real box[4] = {input[4], input[5], input[6], input[7]};
  uint8_t c0 = code(x0, y0, box), c1 = code(x1, y1, box);
  result->outcode_evaluations = 2;
  unsigned processed = 0;
  for (;;) {
    datamunge_algorithms_CohenSutherlandStep step;
    memset(&step, 0, sizeof step);
    step.x0 = x0;
    step.y0 = y0;
    step.x1 = x1;
    step.y1 = y1;
    step.code0 = c0;
    step.code1 = c1;
    step.replaced_endpoint = 2;
    ++result->or_tests;
    if ((c0 | c1) == 0) {
      step.action = DATAMUNGE_ALGORITHMS_CLIP_ACCEPT;
      datamunge_algorithms_ClippedSegment s;
      s.visible = true;
      DATAMUNGE_TRY(narrow(x0, &s.x0));
      DATAMUNGE_TRY(narrow(y0, &s.y0));
      DATAMUNGE_TRY(narrow(x1, &s.x1));
      DATAMUNGE_TRY(narrow(y1, &s.y1));
      result->result = s;
      if (record) result->steps[result->step_count++] = step;
      return DATAMUNGE_OK;
    }
    ++result->and_tests;
    if ((c0 & c1) != 0) {
      step.action = DATAMUNGE_ALGORITHMS_CLIP_REJECT;
      if (record) result->steps[result->step_count++] = step;
      return DATAMUNGE_OK;
    }
    const uint8_t outside = c0 ? c0 : c1;
    step.replaced_endpoint = c0 ? 0 : 1;
    /* Reuse the original supporting segment so rounded cuts cannot tilt the line. */
    const Real ax = input[0], ay = input[1], bx = input[2], by = input[3];
    Real x = 0, y = 0;
    unsigned edge;
    if (outside & 8) {
      edge = 8;
      step.action = DATAMUNGE_ALGORITHMS_CLIP_TOP;
      y = box[3];
      DATAMUNGE_TRY(intersection(ay, by, y, ax, bx, &x));
    } else if (outside & 4) {
      edge = 4;
      step.action = DATAMUNGE_ALGORITHMS_CLIP_BOTTOM;
      y = box[1];
      DATAMUNGE_TRY(intersection(ay, by, y, ax, bx, &x));
    } else if (outside & 2) {
      edge = 2;
      step.action = DATAMUNGE_ALGORITHMS_CLIP_RIGHT;
      x = box[2];
      DATAMUNGE_TRY(intersection(ax, bx, x, ay, by, &y));
    } else {
      edge = 1;
      step.action = DATAMUNGE_ALGORITHMS_CLIP_LEFT;
      x = box[0];
      DATAMUNGE_TRY(intersection(ax, bx, x, ay, by, &y));
    }
    x = clamp(x, min2(x0, x1), max2(x0, x1));
    y = clamp(y, min2(y0, y1), max2(y0, y1));
    /* Each pinned half-plane must stay satisfied; there are only four distinct edges. */
    if ((processed & edge) != 0 || result->intersections == 4) return overflow("Cohen-Sutherland edge progress failed");
    processed |= edge;
    const uint8_t replacement = code(x, y, box);
    if ((replacement & processed) != 0) return overflow("Cohen-Sutherland lost a processed half-plane");
    step.intersection_x = x;
    step.intersection_y = y;
    step.new_code = replacement;
    if (c0) {
      x0 = x;
      y0 = y;
      c0 = replacement;
    } else {
      x1 = x;
      y1 = y;
      c1 = replacement;
    }
    ++result->intersections;
    ++result->outcode_evaluations;
    if (record) result->steps[result->step_count++] = step;
  }
}

datamunge_status datamunge_algorithms_cohen_sutherland_outcode(double x, double y, double xmin, double ymin, double xmax,
                                                               double ymax, uint8_t* out) {
  const double c[6] = {x, y, xmin, ymin, xmax, ymax};
  DATAMUNGE_TRY(validate(c, 6));
  const Real box[4] = {xmin, ymin, xmax, ymax};
  *out = code(x, y, box);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cohen_sutherland_clip(double x0, double y0, double x1, double y1, double xmin,
                                                            double ymin, double xmax, double ymax,
                                                            datamunge_algorithms_ClippedSegment* out) {
  const double input[8] = {x0, y0, x1, y1, xmin, ymin, xmax, ymax};
  datamunge_algorithms_CohenSutherlandTrace t;
  DATAMUNGE_TRY(clip(input, &t, false));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cohen_sutherland_clip_trace(double x0, double y0, double x1, double y1, double xmin,
                                                                  double ymin, double xmax, double ymax,
                                                                  datamunge_algorithms_CohenSutherlandTrace* out) {
  const double input[8] = {x0, y0, x1, y1, xmin, ymin, xmax, ymax};
  return clip(input, out, true);
}
