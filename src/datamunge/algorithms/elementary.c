/** @file elementary.c
 *  @brief Alpha max plus beta min magnitude estimates.
 */
#include <datamunge/algorithms/elementary.h>

#include <math.h>

/** @brief pi rounded to double (std::numbers::pi). */
#define ELEMENTARY_PI 3.141592653589793238462643383279502884
/** @brief sqrt(2) rounded to double (std::numbers::sqrt2). */
#define ELEMENTARY_SQRT2 1.414213562373095048801688724209698079

/** @brief Builds a coefficient pair. */
static datamunge_algorithms_AlphaBetaCoefficients pair(double alpha, double beta) {
  datamunge_algorithms_AlphaBetaCoefficients c;
  c.alpha = alpha;
  c.beta = beta;
  return c;
}

double datamunge_algorithms_alpha_max_beta_min(double x, double y) {
  return datamunge_algorithms_alpha_max_beta_min_with_coefficients(x, y,
                                                                   datamunge_algorithms_alpha_max_beta_min_minimax());
}

double datamunge_algorithms_alpha_max_beta_min_with_coefficients(double x, double y,
                                                                 datamunge_algorithms_AlphaBetaCoefficients c) {
  const double ax = fabs(x);
  const double ay = fabs(y);
  const double hi = ax > ay ? ax : ay;
  const double lo = ax > ay ? ay : ax;
  return c.alpha * hi + c.beta * lo;
}

datamunge_algorithms_AlphaBetaCoefficients datamunge_algorithms_alpha_max_beta_min_minimax(void) {
  /* alpha cos(t) + beta sin(t) = A cos(t - phi) on [0, pi/4]: equal errors at both ends put
     phi = pi/8, and A cos(pi/8) = 1 - e, A = 1 + e gives A = 2 / (1 + cos(pi/8)). */
  const double c = cos(ELEMENTARY_PI / 8), sn = sin(ELEMENTARY_PI / 8);
  const double A = 2.0 / (1.0 + c);
  return pair(A * c, A * sn);
}

datamunge_algorithms_AlphaBetaCoefficients datamunge_algorithms_alpha_max_beta_min_no_underestimate(void) {
  return pair(1.0, tan(ELEMENTARY_PI / 8));
}

datamunge_algorithms_AlphaBetaCoefficients datamunge_algorithms_alpha_max_beta_min_least_squares(void) {
  /* Normal equations from the integrals of cos^2, sin cos, sin^2, cos and sin over [0, pi/4]. */
  const double q = ELEMENTARY_PI / 8, r = ELEMENTARY_SQRT2 / 2;
  const double cc = q + 0.25, ss = q - 0.25, sc = 0.25, c1 = r, s1 = 1.0 - r;
  const double det = cc * ss - sc * sc;
  return pair((c1 * ss - s1 * sc) / det, (s1 * cc - c1 * sc) / det);
}

/** @brief alpha cos(t) + beta sin(t). */
static double ratio(datamunge_algorithms_AlphaBetaCoefficients c, double t) { return c.alpha * cos(t) + c.beta * sin(t); }

datamunge_algorithms_AlphaBetaErrorRange datamunge_algorithms_alpha_max_beta_min_error(
    datamunge_algorithms_AlphaBetaCoefficients c) {
  const double q = ELEMENTARY_PI / 4;
  const double f0 = ratio(c, 0.0), fq = ratio(c, q);
  double lo = fq < f0 ? fq : f0;
  double hi = f0 < fq ? fq : f0;
  const double phi = atan2(c.beta, c.alpha);
  if (phi > 0.0 && phi < q) {
    const double fp = ratio(c, phi);
    lo = fp < lo ? fp : lo;
    hi = hi < fp ? fp : hi;
  }
  datamunge_algorithms_AlphaBetaErrorRange r;
  r.min_ratio = lo;
  r.max_ratio = hi;
  const double el = fabs(lo - 1.0), eh = fabs(hi - 1.0);
  r.peak_error = el < eh ? eh : el;
  return r;
}

datamunge_status datamunge_algorithms_alpha_max_beta_min_polygon(int lines,
                                                                 datamunge_algorithms_AlphaBetaCoefficients* out) {
  if (lines < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_max_beta_min_polygon: lines must be at least 1");
  const double half = ELEMENTARY_PI / (8.0 * lines); /* half the sector width */
  const double A = 2.0 / (1.0 + cos(half));
  for (int j = 0; j < lines; ++j) {
    const double phi = (2 * j + 1) * half; /* sector centre */
    out[j] = pair(A * cos(phi), A * sin(phi));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_alpha_max_beta_min_lines(double x, double y,
                                                               const datamunge_algorithms_AlphaBetaCoefficients* lines,
                                                               size_t count, double* out) {
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_max_beta_min: need at least one line");
  double best = datamunge_algorithms_alpha_max_beta_min_with_coefficients(x, y, lines[0]);
  for (size_t j = 1; j < count; ++j) {
    const double v = datamunge_algorithms_alpha_max_beta_min_with_coefficients(x, y, lines[j]);
    best = best < v ? v : best;
  }
  *out = best;
  return DATAMUNGE_OK;
}
