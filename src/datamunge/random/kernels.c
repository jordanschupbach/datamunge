/** @file kernels.c
 *  @brief Literal C port of beta_kernels.hpp, count_likelihood.hpp, noncentral_t_kernels.hpp
 *         and gamma_sampling.hpp (long double precision preserved). */
#include "../base/platform/floating_point.h"

#include "kernels.h"

#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdbool.h>

#define PI_D 3.14159265358979323846 /* detail::pi (double) */
#define PI_L 3.141592653589793238462643383279502884L
#define SQRT2_L 1.414213562373095048801688724209698079L
#define LN2_L 0.693147180559945309417232121458176568L
#define LOG_PHI_ZERO (-0.91893853320467274178032973640562L)

static long double min_l(long double a, long double b) { return b < a ? b : a; }
static long double max_l(long double a, long double b) { return a < b ? b : a; }
static long double clamp_l(long double v, long double lo, long double hi) { return v < lo ? lo : (hi < v ? hi : v); }

/* ------------------------------------------------------------------ beta kernels */

long double datamunge_random_stirling_remainder(long double x) {
  const long double u = 1 / x;
  const long double square = u * u;
  return u * (1.0L / 12 + square * (-1.0L / 360 + square * (1.0L / 1260 + square * (-1.0L / 1680 + square / 1188))));
}

long double datamunge_random_gamma_increment(long double x, long double delta) {
  if (x < 16) return lgammal(x + delta) - lgammal(x);
  const long double log_ratio = log1pl(delta / x);
  long double correction = datamunge_random_stirling_remainder(x + delta) - datamunge_random_stirling_remainder(x);
  if (delta < .001L * x) {
    const long double u = 1 / x, u2 = u * u;
    correction = u * (expm1l(-log_ratio) / 12 +
                      u2 * (-expm1l(-3 * log_ratio) / 360 +
                            u2 * (expm1l(-5 * log_ratio) / 1260 +
                                  u2 * (-expm1l(-7 * log_ratio) / 1680 + u2 * expm1l(-9 * log_ratio) / 1188))));
  }
  return delta * logl(x) + (x + delta - .5L) * log_ratio - delta + correction;
}

long double datamunge_random_count_log_beta(long double a, long double b) {
  return lgammal(min_l(a, b)) - datamunge_random_gamma_increment(max_l(a, b), min_l(a, b));
}

long double datamunge_random_beta_deviance(long double a, long double b, long double odds, long double crossing) {
  const long double left = crossing / a;
  const long double right = -crossing / b;
  /* Evaluate the log ratios directly near zero probability, where 1+left or 1+right can
   * round to zero despite a finite log ratio. */
  const long double left_log = log1pl(b / a) - log1pl(odds);
  const long double right_log = log1pl(a / b) - log1pl(1 / odds);
  return a * (left < -.5L ? left - left_log : datamunge_random_gamma_divergence(left)) +
         b * (right < -.5L ? right - right_log : datamunge_random_gamma_divergence(right));
}

long double datamunge_random_beta_kernel_log(long double a, long double b, long double deviance) {
  return .5L * logl((a / (a + b)) * b / (2 * PI_D)) - deviance + datamunge_random_stirling_remainder(a + b) -
         datamunge_random_stirling_remainder(a) - datamunge_random_stirling_remainder(b);
}

long double datamunge_random_relative_deviance_correction(long double d) {
  if (fabsl(d) < .001L) return d * (-2.0L / 3 + d * (.5L + d * (-.4L + d * (1.0L / 3 - d * (2.0L / 7)))));
  return 2 * datamunge_random_gamma_divergence(d) / (d * d) - 1;
}

long double datamunge_random_large_beta_tail(long double a, long double b, long double crossing, long double deviance,
                                             int lower_tail) {
  lower_tail = lower_tail != 0;
  if (deviance > 750) return (long double)((crossing > 0) == lower_tail);
  const long double inverse_scale = sqrtl(1 / a + 1 / b);
  const long double u = crossing * inverse_scale;
  const long double w = copysignl(sqrtl(2 * deviance), crossing);
  long double correction = (1 / a - 1 / b) / (3 * inverse_scale);
  if (u != 0) {
    /* Write 1/w - 1/u using w/u to retain precision near the mean. */
    const long double delta = (b / (a + b)) * datamunge_random_relative_deviance_correction(crossing / a) +
                              (a / (a + b)) * datamunge_random_relative_deviance_correction(-crossing / b);
    const long double w_over_u = sqrtl(1 + delta);
    correction = -delta / (u * w_over_u * (1 + w_over_u));
  }
  const long double normal_correction = expl(-deviance) * correction / sqrt(2 * PI_D);
  const int sign = lower_tail ? 1 : -1;
  return clamp_l(.5L * erfcl(-sign * w / sqrtl(2.0L)) + sign * normal_correction, 0.0L, 1.0L);
}

/* ------------------------------------------------------------------ count likelihoods */

long double datamunge_random_negative_binomial_log_mass(size_t k, long double mean, long double a, long double odds) {
  const long double x = (long double)k;
  if (a >= 16 && x >= 16) {
    const long double deviance = datamunge_random_beta_deviance(a, x, odds, (x - mean) / (1 + odds));
    return datamunge_random_beta_kernel_log(a, x, deviance) - logl(x);
  }
  if (k < 16) {
    long double result = -a * log1pl(odds);
    for (size_t j = 0; j < k; ++j)
      result += logl(mean) - log1pl(odds) + log1pl((long double)j / a) - logl((long double)j + 1);
    return result;
  }
  return datamunge_random_gamma_increment(x, a) - lgammal(a) - logl(x) - a * log1pl(odds) - x * log1pl(1 / odds);
}

long double datamunge_random_poisson_log_mass(long double count, long double eta, long double mean) {
  if (count == 0) return -mean;
  if (count < 16) return count * eta - mean - lgammal(count + 1);
  const long double change = (mean - count) / count;
  const long double loss = change < -.5L ? mean - count + count * (logl(count) - eta)
                                         : count * datamunge_random_gamma_divergence(change);
  return -loss - .5L * logl(2 * PI_L * count) - datamunge_random_stirling_remainder(count);
}

/* ------------------------------------------------------------------ noncentral t */

long double datamunge_random_noncentral_t_log_normal(long double z) {
  const long double tail = erfcl(fabsl(z) / SQRT2_L) / 2;
  if (z >= 0) return log1pl(-tail);
  if (tail >= LDBL_MIN) return logl(tail);
  const long double r = (1 / z) / z;
  return LOG_PHI_ZERO - z * z / 2 - logl(-z) + log1pl(r * (-1 + r * (3 - 15 * r)));
}

long double datamunge_random_normal_interval_log(long double lo, long double hi, long double width,
                                                 long double log_width) {
  if (width * (1 + fabsl(lo)) < .001L) {
    /* Three-point Gaussian quadrature after factoring out the density at the lower end. The
     * distance and the small exponent stay distinct. */
    const long double shift = .387298334620741688517926539978L;
    const long double t1 = (.5L - shift) * width, t2 = (.5L + shift) * width, t3 = width / 2;
    const long double average =
        (5 * (expl(-t1 * (lo + t1 / 2)) + expl(-t2 * (lo + t2 / 2))) + 8 * expl(-t3 * (lo + t3 / 2))) / 18;
    return log_width + LOG_PHI_ZERO - lo * lo / 2 + logl(average);
  }
  const long double large =
      lo >= 0 ? datamunge_random_noncentral_t_log_normal(-lo) : datamunge_random_noncentral_t_log_normal(hi);
  const long double small =
      lo >= 0 ? datamunge_random_noncentral_t_log_normal(-hi) : datamunge_random_noncentral_t_log_normal(lo);
  if (small >= large) {
    /* If the endpoints coincide in normal-tail arithmetic despite a material density
     * gradient, both are far into the same tail. */
    const long double nearest = min_l(fabsl(lo), fabsl(hi));
    return log_width + LOG_PHI_ZERO - nearest * nearest / 2;
  }
  return large + logl(-expm1l(small - large));
}

long double datamunge_random_exponential_deviance(long double x) {
  return fabsl(x) < .001L ? x * x * (.5L + x * (1.L / 6 + x * (1.L / 24 + x * (1.L / 120 + x / 720)))) : expm1l(x) - x;
}

typedef struct NctKernel {
  long double x, df, delta, log_x, log_norm;
  int lower;
} NctKernel;

static void nct_evaluate(const NctKernel* k, long double s, long double* first, long double* second) {
  const long double log_width = k->log_x + s;
  const long double width = expl(log_width);
  const long double z = fabsl(s) < .5L ? fmal(k->x, expm1l(s), k->x - k->delta) : width - k->delta;
  const long double log_normal = k->lower ? datamunge_random_normal_interval_log(-k->delta, z, width, log_width)
                                          : datamunge_random_noncentral_t_log_normal(-z);
  if (!isfinite(log_normal)) {
    *first = -INFINITY;
    *second = k->lower ? INFINITY : -INFINITY;
    return;
  }
  const long double log_slope = log_width + LOG_PHI_ZERO - z * z / 2 - log_normal;
  const long double normal_slope = expl(log_slope);
  *first = k->log_norm - (k->df / 2) * datamunge_random_exponential_deviance(2 * s) + log_normal;
  *second = -k->df * expm1l(2 * s) + (k->lower ? normal_slope : -normal_slope);
}

typedef struct NctScaled {
  const NctKernel* kernel;
  long double peak;
} NctScaled;

static long double nct_scaled(const NctScaled* f, long double s) {
  long double first, second;
  nct_evaluate(f->kernel, s, &first, &second);
  return expl(first - f->peak);
}

static long double nct_integrate(const NctScaled* f, long double a, long double b, int depth) {
  static const long double nodes[8] = {
      .991455371120812639206854697526329L, .949107912342758524526189684047851L, .864864423359769072789712788640926L,
      .741531185599394439863864773280788L, .586087235467691130294144838258730L, .405845151377397166906606412076961L,
      .207784955007898467600689403773245L, 0.L};
  static const long double kronrod[8] = {
      .022935322010529224963732008058970L, .063092092629978553290700663189204L, .104790010322250183839876322541518L,
      .140653259715525918745189590510238L, .169004726639267902826583426598550L, .190350578064785409913256402421014L,
      .204432940075298892414161999234649L, .209482141084727828012999174891714L};
  static const long double gauss[4] = {.129484966168869693270611432679082L, .279705391489276667901467771423780L,
                                       .381830050505118944950369775488975L, .417959183673469387755102040816327L};
  const long double center = datamunge_midpointl(a, b);
  if (a == b) return 0;
  const long double half = (b - a) / 2;
  const long double mid_value = nct_scaled(f, center);
  long double fine = kronrod[7] * mid_value, coarse = gauss[3] * mid_value;
  for (size_t i = 0; i + 1 < 8; ++i) {
    const long double offset = half * nodes[i];
    const long double sum = nct_scaled(f, center - offset) + nct_scaled(f, center + offset);
    fine += kronrod[i] * sum;
    if (i % 2 != 0) coarse += gauss[i / 2] * sum;
  }
  if (depth == 0 || center == a || center == b || fabsl(fine - coarse) <= 2e-13L * (fine + 1e-18L)) return half * fine;
  return nct_integrate(f, a, center, depth - 1) + nct_integrate(f, center, b, depth - 1);
}

typedef struct NctBoundary {
  const NctKernel* kernel;
  long double step;
  int by_level;      /* 0: slope >= 0 (the mode); 1: log value >= level */
  long double level;
} NctBoundary;

static int nct_contained(const NctBoundary* p, long double u) {
  long double first, second;
  nct_evaluate(p->kernel, p->step * sinhl(u), &first, &second);
  return p->by_level ? first >= p->level : second >= 0;
}

static long double nct_boundary(long double inside, long double outside, const NctBoundary* p) {
  for (int i = 0; i < 72; ++i) {
    const long double mid = datamunge_midpointl(inside, outside);
    if (mid == inside || mid == outside) break;
    if (nct_contained(p, mid))
      inside = mid;
    else
      outside = mid;
  }
  return datamunge_midpointl(inside, outside);
}

long double datamunge_random_noncentral_t_integrated_tail(long double x, long double df, long double delta,
                                                          int lower) {
  lower = lower != 0;
  const long double base = lower ? expl(datamunge_random_noncentral_t_log_normal(-delta)) : 0.L;
  if (base == 1) return 1;
  const long double a = df / 2;
  const long double log_norm =
      LN2_L + (a < 16 ? a * (logl(a) - 1) - lgammal(a)
                      : .5L * logl(a / (2 * PI_L)) - datamunge_random_stirling_remainder(a));
  NctKernel kernel;
  kernel.x = x;
  kernel.df = df;
  kernel.delta = delta;
  kernel.log_x = logl(x);
  kernel.log_norm = log_norm;
  kernel.lower = lower;
  const long double step = min_l(1.L, 1 / sqrtl(df));
  const long double left = asinhl(-(1000 / df + 40 / sqrtl(df)) / step);
  const long double right = asinhl(log1pl(sqrtl(2000 / df)) / step);
  NctBoundary slope = {&kernel, step, 0, 0};
  const long double mode = nct_boundary(left, right, &slope);
  long double peak, unused;
  nct_evaluate(&kernel, step * sinhl(mode), &peak, &unused);
  const long double span = step * sinhl(right) - step * sinhl(left);
  if (!isfinite(peak) || peak + logl(span) < logl((long double)datamunge_double_true_min()) - 2) return base;
  const NctScaled scaled = {&kernel, peak};
  long double integral = 0;
  const long double limits[2] = {left, right};
  const long double drops[3] = {4, 16, 48};
  for (int l = 0; l < 2; ++l) {
    long double inner = mode;
    for (int d = 0; d < 3; ++d) {
      NctBoundary level = {&kernel, step, 1, peak - drops[d]};
      const long double outer = nct_boundary(inner, limits[l], &level);
      const long double low = step * sinhl(inner), high = step * sinhl(outer);
      integral += nct_integrate(&scaled, min_l(low, high), max_l(low, high), 12);
      inner = outer;
    }
  }
  return clamp_l(base + expl(peak + logl(integral)), 0.L, 1.L);
}

/* ------------------------------------------------------------------ gamma draws */

datamunge_status datamunge_random_positive_uniform(datamunge_random_Source* source, long double* out) {
  double sample;
  do {
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &sample));
  } while (sample == 0);
  *out = sample;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_gamma_draw_log(datamunge_random_Source* source, long double shape,
                                                 long double log_scale, long double* out) {
  if (shape < 1) {
    long double boosted, u;
    DATAMUNGE_TRY(datamunge_random_gamma_draw_log(source, 1 + shape, log_scale, &boosted));
    DATAMUNGE_TRY(datamunge_random_positive_uniform(source, &u));
    *out = boosted + (log_scale / shape) * logl(u);
    return DATAMUNGE_OK;
  }
  const long double d = shape - 1.L / 3;
  const long double c = (1.L / 3) / sqrtl(d);
  for (;;) {
    double normal;
    DATAMUNGE_TRY(datamunge_random_normal(source, &normal));
    const long double z = normal;
    const long double w = c * z;
    if (w <= -1) continue;
    double u;
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
    const long double square = z * z;
    const long double delta = w * (3 + w * (3 + w));
    /* Store the extended-precision operands before TinyCC compares them. */
    const long double uniform = u;
    const long double quick_bound = 1 - .0331L * square * square;
    bool accepted = uniform < quick_bound;
    if (!accepted) {
      const long double log_uniform = log(u);
      const long double bound = square / 2 - d * datamunge_random_gamma_divergence(delta);
      accepted = log_uniform < bound;
    }
    if (accepted) {
      *out = log_scale * (logl(d) + 3 * log1pl(w));
      return DATAMUNGE_OK;
    }
  }
}
