/** @file newton_division.c
 *  @brief Scaled finite division over shared reciprocal updates (newton_division.h). */
#include <datamunge/algorithms/newton_division.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_NewtonDivisionRun Run;
typedef datamunge_algorithms_NewtonDivisionTrace Trace;

static datamunge_status run(double n, double d, Trace* out, size_t cap, Run* r) {
  bool negative;
  double x, product;
  int i;
  if (!isfinite(n) || !isfinite(d) || d == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Newton division: finite operands and nonzero divisor required");
  if (out) {
    if (cap && cap < 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newton division: capture base");
    out->numerator = n;
    out->denominator = d;
    out->captured_entries = 3;
  }
  memset(r, 0, sizeof(*r));
  negative = (signbit(n) != 0) != (signbit(d) != 0);
  if (n == 0) {
    r->zero_shortcut = true;
    r->quotient = copysign(0., negative ? -1. : 1.);
    return DATAMUNGE_OK;
  }
  r->numerator_mantissa = frexp(fabs(n), &r->numerator_exponent);
  r->denominator_mantissa = frexp(fabs(d), &r->denominator_exponent);
  r->seed = 48. / 17. - (32. / 17.) * r->denominator_mantissa;
  x = r->seed;
  for (i = 0; i < DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_MAX_UPDATES; ++i) {
    datamunge_algorithms_NewtonReciprocalStep step;
    if (out) {
      if (cap && out->captured_entries == cap)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newton division: capture quota");
      ++out->captured_entries;
    }
    DATAMUNGE_TRY(datamunge_algorithms_newton_reciprocal_step(r->denominator_mantissa, x, &step));
    ++r->updates;
    if (out) out->steps[out->step_count++] = step;
    r->stationary = fabs(step.after - x) <= 1e-17 * fabs(step.after);
    x = step.after;
    if (r->stationary) break;
  }
  r->reciprocal = x;
  product = r->numerator_mantissa * x;
  r->quotient = ldexp(negative ? -product : product, r->numerator_exponent - r->denominator_exponent);
  if (!isfinite(r->quotient)) return datamunge_error(DATAMUNGE_OVERFLOW, "Newton division: quotient overflow");
  r->underflowed = r->quotient == 0;
  r->subnormal = fpclassify(r->quotient) == FP_SUBNORMAL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_newton_raphson_division(double n, double d, double* out) {
  Run r;
  DATAMUNGE_TRY(run(n, d, NULL, 0, &r));
  *out = r.quotient;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_newton_division_run(double n, double d, Run* out) {
  Run r;
  DATAMUNGE_TRY(run(n, d, NULL, 0, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_newton_division_trace(double n, double d, size_t cap, Trace* out) {
  memset(out, 0, sizeof(*out));
  return run(n, d, out, cap, &out->run);
}

void datamunge_algorithms_newton_division_demo_pairs(
    datamunge_algorithms_NewtonDivisionPair out[DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT]) {
  static const double pairs[4][2] = {{1., 3.}, {-7., 1024.}, {5., 1e-9}, {22., 7.}};
  int i;
  for (i = 0; i < 4; ++i) {
    out[i].numerator = pairs[i][0];
    out[i].denominator = pairs[i][1];
  }
}

datamunge_status datamunge_algorithms_newton_division_check(size_t samples, uint64_t seed,
                                                            datamunge_algorithms_NewtonDivisionCheck* c) {
  datamunge_random_MersenneTwister64 rng;
  size_t i;
  if (samples > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Newton division study: sample cap");
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  memset(c, 0, sizeof(*c));
  for (i = 0; i < samples; ++i) {
    const double mn = .5 + .5 * (double)(datamunge_random_MersenneTwister64_next(&rng) >> 11) * 0x1.0p-53;
    const double md = .5 + .5 * (double)(datamunge_random_MersenneTwister64_next(&rng) >> 11) * 0x1.0p-53;
    const int en = (int)(datamunge_random_MersenneTwister64_next(&rng) % 1001) - 500;
    const int ed = (int)(datamunge_random_MersenneTwister64_next(&rng) % 1001) - 500;
    const bool sn = datamunge_random_MersenneTwister64_next(&rng) & 1;
    const bool sd = datamunge_random_MersenneTwister64_next(&rng) & 1;
    const double n = ldexp(sn ? -mn : mn, en), d = ldexp(sd ? -md : md, ed);
    double value = 0, reference, error;
    DATAMUNGE_TRY(datamunge_algorithms_newton_raphson_division(n, d, &value));
    reference = n / d;
    error = (double)fabsl(((long double)value - reference) / reference);
    ++c->checked;
    if (error > c->max_relative_error) {
      c->max_relative_error = error;
      c->worst_index = i;
    }
  }
  return DATAMUNGE_OK;
}
