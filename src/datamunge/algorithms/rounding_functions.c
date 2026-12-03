/** @file rounding_functions.c
 *  @brief Original-fraction rounding producer and widened error summaries. */
#include <datamunge/algorithms/rounding_functions.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

static const char* mode_name(datamunge_algorithms_RoundMode mode) {
  switch (mode) {
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_TO_EVEN: return "half-to-even";
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_AWAY_FROM_ZERO: return "half-away-from-zero";
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_UP: return "half-up";
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_DOWN: return "half-down";
    case DATAMUNGE_ALGORITHMS_ROUND_TOWARD_ZERO: return "toward-zero";
    case DATAMUNGE_ALGORITHMS_ROUND_CEIL: return "ceil";
    case DATAMUNGE_ALGORITHMS_ROUND_FLOOR: return "floor";
  }
  return NULL;
}

datamunge_status datamunge_algorithms_round_mode_name(datamunge_algorithms_RoundMode mode, const char** out) {
  const char* name = mode_name(mode);
  if (!name) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rounding: unsupported rule");
  *out = name;
  return DATAMUNGE_OK;
}

/* Rounds with a supported mode. */
static double round_valid(double x, datamunge_algorithms_RoundMode mode) {
  if (!isfinite(x) || x == 0) return x;
  if (mode == DATAMUNGE_ALGORITHMS_ROUND_TOWARD_ZERO) return trunc(x);
  if (mode == DATAMUNGE_ALGORITHMS_ROUND_CEIL) return ceil(x);
  if (mode == DATAMUNGE_ALGORITHMS_ROUND_FLOOR) return floor(x);
  /* Avoid cancellation around negative half even when long double has double precision. */
  if (x < 0 && x > -1) {
    if (x > -.5) return 0;
    if (x < -.5) return -1;
  }
  const double lower = floor(x);
  const long double fraction = (long double)x - lower;
  if (fraction < .5) return lower;
  if (fraction > .5) return lower + 1;
  switch (mode) {
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_TO_EVEN: return fmod(lower, 2) == 0 ? lower : lower + 1;
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_AWAY_FROM_ZERO: return x < 0 ? lower : lower + 1;
    case DATAMUNGE_ALGORITHMS_ROUND_HALF_UP: return lower + 1;
    default: return lower; /* HALF_DOWN */
  }
}

datamunge_status datamunge_algorithms_round_with(double x, datamunge_algorithms_RoundMode mode, double* out) {
  if (!mode_name(mode)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rounding: unsupported rule");
  *out = round_valid(x, mode);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_round_half_to_even(double x) { return round_valid(x, DATAMUNGE_ALGORITHMS_ROUND_HALF_TO_EVEN); }
double datamunge_algorithms_round_half_away_from_zero(double x) {
  return round_valid(x, DATAMUNGE_ALGORITHMS_ROUND_HALF_AWAY_FROM_ZERO);
}
double datamunge_algorithms_round_half_up(double x) { return round_valid(x, DATAMUNGE_ALGORITHMS_ROUND_HALF_UP); }
double datamunge_algorithms_round_half_down(double x) { return round_valid(x, DATAMUNGE_ALGORITHMS_ROUND_HALF_DOWN); }
double datamunge_algorithms_round_toward_zero(double x) { return round_valid(x, DATAMUNGE_ALGORITHMS_ROUND_TOWARD_ZERO); }

datamunge_status datamunge_algorithms_rounding_run(const double* values, size_t size, datamunge_algorithms_RoundMode mode,
                                                   size_t cap, int capture, datamunge_algorithms_RoundingRun* out) {
  if (!mode_name(mode)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rounding: unsupported rule");
  if (cap && size > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "rounding: sample policy");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rounding: nonfinite sample");
  memset(out, 0, sizeof *out);
  out->mode = mode;
  if (size) {
    out->rounded = (double*)datamunge_alloc(size * sizeof(double));
    if (capture) out->steps = (datamunge_algorithms_RoundingStep*)datamunge_alloc(size * sizeof *out->steps);
    if (!out->rounded || (capture && !out->steps)) {
      datamunge_algorithms_RoundingRun_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  long double total = 0;
  for (size_t i = 0; i < size; ++i) {
    const double x = values[i];
    const double lower = floor(x), value = round_valid(x, mode), error = value - x;
    const long double fraction = (long double)x - lower;
    double integral_part = 0;
    const bool tie = modf(fabs(x), &integral_part) == .5;
    out->ties += tie;
    out->rounded[out->size++] = value;
    total += (long double)value - x;
    out->mean_error = (double)(total / out->size);
    if (capture) {
      datamunge_algorithms_RoundingStep* s = &out->steps[out->steps_size++];
      s->input = x;
      s->lower = lower;
      s->fraction = fraction;
      s->tie = tie;
      s->rounded = value;
      s->error = error;
      s->mean_error = out->mean_error;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_RoundingRun_free(datamunge_algorithms_RoundingRun* run) {
  if (!run) return;
  datamunge_free(run->rounded);
  datamunge_free(run->steps);
  run->rounded = NULL;
  run->steps = NULL;
  run->size = 0;
  run->steps_size = 0;
}

void datamunge_algorithms_rounding_example_ties(double out[60]) {
  for (int i = 0; i < 60; ++i) out[i] = i + .5;
}
