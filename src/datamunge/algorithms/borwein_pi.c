/** @file borwein_pi.c
 *  @brief Borwein quartic iteration with optional sequence/trace capture. */
#include <datamunge/algorithms/borwein_pi.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

/* Runs the shared kernel; values (if any) receives requested+1 estimates, trace->steps is
 * filled when record is set. */
static datamunge_status iterate(int iterations, int evaluation, bool record,
                                double* values, datamunge_algorithms_BorweinTrace* trace) {
  memset(trace, 0, sizeof *trace);
  if (evaluation != DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT && evaluation != DATAMUNGE_ALGORITHMS_BORWEIN_RATIONALISED)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown Borwein evaluation mode");
  trace->evaluation = (datamunge_algorithms_BorweinEvaluation)evaluation;
  trace->requested_iterations = 0 < iterations ? iterations : 0;
  const double square_root = sqrt(2.0);
  double y = square_root - 1;
  double a = 6 - 4 * square_root;
  trace->initial_y = y;
  trace->initial_inverse_pi = a;
  trace->initial_estimate = trace->estimate = 1 / a;
  size_t written = 0, capacity = 0;
  if (values) values[written++] = trace->initial_estimate;
  for (int k = 0; k < trace->requested_iterations; ++k) {
    const double y_fourth = y * y * y * y;
    const double root = pow(1 - y_fourth, .25);
    const double next_y = evaluation == DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT
                              ? (1 - root) / (1 + root)
                              : y_fourth / ((1 + root) * (1 + root + root * root + root * root * root));
    if (k > (INT_MAX - 3) / 2) {
      datamunge_algorithms_BorweinTrace_free(trace);
      return datamunge_error(DATAMUNGE_OVERFLOW, "Borwein scale exponent exceeds int");
    }
    const double scale = ldexp(1.0, 2 * k + 3);
    if (!isfinite(scale)) {
      datamunge_algorithms_BorweinTrace_free(trace);
      return datamunge_error(DATAMUNGE_OVERFLOW, "Borwein scale exceeds double");
    }
    const double p1 = (1 + next_y) * (1 + next_y);
    const double p4 = p1 * p1;
    const double correction = scale * next_y * (1 + next_y + next_y * next_y);
    const double next_a = a * p4 - correction;
    if (!isfinite(next_a) || next_a <= 0 || !isfinite(next_y)) {
      datamunge_algorithms_BorweinTrace_free(trace);
      return datamunge_error(DATAMUNGE_OVERFLOW, "Borwein state is not positive finite");
    }
    trace->iterations_performed = k + 1;
    trace->estimate = 1 / next_a;
    trace->stagnated = next_a == a;
    if (record) {
      if (trace->step_count == capacity) {
        const size_t c = capacity ? 2 * capacity : 4;
        void* p = datamunge_realloc(trace->steps, c * sizeof *trace->steps);
        if (!p) {
          datamunge_algorithms_BorweinTrace_free(trace);
          return datamunge_error(DATAMUNGE_NO_MEMORY, "Borwein trace: out of memory");
        }
        trace->steps = (datamunge_algorithms_BorweinStep*)p;
        capacity = c;
      }
      datamunge_algorithms_BorweinStep* s = &trace->steps[trace->step_count++];
      s->iteration = k + 1;
      s->previous_y = y;
      s->y_fourth = y_fourth;
      s->fourth_root = root;
      s->y = next_y;
      s->inverse_pi = next_a;
      s->estimate = trace->estimate;
      s->scale = scale;
      s->correction = correction;
      s->unchanged = trace->stagnated;
      s->root_rounded_to_one = root == 1 && y_fourth > 0;
    }
    if (values) values[written++] = trace->estimate;
    y = next_y;
    a = next_a;
    if (trace->stagnated) break;
  }
  if (values)
    while (written < (size_t)trace->requested_iterations + 1) values[written++] = trace->estimate;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_borwein_pi(int iterations, double* out) {
  datamunge_algorithms_BorweinTrace trace;
  DATAMUNGE_TRY(iterate(iterations, DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT, false, NULL, &trace));
  *out = trace.estimate;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_borwein_pi_sequence(int iterations, double* values) {
  datamunge_algorithms_BorweinTrace trace;
  return iterate(iterations, DATAMUNGE_ALGORITHMS_BORWEIN_DIRECT, false, values, &trace);
}

datamunge_status datamunge_algorithms_borwein_pi_trace(int iterations, int evaluation, datamunge_algorithms_BorweinTrace* out) {
  return iterate(iterations, evaluation, true, NULL, out);
}

void datamunge_algorithms_BorweinTrace_free(datamunge_algorithms_BorweinTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

double datamunge_algorithms_borwein_pi_log10_error_bound(int iterations) {
  const int n = 0 < iterations ? iterations : 0;
  if (n > (DBL_MAX_EXP - 2) / 2) return -INFINITY;
  const double pi = acos(-1.0);
  return 2 * log10(pi) + ((double)n + 2) * log10(4.) - ldexp(2 * pi / log(10.), 2 * n);
}
