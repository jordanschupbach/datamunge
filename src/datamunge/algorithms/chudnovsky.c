/** @file chudnovsky.c
 *  @brief Chudnovsky pi series by term-ratio recurrence. */
#include <datamunge/algorithms/chudnovsky.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

static const double A = 13591409;
static const double B = 545140134;
static const double cube_over_24 = 10939058860032000.0;
#define RHO (72.0L / 10939058860032000.0L)

static double ratio(int index) {
  const double k = index, n = k + 1;
  return -(6 - 5 / n) * (2 - 1 / n) * (6 - 1 / n) / cube_over_24 * (1 + B / (A + B * k));
}

void datamunge_algorithms_ChudnovskyTrace_free(datamunge_algorithms_ChudnovskyTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status run(int terms, bool record, datamunge_algorithms_ChudnovskyTrace* out) {
  memset(out, 0, sizeof *out);
  out->first_unchanged_index = -1;
  if (terms < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chudnovsky_pi: terms must be positive");
  out->terms_requested = terms;
  out->stop = DATAMUNGE_ALGORITHMS_CHUDNOVSKY_REQUESTED_TERMS;
  const double normalizer = 426880.0 * sqrt(10005.0);
  double sum = 0, term = A;
  size_t capacity = 0;
  for (int k = 0; k < terms; ++k) {
    double factor = 0;
    if (k) {
      factor = ratio(k - 1);
      term *= factor;
      ++out->ratio_evaluations;
    }
    const double before = sum;
    sum += term;
    ++out->sum_additions;
    ++out->terms_evaluated;
    const bool changed = sum != before;
    if (!changed && out->first_unchanged_index < 0) out->first_unchanged_index = k;
    if (record) {
      if (out->step_count == capacity) {
        const size_t next = capacity ? capacity * 2 : 32;
        void* p = datamunge_realloc(out->steps, next * sizeof *out->steps);
        if (!p) {
          datamunge_algorithms_ChudnovskyTrace_free(out);
          return datamunge_error(DATAMUNGE_NO_MEMORY, "chudnovsky: out of memory");
        }
        out->steps = (datamunge_algorithms_ChudnovskyStep*)p;
        capacity = next;
      }
      datamunge_algorithms_ChudnovskyStep* s = &out->steps[out->step_count++];
      s->index = k;
      s->ratio_to_previous = factor;
      s->term = term;
      s->sum_before = before;
      s->sum_after = sum;
      s->estimate = normalizer / sum;
      s->sum_changed = changed;
    }
    if (term == 0) {
      out->stop = DATAMUNGE_ALGORITHMS_CHUDNOVSKY_TERM_UNDERFLOW;
      break;
    }
  }
  out->value = normalizer / sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chudnovsky_term_ratio(int index, double* out) {
  if (index < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chudnovsky: ratio index must be nonnegative");
  *out = ratio(index);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_chudnovsky_digits_per_term(void) { return (double)(-log10l(RHO)); }

datamunge_status datamunge_algorithms_chudnovsky_log10_truncation_bound(int terms, double* out) {
  if (terms < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "chudnovsky: truncation term count must be positive");
  const long double first = 5.0L * ((long double)A + (long double)B) / (long double)cube_over_24;
  const long double lower = (long double)A - first;
  *out = (double)(log10l(426880.0L) + 0.5L * log10l(10005.0L) + log10l(first) + ((long double)terms - 1) * log10l(RHO) -
                  2 * log10l(lower));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chudnovsky_pi(int terms, double* out) {
  datamunge_algorithms_ChudnovskyTrace t;
  DATAMUNGE_TRY(run(terms, false, &t));
  *out = t.value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_chudnovsky_pi_trace(int terms, datamunge_algorithms_ChudnovskyTrace* out) {
  return run(terms, true, out);
}
