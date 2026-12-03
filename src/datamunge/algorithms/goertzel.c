/** @file goertzel.c
 *  @brief Shared Goertzel recurrence for runs, traces and DTMF peaks; sinusoid synthesis.
 */
#include <datamunge/algorithms/goertzel.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GoertzelRun gz_run;
typedef datamunge_algorithms_GoertzelEvent gz_event;

static const double gz_pi = 3.141592653589793238462643383279502884;
static const double gz_rows[4] = {697, 770, 852, 941};
static const double gz_columns[4] = {1209, 1336, 1477, 1633};
static const char gz_keypad[4][4] = {
    {'1', '2', '3', 'A'}, {'4', '5', '6', 'B'}, {'7', '8', '9', 'C'}, {'*', '0', '#', 'D'}};

/** @brief Size of the C++ GoertzelEvent (for vector::max_size()). */
#define GZ_CXX_EVENT_SIZE 48

static datamunge_status gz_samples(const double* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Goertzel: finite samples required");
  return DATAMUNGE_OK;
}

static datamunge_status gz_rate(double fs) {
  if (!isfinite(fs) || fs <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "signal: finite positive sample rate required");
  return DATAMUNGE_OK;
}

static datamunge_status gz_mode(datamunge_algorithms_GoertzelFrequencyMode mode) {
  if (mode != DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN && mode != DATAMUNGE_ALGORITHMS_GOERTZEL_UNROUNDED)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Goertzel: unknown frequency mode");
  return DATAMUNGE_OK;
}

static datamunge_status gz_finite(double value, double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "Goertzel/signal: nonfinite evaluated value");
  if (out) *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status gz_legacy_integer(double expression, int* out) {
  DATAMUNGE_TRY(gz_finite(expression, NULL));
  const double t = trunc(expression);
  const double lower = (double)INT_MIN;
  if (t < lower || t >= -lower) return datamunge_error(DATAMUNGE_OVERFLOW, "Goertzel: selected bin cannot fit int");
  *out = (int)expression;
  return DATAMUNGE_OK;
}

typedef struct gz_events {
  datamunge_algorithms_GoertzelTrace* trace;
  size_t cap, maximum;
} gz_events;

static datamunge_status gz_append(gz_events* ev, datamunge_algorithms_GoertzelEventKind kind, size_t index,
                                  double input, double s1, double s2, double value) {
  if (!ev) return DATAMUNGE_OK;
  datamunge_algorithms_GoertzelTrace* t = ev->trace;
  if ((ev->maximum && t->event_count >= ev->maximum) || t->event_count == (size_t)PTRDIFF_MAX / GZ_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Goertzel: complete record quota/capacity exceeded");
  if (t->event_count == ev->cap) {
    const size_t next = ev->cap ? ev->cap * 2 : 16;
    gz_event* p = (gz_event*)datamunge_realloc(t->events, next * sizeof(gz_event));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Goertzel: out of memory");
    t->events = p;
    ev->cap = next;
  }
  gz_event* e = &t->events[t->event_count++];
  e->kind = kind;
  e->index = index;
  e->input = input;
  e->before_s1 = s1;
  e->before_s2 = s2;
  e->value = value;
  return DATAMUNGE_OK;
}

static datamunge_status gz_execute(const double* x, size_t n, gz_run* r, gz_events* ev) {
  const double coeff = r->coefficient;
  DATAMUNGE_TRY(gz_append(ev, DATAMUNGE_ALGORITHMS_GOERTZEL_INITIAL, 0, 0, 0, 0, coeff));
  double s1 = 0, s2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double s0 = x[i] + coeff * s1 - s2;
    DATAMUNGE_TRY(gz_finite(s0, NULL));
    DATAMUNGE_TRY(gz_append(ev, DATAMUNGE_ALGORITHMS_GOERTZEL_SAMPLE, i, x[i], s1, s2, s0));
    s2 = s1;
    s1 = s0;
    ++r->sample_updates;
  }
  const double power = n ? s1 * s1 + s2 * s2 - coeff * s1 * s2 : 0.;
  DATAMUNGE_TRY(gz_finite(power, NULL));
  DATAMUNGE_TRY(gz_append(ev, DATAMUNGE_ALGORITHMS_GOERTZEL_STOP, n, 0, s1, s2, power));
  r->s1 = s1;
  r->s2 = s2;
  r->power = power;
  return DATAMUNGE_OK;
}

static datamunge_status gz_frequency_plan(const double* x, size_t n, double f, double fs,
                                          datamunge_algorithms_GoertzelFrequencyMode mode, gz_run* r) {
  DATAMUNGE_TRY(gz_samples(x, n));
  DATAMUNGE_TRY(gz_rate(fs));
  DATAMUNGE_TRY(gz_mode(mode));
  if (!isfinite(f)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Goertzel: finite target frequency required");
  memset(r, 0, sizeof *r);
  r->sample_count = n;
  r->frequency_mode = mode;
  if (!n) return DATAMUNGE_OK;
  if (mode == DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN) {
    DATAMUNGE_TRY(gz_legacy_integer(0.5 + (double)n * f / fs, &r->selected_bin));
    DATAMUNGE_TRY(gz_finite(2 * gz_pi * (double)r->selected_bin / (double)n, &r->omega));
  } else {
    DATAMUNGE_TRY(gz_finite(2 * gz_pi * f / fs, &r->omega));
  }
  DATAMUNGE_TRY(gz_finite(2 * cos(r->omega), &r->coefficient));
  r->has_coefficient = true;
  return DATAMUNGE_OK;
}

static datamunge_status gz_bin_plan(const double* x, size_t n, size_t k, gz_run* r) {
  DATAMUNGE_TRY(gz_samples(x, n));
  memset(r, 0, sizeof *r);
  r->sample_count = n;
  r->bin_indexed = true;
  r->bin = k;
  if (!n) return DATAMUNGE_OK;
  DATAMUNGE_TRY(gz_finite(2 * gz_pi * (double)k / (double)n, &r->omega));
  DATAMUNGE_TRY(gz_finite(2 * cos(r->omega), &r->coefficient));
  r->has_coefficient = true;
  return DATAMUNGE_OK;
}

static datamunge_status gz_traced(const double* x, size_t n, const gz_run* plan, size_t max_records,
                                  datamunge_algorithms_GoertzelTrace* out) {
  datamunge_algorithms_GoertzelTrace t;
  memset(&t, 0, sizeof t);
  t.run = *plan;
  gz_events ev = {&t, 0, max_records};
  const datamunge_status st = gz_execute(x, n, &t.run, &ev);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GoertzelTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GoertzelTrace_free(datamunge_algorithms_GoertzelTrace* t) {
  if (!t) return;
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_goertzel_run(const double* x, size_t n, double target_freq, double sample_rate,
                                                   datamunge_algorithms_GoertzelFrequencyMode mode, gz_run* out) {
  gz_run r;
  DATAMUNGE_TRY(gz_frequency_plan(x, n, target_freq, sample_rate, mode, &r));
  DATAMUNGE_TRY(gz_execute(x, n, &r, NULL));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_goertzel_bin_run(const double* x, size_t n, size_t k, gz_run* out) {
  gz_run r;
  DATAMUNGE_TRY(gz_bin_plan(x, n, k, &r));
  DATAMUNGE_TRY(gz_execute(x, n, &r, NULL));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_goertzel_trace(const double* x, size_t n, double target_freq,
                                                     double sample_rate,
                                                     datamunge_algorithms_GoertzelFrequencyMode mode,
                                                     size_t max_records, datamunge_algorithms_GoertzelTrace* out) {
  gz_run plan;
  DATAMUNGE_TRY(gz_frequency_plan(x, n, target_freq, sample_rate, mode, &plan));
  return gz_traced(x, n, &plan, max_records, out);
}

datamunge_status datamunge_algorithms_goertzel_bin_trace(const double* x, size_t n, size_t k, size_t max_records,
                                                         datamunge_algorithms_GoertzelTrace* out) {
  gz_run plan;
  DATAMUNGE_TRY(gz_bin_plan(x, n, k, &plan));
  return gz_traced(x, n, &plan, max_records, out);
}

datamunge_status datamunge_algorithms_sinusoid_signal(size_t n, double sample_rate,
                                                      const datamunge_algorithms_Sinusoid* terms, size_t term_count,
                                                      size_t max_samples, double** out) {
  DATAMUNGE_TRY(gz_rate(sample_rate));
  for (size_t j = 0; j < term_count; ++j)
    if (!isfinite(terms[j].frequency_hz) || !isfinite(terms[j].amplitude) || !isfinite(terms[j].phase_radians))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "signal: finite sinusoid descriptors required");
  if ((max_samples && n > max_samples) || n > (size_t)PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "signal: whole sample count exceeds quota/capacity");
  double* r = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
  if (!r) return datamunge_error(DATAMUNGE_NO_MEMORY, "signal: out of memory");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < term_count; ++j) {
      const datamunge_algorithms_Sinusoid* tone = &terms[j];
      double phase = 0;
      datamunge_status st =
          gz_finite(2 * gz_pi * tone->frequency_hz * (double)i / sample_rate + tone->phase_radians, &phase);
      if (st == DATAMUNGE_OK) st = gz_finite(r[i] + tone->amplitude * sin(phase), &r[i]);
      if (st != DATAMUNGE_OK) {
        datamunge_free(r);
        return st;
      }
    }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dtmf_signal(char key, size_t n, double sample_rate, size_t max_samples,
                                                  double** out) {
  for (size_t r = 0; r < 4; ++r)
    for (size_t c = 0; c < 4; ++c)
      if (gz_keypad[r][c] == key) {
        const datamunge_algorithms_Sinusoid terms[2] = {{gz_rows[r], 1, 0}, {gz_columns[c], 1, 0}};
        return datamunge_algorithms_sinusoid_signal(n, sample_rate, terms, 2, max_samples, out);
      }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DTMF: expected one of 0123456789*#ABCD");
}

datamunge_status datamunge_algorithms_dtmf_peaks(const double* x, size_t n, double sample_rate,
                                                 datamunge_algorithms_GoertzelFrequencyMode mode,
                                                 datamunge_algorithms_DtmfPeaks* out) {
  DATAMUNGE_TRY(gz_samples(x, n));
  DATAMUNGE_TRY(gz_rate(sample_rate));
  DATAMUNGE_TRY(gz_mode(mode));
  datamunge_algorithms_DtmfPeaks r;
  memset(&r, 0, sizeof r);
  for (size_t i = 0; i < 8; ++i) {
    r.target_hz[i] = i < 4 ? gz_rows[i] : gz_columns[i - 4];
    DATAMUNGE_TRY(datamunge_algorithms_goertzel_run(x, n, r.target_hz[i], sample_rate, mode, &r.responses[i]));
    const size_t count = r.responses[i].sample_updates;
    if (count > SIZE_MAX - r.sample_updates)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DTMF: aggregate update count overflow");
    r.sample_updates += count;
  }
  for (size_t i = 1; i < 4; ++i) {
    if (r.responses[i].power > r.responses[r.row].power) r.row = i;
    if (r.responses[i + 4].power > r.responses[r.column + 4].power) r.column = i;
  }
  r.candidate = gz_keypad[r.row][r.column];
  *out = r;
  return DATAMUNGE_OK;
}
