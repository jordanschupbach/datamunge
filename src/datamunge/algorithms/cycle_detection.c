/** @file cycle_detection.c
 *  @brief Canonical checked Brent/Floyd kernels and orbit/digit-map helpers (see cycle_detection.h). */
#include <datamunge/algorithms/cycle_detection.h>
#include <datamunge/base/alloc.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "../base/platform/int128.h"

/** @brief Increments a counter without wrapping. */
static datamunge_status cyc_increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "cycle counter exceeds size_t");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Borrowed transition, budget and counters of one invocation. */
typedef struct cyc_eval {
  datamunge_algorithms_cycle_fn f;
  void* user;
  size_t max_evaluations;
  datamunge_algorithms_CycleWork* work;
} cyc_eval;

/** @brief One counted transition charged to @p phase. */
static datamunge_status cyc_apply(cyc_eval* e, uint64_t value, datamunge_algorithms_CyclePhase phase, uint64_t* out) {
  datamunge_algorithms_CycleWork* w = e->work;
  if (e->max_evaluations && w->evaluations >= e->max_evaluations)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cycle evaluation budget exhausted");
  if (w->evaluations == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "cycle evaluations exceed size_t");
  DATAMUNGE_TRY(e->f(e->user, value, out));
  ++w->evaluations;
  switch (phase) {
    case DATAMUNGE_ALGORITHMS_CYCLE_DETECT: ++w->detection_evaluations; break;
    case DATAMUNGE_ALGORITHMS_CYCLE_ALIGN: ++w->alignment_evaluations; break;
    case DATAMUNGE_ALGORITHMS_CYCLE_LOCATE: ++w->entry_evaluations; break;
    case DATAMUNGE_ALGORITHMS_CYCLE_MEASURE: ++w->period_evaluations; break;
  }
  return DATAMUNGE_OK;
}

/** @brief One counted equality test. */
static datamunge_status cyc_equal(cyc_eval* e, uint64_t a, uint64_t b, bool* out) {
  DATAMUNGE_TRY(cyc_increment(&e->work->comparisons));
  *out = a == b;
  return DATAMUNGE_OK;
}

/** @brief Appends one record to a growable array of @p size-byte records. */
static datamunge_status cyc_push(void** data, size_t* count, size_t* capacity, size_t size, const void* record) {
  if (*count == *capacity) {
    const size_t next = *capacity ? *capacity * 2 : 16;
    if (next > SIZE_MAX / size) return DATAMUNGE_NO_MEMORY;
    void* p = datamunge_realloc(*data, next * size);
    if (!p) return DATAMUNGE_NO_MEMORY;
    *data = p;
    *capacity = next;
  }
  memcpy((char*)*data + *count * size, record, size);
  ++*count;
  return DATAMUNGE_OK;
}

/** @brief Brent recording state. */
typedef struct brent_rec {
  datamunge_algorithms_BrentCycleTrace* trace; /* NULL: no recording */
  size_t capacity;
} brent_rec;

/** @brief Records one Brent state when recording. */
static datamunge_status brent_record(brent_rec* r, const datamunge_algorithms_CycleWork* w,
                                     datamunge_algorithms_CyclePhase phase, uint64_t reference, uint64_t runner,
                                     size_t reference_index, size_t runner_index, size_t power, size_t offset,
                                     bool checkpoint) {
  if (!r->trace) return DATAMUNGE_OK;
  datamunge_algorithms_BrentCycleStep s = {phase, reference, runner, reference_index, runner_index,
                                           power, offset, w->evaluations, checkpoint};
  void* data = r->trace->steps;
  datamunge_status st = cyc_push(&data, &r->trace->step_count, &r->capacity, sizeof s, &s);
  r->trace->steps = data;
  return st;
}

/** @brief The canonical Brent kernel. */
static datamunge_status brent_kernel(uint64_t x0, cyc_eval* e, brent_rec* r) {
  datamunge_algorithms_CycleWork* w = e->work;
  size_t power = 1, lambda = 1, reference_index = 0, runner_index = 1;
  uint64_t reference = x0, runner = 0;
  bool eq = false;
  DATAMUNGE_TRY(cyc_apply(e, x0, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &runner));
  DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, reference, runner, reference_index, runner_index,
                             power, lambda, false));
  for (;;) {
    DATAMUNGE_TRY(cyc_equal(e, reference, runner, &eq));
    if (eq) break;
    if (power == lambda) {
      if (power > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_OVERFLOW, "Brent block length exceeds size_t");
      reference = runner;
      reference_index = runner_index;
      power *= 2;
      lambda = 0;
      DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, reference, runner, reference_index,
                                 runner_index, power, lambda, true));
    }
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &runner));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_increment(&lambda));
    DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, reference, runner, reference_index,
                               runner_index, power, lambda, false));
  }
  reference = runner = x0;
  reference_index = runner_index = 0;
  DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_ALIGN, reference, runner, 0, 0, 0, 0, false));
  for (size_t i = 0; i < lambda; ++i) {
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_ALIGN, &runner));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_ALIGN, reference, runner, 0, runner_index, 0,
                               runner_index, false));
  }
  size_t mu = 0;
  DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, reference, runner, 0, runner_index, 0, 0, false));
  for (;;) {
    DATAMUNGE_TRY(cyc_equal(e, reference, runner, &eq));
    if (eq) break;
    DATAMUNGE_TRY(cyc_apply(e, reference, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, &reference));
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, &runner));
    DATAMUNGE_TRY(cyc_increment(&reference_index));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_increment(&mu));
    DATAMUNGE_TRY(brent_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, reference, runner, reference_index,
                               runner_index, 0, mu, false));
  }
  w->result.lambda = lambda;
  w->result.mu = mu;
  w->entry = reference;
  return DATAMUNGE_OK;
}

/** @brief Floyd recording state. */
typedef struct floyd_rec {
  datamunge_algorithms_FloydCycleTrace* trace; /* NULL: no recording */
  size_t capacity;
  size_t cap;
} floyd_rec;

/** @brief Admits the next pair under the row cap. */
static datamunge_status floyd_admit(const floyd_rec* r) {
  if (r->trace && ((r->cap && r->trace->step_count >= r->cap) || r->trace->step_count == SIZE_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Floyd trace row cap exhausted");
  return DATAMUNGE_OK;
}

/** @brief Records one Floyd pair when recording. */
static datamunge_status floyd_record(floyd_rec* r, const datamunge_algorithms_CycleWork* w,
                                     datamunge_algorithms_CyclePhase phase, uint64_t tortoise, uint64_t hare,
                                     size_t tortoise_index, size_t hare_index, size_t progress, bool entry) {
  if (!r->trace) return DATAMUNGE_OK;
  datamunge_algorithms_FloydCycleStep s = {phase, tortoise, hare, tortoise_index, hare_index,
                                           progress, w->evaluations, entry};
  void* data = r->trace->steps;
  datamunge_status st = cyc_push(&data, &r->trace->step_count, &r->capacity, sizeof s, &s);
  r->trace->steps = data;
  return st;
}

/** @brief The canonical Floyd kernel (with the historical repeated initial f(x0)). */
static datamunge_status floyd_kernel(uint64_t x0, cyc_eval* e, floyd_rec* r) {
  datamunge_algorithms_CycleWork* w = e->work;
  uint64_t reference = 0, intermediate = 0, runner = 0;
  bool eq = false;
  DATAMUNGE_TRY(floyd_admit(r));
  DATAMUNGE_TRY(cyc_apply(e, x0, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &reference));
  DATAMUNGE_TRY(cyc_apply(e, x0, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &intermediate));
  DATAMUNGE_TRY(cyc_apply(e, intermediate, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &runner));
  size_t reference_index = 1, runner_index = 2;
  DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, reference, runner, reference_index, runner_index,
                             reference_index, true));
  for (;;) {
    DATAMUNGE_TRY(cyc_equal(e, reference, runner, &eq));
    if (eq) break;
    DATAMUNGE_TRY(floyd_admit(r));
    DATAMUNGE_TRY(cyc_increment(&reference_index));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_apply(e, reference, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &reference));
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &intermediate));
    DATAMUNGE_TRY(cyc_apply(e, intermediate, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, &runner));
    DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_DETECT, reference, runner, reference_index,
                               runner_index, reference_index, false));
  }
  DATAMUNGE_TRY(floyd_admit(r));
  reference = x0;
  reference_index = 0;
  size_t mu = 0;
  DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, reference, runner, reference_index, runner_index,
                             mu, true));
  for (;;) {
    DATAMUNGE_TRY(cyc_equal(e, reference, runner, &eq));
    if (eq) break;
    DATAMUNGE_TRY(floyd_admit(r));
    DATAMUNGE_TRY(cyc_increment(&reference_index));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_increment(&mu));
    DATAMUNGE_TRY(cyc_apply(e, reference, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, &reference));
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, &runner));
    DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_LOCATE, reference, runner, reference_index,
                               runner_index, mu, false));
  }
  w->entry = reference;
  size_t lambda = 1;
  DATAMUNGE_TRY(floyd_admit(r));
  runner_index = reference_index;
  DATAMUNGE_TRY(cyc_increment(&runner_index));
  DATAMUNGE_TRY(cyc_apply(e, reference, DATAMUNGE_ALGORITHMS_CYCLE_MEASURE, &runner));
  DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_MEASURE, reference, runner, reference_index, runner_index,
                             lambda, true));
  for (;;) {
    DATAMUNGE_TRY(cyc_equal(e, reference, runner, &eq));
    if (eq) break;
    DATAMUNGE_TRY(floyd_admit(r));
    DATAMUNGE_TRY(cyc_increment(&runner_index));
    DATAMUNGE_TRY(cyc_increment(&lambda));
    DATAMUNGE_TRY(cyc_apply(e, runner, DATAMUNGE_ALGORITHMS_CYCLE_MEASURE, &runner));
    DATAMUNGE_TRY(floyd_record(r, w, DATAMUNGE_ALGORITHMS_CYCLE_MEASURE, reference, runner, reference_index,
                               runner_index, lambda, false));
  }
  w->result.lambda = lambda;
  w->result.mu = mu;
  return DATAMUNGE_OK;
}

/** @brief Empty-transition error. */
static datamunge_status cyc_empty(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cycle detection: empty transition");
}

datamunge_status datamunge_algorithms_brent_cycle_work(uint64_t x0, datamunge_algorithms_cycle_fn f, void* user,
                                                       size_t max_evaluations, datamunge_algorithms_CycleWork* out) {
  if (!f) return cyc_empty();
  datamunge_algorithms_CycleWork w;
  memset(&w, 0, sizeof w);
  cyc_eval e = {f, user, max_evaluations, &w};
  brent_rec r = {NULL, 0};
  DATAMUNGE_TRY(brent_kernel(x0, &e, &r));
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_floyd_cycle_work(uint64_t x0, datamunge_algorithms_cycle_fn f, void* user,
                                                       size_t max_evaluations, datamunge_algorithms_CycleWork* out) {
  if (!f) return cyc_empty();
  datamunge_algorithms_CycleWork w;
  memset(&w, 0, sizeof w);
  cyc_eval e = {f, user, max_evaluations, &w};
  floyd_rec r = {NULL, 0, 0};
  DATAMUNGE_TRY(floyd_kernel(x0, &e, &r));
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_brent_cycle_trace(uint64_t x0, datamunge_algorithms_cycle_fn f, void* user,
                                                        size_t max_evaluations,
                                                        datamunge_algorithms_BrentCycleTrace* out) {
  memset(out, 0, sizeof *out);
  if (!f) return cyc_empty();
  cyc_eval e = {f, user, max_evaluations, &out->work};
  brent_rec r = {out, 0};
  datamunge_status s = brent_kernel(x0, &e, &r);
  if (s != DATAMUNGE_OK) datamunge_algorithms_BrentCycleTrace_free(out);
  return s;
}

void datamunge_algorithms_BrentCycleTrace_free(datamunge_algorithms_BrentCycleTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_floyd_cycle_trace(uint64_t x0, datamunge_algorithms_cycle_fn f, void* user,
                                                        size_t max_evaluations, size_t max_records,
                                                        datamunge_algorithms_FloydCycleTrace* out) {
  memset(out, 0, sizeof *out);
  if (!f) return cyc_empty();
  cyc_eval e = {f, user, max_evaluations, &out->work};
  floyd_rec r = {out, 0, max_records};
  datamunge_status s = floyd_kernel(x0, &e, &r);
  if (s != DATAMUNGE_OK) datamunge_algorithms_FloydCycleTrace_free(out);
  return s;
}

void datamunge_algorithms_FloydCycleTrace_free(datamunge_algorithms_FloydCycleTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_quadratic_cycle_step(uint64_t state, uint64_t modulus, uint64_t constant,
                                                           uint64_t* out) {
  if (!modulus) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadratic cycle step: modulus must be positive");
  uint64_t low = 0;
  uint64_t high = datamunge_mul64(state, state, &low);
  const uint64_t sum = low + constant;
  if (sum < low) ++high;
  *out = datamunge_mod128(high, sum, modulus);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_iterate_states(uint64_t x0, datamunge_algorithms_cycle_fn f, void* user,
                                                     size_t count, uint64_t* out) {
  if (!count) return DATAMUNGE_OK;
  out[0] = x0;
  if (count > 1 && !f) return cyc_empty();
  for (size_t i = 1; i < count; ++i) DATAMUNGE_TRY(f(user, out[i - 1], &out[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rho_successors(size_t mu, size_t lambda, uint64_t** out, size_t* count) {
  *out = NULL;
  *count = 0;
  if (!lambda) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rho period must be positive");
  if (mu > SIZE_MAX - lambda) return datamunge_error(DATAMUNGE_OVERFLOW, "rho state count exceeds size_t");
  const size_t n = mu + lambda;
  if (n > (size_t)PTRDIFF_MAX / sizeof(uint64_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  uint64_t* next = datamunge_alloc(n * sizeof(uint64_t));
  if (!next) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n - 1; ++i) next[i] = i + 1;
  next[n - 1] = mu;
  *out = next;
  *count = n;
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_sum_squared_decimal_digits(uint64_t value) {
  uint64_t sum = 0;
  do {
    const uint64_t digit = value % 10;
    sum += digit * digit;
    value /= 10;
  } while (value);
  return sum;
}

/** @brief Digit-square map as a transition. */
static datamunge_status digit_square(void* user, uint64_t x, uint64_t* out) {
  (void)user;
  *out = datamunge_algorithms_sum_squared_decimal_digits(x);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_is_happy_number(uint64_t value, bool* out) {
  if (!value) {
    *out = false;
    return DATAMUNGE_OK;
  }
  datamunge_algorithms_CycleWork w;
  DATAMUNGE_TRY(datamunge_algorithms_brent_cycle_work(value, digit_square, NULL, 0, &w));
  *out = w.entry == 1 && w.result.lambda == 1;
  return DATAMUNGE_OK;
}
