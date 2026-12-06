/** @file analysis.c
 *  @brief Engine traces, orbits and the reference sampling run (ports of the *_analysis.cpp
 *         units). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/analysis.h>

#include <math.h>
#include <string.h>

#include "../base/u64map.h"

/* A growable uint64_t array. */
typedef struct U64Vec {
  uint64_t* data;
  size_t size, capacity;
} U64Vec;

static datamunge_status u64vec_push(U64Vec* v, uint64_t x) {
  if (v->size == v->capacity) {
    const size_t capacity = v->capacity ? v->capacity * 2 : 64;
    uint64_t* data = (uint64_t*)datamunge_realloc(v->data, capacity * sizeof *data);
    if (!data) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    v->data = data;
    v->capacity = capacity;
  }
  v->data[v->size++] = x;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Blum Blum Shub */

void datamunge_random_blum_blum_shub_trace(datamunge_random_BlumBlumShub* e, size_t count,
                                           datamunge_random_BlumBlumShubStep* out) {
  for (size_t i = 0; i < count; ++i) {
    out[i].before = e->state;
    out[i].bit = datamunge_random_BlumBlumShub_next_bit(e);
    out[i].after = e->state;
  }
}

datamunge_status datamunge_random_blum_blum_shub_orbit(const datamunge_random_BlumBlumShub* e, size_t max_steps,
                                                       uint64_t** states, size_t* count, int* closed,
                                                       size_t* transient, size_t* period) {
  datamunge_random_BlumBlumShub copy = *e;
  U64Vec v = {NULL, 0, 0};
  datamunge_u64map first;
  datamunge_u64map_init(&first);
  *closed = 0;
  *transient = *period = 0;
  size_t existing = 0;
  int inserted = 0;
  datamunge_status status = u64vec_push(&v, copy.state);
  if (status == DATAMUNGE_OK) status = datamunge_u64map_emplace(&first, copy.state, 0, &existing, &inserted);
  for (size_t i = 0; i < max_steps && status == DATAMUNGE_OK; ++i) {
    (void)datamunge_random_BlumBlumShub_next_bit(&copy);
    status = u64vec_push(&v, copy.state);
    if (status == DATAMUNGE_OK) status = datamunge_u64map_emplace(&first, copy.state, i + 1, &existing, &inserted);
    if (status == DATAMUNGE_OK && !inserted) {
      *closed = 1;
      *transient = existing;
      *period = i + 1 - existing;
      break;
    }
  }
  datamunge_u64map_free(&first);
  if (status != DATAMUNGE_OK) {
    datamunge_free(v.data);
    return status;
  }
  *states = v.data;
  *count = v.size;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ ChaCha20 */

datamunge_status datamunge_random_chacha20_trace(datamunge_random_ChaCha20* e, size_t count,
                                                 datamunge_random_ChaCha20Draw* out) {
  if (count > datamunge_random_ChaCha20_remaining(e) || count > SIZE_MAX / sizeof *out / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "chacha20_trace: requested raw draws exceed capacity");
  if (!out) return DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t before = datamunge_random_ChaCha20_remaining(e);
    out[i].counter = (uint32_t)(UINT32_MAX - (before - 1) / 8);
    out[i].word_index = (size_t)((8 - before % 8) % 8);
    out[i].remaining_before = before;
    DATAMUNGE_TRY(datamunge_random_ChaCha20_next(e, &out[i].value));
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ SFC64 */

datamunge_status datamunge_random_sfc64_sample(uint64_t seed, size_t count, size_t max_draws, size_t max_trace_entries,
                                               int capture, uint64_t* outputs, datamunge_random_Sfc64Step* steps,
                                               datamunge_random_Sfc64Summary* summary) {
  if ((max_draws && count > max_draws) || (capture && max_trace_entries && count > max_trace_entries) ||
      count > SIZE_MAX / sizeof *outputs / 2 || (capture && count > SIZE_MAX / sizeof *steps / 2))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SFC64: complete sample/capture policy");
  if (!summary) return DATAMUNGE_OK;
  datamunge_random_Sfc64 generator;
  datamunge_random_Sfc64_seed(&generator, seed);
  memset(summary, 0, sizeof *summary);
  memcpy(summary->initial, generator.state, sizeof summary->initial);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t value = capture ? (steps[i].value = datamunge_random_Sfc64_next(&generator, steps[i].before,
                                                                                    steps[i].after))
                                   : datamunge_random_Sfc64_next(&generator, NULL, NULL);
    outputs[i] = value;
    ++summary->low_bytes[value & 255];
    for (unsigned bit = 0; bit < 64; ++bit) summary->ones[bit] += (value >> bit) & 1;
  }
  memcpy(summary->final, generator.state, sizeof summary->final);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ lagged Fibonacci */

datamunge_status datamunge_random_lagged_fibonacci_trace(uint64_t* state, size_t long_lag, size_t short_lag,
                                                         size_t* index, size_t count, size_t max_entries,
                                                         datamunge_random_LaggedFibonacciStep* steps,
                                                         size_t* captured) {
  if (long_lag > SIZE_MAX / 2 || count > SIZE_MAX - 2 * long_lag)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG capture count overflow");
  const size_t capture = 2 * long_lag + count;
  if (max_entries && capture > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG capture quota");
  if (count > SIZE_MAX / sizeof *steps / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LFG record geometry");
  *captured = capture;
  for (size_t i = 0; i < count; ++i)
    (void)datamunge_random_lagged_fibonacci_step(state, long_lag, short_lag, index, &steps[i]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_random_lagged_fibonacci_parity_orbit(const uint64_t* state, size_t long_lag,
                                                                size_t short_lag, size_t index, size_t max_states,
                                                                uint64_t** masks, size_t* count, int* complete,
                                                                size_t* repeat_offset, size_t* period) {
  if (long_lag > 63) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LFG parity masks require k<=63");
  uint64_t* ring = (uint64_t*)datamunge_alloc((long_lag ? long_lag : 1) * sizeof *ring);
  if (!ring) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if (long_lag) memcpy(ring, state, long_lag * sizeof *ring);
  U64Vec v = {NULL, 0, 0};
  datamunge_u64map seen;
  datamunge_u64map_init(&seen);
  *complete = 0;
  *repeat_offset = *period = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (;;) {
    uint64_t mask = 0;
    size_t at = index;
    for (size_t i = 0; i < long_lag; ++i) {
      mask |= (ring[at] & 1ULL) << i;
      if (++at == long_lag) at = 0;
    }
    size_t existing = 0;
    if (datamunge_u64map_find(&seen, mask, &existing)) {
      *complete = 1;
      *repeat_offset = existing;
      *period = v.size - existing;
      break;
    }
    if (max_states && v.size >= max_states) break;
    int inserted = 0;
    status = datamunge_u64map_emplace(&seen, mask, v.size, &existing, &inserted);
    if (status == DATAMUNGE_OK) status = u64vec_push(&v, mask);
    if (status != DATAMUNGE_OK) break;
    (void)datamunge_random_lagged_fibonacci_step(ring, long_lag, short_lag, &index, NULL);
  }
  datamunge_u64map_free(&seen);
  datamunge_free(ring);
  if (status != DATAMUNGE_OK) {
    datamunge_free(v.data);
    return status;
  }
  *masks = v.data;
  *count = v.size;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ linear congruential */

datamunge_status datamunge_random_lcg64_trace(datamunge_random_LinearCongruential64* e, size_t count,
                                              size_t max_entries, datamunge_random_LCG64Step* steps) {
  if (count == SIZE_MAX || count > SIZE_MAX / sizeof *steps / 2 || (max_entries && count + 1 > max_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCG complete trace count/quota");
  for (size_t i = 0; i < count; ++i) steps[i] = datamunge_random_LinearCongruential64_step(e);
  return DATAMUNGE_OK;
}

uint64_t datamunge_random_lcg64_jump(uint64_t state, uint64_t multiplier, uint64_t increment, uint64_t count,
                                     datamunge_random_LCG64JumpStage stages[64], size_t* nstages) {
  uint64_t a = multiplier, c = increment, ma = 1, mc = 0, remaining = count;
  size_t n = 0;
  while (remaining) {
    datamunge_random_LCG64JumpStage* stage = &stages[n++];
    stage->remaining = remaining;
    stage->applied = (int)(remaining & 1);
    stage->power_multiplier = a;
    stage->power_increment = c;
    if (stage->applied) {
      mc = a * mc + c;
      ma = a * ma;
    }
    stage->accumulated_multiplier = ma;
    stage->accumulated_increment = mc;
    stage->squared_increment = (a + 1) * c;
    stage->squared_multiplier = a * a;
    a = stage->squared_multiplier;
    c = stage->squared_increment;
    remaining >>= 1;
  }
  *nstages = n;
  return ma * state + mc;
}

datamunge_status datamunge_random_lcg64_low_bits_orbit(uint64_t seed, uint64_t multiplier, uint64_t increment,
                                                       unsigned bits, size_t max_steps, uint64_t* states,
                                                       size_t* count, int* complete, size_t* repeat_offset,
                                                       size_t* period) {
  if (bits < 1 || bits > 20 || max_steps > 1048576)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCG reduced width/step budget");
  const uint64_t mask = ((uint64_t)1 << bits) - 1;
  uint64_t state = seed & mask;
  datamunge_u64map first;
  datamunge_u64map_init(&first);
  *complete = 0;
  *repeat_offset = *period = 0;
  size_t n = 0, existing;
  int inserted = 0;
  datamunge_status status = datamunge_u64map_emplace(&first, state, 0, &existing, &inserted);
  states[n++] = state;
  for (size_t k = 0; k < max_steps && status == DATAMUNGE_OK; ++k) {
    state = datamunge_random_lcg64_step(state, multiplier, increment).after & mask;
    states[n++] = state;
    status = datamunge_u64map_emplace(&first, state, n - 1, &existing, &inserted);
    if (status == DATAMUNGE_OK && !inserted) {
      *complete = 1;
      *repeat_offset = existing;
      *period = n - 1 - existing;
      break;
    }
  }
  datamunge_u64map_free(&first);
  *count = n;
  return status;
}

/* ------------------------------------------------------------------ sampling report */

typedef struct Observed {
  datamunge_random_SplitMix64 engine;
  size_t raw_draws, max_raw_draws, max_trace_entries;
  U64Vec* words; /* NULL: no capture */
} Observed;

static datamunge_status observed_next(void* self, uint64_t* out) {
  Observed* o = (Observed*)self;
  if (o->raw_draws == SIZE_MAX || (o->max_raw_draws && o->raw_draws >= o->max_raw_draws) ||
      (o->words && o->max_trace_entries && o->words->size >= o->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sampling: raw/history policy");
  const uint64_t word = datamunge_random_SplitMix64_next(&o->engine);
  ++o->raw_draws;
  if (o->words) DATAMUNGE_TRY(u64vec_push(o->words, word));
  *out = word;
  return DATAMUNGE_OK;
}

#define SAMPLING_TRY(expr)                    \
  do {                                        \
    status = (expr);                          \
    if (status != DATAMUNGE_OK) goto cleanup; \
  } while (0)

datamunge_status datamunge_random_sample_distributions(uint64_t seed, size_t count,
                                                       const datamunge_random_SamplingParameters* p,
                                                       size_t max_samples, size_t max_raw_draws,
                                                       size_t max_trace_entries, datamunge_random_SamplingTuple* samples,
                                                       uint64_t** raw_words, size_t* nraw,
                                                       datamunge_random_SamplingSummary* r) {
  if (p->integer_upper < p->integer_lower || !isfinite(p->probability) || p->probability < 0 || p->probability > 1 ||
      !isfinite(p->normal_mean) || !isfinite(p->normal_deviation) || p->normal_deviation <= 0 ||
      !isfinite(p->exponential_rate) || p->exponential_rate <= 0 || !isfinite(p->uniform_lower) ||
      !isfinite(p->uniform_upper) || p->uniform_upper <= p->uniform_lower)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sampling: invalid distribution parameter");
  if (max_samples && count > max_samples) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sampling: tuple policy");
  memset(r, 0, sizeof *r);
  U64Vec words = {NULL, 0, 0};
  Observed o;
  datamunge_random_SplitMix64_seed(&o.engine, seed);
  o.raw_draws = 0;
  o.max_raw_draws = max_raw_draws;
  o.max_trace_entries = max_trace_entries;
  o.words = raw_words ? &words : NULL;
  datamunge_random_Source source = datamunge_random_source(observed_next, &o);
  datamunge_status status = DATAMUNGE_OK;
  double normal_sum = 0, exponential_sum = 0;
  for (size_t i = 0; i < count; ++i) {
    datamunge_random_SamplingTuple* row = &samples[i];
    row->raw_offsets[0] = o.raw_draws;
    SAMPLING_TRY(datamunge_random_uniform_u64(&source, p->integer_lower, p->integer_upper, &row->integer));
    row->raw_offsets[1] = o.raw_draws;
    SAMPLING_TRY(datamunge_random_bernoulli(&source, p->probability, &row->bernoulli));
    row->raw_offsets[2] = o.raw_draws;
    SAMPLING_TRY(datamunge_random_normal_scaled(&source, p->normal_mean, p->normal_deviation, &row->normal));
    row->raw_offsets[3] = o.raw_draws;
    SAMPLING_TRY(datamunge_random_exponential(&source, p->exponential_rate, &row->exponential));
    row->raw_offsets[4] = o.raw_draws;
    if (i == 0)
      r->minimum = r->maximum = row->integer;
    else {
      if (row->integer < r->minimum) r->minimum = row->integer;
      if (r->maximum < row->integer) r->maximum = row->integer;
    }
    r->successes += row->bernoulli != 0;
    normal_sum += row->normal;
    exponential_sum += row->exponential;
    if (!isfinite(normal_sum) || !isfinite(exponential_sum)) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "sampling: nonfinite empirical sum");
      goto cleanup;
    }
  }
  if (count) {
    r->bernoulli_mean = (double)r->successes / (double)count;
    r->normal_mean = normal_sum / (double)count;
    r->exponential_mean = exponential_sum / (double)count;
  }
  r->uniform_raw_begin = o.raw_draws;
  SAMPLING_TRY(datamunge_random_uniform(&source, p->uniform_lower, p->uniform_upper, &r->final_uniform));
  r->raw_draws = o.raw_draws;
cleanup:
  if (status != DATAMUNGE_OK || !raw_words) {
    datamunge_free(words.data);
  } else {
    *raw_words = words.data;
    *nraw = words.size;
  }
  return status;
}
