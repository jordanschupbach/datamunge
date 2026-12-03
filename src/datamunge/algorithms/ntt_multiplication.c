/** @file ntt_multiplication.c
 *  @brief Fixed-prime decimal convolution with phase and carry records (ntt_multiplication.h). */
#include <datamunge/algorithms/modular_exponentiation.h>
#include <datamunge/algorithms/ntt_multiplication.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <string.h>

typedef datamunge_algorithms_NTTMultiplicationOptions Options;
typedef datamunge_algorithms_NTTMultiplicationRun Run;

#define MODULUS 998244353u
#define PRIMITIVE_ROOT 3u

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "NTT: out of memory"); }

static datamunge_status decimal(const char* v, size_t size, size_t cap, char** out, size_t* out_size) {
  size_t i, first = size;
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NTT: empty decimal");
  if (cap && size > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NTT: original digit policy");
  for (i = 0; i < size; ++i) {
    const unsigned char c = (unsigned char)v[i];
    if (c < '0' || c > '9') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NTT: nondecimal character");
  }
  for (i = 0; i < size; ++i)
    if (v[i] != '0') {
      first = i;
      break;
    }
  if (first == size) {
    v = "0";
    first = 0;
    size = 1;
  }
  *out_size = size - first;
  *out = (char*)datamunge_alloc(*out_size + 1);
  if (!*out) return no_memory();
  memcpy(*out, v + first, *out_size);
  (*out)[*out_size] = 0;
  return DATAMUNGE_OK;
}

typedef struct Work {
  Run* out;
  bool capture;
  size_t n;
  uint64_t* stage_values; /* capture: stage_count * n */
} Work;

static uint64_t multiply(Work* w, uint64_t a, uint64_t b) {
  ++w->out->modular_products;
  return a * b % MODULUS;
}

static uint64_t power(Work* w, uint64_t a, uint64_t exponent) {
  datamunge_algorithms_ModPowTrace t;
  (void)datamunge_algorithms_mod_pow_trace(a, exponent, MODULUS, 64, &t);
  w->out->root_products += t.work.products;
  w->out->modular_products += t.work.products;
  return t.result;
}

static void record(Work* w, const uint64_t* values, datamunge_algorithms_NTTTransform which,
                   datamunge_algorithms_NTTPhase phase, size_t length, uint64_t root, size_t butterflies) {
  datamunge_algorithms_NTTStage* s;
  if (!w->capture) return;
  s = &w->out->stages[w->out->stage_count];
  s->transform = which;
  s->phase = phase;
  s->length = length;
  s->root = root;
  s->butterflies = butterflies;
  s->values = w->stage_values + w->out->stage_count * w->n;
  s->value_count = w->n;
  memcpy(s->values, values, w->n * sizeof(uint64_t));
  ++w->out->stage_count;
}

static void transform(Work* w, uint64_t* values, datamunge_algorithms_NTTTransform which) {
  const size_t n = w->n;
  const bool inverse = which == DATAMUNGE_ALGORITHMS_NTT_INVERSE;
  size_t i, j = 0, length;
  uint64_t root;
  for (i = 1; i < n; ++i) {
    size_t bit = n >> 1;
    ++w->out->bit_reversal_visits;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const uint64_t t = values[i];
      values[i] = values[j];
      values[j] = t;
      ++w->out->bit_reversal_swaps;
    }
  }
  record(w, values, which, DATAMUNGE_ALGORITHMS_NTT_BIT_REVERSE, 0, 0, 0);
  root = inverse ? power(w, PRIMITIVE_ROOT, MODULUS - 2) : PRIMITIVE_ROOT;
  for (length = 2; length <= n; length <<= 1) {
    const uint64_t wl = power(w, root, (MODULUS - 1) / length);
    size_t stage_butterflies = 0, k;
    for (i = 0; i < n; i += length) {
      uint64_t twiddle = 1;
      for (k = 0; k < length / 2; ++k) {
        const uint64_t u = values[i + k], v = multiply(w, values[i + k + length / 2], twiddle);
        values[i + k] = (u + v) % MODULUS;
        values[i + k + length / 2] = (u + MODULUS - v) % MODULUS;
        twiddle = multiply(w, twiddle, wl);
        ++w->out->butterflies;
        ++stage_butterflies;
      }
    }
    record(w, values, which, DATAMUNGE_ALGORITHMS_NTT_BUTTERFLY, length, wl, stage_butterflies);
  }
  if (inverse) {
    const uint64_t scale = power(w, n, MODULUS - 2);
    for (i = 0; i < n; ++i) {
      values[i] = multiply(w, values[i], scale);
      ++w->out->inverse_scale_products;
    }
    record(w, values, which, DATAMUNGE_ALGORITHMS_NTT_SCALE, 0, scale, 0);
  }
}

static uint64_t* dup_u64(const uint64_t* v, size_t n) {
  uint64_t* p = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
  if (p) memcpy(p, v, n * sizeof(uint64_t));
  return p;
}

static datamunge_status solve(const char* a, size_t as, const char* b, size_t bs, const Options* o, bool capture,
                              Run* out) {
  const size_t max = SIZE_MAX;
  size_t required, n = 1, levels = 0, stages = 0, i;
  uint64_t *first = NULL, *second = NULL, carry = 0;
  char* reversed = NULL;
  Work work;
  DATAMUNGE_TRY(decimal(a, as, o->max_digits, &out->first, &out->first_size));
  DATAMUNGE_TRY(decimal(b, bs, o->max_digits, &out->second, &out->second_size));
  if ((out->first_size == 1 && out->first[0] == '0') || (out->second_size == 1 && out->second[0] == '0')) {
    out->product = (char*)datamunge_alloc(2);
    if (!out->product) return no_memory();
    out->product[0] = '0';
    out->product[1] = 0;
    out->product_size = 1;
    return DATAMUNGE_OK;
  }
  if (out->first_size > max - out->second_size) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NTT: digit sum capacity");
  required = out->first_size + out->second_size;
  while (n < required) {
    if (n >= 8388608) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NTT: hard root capacity");
    n *= 2;
    ++levels;
  }
  if ((o->max_transform_size && n > o->max_transform_size) ||
      (out->second_size < out->first_size ? out->second_size : out->first_size) > (MODULUS - 1) / 81)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NTT: transform/coefficient bound");
  if (capture) {
    stages = 3 * levels + 4;
    if (n > max / 5 || n == max || stages > max / (n + 1) || 5 * n > max - stages * (n + 1) ||
        (o->max_trace_entries && 5 * n + stages * (n + 1) > o->max_trace_entries))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "NTT: complete capture geometry");
  }
  out->transform_size = n;
  first = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
  second = (uint64_t*)datamunge_alloc(n * sizeof(uint64_t));
  reversed = (char*)datamunge_alloc(n + 1);
  memset(&work, 0, sizeof work);
  work.out = out;
  work.capture = capture;
  work.n = n;
  if (!first || !second || !reversed) goto oom;
  memset(first, 0, n * sizeof(uint64_t));
  memset(second, 0, n * sizeof(uint64_t));
  for (i = 0; i < out->first_size; ++i) first[i] = (uint64_t)(out->first[out->first_size - 1 - i] - '0');
  for (i = 0; i < out->second_size; ++i) second[i] = (uint64_t)(out->second[out->second_size - 1 - i] - '0');
  if (capture) {
    out->stages = (datamunge_algorithms_NTTStage*)datamunge_alloc(stages * sizeof(datamunge_algorithms_NTTStage));
    work.stage_values = (uint64_t*)datamunge_alloc(stages * n * sizeof(uint64_t));
    out->carries = (datamunge_algorithms_NTTCarry*)datamunge_alloc(n * sizeof(datamunge_algorithms_NTTCarry));
    out->first_padded = dup_u64(first, n);
    out->second_padded = dup_u64(second, n);
    if (out->stages)
      out->stages[0].values = work.stage_values; /* block owner, released by _free */
    else
      datamunge_free(work.stage_values);
    if (!out->stages || !work.stage_values || !out->carries || !out->first_padded || !out->second_padded) goto oom;
    out->first_padded_count = out->second_padded_count = n;
  }
  transform(&work, first, DATAMUNGE_ALGORITHMS_NTT_FIRST);
  transform(&work, second, DATAMUNGE_ALGORITHMS_NTT_SECOND);
  for (i = 0; i < n; ++i) {
    first[i] = multiply(&work, first[i], second[i]);
    ++out->pointwise_products;
  }
  if (capture) {
    if (!(out->pointwise = dup_u64(first, n))) goto oom;
    out->pointwise_count = n;
  }
  transform(&work, first, DATAMUNGE_ALGORITHMS_NTT_INVERSE);
  if (capture) {
    if (!(out->coefficients = dup_u64(first, n))) goto oom;
    out->coefficient_count = n;
  }
  for (i = 0; i < n; ++i) {
    const uint64_t before = carry, total = first[i] + carry;
    const unsigned digit = (unsigned)(total % 10);
    carry = total / 10;
    reversed[i] = (char)('0' + digit);
    ++out->carry_updates;
    if (capture) {
      datamunge_algorithms_NTTCarry* c = &out->carries[out->carry_count++];
      c->index = i;
      c->coefficient = first[i];
      c->before = before;
      c->digit = digit;
      c->after = carry;
    }
  }
  datamunge_free(first);
  datamunge_free(second);
  first = second = NULL;
  if (carry) {
    datamunge_free(reversed);
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "NTT: recovered carry invariant");
  }
  {
    size_t len = n;
    while (len > 1 && reversed[len - 1] == '0') --len;
    for (i = 0; i < len / 2; ++i) {
      const char t = reversed[i];
      reversed[i] = reversed[len - 1 - i];
      reversed[len - 1 - i] = t;
    }
    reversed[len] = 0;
    out->product = reversed;
    out->product_size = len;
  }
  return DATAMUNGE_OK;
oom:
  datamunge_free(first);
  datamunge_free(second);
  datamunge_free(reversed);
  return no_memory();
}

datamunge_algorithms_NTTMultiplicationOptions datamunge_algorithms_ntt_default_options(void) {
  Options o;
  o.max_digits = 1000000;
  o.max_transform_size = 8388608;
  o.max_trace_entries = 1000000;
  return o;
}

static datamunge_status entry(const char* a, size_t as, const char* b, size_t bs, const Options* o, bool capture,
                              Run* out) {
  const Options d = datamunge_algorithms_ntt_default_options();
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = solve(a, as, b, bs, o ? o : &d, capture, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NTTMultiplicationRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_ntt_multiply_run(const char* a, size_t as, const char* b, size_t bs,
                                                       const Options* o, Run* out) {
  return entry(a, as, b, bs, o, false, out);
}

datamunge_status datamunge_algorithms_ntt_multiply_trace(const char* a, size_t as, const char* b, size_t bs,
                                                         const Options* o, Run* out) {
  return entry(a, as, b, bs, o, true, out);
}

datamunge_status datamunge_algorithms_ntt_mul(const char* a, size_t as, const char* b, size_t bs, char** out,
                                              size_t* out_size) {
  Run r;
  DATAMUNGE_TRY(entry(a, as, b, bs, NULL, false, &r));
  *out = r.product;
  *out_size = r.product_size;
  r.product = NULL;
  datamunge_algorithms_NTTMultiplicationRun_free(&r);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_NTTMultiplicationRun_free(Run* run) {
  if (!run) return;
  datamunge_free(run->product);
  datamunge_free(run->first);
  datamunge_free(run->second);
  datamunge_free(run->first_padded);
  datamunge_free(run->second_padded);
  datamunge_free(run->pointwise);
  datamunge_free(run->coefficients);
  if (run->stages) datamunge_free(run->stages[0].values);
  datamunge_free(run->stages);
  datamunge_free(run->carries);
  memset(run, 0, sizeof(*run));
}
