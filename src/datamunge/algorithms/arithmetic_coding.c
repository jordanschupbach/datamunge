/** @file arithmetic_coding.c
 *  @brief Integer arithmetic coder, adaptive frequency model and code-length helpers
 *         (see arithmetic_coding.h).
 */
#include <datamunge/algorithms/arithmetic_coding.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdbool.h>
#include <string.h>

#define MASK 0xFFFFFFFFull
#define HALF 0x80000000ull
#define QUARTER 0x40000000ull
#define THREE_Q 0xC0000000ull
#define MAX_TOTAL (1ull << 30)

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "arithmetic coding: out of memory");
}

/* ---- encoder ---- */

static size_t emit(datamunge_algorithms_ArithmeticEncoder* enc, int bit, uint8_t* out) {
  size_t n = 0;
  out[n++] = (uint8_t)(bit != 0);
  for (; enc->pending > 0; --enc->pending) out[n++] = (uint8_t)(bit == 0);
  return n;
}

void datamunge_algorithms_ArithmeticEncoder_init(datamunge_algorithms_ArithmeticEncoder* enc) {
  enc->low = 0;
  enc->high = MASK;
  enc->pending = 0;
}

datamunge_status datamunge_algorithms_ArithmeticEncoder_encode(datamunge_algorithms_ArithmeticEncoder* enc,
                                                               uint64_t cum_low, uint64_t cum_high, uint64_t total,
                                                               uint8_t* out, size_t* written) {
  *written = 0;
  if (cum_low >= cum_high || cum_high > total || total > MAX_TOTAL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ArithmeticEncoder::encode: empty or invalid slice");
  size_t n = 0;
  const uint64_t range = enc->high - enc->low + 1;
  enc->high = enc->low + range * cum_high / total - 1;
  enc->low = enc->low + range * cum_low / total;
  for (;;) {
    if (enc->high < HALF) {
      n += emit(enc, 0, out + n);
    } else if (enc->low >= HALF) {
      n += emit(enc, 1, out + n);
      enc->low -= HALF;
      enc->high -= HALF;
    } else if (enc->low >= QUARTER && enc->high < THREE_Q) {
      ++enc->pending;
      enc->low -= QUARTER;
      enc->high -= QUARTER;
    } else {
      break;
    }
    enc->low = (enc->low << 1) & MASK;
    enc->high = ((enc->high << 1) | 1) & MASK;
  }
  *written = n;
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_ArithmeticEncoder_finish(datamunge_algorithms_ArithmeticEncoder* enc, uint8_t* out) {
  ++enc->pending;
  return emit(enc, enc->low < QUARTER ? 0 : 1, out);
}

/* ---- decoder ---- */

static uint64_t read_bit(datamunge_algorithms_ArithmeticDecoder* dec, const uint8_t* bits, size_t size) {
  return dec->pos < size ? (bits[dec->pos++] ? 1 : 0) : 0;
}

void datamunge_algorithms_ArithmeticDecoder_init(datamunge_algorithms_ArithmeticDecoder* dec, const uint8_t* bits,
                                                 size_t size) {
  dec->pos = 0;
  dec->low = 0;
  dec->high = MASK;
  dec->value = 0;
  for (int i = 0; i < 32; ++i) dec->value = (dec->value << 1) | read_bit(dec, bits, size);
}

uint64_t datamunge_algorithms_ArithmeticDecoder_target(const datamunge_algorithms_ArithmeticDecoder* dec,
                                                       uint64_t total) {
  const uint64_t range = dec->high - dec->low + 1;
  return ((dec->value - dec->low + 1) * total - 1) / range;
}

datamunge_status datamunge_algorithms_ArithmeticDecoder_consume(datamunge_algorithms_ArithmeticDecoder* dec,
                                                                const uint8_t* bits, size_t size, uint64_t cum_low,
                                                                uint64_t cum_high, uint64_t total) {
  if (total == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ArithmeticDecoder::consume: total must be positive");
  const uint64_t range = dec->high - dec->low + 1;
  dec->high = dec->low + range * cum_high / total - 1;
  dec->low = dec->low + range * cum_low / total;
  for (;;) {
    if (dec->high < HALF) {
      /* settled in the lower half */
    } else if (dec->low >= HALF) {
      dec->low -= HALF;
      dec->high -= HALF;
      dec->value -= HALF;
    } else if (dec->low >= QUARTER && dec->high < THREE_Q) {
      dec->low -= QUARTER;
      dec->high -= QUARTER;
      dec->value -= QUARTER;
    } else {
      break;
    }
    dec->low = (dec->low << 1) & MASK;
    dec->high = ((dec->high << 1) | 1) & MASK;
    dec->value = ((dec->value << 1) | read_bit(dec, bits, size)) & MASK;
  }
  return DATAMUNGE_OK;
}

/* ---- adaptive model ---- */

datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_check(size_t alphabet_size, uint64_t max_total) {
  if (alphabet_size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaptiveFrequencyModel: empty alphabet");
  if (max_total < 2 * (uint64_t)alphabet_size || max_total > MAX_TOTAL)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "AdaptiveFrequencyModel: max_total must be in [2K, 2^30]");
  return DATAMUNGE_OK;
}

static datamunge_status range_check(const datamunge_algorithms_AdaptiveFrequencyModel* m, int symbol) {
  const size_t n = (size_t)(ptrdiff_t)symbol;
  if (n >= m->alphabet_size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE,
                           "vector::_M_range_check: __n (which is %zu) >= this->size() (which is %zu)", n,
                           m->alphabet_size);
  return DATAMUNGE_OK;
}

uint64_t datamunge_algorithms_AdaptiveFrequencyModel_cum_low(const datamunge_algorithms_AdaptiveFrequencyModel* m,
                                                             int symbol) {
  uint64_t c = 0;
  for (int i = 0; i < symbol && (size_t)i < m->alphabet_size; ++i) c += m->counts[i];
  return c;
}

datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_cum_high(
    const datamunge_algorithms_AdaptiveFrequencyModel* m, int symbol, uint64_t* out) {
  DATAMUNGE_TRY(range_check(m, symbol));
  *out = datamunge_algorithms_AdaptiveFrequencyModel_cum_low(m, symbol) + m->counts[symbol];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_probability(
    const datamunge_algorithms_AdaptiveFrequencyModel* m, int symbol, double* out) {
  DATAMUNGE_TRY(range_check(m, symbol));
  *out = (double)m->counts[symbol] / (double)m->total;
  return DATAMUNGE_OK;
}

int datamunge_algorithms_AdaptiveFrequencyModel_find(const datamunge_algorithms_AdaptiveFrequencyModel* m,
                                                     uint64_t target) {
  uint64_t c = 0;
  for (size_t s = 0; s < m->alphabet_size; ++s) {
    c += m->counts[s];
    if (target < c) return (int)s;
  }
  return (int)m->alphabet_size - 1;
}

datamunge_status datamunge_algorithms_AdaptiveFrequencyModel_update(datamunge_algorithms_AdaptiveFrequencyModel* m,
                                                                    int symbol) {
  DATAMUNGE_TRY(range_check(m, symbol));
  ++m->counts[symbol];
  ++m->total;
  if (m->total > m->max_total) {
    m->total = 0;
    for (size_t s = 0; s < m->alphabet_size; ++s) {
      m->counts[s] = (m->counts[s] + 1) / 2;
      m->total += m->counts[s];
    }
  }
  return DATAMUNGE_OK;
}

/* ---- static model helpers ---- */

/* Prefix sums (size + 1 entries) into a new array. */
static datamunge_status cumulative(const uint32_t* freq, size_t size, uint64_t** out) {
  *out = NULL;
  uint64_t* cum = datamunge_alloc((size + 1) * sizeof *cum);
  if (!cum) return no_memory();
  cum[0] = 0;
  for (size_t i = 0; i < size; ++i) cum[i + 1] = cum[i] + freq[i];
  if (cum[size] == 0 || cum[size] > MAX_TOTAL) {
    datamunge_free(cum);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arithmetic coding: frequency total must be in [1, 2^30]");
  }
  *out = cum;
  return DATAMUNGE_OK;
}

static datamunge_status check_symbol(int s, const uint64_t* cum, size_t size) {
  if (s < 0 || (size_t)s + 1 >= size + 1 || cum[s + 1] == cum[s])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "arithmetic coding: symbol %d is out of range or has zero frequency", s);
  return DATAMUNGE_OK;
}

/* Growing bit buffer. */
typedef struct bitbuf {
  uint8_t* data;
  size_t size, cap;
} bitbuf;

static datamunge_status reserve_bits(bitbuf* b, size_t extra) {
  if (extra > SIZE_MAX - b->size) return no_memory();
  const size_t need = b->size + extra;
  if (need <= b->cap) return DATAMUNGE_OK;
  size_t ncap = b->cap ? b->cap : 64;
  while (ncap < need) ncap = ncap > SIZE_MAX / 2 ? need : 2 * ncap;
  uint8_t* p = datamunge_realloc(b->data, ncap);
  if (!p) return no_memory();
  b->data = p;
  b->cap = ncap;
  return DATAMUNGE_OK;
}

static datamunge_status encode_into(datamunge_algorithms_ArithmeticEncoder* enc, bitbuf* b, uint64_t lo, uint64_t hi,
                                    uint64_t total) {
  DATAMUNGE_TRY(reserve_bits(b, enc->pending + DATAMUNGE_ALGORITHMS_ARITHMETIC_ENCODE_SLACK));
  size_t written = 0;
  DATAMUNGE_TRY(datamunge_algorithms_ArithmeticEncoder_encode(enc, lo, hi, total, b->data + b->size, &written));
  b->size += written;
  return DATAMUNGE_OK;
}

static datamunge_status finish_into(datamunge_algorithms_ArithmeticEncoder* enc, bitbuf* b, uint8_t** bits,
                                    size_t* bit_count) {
  DATAMUNGE_TRY(reserve_bits(b, enc->pending + 2));
  b->size += datamunge_algorithms_ArithmeticEncoder_finish(enc, b->data + b->size);
  *bits = b->data;
  *bit_count = b->size;
  b->data = NULL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arithmetic_encode(const int* symbols, size_t count, const uint32_t* freq,
                                                        size_t alphabet_size, uint8_t** bits, size_t* bit_count) {
  *bits = NULL;
  *bit_count = 0;
  uint64_t* cum = NULL;
  DATAMUNGE_TRY(cumulative(freq, alphabet_size, &cum));
  datamunge_algorithms_ArithmeticEncoder enc;
  datamunge_algorithms_ArithmeticEncoder_init(&enc);
  bitbuf b = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const int s = symbols[k];
    st = check_symbol(s, cum, alphabet_size);
    if (st == DATAMUNGE_OK) st = encode_into(&enc, &b, cum[s], cum[s + 1], cum[alphabet_size]);
  }
  if (st == DATAMUNGE_OK) st = finish_into(&enc, &b, bits, bit_count);
  datamunge_free(b.data);
  datamunge_free(cum);
  return st;
}

datamunge_status datamunge_algorithms_arithmetic_decode(const uint8_t* bits, size_t bit_count, const uint32_t* freq,
                                                        size_t alphabet_size, int count, int* out) {
  uint64_t* cum = NULL;
  DATAMUNGE_TRY(cumulative(freq, alphabet_size, &cum));
  const uint64_t total = cum[alphabet_size];
  datamunge_algorithms_ArithmeticDecoder dec;
  datamunge_algorithms_ArithmeticDecoder_init(&dec, bits, bit_count);
  for (int c = 0; c < count; ++c) {
    const uint64_t t = datamunge_algorithms_ArithmeticDecoder_target(&dec, total);
    int s = 0;
    while ((size_t)s + 2 < alphabet_size + 1 && cum[s + 1] <= t) ++s;
    out[c] = s;
    datamunge_algorithms_ArithmeticDecoder_consume(&dec, bits, bit_count, cum[s], cum[s + 1], total);
  }
  datamunge_free(cum);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arithmetic_bits_trace(const int* symbols, size_t count, const uint32_t* freq,
                                                            size_t alphabet_size, size_t* out) {
  uint64_t* cum = NULL;
  DATAMUNGE_TRY(cumulative(freq, alphabet_size, &cum));
  datamunge_algorithms_ArithmeticEncoder enc;
  datamunge_algorithms_ArithmeticEncoder_init(&enc);
  bitbuf b = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const int s = symbols[k];
    st = check_symbol(s, cum, alphabet_size);
    if (st == DATAMUNGE_OK) st = encode_into(&enc, &b, cum[s], cum[s + 1], cum[alphabet_size]);
    if (st == DATAMUNGE_OK) out[k] = b.size + enc.pending;
  }
  datamunge_free(b.data);
  datamunge_free(cum);
  return st;
}

datamunge_status datamunge_algorithms_arithmetic_intervals(const int* symbols, size_t count, const uint32_t* freq,
                                                           size_t alphabet_size, double* lows, double* highs) {
  uint64_t* cum = NULL;
  DATAMUNGE_TRY(cumulative(freq, alphabet_size, &cum));
  const double total = (double)cum[alphabet_size];
  double low = 0.0, width = 1.0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count; ++k) {
    const int s = symbols[k];
    st = check_symbol(s, cum, alphabet_size);
    if (st != DATAMUNGE_OK) break;
    low += width * (double)cum[s] / total;
    width *= (double)freq[s] / total;
    lows[k] = low;
    highs[k] = low + width;
  }
  datamunge_free(cum);
  return st;
}

datamunge_status datamunge_algorithms_ideal_code_length(const int* symbols, size_t count, const uint32_t* freq,
                                                        size_t alphabet_size, double* out) {
  uint64_t* cum = NULL;
  DATAMUNGE_TRY(cumulative(freq, alphabet_size, &cum));
  const double total = (double)cum[alphabet_size];
  double bits = 0.0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count; ++k) {
    const int s = symbols[k];
    st = check_symbol(s, cum, alphabet_size);
    if (st != DATAMUNGE_OK) break;
    bits -= log2((double)freq[s] / total);
  }
  datamunge_free(cum);
  if (st == DATAMUNGE_OK) *out = bits;
  return st;
}

/* ---- adaptive and context models ---- */

/* Context of the next position. */
static datamunge_status pick_context(datamunge_algorithms_ArithmeticContext context, void* user, const int* history,
                                     size_t size, size_t num_contexts, size_t* out) {
  *out = 0;
  if (!context) return DATAMUNGE_OK;
  int c = 0;
  DATAMUNGE_TRY(context(history, size, user, &c));
  if (c < 0 || (size_t)c >= num_contexts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arithmetic coding: context %d out of range", c);
  *out = (size_t)c;
  return DATAMUNGE_OK;
}

/* num_contexts adaptive models with counts 1, sharing one counts block. */
typedef struct models {
  datamunge_algorithms_AdaptiveFrequencyModel* m;
  uint64_t* counts;
} models;

static void models_free(models* ms) {
  datamunge_free(ms->m);
  datamunge_free(ms->counts);
}

static datamunge_status make_models(size_t alphabet_size, size_t num_contexts, models* ms) {
  ms->m = NULL;
  ms->counts = NULL;
  if (num_contexts == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arithmetic coding: need at least one context");
  const uint64_t max_total = 1u << 24;
  DATAMUNGE_TRY(datamunge_algorithms_AdaptiveFrequencyModel_check(alphabet_size, max_total));
  if (alphabet_size > SIZE_MAX / sizeof(uint64_t) / num_contexts) return no_memory();
  ms->m = datamunge_alloc(num_contexts * sizeof *ms->m);
  ms->counts = datamunge_alloc(num_contexts * alphabet_size * sizeof *ms->counts);
  if (!ms->m || !ms->counts) {
    models_free(ms);
    return no_memory();
  }
  for (size_t k = 0; k < num_contexts * alphabet_size; ++k) ms->counts[k] = 1;
  for (size_t c = 0; c < num_contexts; ++c) {
    ms->m[c].counts = ms->counts + c * alphabet_size;
    ms->m[c].alphabet_size = alphabet_size;
    ms->m[c].total = alphabet_size;
    ms->m[c].max_total = max_total;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_arithmetic_encode_adaptive(const int* symbols, size_t count,
                                                                 size_t alphabet_size,
                                                                 datamunge_algorithms_ArithmeticContext context,
                                                                 void* user, size_t num_contexts, uint8_t** bits,
                                                                 size_t* bit_count) {
  *bits = NULL;
  *bit_count = 0;
  models ms;
  DATAMUNGE_TRY(make_models(alphabet_size, num_contexts, &ms));
  datamunge_algorithms_ArithmeticEncoder enc;
  datamunge_algorithms_ArithmeticEncoder_init(&enc);
  bitbuf b = {NULL, 0, 0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const int s = symbols[k];
    if (s < 0 || (size_t)s >= alphabet_size) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "arithmetic_encode_adaptive: symbol out of range");
      break;
    }
    size_t c = 0;
    st = pick_context(context, user, symbols, k, num_contexts, &c);
    if (st != DATAMUNGE_OK) break;
    datamunge_algorithms_AdaptiveFrequencyModel* m = &ms.m[c];
    const uint64_t lo = datamunge_algorithms_AdaptiveFrequencyModel_cum_low(m, s);
    st = encode_into(&enc, &b, lo, lo + m->counts[s], m->total);
    if (st == DATAMUNGE_OK) st = datamunge_algorithms_AdaptiveFrequencyModel_update(m, s);
  }
  if (st == DATAMUNGE_OK) st = finish_into(&enc, &b, bits, bit_count);
  datamunge_free(b.data);
  models_free(&ms);
  return st;
}

datamunge_status datamunge_algorithms_arithmetic_decode_adaptive(const uint8_t* bits, size_t bit_count,
                                                                 size_t alphabet_size, int count,
                                                                 datamunge_algorithms_ArithmeticContext context,
                                                                 void* user, size_t num_contexts, int* out) {
  models ms;
  DATAMUNGE_TRY(make_models(alphabet_size, num_contexts, &ms));
  datamunge_algorithms_ArithmeticDecoder dec;
  datamunge_algorithms_ArithmeticDecoder_init(&dec, bits, bit_count);
  datamunge_status st = DATAMUNGE_OK;
  for (int k = 0; k < count; ++k) {
    size_t c = 0;
    st = pick_context(context, user, out, (size_t)k, num_contexts, &c);
    if (st != DATAMUNGE_OK) break;
    datamunge_algorithms_AdaptiveFrequencyModel* m = &ms.m[c];
    const int s = datamunge_algorithms_AdaptiveFrequencyModel_find(m, datamunge_algorithms_ArithmeticDecoder_target(&dec, m->total));
    const uint64_t lo = datamunge_algorithms_AdaptiveFrequencyModel_cum_low(m, s);
    datamunge_algorithms_ArithmeticDecoder_consume(&dec, bits, bit_count, lo, lo + m->counts[s], m->total);
    datamunge_algorithms_AdaptiveFrequencyModel_update(m, s);
    out[k] = s;
  }
  models_free(&ms);
  return st;
}

/* ---- code-length helpers ---- */

datamunge_status datamunge_algorithms_symbol_counts(const int* symbols, size_t count, size_t alphabet_size,
                                                    uint64_t* out) {
  if (alphabet_size) memset(out, 0, alphabet_size * sizeof *out);
  for (size_t k = 0; k < count; ++k) {
    const int s = symbols[k];
    if (s < 0 || (size_t)s >= alphabet_size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symbol_counts: symbol out of range");
    ++out[s];
  }
  return DATAMUNGE_OK;
}

double datamunge_algorithms_shannon_entropy_bits(const uint64_t* counts, size_t size) {
  double n = 0.0;
  for (size_t k = 0; k < size; ++k) n += (double)counts[k];
  if (n == 0.0) return 0.0;
  double h = 0.0;
  for (size_t k = 0; k < size; ++k)
    if (counts[k] > 0) {
      const double p = (double)counts[k] / n;
      h -= p * log2(p);
    }
  return h;
}

datamunge_status datamunge_algorithms_adaptive_code_length(const uint64_t* counts, size_t size, double* out) {
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive_code_length: empty alphabet");
  const double k = (double)size;
  double n = 0.0, log_p = lgamma(k);
  for (size_t i = 0; i < size; ++i) {
    n += (double)counts[i];
    log_p += lgamma((double)counts[i] + 1.0);
  }
  log_p -= lgamma(n + k);
  *out = -log_p / log(2.0);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_adaptive_redundancy_approx(const uint64_t* counts, size_t size, double* out) {
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive_redundancy_approx: empty alphabet");
  const double pi = acos(-1.0);
  const double k = (double)size;
  double n = 0.0;
  for (size_t i = 0; i < size; ++i) {
    if (counts[i] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive_redundancy_approx: counts must be positive");
    n += (double)counts[i];
  }
  double r = 0.5 * (k - 1.0) * log2(n / (2.0 * pi)) - lgamma(k) / log(2.0);
  for (size_t i = 0; i < size; ++i) r -= 0.5 * log2((double)counts[i] / n);
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_context_counts(const int* symbols, size_t count, size_t alphabet_size,
                                                     datamunge_algorithms_ArithmeticContext context, void* user,
                                                     size_t num_contexts, uint64_t* out) {
  if (num_contexts == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "context_counts: need at least one context");
  if (alphabet_size) memset(out, 0, num_contexts * alphabet_size * sizeof *out);
  for (size_t k = 0; k < count; ++k) {
    const int s = symbols[k];
    if (s < 0 || (size_t)s >= alphabet_size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "context_counts: symbol out of range");
    size_t c = 0;
    DATAMUNGE_TRY(pick_context(context, user, symbols, k, num_contexts, &c));
    ++out[c * alphabet_size + (size_t)s];
  }
  return DATAMUNGE_OK;
}
