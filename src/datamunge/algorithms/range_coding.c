/** @file range_coding.c
 *  @brief Shared carry-free encode/decode register producer (see range_coding.h). */
#include <datamunge/algorithms/range_coding.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define RC_TOP ((uint32_t)1 << 24)
#define RC_BOTTOM ((uint32_t)1 << 16)

static datamunge_status rc_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "range coding: out of memory"); }

static datamunge_status rc_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return rc_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return rc_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return rc_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Validates the model and builds its prefix table (alphabet + 1 entries). */
static datamunge_status rc_model(const uint32_t* f, size_t alphabet, size_t max_alphabet, uint32_t** out) {
  *out = NULL;
  if (alphabet == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "range coding: empty model");
  if (alphabet > (size_t)INT_MAX || (max_alphabet && alphabet > max_alphabet))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: alphabet policy");
  uint32_t* cum = (uint32_t*)datamunge_alloc((alphabet + 1) * sizeof(uint32_t));
  if (!cum) return rc_oom();
  cum[0] = 0;
  uint64_t total = 0;
  for (size_t i = 0; i < alphabet; ++i) {
    total += f[i];
    if (total > RC_BOTTOM) {
      datamunge_free(cum);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "range coding: model total exceeds65536");
    }
    cum[i + 1] = (uint32_t)total;
  }
  if (!total) {
    datamunge_free(cum);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "range coding: zero total");
  }
  *out = cum;
  return DATAMUNGE_OK;
}

typedef struct rc_state {
  const datamunge_algorithms_RangeCodingOptions* o;
  bool decoding, capture;
  const uint8_t* in;
  size_t in_size;
  datamunge_algorithms_RangeCodingResult* r;
  size_t pos, history, byte_cap, symbol_cap, step_cap, shift_cap;
} rc_state;

static datamunge_status rc_admit(rc_state* s) {
  if (!s->capture) return DATAMUNGE_OK;
  if (s->history == SIZE_MAX || (s->o->max_trace_entries && s->history >= s->o->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: history policy");
  ++s->history;
  return DATAMUNGE_OK;
}

static datamunge_status rc_read(rc_state* s, uint32_t* out) {
  if (s->pos >= s->in_size) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "range coding: truncated byte stream");
  *out = s->in[s->pos++];
  return DATAMUNGE_OK;
}

static datamunge_status rc_emit(rc_state* s, uint8_t byte) {
  datamunge_algorithms_RangeCodingResult* r = s->r;
  if (s->o->max_bytes && r->byte_count >= s->o->max_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: output byte policy");
  DATAMUNGE_TRY(rc_grow((void**)&r->bytes, &s->byte_cap, r->byte_count + 1, 1));
  r->bytes[r->byte_count++] = byte;
  ++s->pos;
  return DATAMUNGE_OK;
}

/** @brief First index i with cum[i] > value (std::upper_bound), over n entries. */
static size_t rc_upper_bound(const uint32_t* cum, size_t n, uint32_t value) {
  size_t lo = 0, len = n;
  while (len > 0) {
    const size_t half = len / 2;
    if (value < cum[lo + half]) {
      len = half;
    } else {
      lo += half + 1;
      len -= half + 1;
    }
  }
  return lo;
}

static datamunge_status rc_solve(rc_state* s, const int* input_symbols, const uint32_t* frequency, size_t alphabet,
                                 size_t count) {
  datamunge_algorithms_RangeCodingResult* r = s->r;
  const uint32_t* cum = r->cumulative;
  const uint32_t total = cum[alphabet];
  uint32_t low = 0, range = 0xffffffffU, code = 0;
  if (s->decoding)
    for (int i = 0; i < 4; ++i) {
      uint32_t b = 0;
      DATAMUNGE_TRY(rc_read(s, &b));
      code = (code << 8) | b;
    }
  for (size_t index = 0; index < count; ++index) {
    DATAMUNGE_TRY(rc_admit(s));
    datamunge_algorithms_RangeSymbolStep step;
    memset(&step, 0, sizeof step);
    step.low_before = low;
    step.range_before = range;
    step.code_before = code;
    step.position_before = s->pos;
    step.shift_offset = r->shift_total;
    const uint32_t unit = range / total;
    if (!unit) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "range coding: zero subdivision");
    int symbol;
    if (s->decoding) {
      const uint32_t value = (code - low) / unit;
      if (value >= total) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "range coding: quotient outside model");
      const ptrdiff_t k = (ptrdiff_t)rc_upper_bound(cum, alphabet + 1, value) - 1;
      if (k < 0 || (size_t)k >= alphabet || frequency[k] == 0)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "range coding: invalid decoded symbol");
      symbol = (int)k;
    } else {
      symbol = input_symbols[index];
    }
    step.symbol = symbol;
    step.unit = unit;
    low += cum[symbol] * unit;
    range = unit * frequency[symbol];
    step.low_narrowed = low;
    step.range_narrowed = range;
    for (;;) {
      const uint32_t before = range;
      const bool stable = (low ^ (low + range)) < RC_TOP;
      bool corrected = false;
      if (!stable) {
        if (range >= RC_BOTTOM) break;
        range = (0U - low) & (RC_BOTTOM - 1);
        corrected = true;
      }
      DATAMUNGE_TRY(rc_admit(s));
      datamunge_algorithms_RangeByteStep bs;
      memset(&bs, 0, sizeof bs);
      bs.low_before = low;
      bs.range_before = before;
      bs.adjusted_range = range;
      bs.corrected = corrected;
      bs.code_before = code;
      if (s->decoding) {
        uint32_t byte = 0;
        DATAMUNGE_TRY(rc_read(s, &byte));
        bs.byte = (uint8_t)byte;
        code = (code << 8) | byte;
      } else {
        bs.byte = (uint8_t)(low >> 24);
        DATAMUNGE_TRY(rc_emit(s, bs.byte));
      }
      low <<= 8;
      range <<= 8;
      bs.low_after = low;
      bs.range_after = range;
      bs.code_after = code;
      if (r->renormalizations == SIZE_MAX)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: shift counter capacity");
      ++r->renormalizations;
      if (s->capture) {
        DATAMUNGE_TRY(rc_grow((void**)&r->shifts, &s->shift_cap, r->shift_total + 1, sizeof *r->shifts));
        r->shifts[r->shift_total++] = bs;
        ++step.shift_count;
      }
    }
    step.low_after = low;
    step.range_after = range;
    step.code_after = code;
    step.position_after = s->pos;
    if (s->decoding) {
      DATAMUNGE_TRY(rc_grow((void**)&r->symbols, &s->symbol_cap, r->symbol_count + 1, sizeof *r->symbols));
      r->symbols[r->symbol_count++] = symbol;
    }
    if (s->capture) {
      DATAMUNGE_TRY(rc_grow((void**)&r->steps, &s->step_cap, r->step_count + 1, sizeof *r->steps));
      r->steps[r->step_count++] = step;
    }
  }
  r->final_low = low;
  r->final_range = range;
  r->final_code = code;
  if (!s->decoding)
    for (int i = 0; i < 4; ++i) {
      DATAMUNGE_TRY(rc_emit(s, (uint8_t)(low >> 24)));
      low <<= 8;
    }
  r->stream_position = s->pos;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_RangeCodingResult_free(datamunge_algorithms_RangeCodingResult* result) {
  if (!result) return;
  datamunge_free(result->symbols);
  datamunge_free(result->bytes);
  datamunge_free(result->cumulative);
  datamunge_free(result->steps);
  datamunge_free(result->shifts);
  memset(result, 0, sizeof *result);
}

/** @brief Validation and dispatch shared by encode and decode. */
static datamunge_status rc_run(const int* symbols, const uint8_t* bytes, size_t byte_count, const uint32_t* frequency,
                               size_t alphabet, size_t count, const datamunge_algorithms_RangeCodingOptions* o,
                               bool decoding, bool capture, datamunge_algorithms_RangeCodingResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(rc_model(frequency, alphabet, o->max_alphabet, &out->cumulative));
  out->cumulative_count = alphabet + 1;
  out->decoding = decoding;
  datamunge_status st = DATAMUNGE_OK;
  if (o->max_symbols && count > o->max_symbols) st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: symbol policy");
  else if (decoding && o->max_bytes && byte_count > o->max_bytes)
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "range coding: input byte policy");
  if (st == DATAMUNGE_OK && !decoding)
    for (size_t i = 0; i < count; ++i)
      if (symbols[i] < 0 || (size_t)symbols[i] >= alphabet || frequency[symbols[i]] == 0) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "range coding: invalid/zero-frequency symbol");
        break;
      }
  if (st == DATAMUNGE_OK) {
    rc_state s = {o, decoding, capture, bytes, byte_count, out, 0, 0, 0, 0, 0, 0};
    st = rc_solve(&s, symbols, frequency, alphabet, count);
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_RangeCodingResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_range_encode(const int* symbols, size_t count, const uint32_t* frequencies,
                                                   size_t alphabet, const datamunge_algorithms_RangeCodingOptions* options,
                                                   bool capture, datamunge_algorithms_RangeCodingResult* out) {
  return rc_run(symbols, NULL, 0, frequencies, alphabet, count, options, false, capture, out);
}

datamunge_status datamunge_algorithms_range_decode(const uint8_t* bytes, size_t byte_count, const uint32_t* frequencies,
                                                   size_t alphabet, size_t count,
                                                   const datamunge_algorithms_RangeCodingOptions* options, bool capture,
                                                   datamunge_algorithms_RangeCodingResult* out) {
  return rc_run(NULL, bytes, byte_count, frequencies, alphabet, count, options, true, capture, out);
}

datamunge_status datamunge_algorithms_range_frequency_pattern(const uint32_t* frequencies, size_t alphabet,
                                                              size_t repetitions, size_t max_symbols, int** out,
                                                              size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  uint32_t* prefix;
  DATAMUNGE_TRY(rc_model(frequencies, alphabet, 65536u, &prefix));
  const size_t total = prefix[alphabet];
  datamunge_free(prefix);
  if (repetitions > SIZE_MAX / total || (max_symbols && repetitions * total > max_symbols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "range pattern: complete allocation policy");
  const size_t n = repetitions * total;
  if (n == 0) return DATAMUNGE_OK;
  /* std::vector<int>::reserve beyond max_size() (C++ std::length_error). */
  if (n > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  int* p = (int*)datamunge_alloc(n * sizeof(int));
  if (!p) return rc_oom();
  size_t k = 0;
  for (size_t repeat = 0; repeat < repetitions; ++repeat)
    for (size_t symbol = 0; symbol < alphabet; ++symbol)
      for (uint32_t i = 0; i < frequencies[symbol]; ++i) p[k++] = (int)symbol;
  *out = p;
  *out_count = n;
  return DATAMUNGE_OK;
}
