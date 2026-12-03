/** @file levenshtein_coding.c
 *  @brief Levenshtein universal code emitter and exact-prefix parser (see levenshtein_coding.h). */
#include <datamunge/algorithms/levenshtein_coding.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Run state. */
typedef struct levc_state {
  datamunge_algorithms_LevenshteinCodingWork work;     /**< Counters. */
  datamunge_algorithms_LevenshteinCodingTrace* trace;  /**< Capture or NULL. */
  size_t cap;                                          /**< Record ceiling. */
  uint8_t* bits;                                       /**< Encoder output. */
  size_t bit_count, bit_cap, word_cap, block_cap;      /**< Sizes and capacities. */
} levc_state;

/** @brief Grows @p *p to hold @p need elements. */
static datamunge_status levc_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 64;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > (size_t)PTRDIFF_MAX / elem) return DATAMUNGE_NO_MEMORY;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Admits @p amount records in trace mode. */
static datamunge_status levc_admit(levc_state* s, size_t amount) {
  if (!s->trace) return DATAMUNGE_OK;
  size_t* n = &s->trace->captured_entries;
  if (amount > SIZE_MAX - *n || (s->cap && (*n > s->cap || amount > s->cap - *n)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Levenshtein coding actual capture quota");
  *n += amount;
  return DATAMUNGE_OK;
}

/** @brief Emits one bit. */
static datamunge_status levc_write(levc_state* s, int bit, bool payload) {
  DATAMUNGE_TRY(levc_admit(s, 1));
  DATAMUNGE_TRY(levc_reserve((void**)&s->bits, &s->bit_cap, s->bit_count + 1, 1));
  s->bits[s->bit_count++] = (uint8_t)bit;
  if (payload)
    ++s->work.payload_bits;
  else
    ++s->work.unary_bits;
  ++s->work.bit_visits;
  return DATAMUNGE_OK;
}

/** @brief floor(log2 n) for n > 0 (std::bit_width(n) - 1). */
static size_t levc_width(uint64_t n) {
  size_t w = 0;
  while (n >>= 1) ++w;
  return w;
}

/** @brief Appends a word record (trace mode). */
static datamunge_status levc_push_word(levc_state* s, const datamunge_algorithms_LevenshteinCodeword* w) {
  datamunge_algorithms_LevenshteinCodingTrace* t = s->trace;
  DATAMUNGE_TRY(levc_reserve((void**)&t->words, &s->word_cap, t->word_count + 1, sizeof *w));
  t->words[t->word_count++] = *w;
  return DATAMUNGE_OK;
}

/** @brief Appends a block record (trace mode). */
static datamunge_status levc_push_block(levc_state* s, size_t begin, size_t width, uint64_t value) {
  datamunge_algorithms_LevenshteinCodingTrace* t = s->trace;
  DATAMUNGE_TRY(levc_reserve((void**)&t->blocks, &s->block_cap, t->block_count + 1, sizeof *t->blocks));
  t->blocks[t->block_count].begin = begin;
  t->blocks[t->block_count].width = width;
  t->blocks[t->block_count].value = value;
  ++t->block_count;
  return DATAMUNGE_OK;
}

/** @brief Emits all values into s->bits. */
static datamunge_status levc_encode(const uint64_t* values, size_t count, levc_state* s) {
  for (size_t v = 0; v < count; ++v) {
    const uint64_t value = values[v];
    datamunge_algorithms_LevenshteinCodeword word;
    memset(&word, 0, sizeof word);
    word.value = value;
    word.begin = s->bit_count;
    if (s->trace) word.block_offset = s->trace->block_count;
    uint64_t levels[8];
    size_t nlevels = 0;
    if (value) {
      uint64_t n = value;
      for (;;) {
        levels[nlevels++] = n;
        const size_t width = levc_width(n);
        if (width == 0) break;
        n = width;
      }
    }
    word.unary_ones = nlevels;
    DATAMUNGE_TRY(levc_admit(s, 1));
    for (size_t i = 0; i < nlevels; ++i) DATAMUNGE_TRY(levc_write(s, 1, false));
    DATAMUNGE_TRY(levc_write(s, 0, false));
    for (size_t i = nlevels; i-- > 0;) {
      const uint64_t n = levels[i];
      const size_t width = levc_width(n), begin = s->bit_count;
      DATAMUNGE_TRY(levc_admit(s, 1));
      for (size_t k = width; k-- > 0;) DATAMUNGE_TRY(levc_write(s, (int)((n >> k) & 1), true));
      if (s->trace) {
        DATAMUNGE_TRY(levc_push_block(s, begin, width, n));
        ++word.block_count;
      }
    }
    word.end = s->bit_count;
    if (s->trace) DATAMUNGE_TRY(levc_push_word(s, &word));
    ++s->work.values;
  }
  return DATAMUNGE_OK;
}

/** @brief Reads one bit. */
static datamunge_status levc_read(const uint8_t* bits, size_t bit_count, size_t* pos, bool payload, levc_state* s,
                                  int* bit) {
  if (*pos >= bit_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated Levenshtein codeword");
  *bit = bits[(*pos)++] != 0;
  if (payload)
    ++s->work.payload_bits;
  else
    ++s->work.unary_bits;
  ++s->work.bit_visits;
  return DATAMUNGE_OK;
}

/** @brief Parses exactly @p count words into @p values. */
static datamunge_status levc_decode(const uint8_t* bits, size_t bit_count, int count, size_t* pos, levc_state* s,
                                    uint64_t* values) {
  if (count < 0 || (size_t)count > bit_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Levenshtein exact nonnegative word count");
  for (int c = 0; c < count; ++c) {
    datamunge_algorithms_LevenshteinCodeword word;
    memset(&word, 0, sizeof word);
    word.begin = *pos;
    if (s->trace) word.block_offset = s->trace->block_count;
    size_t ones = 0;
    int bit = 0;
    for (;;) {
      DATAMUNGE_TRY(levc_read(bits, bit_count, pos, false, s, &bit));
      if (!bit) break;
      if (++ones > 5)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Levenshtein unary depth exceeds uint64 domain");
    }
    word.unary_ones = ones;
    uint64_t n = ones ? 1 : 0;
    DATAMUNGE_TRY(levc_admit(s, 2));
    if (ones) {
      DATAMUNGE_TRY(levc_admit(s, 1));
      if (s->trace) {
        DATAMUNGE_TRY(levc_push_block(s, *pos, 0, 1));
        ++word.block_count;
      }
      for (size_t i = 1; i < ones; ++i) {
        if (n > 63 || n > bit_count - *pos)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Levenshtein block width/extent");
        const size_t width = (size_t)n, begin = *pos;
        uint64_t payload = 0;
        for (size_t j = 0; j < width; ++j) {
          DATAMUNGE_TRY(levc_read(bits, bit_count, pos, true, s, &bit));
          payload = (payload << 1) | (uint64_t)bit;
        }
        n = ((uint64_t)1 << width) | payload;
        DATAMUNGE_TRY(levc_admit(s, 1));
        if (s->trace) {
          DATAMUNGE_TRY(levc_push_block(s, begin, width, n));
          ++word.block_count;
        }
      }
    }
    word.value = n;
    word.end = *pos;
    values[c] = n;
    if (s->trace) DATAMUNGE_TRY(levc_push_word(s, &word));
    ++s->work.values;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levenshtein_encode(const uint64_t* values, size_t count, uint8_t** bits,
                                                         size_t* bit_count) {
  levc_state s;
  memset(&s, 0, sizeof s);
  *bits = NULL;
  *bit_count = 0;
  datamunge_status st = levc_encode(values, count, &s);
  if (st == DATAMUNGE_OK && !s.bits) st = levc_reserve((void**)&s.bits, &s.bit_cap, 1, 1);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.bits);
    return st;
  }
  *bits = s.bits;
  *bit_count = s.bit_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levenshtein_decode(const uint8_t* bits, size_t bit_count, int count,
                                                         uint64_t* values) {
  levc_state s;
  memset(&s, 0, sizeof s);
  size_t pos = 0;
  return levc_decode(bits, bit_count, count, &pos, &s, values);
}

datamunge_status datamunge_algorithms_levenshtein_encode_trace(const uint64_t* values, size_t count,
                                                               size_t max_entries,
                                                               datamunge_algorithms_LevenshteinCodingTrace* out) {
  memset(out, 0, sizeof *out);
  levc_state s;
  memset(&s, 0, sizeof s);
  s.trace = out;
  s.cap = max_entries;
  datamunge_status st = levc_admit(&s, count);
  if (st == DATAMUNGE_OK) {
    if (count <= (size_t)PTRDIFF_MAX / sizeof(uint64_t))
      out->values = datamunge_alloc(count ? count * sizeof(uint64_t) : 1);
    if (!out->values)
      st = DATAMUNGE_NO_MEMORY;
    else {
      if (count) memcpy(out->values, values, count * sizeof(uint64_t));
      out->value_count = count;
      st = levc_encode(values, count, &s);
    }
  }
  out->bits = s.bits;
  if (st == DATAMUNGE_OK && !out->bits) st = levc_reserve((void**)&out->bits, &s.bit_cap, 1, 1);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LevenshteinCodingTrace_free(out);
    return st;
  }
  out->bit_count = s.bit_count;
  out->work = s.work;
  out->consumed_bits = s.bit_count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_levenshtein_decode_trace(const uint8_t* bits, size_t bit_count, int count,
                                                               size_t max_entries,
                                                               datamunge_algorithms_LevenshteinCodingTrace* out) {
  memset(out, 0, sizeof *out);
  if (count < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Levenshtein negative count");
  levc_state s;
  memset(&s, 0, sizeof s);
  s.trace = out;
  s.cap = max_entries;
  out->decoding = true;
  datamunge_status st = levc_admit(&s, bit_count);
  if (st == DATAMUNGE_OK) {
    out->bits = datamunge_alloc(bit_count ? bit_count : 1);
    const size_t nv = (size_t)count <= bit_count ? (size_t)count : 0;
    out->values = datamunge_alloc(nv ? nv * sizeof(uint64_t) : 1);
    if (!out->bits || !out->values)
      st = DATAMUNGE_NO_MEMORY;
    else {
      if (bit_count) memcpy(out->bits, bits, bit_count);
      out->bit_count = bit_count;
      st = levc_decode(bits, bit_count, count, &out->consumed_bits, &s, out->values);
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LevenshteinCodingTrace_free(out);
    return st;
  }
  out->value_count = (size_t)count;
  out->work = s.work;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LevenshteinCodingTrace_free(datamunge_algorithms_LevenshteinCodingTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->bits);
  datamunge_free(trace->values);
  datamunge_free(trace->words);
  datamunge_free(trace->blocks);
  memset(trace, 0, sizeof *trace);
}
