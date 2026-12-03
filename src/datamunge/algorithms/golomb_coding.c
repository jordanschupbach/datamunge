/** @file golomb_coding.c
 *  @brief Golomb/Rice encode and decode with codeword records (golomb_coding.h). */
#include <datamunge/algorithms/golomb_coding.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <string.h>

typedef datamunge_algorithms_GolombWord Word;
typedef datamunge_algorithms_GolombTrace Trace;

/* libstdc++ std::vector<GolombWord>::max_size() (48-byte elements). */
#define WORDS_MAX ((size_t)PTRDIFF_MAX / sizeof(Word))

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Golomb: out of memory"); }

static datamunge_status add_size(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb size overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_parameter(int M) {
  if (M <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Golomb M must be positive");
  return DATAMUNGE_OK;
}

unsigned datamunge_algorithms_golomb_width(int M) {
  unsigned x = (unsigned)M - 1u, w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

uint64_t datamunge_algorithms_golomb_cutoff(int M) {
  return ((uint64_t)1 << datamunge_algorithms_golomb_width(M)) - (unsigned)M;
}

unsigned datamunge_algorithms_golomb_payload(uint64_t n, int M) {
  const unsigned b = datamunge_algorithms_golomb_width(M);
  return n % (uint64_t)(int64_t)M < datamunge_algorithms_golomb_cutoff(M) ? b - 1 : b;
}

datamunge_status datamunge_algorithms_golomb_length(uint64_t n, int M, size_t* out) {
  const uint64_t q = n / (uint64_t)(int64_t)M;
  size_t a = 0;
#if SIZE_MAX < UINT64_MAX
  if (q > SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb quotient size overflow");
#endif
  DATAMUNGE_TRY(add_size((size_t)q, 1, &a));
  return add_size(a, datamunge_algorithms_golomb_payload(n, M), out);
}

datamunge_status datamunge_algorithms_golomb_total(const uint64_t* values, size_t count, int M, size_t* out) {
  size_t n = 0, i;
  for (i = 0; i < count; ++i) {
    size_t len = 0;
    DATAMUNGE_TRY(datamunge_algorithms_golomb_length(values[i], M, &len));
    DATAMUNGE_TRY(add_size(n, len, &n));
  }
  if (n > DATAMUNGE_ALGORITHMS_GOLOMB_MAX_BITS) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb bit capacity");
  *out = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_reconstruct(uint64_t q, uint64_t r, int M, uint64_t* out) {
  const unsigned m = (unsigned)M;
  if (q > UINT64_MAX / m || r > UINT64_MAX - q * m)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Golomb value overflow");
  *out = q * m + r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_rice_parameter(int k, int* out) {
  if (k < 0 || k >= (int)(sizeof(int) * CHAR_BIT - 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Rice order outside int parameter range");
  *out = (int)(1u << k);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_code_length(uint64_t n, int M, size_t* out) {
  DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(M));
  return datamunge_algorithms_golomb_length(n, M, out);
}

/* Writes the codeword of n at out[at..]; positions in the record are offset by base. */
static Word emit(uint64_t n, int M, unsigned char* out, size_t at, size_t base) {
  const uint64_t m = (uint64_t)(int64_t)M;
  const uint64_t q = n / m, r = n % m;
  const uint64_t c = datamunge_algorithms_golomb_cutoff(M);
  const unsigned b = datamunge_algorithms_golomb_payload(n, M);
  const uint64_t v = r < c ? r : r + c;
  Word w;
  uint64_t j;
  unsigned k;
  w.value = n;
  w.quotient = q;
  w.remainder = r;
  w.begin = base + at;
  for (j = 0; j < q; ++j) out[at++] = 1;
  out[at++] = 0;
  w.remainder_begin = base + at;
  for (k = b; k > 0; --k) out[at++] = (unsigned char)((v >> (k - 1)) & 1);
  w.end = base + at;
  return w;
}

datamunge_status datamunge_algorithms_golomb_encode_value(uint64_t n, int M, size_t existing, unsigned char** bits,
                                                          size_t* bit_count, Word* word) {
  size_t len = 0, total = 0;
  unsigned char* buf;
  Word w;
  DATAMUNGE_TRY(datamunge_algorithms_golomb_code_length(n, M, &len));
  DATAMUNGE_TRY(add_size(existing, len, &total));
  if (total > DATAMUNGE_ALGORITHMS_GOLOMB_MAX_BITS)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb bit capacity");
  if (!(buf = (unsigned char*)datamunge_alloc(len))) return no_memory();
  w = emit(n, M, buf, 0, existing);
  if (word) *word = w;
  *bits = buf;
  *bit_count = len;
  return DATAMUNGE_OK;
}

static datamunge_status encode(const uint64_t* values, size_t count, int M, Trace* trace, size_t cap,
                               unsigned char** bits, size_t* bit_count) {
  size_t n = 0, i, at = 0;
  unsigned char* out = NULL;
  DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(M));
  DATAMUNGE_TRY(datamunge_algorithms_golomb_total(values, count, M, &n));
  if (trace && ((cap && count > cap) || count > WORDS_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb word quota");
  if (n && !(out = (unsigned char*)datamunge_alloc(n))) return no_memory();
  if (trace && count && !(trace->words = (Word*)datamunge_alloc(count * sizeof(Word)))) {
    datamunge_free(out);
    return no_memory();
  }
  for (i = 0; i < count; ++i) {
    const Word w = emit(values[i], M, out, at, 0);
    at = w.end;
    if (trace) {
      trace->words[trace->word_count++] = w;
      trace->unary_bits += w.remainder_begin - w.begin;
      trace->remainder_bits += w.end - w.remainder_begin;
    }
  }
  *bits = out;
  *bit_count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_encode(const uint64_t* values, size_t count, int M, unsigned char** bits,
                                                    size_t* bit_count) {
  return encode(values, count, M, NULL, 0, bits, bit_count);
}

datamunge_status datamunge_algorithms_golomb_encode_trace(const uint64_t* values, size_t count, int M,
                                                          size_t max_words, Trace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = encode(values, count, M, out, max_words, &out->bits, &out->bit_count);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GolombTrace_free(out);
  return st;
}

static datamunge_status read_bit(const unsigned char* bits, size_t size, size_t* pos, unsigned* bit) {
  if (*pos == size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated Golomb word");
  *bit = bits[(*pos)++] != 0;
  return DATAMUNGE_OK;
}

static datamunge_status decode(const unsigned char* bits, size_t size, int M, int count, Trace* trace, size_t cap,
                               uint64_t* values, size_t* value_count) {
  size_t pos = 0;
  unsigned b, bit = 0;
  uint64_t c;
  int i;
  DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(M));
  if (count < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Golomb count must be nonnegative");
  b = datamunge_algorithms_golomb_width(M);
  c = datamunge_algorithms_golomb_cutoff(M);
  for (i = 0; i < count && pos < size; ++i) {
    size_t begin, start;
    uint64_t q = 0, r = 0, value;
    if (trace && ((cap && trace->word_count >= cap) || trace->word_count >= WORDS_MAX))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Golomb word quota");
    begin = pos;
    for (;;) {
      DATAMUNGE_TRY(read_bit(bits, size, &pos, &bit));
      if (!bit) break;
      if (q == UINT64_MAX / (unsigned)M) return datamunge_error(DATAMUNGE_OVERFLOW, "Golomb quotient overflow");
      ++q;
    }
    start = pos;
    if (b) {
      unsigned j;
      for (j = 0; j < b - 1; ++j) {
        DATAMUNGE_TRY(read_bit(bits, size, &pos, &bit));
        r = (r << 1) | bit;
      }
      if (r >= c) {
        DATAMUNGE_TRY(read_bit(bits, size, &pos, &bit));
        r = ((r << 1) | bit) - c;
      }
    }
    DATAMUNGE_TRY(datamunge_algorithms_golomb_reconstruct(q, r, M, &value));
    values[(*value_count)++] = value;
    if (trace) {
      Word* w = &trace->words[trace->word_count++];
      w->value = value;
      w->quotient = q;
      w->remainder = r;
      w->begin = begin;
      w->remainder_begin = start;
      w->end = pos;
      trace->unary_bits += start - begin;
      trace->remainder_bits += pos - start;
    }
  }
  if (trace) {
    if (pos && !(trace->bits = (unsigned char*)datamunge_alloc(pos))) return no_memory();
    if (pos) memcpy(trace->bits, bits, pos);
    trace->bit_count = pos;
  }
  return DATAMUNGE_OK;
}

/* Every decoded word consumes at least one bit, so min(count, size) bounds the output. */
static size_t bound(int count, size_t size) {
  return count < 0 ? 0 : ((size_t)count < size ? (size_t)count : size);
}

datamunge_status datamunge_algorithms_golomb_decode(const unsigned char* bits, size_t bit_count, int M, int count,
                                                    uint64_t** values, size_t* value_count) {
  const size_t cap = bound(count, bit_count);
  uint64_t* out = NULL;
  size_t n = 0;
  datamunge_status st;
  if (cap && !(out = (uint64_t*)datamunge_alloc(cap * sizeof(uint64_t)))) return no_memory();
  st = decode(bits, bit_count, M, count, NULL, 0, out, &n);
  if (st != DATAMUNGE_OK) {
    datamunge_free(out);
    return st;
  }
  *values = out;
  *value_count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_decode_trace(const unsigned char* bits, size_t bit_count, int M,
                                                          int count, size_t max_words, Trace* out) {
  const size_t cap = bound(count, bit_count);
  uint64_t* values = NULL;
  size_t n = 0;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (cap && (!(values = (uint64_t*)datamunge_alloc(cap * sizeof(uint64_t))) ||
              !(out->words = (Word*)datamunge_alloc(cap * sizeof(Word))))) {
    datamunge_free(values);
    return no_memory();
  }
  st = decode(bits, bit_count, M, count, out, max_words, values, &n);
  datamunge_free(values);
  if (st != DATAMUNGE_OK) datamunge_algorithms_GolombTrace_free(out);
  return st;
}

void datamunge_algorithms_GolombTrace_free(Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->bits);
  datamunge_free(trace->words);
  memset(trace, 0, sizeof(*trace));
}
