/** @file exp_golomb.c
 *  @brief Full-range Exp-Golomb emission and bounded-prefix parsing with word spans (see exp_golomb.h). */
#include <datamunge/algorithms/exp_golomb.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_ExpGolombWork egw;
typedef datamunge_algorithms_ExpGolombWord egword;
typedef datamunge_algorithms_ExpGolombTrace egt;

/** @brief std::vector<bool>::max_size(). */
#define EG_BITS_MAX ((size_t)PTRDIFF_MAX - 63)

/** @brief Order check. */
static datamunge_status eg_order(int k) {
  if (k < 0 || k > 63) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Exp-Golomb order must be in [0,63]");
  return DATAMUNGE_OK;
}

/** @brief Checked sum. */
static datamunge_status eg_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked product. */
static datamunge_status eg_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Bit width. */
static size_t eg_width(uint64_t x) {
  size_t w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

/** @brief floor(log2(q+1)) without forming 2^64. */
static size_t eg_zeros(uint64_t q) { return q == UINT64_MAX ? 64 : eg_width(q + 1) - 1; }

/** @brief 2^m-1 without a shift by 64. */
static uint64_t eg_base(size_t m) { return m == 64 ? UINT64_MAX : ((uint64_t)1 << m) - 1; }

/** @brief Total coded size. */
static datamunge_status eg_geometry(const uint64_t* v, size_t count, int k, size_t* out) {
  size_t b = 0;
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(eg_add(b, 2 * eg_zeros(v[i] >> k) + 1 + (size_t)k, &b));
  if (b > EG_BITS_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb bit container limit");
  *out = b;
  return DATAMUNGE_OK;
}

/** @brief Reserves retained entries. */
static datamunge_status eg_capture(egt* t, size_t n, size_t cap) {
  size_t c = 0;
  DATAMUNGE_TRY(eg_add(t->captured_entries, n, &c));
  if (cap && c > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb capture limit");
  t->captured_entries = c;
  return DATAMUNGE_OK;
}

/** @brief Counts one word. */
static datamunge_status eg_record(egw* w, size_t m, int k) {
  DATAMUNGE_TRY(eg_add(w->values, 1, &w->values));
  DATAMUNGE_TRY(eg_add(w->zero_prefix_bits, m, &w->zero_prefix_bits));
  DATAMUNGE_TRY(eg_add(w->quotient_bits, m + 1, &w->quotient_bits));
  DATAMUNGE_TRY(eg_add(w->suffix_bits, (size_t)k, &w->suffix_bits));
  return eg_add(w->bit_visits, 2 * m + 1 + (size_t)k, &w->bit_visits);
}

/** @brief Writes one word at out[pos..]; returns its boundaries. */
static egword eg_emit_word(uint64_t n, unsigned char* out, size_t pos, int k) {
  const uint64_t q = n >> k;
  const size_t m = eg_zeros(q);
  const uint64_t tail = q - eg_base(m);
  egword w;
  w.value = n;
  w.begin = pos;
  for (size_t j = 0; j < m; ++j) out[pos++] = 0;
  w.payload_begin = pos;
  out[pos++] = 1;
  for (size_t j = m; j > 0; --j) out[pos++] = (unsigned char)((tail >> (j - 1)) & 1);
  w.suffix_begin = pos;
  for (int j = k; j > 0; --j) out[pos++] = (unsigned char)((n >> (j - 1)) & 1);
  w.end = pos;
  return w;
}

/** @brief Sequence emitter into a buffer of the planned size. */
static datamunge_status eg_emit(const uint64_t* v, size_t count, int k, unsigned char* out, egw* w, egword* words) {
  size_t pos = 0;
  for (size_t i = 0; i < count; ++i) {
    const egword word = eg_emit_word(v[i], out, pos, k);
    pos = word.end;
    DATAMUNGE_TRY(eg_record(w, word.payload_begin - word.begin, k));
    if (words) words[i] = word;
  }
  return DATAMUNGE_OK;
}

/** @brief Growable parser output. */
typedef struct eg_parsed {
  uint64_t* values;
  egword* words;
  size_t count, cap;
} eg_parsed;

/** @brief Bounded-prefix parser. */
static datamunge_status eg_parse(const unsigned char* bits, size_t size, int count, int k, egt* t, size_t cap, eg_parsed* out,
                                 egw* w, size_t* consumed) {
  size_t pos = 0;
  while (pos < size && out->count < (size_t)count) {
    const size_t begin = pos;
    size_t m = 0;
    while (pos < size && !bits[pos]) {
      ++pos;
      if (++m > (size_t)(64 - k)) return datamunge_error(DATAMUNGE_OVERFLOW, "Exp-Golomb prefix exceeds native range");
    }
    if (pos == size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "incomplete Exp-Golomb zero run");
    const size_t payload = pos++;
    if (m + (size_t)k > size - pos)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "incomplete Exp-Golomb quotient or suffix");
    uint64_t tail = 0;
    for (size_t j = 0; j < m; ++j) tail = (tail << 1) | (uint64_t)(bits[pos++] != 0);
    const uint64_t b = eg_base(m);
    if (tail > UINT64_MAX - b) return datamunge_error(DATAMUNGE_OVERFLOW, "Exp-Golomb quotient overflow");
    const uint64_t q = b + tail;
    const size_t suffix = pos;
    uint64_t low = 0;
    for (int j = 0; j < k; ++j) low = (low << 1) | (uint64_t)(bits[pos++] != 0);
    if (q > (UINT64_MAX >> k)) return datamunge_error(DATAMUNGE_OVERFLOW, "Exp-Golomb value overflow");
    const uint64_t value = (q << k) | low;
    if (out->count == (size_t)PTRDIFF_MAX / sizeof(uint64_t) || (t && out->count == (size_t)PTRDIFF_MAX / sizeof(egword)))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb output container limit");
    if (t) DATAMUNGE_TRY(eg_capture(t, 2, cap));
    if (out->count == out->cap) {
      const size_t nc = out->cap ? 2 * out->cap : 16;
      uint64_t* nv = datamunge_realloc(out->values, nc * sizeof *nv);
      if (!nv) return DATAMUNGE_NO_MEMORY;
      out->values = nv;
      if (t) {
        egword* nw = datamunge_realloc(out->words, nc * sizeof *nw);
        if (!nw) return DATAMUNGE_NO_MEMORY;
        out->words = nw;
      }
      out->cap = nc;
    }
    out->values[out->count] = value;
    if (t) {
      egword* x = &out->words[out->count];
      x->value = value;
      x->begin = begin;
      x->payload_begin = payload;
      x->suffix_begin = suffix;
      x->end = pos;
    }
    ++out->count;
    DATAMUNGE_TRY(eg_record(w, m, k));
  }
  *consumed = pos;
  return DATAMUNGE_OK;
}

/** @brief Decoder scalar checks. */
static datamunge_status eg_parameters(int count, int k) {
  DATAMUNGE_TRY(eg_order(k));
  if (count < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Exp-Golomb count must be nonnegative");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_code_length(uint64_t n, int k, size_t* out) {
  DATAMUNGE_TRY(eg_order(k));
  *out = 2 * eg_zeros(n >> k) + 1 + (size_t)k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_size(const uint64_t* v, size_t count, int k,
                                                      datamunge_algorithms_ExpGolombSize* out) {
  DATAMUNGE_TRY(eg_order(k));
  datamunge_algorithms_ExpGolombSize s;
  memset(&s, 0, sizeof s);
  s.values = count;
  s.order = k;
  for (size_t i = 0; i < count; ++i) {
    size_t len = 0;
    DATAMUNGE_TRY(datamunge_algorithms_exp_golomb_code_length(v[i], k, &len));
    DATAMUNGE_TRY(eg_add(s.bits, len, &s.bits));
    if (s.maximum < v[i]) s.maximum = v[i];
  }
  if (count) {
    const size_t w = eg_width(s.maximum);
    s.fixed_width = w > 1 ? w : 1;
  }
  DATAMUNGE_TRY(eg_mul(s.values, s.fixed_width, &s.fixed_bits));
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_bit_string(const unsigned char* bits, size_t count, char** text) {
  *text = NULL;
  if (count > (size_t)PTRDIFF_MAX - 1) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb debug text limit");
  char* s = datamunge_alloc(count + 1);
  if (!s) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i) s[i] = bits[i] ? '1' : '0';
  s[count] = '\0';
  *text = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_append(uint64_t n, int k, size_t existing, unsigned char* word, size_t* length,
                                                        egw* work) {
  size_t len = 0, b = 0;
  DATAMUNGE_TRY(datamunge_algorithms_exp_golomb_code_length(n, k, &len));
  DATAMUNGE_TRY(eg_add(existing, len, &b));
  if (b > EG_BITS_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb append limit");
  const egword w = eg_emit_word(n, word, 0, k);
  egw counts;
  memset(&counts, 0, sizeof counts);
  DATAMUNGE_TRY(eg_record(&counts, w.payload_begin - w.begin, k));
  *length = w.end;
  *work = counts;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_encode(const uint64_t* v, size_t count, int k, unsigned char** bits,
                                                        size_t* bit_count, egw* work) {
  *bits = NULL;
  *bit_count = 0;
  size_t b = 0;
  DATAMUNGE_TRY(eg_order(k));
  DATAMUNGE_TRY(eg_geometry(v, count, k, &b));
  unsigned char* out = datamunge_alloc(b ? b : 1);
  if (!out) return DATAMUNGE_NO_MEMORY;
  egw w;
  memset(&w, 0, sizeof w);
  const datamunge_status s = eg_emit(v, count, k, out, &w, NULL);
  if (s != DATAMUNGE_OK) {
    datamunge_free(out);
    return s;
  }
  *bits = out;
  *bit_count = b;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_decode(const unsigned char* bits, size_t size, int count, int k, uint64_t** values,
                                                        size_t* value_count, size_t* consumed, egw* work) {
  *values = NULL;
  *value_count = 0;
  *consumed = 0;
  DATAMUNGE_TRY(eg_parameters(count, k));
  eg_parsed p;
  memset(&p, 0, sizeof p);
  egw w;
  memset(&w, 0, sizeof w);
  size_t used = 0;
  const datamunge_status s = eg_parse(bits, size, count, k, NULL, 0, &p, &w, &used);
  if (s != DATAMUNGE_OK) {
    datamunge_free(p.values);
    return s;
  }
  *values = p.values;
  *value_count = p.count;
  *consumed = used;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ExpGolombTrace_free(egt* t) {
  if (!t) return;
  datamunge_free(t->bits);
  datamunge_free(t->values);
  datamunge_free(t->words);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_exp_golomb_encode_trace(const uint64_t* v, size_t count, int k, size_t max_entries, egt* out) {
  memset(out, 0, sizeof *out);
  size_t b = 0, twice = 0, entries = 0;
  DATAMUNGE_TRY(eg_order(k));
  DATAMUNGE_TRY(eg_geometry(v, count, k, &b));
  out->order = k;
  if (count > (size_t)PTRDIFF_MAX / sizeof(egword)) {
    memset(out, 0, sizeof *out);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Exp-Golomb word history limit");
  }
  datamunge_status s = eg_mul(count, 2, &twice);
  if (s == DATAMUNGE_OK) s = eg_add(b, twice, &entries);
  if (s == DATAMUNGE_OK) s = eg_capture(out, entries, max_entries);
  if (s == DATAMUNGE_OK) {
    out->values = datamunge_alloc((count ? count : 1) * sizeof(uint64_t));
    out->words = datamunge_alloc((count ? count : 1) * sizeof(egword));
    out->bits = datamunge_alloc(b ? b : 1);
    s = out->values && out->words && out->bits ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  if (s == DATAMUNGE_OK) {
    if (count) memcpy(out->values, v, count * sizeof(uint64_t));
    out->value_count = count;
    s = eg_emit(out->values, count, k, out->bits, &out->work, out->words);
  }
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_ExpGolombTrace_free(out);
    return s;
  }
  out->word_count = count;
  out->bit_count = b;
  out->consumed_bits = b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exp_golomb_decode_trace(const unsigned char* bits, size_t size, int count, int k,
                                                              size_t max_entries, egt* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(eg_parameters(count, k));
  out->order = k;
  datamunge_status s = eg_capture(out, size, max_entries);
  if (s == DATAMUNGE_OK) {
    out->bits = datamunge_alloc(size ? size : 1);
    s = out->bits ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
  }
  if (s == DATAMUNGE_OK) {
    for (size_t i = 0; i < size; ++i) out->bits[i] = bits[i] != 0;
    out->bit_count = size;
    eg_parsed p;
    memset(&p, 0, sizeof p);
    s = eg_parse(out->bits, size, count, k, out, max_entries, &p, &out->work, &out->consumed_bits);
    out->values = p.values;
    out->words = p.words;
    out->value_count = out->word_count = p.count;
  }
  if (s != DATAMUNGE_OK) datamunge_algorithms_ExpGolombTrace_free(out);
  return s;
}
