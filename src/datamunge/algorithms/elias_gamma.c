/** @file elias_gamma.c
 *  @brief Checked uint64 gamma emission, strict complete parsing and span capture (see elias_gamma.h). */
#include <datamunge/algorithms/elias_gamma.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_GammaWork gw;
typedef datamunge_algorithms_GammaTrace gt;

/** @brief Checked sum. */
static datamunge_status g_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gamma count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked product. */
static datamunge_status g_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gamma count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Binary width of a positive value. */
static size_t g_width(uint64_t n) {
  size_t w = 0;
  while (n) {
    ++w;
    n >>= 1;
  }
  return w;
}

datamunge_status datamunge_algorithms_elias_gamma_code_length(uint64_t n, size_t* out) {
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma coding requires positive integers");
  *out = 2 * g_width(n) - 1;
  return DATAMUNGE_OK;
}

/** @brief Encoding plan. */
typedef struct g_plan {
  size_t bits;
  uint64_t maximum;
  size_t width;
} g_plan;

/** @brief Validates values and computes geometry. */
static datamunge_status g_make_plan(const uint64_t* v, size_t count, g_plan* p) {
  memset(p, 0, sizeof *p);
  for (size_t i = 0; i < count; ++i) {
    size_t length = 0;
    DATAMUNGE_TRY(datamunge_algorithms_elias_gamma_code_length(v[i], &length));
    DATAMUNGE_TRY(g_add(p->bits, length, &p->bits));
    if (v[i] > p->maximum) {
      p->maximum = v[i];
      p->width = (length + 1) / 2;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Output-string geometry (std::string::max_size). */
static datamunge_status g_string_geometry(size_t bits) {
  if (bits > (size_t)PTRDIFF_MAX - 1)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gamma bit string exceeds container limits");
  return DATAMUNGE_OK;
}

/** @brief Alphabet check. */
static datamunge_status g_validate(datamunge_text bits) {
  for (size_t i = 0; i < bits.size; ++i)
    if (bits.data[i] != '0' && bits.data[i] != '1')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gamma bit string must contain only zero and one");
  return DATAMUNGE_OK;
}

/** @brief Reserves retained entries. */
static datamunge_status g_capture(gt* t, size_t count, size_t cap) {
  size_t total = 0;
  DATAMUNGE_TRY(g_add(t->captured_entries, count, &total));
  if (cap && total > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gamma capture limit exceeded");
  t->captured_entries = total;
  return DATAMUNGE_OK;
}

/** @brief Counts one word. */
static datamunge_status g_record(gw* w, size_t prefix, size_t payload) {
  size_t both = 0;
  DATAMUNGE_TRY(g_add(w->values, 1, &w->values));
  DATAMUNGE_TRY(g_add(w->zero_prefix_bits, prefix, &w->zero_prefix_bits));
  DATAMUNGE_TRY(g_add(w->payload_bits, payload, &w->payload_bits));
  DATAMUNGE_TRY(g_add(prefix, payload, &both));
  return g_add(w->bit_visits, both, &w->bit_visits);
}

/** @brief Emits into a preallocated buffer of p->bits+1 bytes. */
static datamunge_status g_emit(const uint64_t* v, size_t count, char* out, gw* w, datamunge_algorithms_GammaWord* words) {
  size_t pos = 0;
  for (size_t i = 0; i < count; ++i) {
    const uint64_t n = v[i];
    const size_t width = g_width(n), prefix = width ? width - 1 : 0, begin = pos; /* n > 0 */
    for (size_t z = 0; z < prefix; ++z) out[pos++] = '0';
    const size_t payload_begin = pos;
    for (size_t b = width; b > 0; --b) out[pos++] = (n >> (b - 1)) & 1 ? '1' : '0';
    if (words) {
      words[i].value = n;
      words[i].begin = begin;
      words[i].payload_begin = payload_begin;
      words[i].end = pos;
    }
    DATAMUNGE_TRY(g_record(w, prefix, width));
  }
  out[pos] = '\0';
  return DATAMUNGE_OK;
}

/** @brief Growable value/word output of the parser. */
typedef struct g_parsed {
  uint64_t* values;
  size_t count, cap;
  datamunge_algorithms_GammaWord* words;
} g_parsed;

/** @brief Strict parser. */
static datamunge_status g_parse(datamunge_text bits, gt* t, size_t cap, g_parsed* out, gw* w) {
  size_t i = 0;
  while (i < bits.size) {
    const size_t begin = i;
    size_t zeros = 0;
    while (i < bits.size && bits.data[i] == '0') {
      ++i;
      if (++zeros > 63) return datamunge_error(DATAMUNGE_OVERFLOW, "gamma prefix requires more than 64 value bits");
    }
    if (i == bits.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated gamma zero prefix");
    const size_t payload_begin = i++;
    if (zeros > bits.size - i) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "truncated gamma binary payload");
    uint64_t value = 1;
    for (size_t b = 0; b < zeros; ++b) value = (value << 1) | (uint64_t)(bits.data[i++] == '1');
    if (t) DATAMUNGE_TRY(g_capture(t, 2, cap));
    if (out->count == out->cap) {
      const size_t nc = out->cap ? 2 * out->cap : 16;
      uint64_t* nv = datamunge_realloc(out->values, nc * sizeof *nv);
      if (!nv) return DATAMUNGE_NO_MEMORY;
      out->values = nv;
      if (t) {
        datamunge_algorithms_GammaWord* nw = datamunge_realloc(out->words, nc * sizeof *nw);
        if (!nw) return DATAMUNGE_NO_MEMORY;
        out->words = nw;
      }
      out->cap = nc;
    }
    out->values[out->count] = value;
    if (t) {
      datamunge_algorithms_GammaWord* x = &out->words[out->count];
      x->value = value;
      x->begin = begin;
      x->payload_begin = payload_begin;
      x->end = i;
    }
    ++out->count;
    DATAMUNGE_TRY(g_record(w, zeros, zeros + 1));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_elias_gamma_size_summary(const uint64_t* v, size_t count,
                                                               datamunge_algorithms_GammaSizeSummary* out) {
  g_plan p;
  size_t fixed = 0;
  DATAMUNGE_TRY(g_make_plan(v, count, &p));
  DATAMUNGE_TRY(g_mul(count, p.width, &fixed));
  out->values = count;
  out->maximum = p.maximum;
  out->gamma_bits = p.bits;
  out->fixed_width = p.width;
  out->fixed_bits = fixed;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_elias_gamma_encode(const uint64_t* v, size_t count, char** bits, size_t* bit_count, gw* work) {
  *bits = NULL;
  *bit_count = 0;
  g_plan p;
  DATAMUNGE_TRY(g_make_plan(v, count, &p));
  DATAMUNGE_TRY(g_string_geometry(p.bits));
  char* out = datamunge_alloc(p.bits + 1);
  if (!out) return DATAMUNGE_NO_MEMORY;
  gw w;
  memset(&w, 0, sizeof w);
  const datamunge_status s = g_emit(v, count, out, &w, NULL);
  if (s != DATAMUNGE_OK) {
    datamunge_free(out);
    return s;
  }
  *bits = out;
  *bit_count = p.bits;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_elias_gamma_decode(datamunge_text bits, uint64_t** values, size_t* count, gw* work) {
  *values = NULL;
  *count = 0;
  DATAMUNGE_TRY(g_validate(bits));
  g_parsed p;
  memset(&p, 0, sizeof p);
  gw w;
  memset(&w, 0, sizeof w);
  const datamunge_status s = g_parse(bits, NULL, 0, &p, &w);
  if (s != DATAMUNGE_OK) {
    datamunge_free(p.values);
    return s;
  }
  *values = p.values;
  *count = p.count;
  if (work) *work = w;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GammaTrace_free(gt* t) {
  if (!t) return;
  datamunge_free(t->values);
  datamunge_free(t->bits);
  datamunge_free(t->words);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_elias_gamma_encode_trace(const uint64_t* v, size_t count, size_t max_entries, gt* out) {
  memset(out, 0, sizeof *out);
  g_plan p;
  size_t twice = 0, entries = 0;
  DATAMUNGE_TRY(g_make_plan(v, count, &p));
  DATAMUNGE_TRY(g_string_geometry(p.bits));
  if (count > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_GammaWord))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gamma word history exceeds container limits");
  DATAMUNGE_TRY(g_mul(count, 2, &twice));
  DATAMUNGE_TRY(g_add(p.bits, twice, &entries));
  DATAMUNGE_TRY(g_capture(out, entries, max_entries));
  out->encoding = true;
  out->values = datamunge_alloc((count ? count : 1) * sizeof(uint64_t));
  out->words = datamunge_alloc((count ? count : 1) * sizeof(datamunge_algorithms_GammaWord));
  out->bits = datamunge_alloc(p.bits + 1);
  datamunge_status s = DATAMUNGE_NO_MEMORY;
  if (out->values && out->words && out->bits) {
    if (count) memcpy(out->values, v, count * sizeof(uint64_t));
    out->value_count = count;
    s = g_emit(out->values, count, out->bits, &out->work, out->words);
  }
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GammaTrace_free(out);
    return s;
  }
  out->word_count = count;
  out->bit_count = p.bits;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_elias_gamma_decode_trace(datamunge_text bits, size_t max_entries, gt* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(g_validate(bits));
  DATAMUNGE_TRY(g_capture(out, bits.size, max_entries));
  out->bits = datamunge_alloc(bits.size + 1);
  if (!out->bits) {
    datamunge_algorithms_GammaTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  if (bits.size) memcpy(out->bits, bits.data, bits.size);
  out->bits[bits.size] = '\0';
  out->bit_count = bits.size;
  g_parsed p;
  memset(&p, 0, sizeof p);
  const datamunge_status s = g_parse(bits, out, max_entries, &p, &out->work);
  out->values = p.values;
  out->words = p.words;
  out->value_count = out->word_count = p.count;
  if (s != DATAMUNGE_OK) datamunge_algorithms_GammaTrace_free(out);
  return s;
}
