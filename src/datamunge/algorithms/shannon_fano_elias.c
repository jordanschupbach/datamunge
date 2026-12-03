/** @file shannon_fano_elias.c
 *  @brief Exact integer-midpoint construction and shared prefix codec delegation (shannon_fano_elias.h). */
#include <datamunge/algorithms/shannon_fano_elias.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_SFEOptions Options;
typedef datamunge_algorithms_SFECodebookRun Run;

/* Two-word unsigned value; every quantity here stays below 2^67. */
typedef struct W {
  uint64_t hi, lo;
} W;
static W w64(uint64_t v) {
  W r;
  r.hi = 0;
  r.lo = v;
  return r;
}
static W twice(W x) {
  x.hi = (x.hi << 1) | (x.lo >> 63);
  x.lo <<= 1;
  return x;
}
static int lt(W a, W b) { return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo; }
static W plus64(W x, uint64_t v) {
  x.lo += v;
  if (x.lo < v) ++x.hi;
  return x;
}
static W minus(W a, W b) {
  W r;
  r.lo = a.lo - b.lo;
  r.hi = a.hi - b.hi - (a.lo < b.lo);
  return r;
}

static size_t word_length(uint32_t f, uint64_t total) {
  W scaled = w64(f);
  const W t = w64(total);
  size_t length = 1;
  while (lt(scaled, t)) {
    scaled = twice(scaled);
    ++length;
  }
  return length;
}

datamunge_algorithms_SFEOptions datamunge_algorithms_sfe_default_options(void) {
  Options o;
  o.max_symbols = 1000000;
  o.max_bits = 10000000;
  o.max_nodes = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

static datamunge_status build(const uint32_t* f, size_t n, const Options* o, int capture, Run* out) {
  uint64_t total = 0, cumulative = 0;
  size_t positive = 0, complete_bits = 0, i, pos = 0;
  long double entropy = 0, weighted = 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, n, o->max_symbols));
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SFE: int alphabet capacity");
  for (i = 0; i < n; ++i) {
    if (f[i] > UINT64_MAX - total) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SFE: total overflow");
    total += f[i];
    if (f[i]) ++positive;
  }
  if (n && !total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SFE: all-zero model");
  if (capture) DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(0, positive, o->max_trace_entries));
  for (i = 0; i < n; ++i)
    if (f[i]) {
      const size_t length = word_length(f[i], total);
      DATAMUNGE_TRY(datamunge_algorithms_prefix_codec_admit(complete_bits, length, o->max_bits));
      complete_bits += length;
    }
  out->total = total;
  out->symbol_count = n;
  out->codebook_offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  out->codebook_bits = (unsigned char*)datamunge_alloc(complete_bits ? complete_bits : 1);
  if (capture) out->words = (datamunge_algorithms_SFEWord*)datamunge_alloc((positive ? positive : 1) * sizeof(*out->words));
  if (!out->codebook_offsets || !out->codebook_bits || (capture && !out->words))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SFE: out of memory");
  out->codebook_offsets[0] = 0;
  for (i = 0; i < n; ++i) {
    size_t length, bit;
    W denominator, remainder;
    if (!f[i]) {
      out->codebook_offsets[i + 1] = pos;
      continue;
    }
    length = word_length(f[i], total);
    denominator = twice(w64(total));
    remainder = plus64(twice(w64(cumulative)), f[i]);
    for (bit = 0; bit < length; ++bit) {
      int value;
      remainder = twice(remainder);
      value = !lt(remainder, denominator);
      if (value) remainder = minus(remainder, denominator);
      out->codebook_bits[pos + bit] = (unsigned char)value;
      ++out->emitted_bits;
    }
    if (capture) {
      datamunge_algorithms_SFEWord* w = &out->words[out->word_count++];
      w->symbol = i;
      w->frequency = f[i];
      w->cumulative = cumulative;
      w->length = length;
      w->bits = out->codebook_bits + pos;
    }
    pos += length;
    out->codebook_offsets[i + 1] = pos;
    cumulative += f[i];
  }
  for (i = 0; i < n; ++i)
    if (f[i]) {
      const long double probability = (long double)f[i] / total;
      entropy -= probability * log2l(probability);
      weighted += probability * (out->codebook_offsets[i + 1] - out->codebook_offsets[i]);
    }
  out->entropy = (double)entropy;
  out->average_bits = (double)weighted;
  return DATAMUNGE_OK;
}

static datamunge_status entry(const uint32_t* f, size_t n, const Options* o, int capture, Run* out) {
  const Options d = datamunge_algorithms_sfe_default_options();
  const datamunge_status st = build(f, n, o ? o : &d, capture, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SFECodebookRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_shannon_fano_elias_run(const uint32_t* f, size_t n, const Options* o, Run* out) {
  return entry(f, n, o, 0, out);
}

datamunge_status datamunge_algorithms_shannon_fano_elias_trace(const uint32_t* f, size_t n, const Options* o,
                                                               Run* out) {
  return entry(f, n, o, 1, out);
}

void datamunge_algorithms_SFECodebookRun_free(Run* run) {
  if (!run) return;
  datamunge_free(run->codebook_bits);
  datamunge_free(run->codebook_offsets);
  datamunge_free(run->words);
  memset(run, 0, sizeof(*run));
}

datamunge_status datamunge_algorithms_shannon_fano_elias_encode(const int* symbols, size_t symbol_count,
                                                                const uint32_t* f, size_t n, const Options* o,
                                                                int capture,
                                                                datamunge_algorithms_PrefixCodecResult* out) {
  const Options d = datamunge_algorithms_sfe_default_options();
  Run book;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (!o) o = &d;
  DATAMUNGE_TRY(entry(f, n, o, 0, &book));
  st = datamunge_algorithms_prefix_codec_encode(book.codebook_bits, book.codebook_offsets, n, symbols, symbol_count,
                                                o->max_bits, o->max_symbols, o->max_nodes, capture,
                                                o->max_trace_entries, out);
  datamunge_algorithms_SFECodebookRun_free(&book);
  return st;
}

datamunge_status datamunge_algorithms_shannon_fano_elias_decode(const unsigned char* bits, size_t bit_count,
                                                                const uint32_t* f, size_t n, size_t count,
                                                                const Options* o, int capture,
                                                                datamunge_algorithms_PrefixCodecResult* out) {
  const Options d = datamunge_algorithms_sfe_default_options();
  Run book;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (!o) o = &d;
  DATAMUNGE_TRY(entry(f, n, o, 0, &book));
  st = datamunge_algorithms_prefix_codec_decode(book.codebook_bits, book.codebook_offsets, n, bits, bit_count, count,
                                                o->max_bits, o->max_symbols, o->max_nodes, capture,
                                                o->max_trace_entries, out);
  datamunge_algorithms_SFECodebookRun_free(&book);
  return st;
}
