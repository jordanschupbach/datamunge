/** @file shannon_fano.c
 *  @brief Top-down partition producer and shared prefix-code adapters (shannon_fano.h). */
#include <datamunge/algorithms/detail/prefix_codec.h>
#include <datamunge/algorithms/shannon_fano.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_ShannonFanoOptions Options;
typedef datamunge_algorithms_ShannonFanoRun Run;
typedef datamunge_algorithms_ShannonFanoCode Code;
typedef datamunge_algorithms_ShannonFanoCodecRun CodecRun;

/* libstdc++ std::string::max_size(): (PTRDIFF_MAX - 1) / 2. */
#define STRING_MAX (((size_t)PTRDIFF_MAX - 1) / 2)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Shannon-Fano: out of memory"); }
static datamunge_status admit(size_t used, size_t count, size_t cap) {
  return datamunge_algorithms_prefix_codec_admit(used, count, cap);
}

datamunge_algorithms_ShannonFanoOptions datamunge_algorithms_shannon_fano_default_options(void) {
  Options o;
  o.max_bytes = 1000000;
  o.max_bits = 10000000;
  o.max_nodes = 1000000;
  o.max_split_comparisons = 20000000;
  o.max_trace_entries = 1000000;
  return o;
}

/* ---- construction ---- */

typedef struct Builder {
  const Options* o;
  int capture;
  Run* out;
  unsigned symbols[256];
  size_t freq[256];
  size_t count;
  char words[256][256]; /* by sorted address; depth is below 256 */
  size_t lengths[256];
  size_t split_cap;
} Builder;

static datamunge_status split(Builder* b, size_t lo, size_t hi) {
  size_t total = 0, accumulated = 0, best = lo + 1, best_left = 0, best_difference = SIZE_MAX, i;
  if (hi - lo <= 1) return DATAMUNGE_OK;
  for (i = lo; i < hi; ++i) total += b->freq[i];
  for (i = lo; i + 1 < hi; ++i) {
    size_t right, difference;
    DATAMUNGE_TRY(admit(b->out->split_comparisons, 1, b->o->max_split_comparisons));
    ++b->out->split_comparisons;
    accumulated += b->freq[i];
    right = total - accumulated;
    difference = accumulated >= right ? accumulated - right : right - accumulated;
    if (difference < best_difference) {
      best_difference = difference;
      best = i + 1;
      best_left = accumulated;
    }
  }
  if (b->capture) {
    datamunge_algorithms_ShannonFanoSplit* s;
    if (b->out->split_count == b->split_cap) {
      const size_t next = b->split_cap ? b->split_cap * 2 : 16;
      void* p = datamunge_realloc(b->out->splits, next * sizeof(*s));
      if (!p) return no_memory();
      b->out->splits = (datamunge_algorithms_ShannonFanoSplit*)p;
      b->split_cap = next;
    }
    s = &b->out->splits[b->out->split_count++];
    s->begin = lo;
    s->end = hi;
    s->middle = best;
    s->left = best_left;
    s->right = total - best_left;
    s->imbalance = best_difference;
  }
  for (i = lo; i < hi; ++i) {
    DATAMUNGE_TRY(admit(b->out->code_bit_appends, 1, b->o->max_bits));
    b->words[i][b->lengths[i]++] = i < best ? '0' : '1';
    ++b->out->code_bit_appends;
  }
  DATAMUNGE_TRY(split(b, lo, best));
  return split(b, best, hi);
}

static datamunge_status build(const char* text, size_t size, const Options* o, int capture, Run* out,
                              Builder* b) {
  size_t i, j, total_chars = 0;
  int c;
  long double entropy = 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(admit(0, size, o->max_bytes));
  b->o = o;
  b->capture = capture;
  b->out = out;
  b->count = 0;
  b->split_cap = 0;
  for (i = 0; i < size; ++i) ++out->frequencies[(unsigned char)text[i]];
  /* std::map<char> order (signed char), then a stable sort by descending frequency. */
  for (c = -128; c < 128; ++c) {
    const unsigned u = (unsigned char)(signed char)c;
    if (out->frequencies[u]) {
      b->symbols[b->count] = u;
      b->freq[b->count++] = out->frequencies[u];
    }
  }
  for (i = 1; i < b->count; ++i) {
    const unsigned s = b->symbols[i];
    const size_t f = b->freq[i];
    for (j = i; j > 0 && b->freq[j - 1] < f; --j) {
      b->symbols[j] = b->symbols[j - 1];
      b->freq[j] = b->freq[j - 1];
    }
    b->symbols[j] = s;
    b->freq[j] = f;
  }
  if (capture) DATAMUNGE_TRY(admit(2 * b->count, b->count ? b->count - 1 : 0, o->max_trace_entries));
  out->symbol_count = b->count;
  if (capture) out->sorted_count = b->count;
  for (i = 0; i < b->count; ++i) {
    out->symbol_order[i] = b->symbols[i];
    out->code.present[b->symbols[i]] = 1;
    b->lengths[i] = 0;
  }
  if (b->count == 1) {
    DATAMUNGE_TRY(admit(0, 1, o->max_bits));
    b->words[0][0] = '0';
    b->lengths[0] = 1;
    ++out->code_bit_appends;
  }
  DATAMUNGE_TRY(split(b, 0, b->count));
  for (i = 0; i < b->count; ++i) {
    const size_t f = b->freq[i], length = b->lengths[i];
    long double probability;
    if (length && f > SIZE_MAX / length)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Shannon-Fano: weighted length capacity");
    DATAMUNGE_TRY(admit(out->weighted_bits, f * length, 0));
    out->weighted_bits += f * length;
    probability = (long double)f / size;
    entropy -= probability * log2l(probability);
    total_chars += length;
  }
  out->entropy = (double)entropy;
  out->average_bits = size == 0 ? 0 : (double)out->weighted_bits / size;
  /* flatten the words into byte order */
  out->code.chars = (char*)datamunge_alloc(total_chars + 1);
  if (!out->code.chars) return no_memory();
  {
    size_t address[256], pos = 0, s;
    for (i = 0; i < b->count; ++i) address[b->symbols[i]] = i;
    out->code.offsets[0] = 0;
    for (s = 0; s < 256; ++s) {
      if (out->code.present[s]) {
        memcpy(out->code.chars + pos, b->words[address[s]], b->lengths[address[s]]);
        pos += b->lengths[address[s]];
      }
      out->code.offsets[s + 1] = pos;
    }
    out->code.chars[pos] = 0;
  }
  return DATAMUNGE_OK;
}

static datamunge_status build_entry(const char* text, size_t size, const Options* o, int capture, Run* out) {
  const Options d = datamunge_algorithms_shannon_fano_default_options();
  datamunge_status st;
  Builder* b = (Builder*)datamunge_alloc(sizeof(Builder));
  if (!b) {
    memset(out, 0, sizeof(*out));
    return no_memory();
  }
  st = build(text, size, o ? o : &d, capture, out, b);
  datamunge_free(b);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShannonFanoRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_shannon_fano_build_run(const char* text, size_t size, const Options* o,
                                                             Run* out) {
  return build_entry(text, size, o, 0, out);
}

datamunge_status datamunge_algorithms_shannon_fano_build_trace(const char* text, size_t size, const Options* o,
                                                               Run* out) {
  return build_entry(text, size, o, 1, out);
}

void datamunge_algorithms_ShannonFanoCode_free(Code* code) {
  if (!code) return;
  datamunge_free(code->chars);
  code->chars = NULL;
}

void datamunge_algorithms_ShannonFanoRun_free(Run* run) {
  if (!run) return;
  datamunge_algorithms_ShannonFanoCode_free(&run->code);
  datamunge_free(run->splits);
  run->splits = NULL;
  run->split_count = 0;
}

/* ---- codec ---- */

/* Validated flat codebook over the 256 byte ids. */
typedef struct Book {
  unsigned char* bits;
  size_t offsets[257];
} Book;

static datamunge_status words(const Code* c, size_t max_bits, Book* book) {
  size_t complete = 0, s, k, pos = 0;
  book->bits = NULL;
  for (s = 0; s < 256; ++s)
    if (c->present[s]) {
      const size_t len = c->offsets[s + 1] - c->offsets[s];
      DATAMUNGE_TRY(admit(complete, len, max_bits));
      complete += len;
    }
  for (s = 0; s < 256; ++s)
    if (c->present[s]) {
      const char* w = c->chars + c->offsets[s];
      const size_t len = c->offsets[s + 1] - c->offsets[s];
      if (!len) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shannon-Fano: empty active word");
      for (k = 0; k < len; ++k)
        if (w[k] != '0' && w[k] != '1') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shannon-Fano: nonbinary model");
    }
  book->bits = (unsigned char*)datamunge_alloc(complete ? complete : 1);
  if (!book->bits) return no_memory();
  book->offsets[0] = 0;
  for (s = 0; s < 256; ++s) {
    if (c->present[s]) {
      const char* w = c->chars + c->offsets[s];
      const size_t len = c->offsets[s + 1] - c->offsets[s];
      for (k = 0; k < len; ++k) book->bits[pos++] = (unsigned char)(w[k] == '1');
    }
    book->offsets[s + 1] = pos;
  }
  return DATAMUNGE_OK;
}

static datamunge_status project(datamunge_algorithms_PrefixCodecResult* r, CodecRun* out, int encoding) {
  size_t i;
  if (encoding) {
    out->bits = (char*)datamunge_alloc(r->bit_count + 1);
    if (!out->bits) return no_memory();
    for (i = 0; i < r->bit_count; ++i) out->bits[i] = r->bits[i] ? '1' : '0';
    out->bits[r->bit_count] = 0;
    out->bit_count = r->bit_count;
  } else {
    out->text = (char*)datamunge_alloc(r->symbol_count + 1);
    if (!out->text) return no_memory();
    for (i = 0; i < r->symbol_count; ++i) out->text[i] = (char)(unsigned char)r->symbols[i];
    out->text[r->symbol_count] = 0;
    out->text_size = r->symbol_count;
  }
  out->bit_visits = r->bit_visits;
  out->trie_nodes = r->nodes;
  out->words = r->spans;
  out->word_count = r->span_count;
  r->spans = NULL;
  r->span_count = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_shannon_fano_encode_run(const Code* c, const char* text, size_t size,
                                                              const Options* o, int capture, CodecRun* out) {
  const Options d = datamunge_algorithms_shannon_fano_default_options();
  datamunge_algorithms_PrefixCodecResult r;
  Book book;
  int* ids;
  size_t i;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (!o) o = &d;
  /* Source admission runs before model validation, as in the C++ argument evaluation. */
  DATAMUNGE_TRY(admit(0, size, o->max_bytes));
  ids = (int*)datamunge_alloc((size ? size : 1) * sizeof(int));
  if (!ids) return no_memory();
  for (i = 0; i < size; ++i) ids[i] = (unsigned char)text[i];
  st = words(c, o->max_bits, &book);
  if (st == DATAMUNGE_OK) {
    memset(&r, 0, sizeof r);
    st = datamunge_algorithms_prefix_codec_encode(book.bits, book.offsets, 256, ids, size, o->max_bits, o->max_bytes,
                                                  o->max_nodes, capture, o->max_trace_entries, &r);
    if (st == DATAMUNGE_OK) st = project(&r, out, 1);
    datamunge_algorithms_PrefixCodecResult_free(&r);
  }
  datamunge_free(book.bits);
  datamunge_free(ids);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShannonFanoCodecRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_shannon_fano_decode_run(const Code* c, const char* bits, size_t bit_count,
                                                              size_t count, const Options* o, int capture,
                                                              CodecRun* out) {
  const Options d = datamunge_algorithms_shannon_fano_default_options();
  datamunge_algorithms_PrefixCodecResult r;
  Book book;
  unsigned char* payload;
  size_t i;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (!o) o = &d;
  DATAMUNGE_TRY(admit(0, bit_count, o->max_bits));
  payload = (unsigned char*)datamunge_alloc(bit_count ? bit_count : 1);
  if (!payload) return no_memory();
  for (i = 0; i < bit_count; ++i) {
    if (bits[i] != '0' && bits[i] != '1') {
      datamunge_free(payload);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shannon-Fano: nonbinary payload");
    }
    payload[i] = (unsigned char)(bits[i] == '1');
  }
  st = words(c, o->max_bits, &book);
  if (st == DATAMUNGE_OK) {
    memset(&r, 0, sizeof r);
    st = datamunge_algorithms_prefix_codec_decode(book.bits, book.offsets, 256, payload, bit_count, count, o->max_bits,
                                                  o->max_bytes, o->max_nodes, capture, o->max_trace_entries, &r);
    if (st == DATAMUNGE_OK) st = project(&r, out, 0);
    datamunge_algorithms_PrefixCodecResult_free(&r);
  }
  datamunge_free(book.bits);
  datamunge_free(payload);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ShannonFanoCodecRun_free(out);
  return st;
}

void datamunge_algorithms_ShannonFanoCodecRun_free(CodecRun* run) {
  if (!run) return;
  datamunge_free(run->bits);
  datamunge_free(run->text);
  datamunge_free(run->words);
  memset(run, 0, sizeof(*run));
}

datamunge_status datamunge_algorithms_shannon_fano_average_bits(const Code* c, const char* t, size_t n, double* out) {
  const Options o = datamunge_algorithms_shannon_fano_default_options();
  datamunge_algorithms_PrefixNode* nodes = NULL;
  size_t node_count = 0, size = 0, i;
  Book book;
  datamunge_status st;
  DATAMUNGE_TRY(admit(0, n, o.max_bytes));
  DATAMUNGE_TRY(words(c, o.max_bits, &book));
  st = datamunge_algorithms_prefix_codec_tree(book.bits, book.offsets, 256, o.max_nodes, o.max_bits, &nodes,
                                              &node_count);
  datamunge_free(nodes);
  for (i = 0; st == DATAMUNGE_OK && i < n; ++i) {
    const unsigned s = (unsigned char)t[i];
    const size_t len = book.offsets[s + 1] - book.offsets[s];
    if (!len) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Shannon-Fano: absent source byte");
      break;
    }
    st = admit(size, len, o.max_bits);
    size += len;
  }
  datamunge_free(book.bits);
  if (st != DATAMUNGE_OK) return st;
  *out = n == 0 ? 0 : (double)size / n;
  return DATAMUNGE_OK;
}

const char* datamunge_algorithms_shannon_fano_example_text(void) {
  return "the quick brown fox jumps over the lazy dog. pack my box with five dozen liquor jugs.";
}

datamunge_status datamunge_algorithms_shannon_fano_frequency_text(const size_t* counts, size_t n, size_t cap,
                                                                  char** out, size_t* out_size) {
  size_t total = 0, i, pos = 0;
  char* s;
  *out = NULL;
  *out_size = 0;
  if (n > 256) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "byte-frequency fixture: at most256 ids");
  for (i = 0; i < n; ++i) {
    DATAMUNGE_TRY(admit(total, counts[i], cap));
    total += counts[i];
  }
  if (total > STRING_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "byte-frequency fixture: container capacity");
  s = (char*)datamunge_alloc(total + 1);
  if (!s) return no_memory();
  for (i = 0; i < n; ++i) {
    memset(s + pos, (int)(unsigned char)i, counts[i]);
    pos += counts[i];
  }
  s[total] = 0;
  *out = s;
  *out_size = total;
  return DATAMUNGE_OK;
}
