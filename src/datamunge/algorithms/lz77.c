/* Checked greedy LZ77 byte encoder and validated overlap-capable decoder with capture. */
#include <datamunge/algorithms/lz77.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status increase(size_t* value, size_t extra) {
  if (extra > SIZE_MAX - *value)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZ77: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *value += extra;
  return DATAMUNGE_OK;
}

static datamunge_status admit(datamunge_algorithms_LZ77EncodeTrace* trace, size_t amount, size_t quota) {
  if (!trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(increase(&trace->captured_entries, amount));
  if (quota && trace->captured_entries > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZ77: encoder trace quota");
  return DATAMUNGE_OK;
}

typedef struct caps {
  size_t tokens, comparisons, candidates, emissions;
} caps;

static datamunge_status encode(const char* data, size_t n, int window, int max_match,
                               datamunge_algorithms_LZ77EncodeTrace* trace, size_t quota,
                               datamunge_algorithms_LZ77EncodeAnalysis* out) {
  if (window < 0 || max_match < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LZ77: negative window or match cap");
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZ77: input exceeds native int token geometry");
  caps c = {0, 0, 0, 0};
  if (trace) {
    DATAMUNGE_TRY(admit(trace, n, quota));
    trace->input = (char*)datamunge_alloc(n + 1);
    if (!trace->input) return no_memory();
    if (n) memcpy(trace->input, data, n);
    trace->input[n] = '\0';
    trace->input_size = n;
  }
  size_t i = 0;
  while (i < n) {
    const size_t start = i > (size_t)window ? i - (size_t)window : 0;
    size_t best_len = 0, best_off = 0;
    for (size_t j = start; j < i; ++j) {
      DATAMUNGE_TRY(increase(&out->work.candidates, 1));
      size_t len = 0;
      while (len < (size_t)max_match && len < n - i) {
        const unsigned char a = (unsigned char)data[j + len], b = (unsigned char)data[i + len];
        const bool equal = a == b;
        DATAMUNGE_TRY(increase(&out->work.comparisons, 1));
        if (trace) {
          DATAMUNGE_TRY(admit(trace, 1, quota));
          DATAMUNGE_TRY(reserve((void**)&trace->comparisons, &c.comparisons, trace->comparison_count + 1,
                                sizeof *trace->comparisons));
          datamunge_algorithms_LZ77Comparison r = {i, j, len, a, b, equal};
          trace->comparisons[trace->comparison_count++] = r;
        }
        if (!equal) break;
        ++len;
      }
      const bool record = len > best_len;
      if (record) {
        best_len = len;
        best_off = i - j;
        DATAMUNGE_TRY(increase(&out->work.best_updates, 1));
      }
      if (trace) {
        DATAMUNGE_TRY(admit(trace, 1, quota));
        DATAMUNGE_TRY(reserve((void**)&trace->candidates, &c.candidates, trace->candidate_count + 1,
                              sizeof *trace->candidates));
        datamunge_algorithms_LZ77Candidate r = {i, j, len, record};
        trace->candidates[trace->candidate_count++] = r;
      }
    }
    const bool literal = best_len < n - i;
    const size_t next = i + best_len + (literal ? 1 : 0);
    DATAMUNGE_TRY(reserve((void**)&out->tokens, &c.tokens, out->token_count + 1, sizeof *out->tokens));
    datamunge_algorithms_LZ77Token t = {(int)best_off, (int)best_len, literal ? data[i + best_len] : '\0', literal};
    out->tokens[out->token_count++] = t;
    DATAMUNGE_TRY(increase(&out->work.emissions, 1));
    if (trace) {
      DATAMUNGE_TRY(admit(trace, 1, quota));
      DATAMUNGE_TRY(reserve((void**)&trace->emissions, &c.emissions, trace->emission_count + 1,
                            sizeof *trace->emissions));
      datamunge_algorithms_LZ77Emission r = {i, next, out->token_count - 1};
      trace->emissions[trace->emission_count++] = r;
    }
    i = next;
  }
  return DATAMUNGE_OK;
}

static datamunge_status decoded_size(const datamunge_algorithms_LZ77Token* tokens, size_t count, size_t cap,
                                     size_t* out) {
  size_t size = 0;
  for (size_t k = 0; k < count; ++k) {
    const datamunge_algorithms_LZ77Token* t = &tokens[k];
    if (t->offset < 0 || t->length < 0 || (!t->length && (t->offset || !t->literal)) ||
        (t->length && (t->offset == 0 || (size_t)t->offset > size)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LZ77: invalid complete token stream");
    DATAMUNGE_TRY(increase(&size, (size_t)t->length));
    DATAMUNGE_TRY(increase(&size, t->literal ? 1 : 0));
    if (size > (size_t)PTRDIFF_MAX - 1 || (cap && size > cap))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZ77: complete decoded output limit");
  }
  *out = size;
  return DATAMUNGE_OK;
}

static datamunge_status decode(const datamunge_algorithms_LZ77Token* tokens, size_t count, size_t cap,
                               datamunge_algorithms_LZ77DecodeTrace* trace, size_t quota,
                               datamunge_algorithms_LZ77DecodeAnalysis* out) {
  size_t size = 0;
  DATAMUNGE_TRY(decoded_size(tokens, count, cap, &size));
  if (trace) {
    size_t entries = count;
    DATAMUNGE_TRY(increase(&entries, size));
    if (quota && entries > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZ77: complete decoder trace quota");
    trace->captured_entries = entries;
    if (count > SIZE_MAX / sizeof *tokens || size > SIZE_MAX / sizeof *trace->bytes) return no_memory();
    trace->input = (datamunge_algorithms_LZ77Token*)datamunge_alloc(count * sizeof *tokens);
    trace->bytes = (datamunge_algorithms_LZ77Byte*)datamunge_alloc(size * sizeof *trace->bytes);
    if (!trace->input || !trace->bytes) return no_memory();
    if (count) memcpy(trace->input, tokens, count * sizeof *tokens);
    trace->input_count = count;
  }
  out->data = (char*)datamunge_alloc(size + 1);
  if (!out->data) return no_memory();
  char* d = out->data;
  for (size_t token = 0; token < count; ++token) {
    const datamunge_algorithms_LZ77Token* t = &tokens[token];
    ++out->tokens;
    const size_t initial = out->size;
    if (t->length) {
      const size_t start = initial - (size_t)t->offset;
      for (int k = 0; k < t->length; ++k) {
        const size_t source = start + (size_t)k;
        const unsigned value = (unsigned char)d[source];
        const size_t position = out->size;
        d[out->size++] = (char)value;
        ++out->copied;
        out->overlapping_reads += source >= initial;
        if (trace) {
          datamunge_algorithms_LZ77Byte b = {token, position, source, value};
          trace->bytes[trace->byte_count++] = b;
        }
      }
    }
    if (t->literal) {
      const size_t position = out->size;
      d[out->size++] = t->next;
      ++out->literals;
      if (trace) {
        datamunge_algorithms_LZ77Byte b = {token, position, SIZE_MAX, (unsigned char)t->next};
        trace->bytes[trace->byte_count++] = b;
      }
    }
  }
  d[out->size] = '\0';
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LZ77EncodeAnalysis_free(datamunge_algorithms_LZ77EncodeAnalysis* p) {
  if (!p) return;
  datamunge_free(p->tokens);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZ77EncodeTrace_free(datamunge_algorithms_LZ77EncodeTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->comparisons);
  datamunge_free(p->candidates);
  datamunge_free(p->emissions);
  datamunge_algorithms_LZ77EncodeAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZ77DecodeAnalysis_free(datamunge_algorithms_LZ77DecodeAnalysis* p) {
  if (!p) return;
  datamunge_free(p->data);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZ77DecodeTrace_free(datamunge_algorithms_LZ77DecodeTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->bytes);
  datamunge_algorithms_LZ77DecodeAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_lz77_encode_analyze(const char* data, size_t n, int window, int max_match,
                                                          datamunge_algorithms_LZ77EncodeAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = encode(data, n, window, max_match, NULL, 0, out);
  if (st) datamunge_algorithms_LZ77EncodeAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lz77_encode_trace(const char* data, size_t n, int window, int max_match,
                                                        size_t max_entries, datamunge_algorithms_LZ77EncodeTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = encode(data, n, window, max_match, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LZ77EncodeTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lz77_decode_analyze(const datamunge_algorithms_LZ77Token* tokens, size_t count,
                                                          size_t max_output_bytes,
                                                          datamunge_algorithms_LZ77DecodeAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = decode(tokens, count, max_output_bytes, NULL, 0, out);
  if (st) datamunge_algorithms_LZ77DecodeAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lz77_decode_trace(const datamunge_algorithms_LZ77Token* tokens, size_t count,
                                                        size_t max_output_bytes, size_t max_entries,
                                                        datamunge_algorithms_LZ77DecodeTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = decode(tokens, count, max_output_bytes, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LZ77DecodeTrace_free(out);
  return st;
}

const char* datamunge_algorithms_lz77_demo_text(void) {
  return "the quick brown fox jumps over the lazy dog. the quick brown fox jumps over the lazy "
         "dog.";
}
