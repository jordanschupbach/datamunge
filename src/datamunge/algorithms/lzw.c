/* Shared checked LZW producers with streaming/learning capture. The encoder dictionary is a
   (prefix code, byte) -> code map, equivalent to the string dictionary because every pending
   prefix is itself a dictionary word. The decoder stores each word as a range of the output. */
#include <datamunge/algorithms/lzw.h>
#include <datamunge/base/alloc.h>

#include "../base/u64map.h"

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

static datamunge_status increase(size_t* count, size_t extra) {
  if (extra > SIZE_MAX - *count)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZW: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *count += extra;
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t* count, size_t extra, size_t quota) {
  DATAMUNGE_TRY(increase(count, extra));
  if (quota && *count > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZW: capture quota");
  return DATAMUNGE_OK;
}

static char* dup_bytes(const char* s, size_t n) {
  char* p = (char*)datamunge_alloc(n + 1);
  if (!p) return NULL;
  if (n) memcpy(p, s, n);
  p[n] = '\0';
  return p;
}

typedef struct encoder {
  datamunge_u64map dict; /* (prefix code << 8 | byte) -> code, learned entries only */
  char* w;               /* pending prefix bytes */
  size_t w_size, w_cap;
  int w_code;
  size_t code_cap, step_cap;
} encoder;

static datamunge_status push_encode_step(datamunge_algorithms_LZWEncodeTrace* trace, encoder* e, size_t position,
                                         unsigned byte, bool flush, const char* candidate, size_t candidate_size,
                                         bool known, int emitted, int learned) {
  DATAMUNGE_TRY(reserve((void**)&trace->steps, &e->step_cap, trace->step_count + 1, sizeof *trace->steps));
  datamunge_algorithms_LZWEncodeStep s;
  memset(&s, 0, sizeof s);
  s.input_index = position;
  s.byte = byte;
  s.flush = flush;
  s.prefix = dup_bytes(e->w, e->w_size);
  s.prefix_size = e->w_size;
  s.candidate = dup_bytes(candidate, candidate_size);
  s.candidate_size = candidate_size;
  s.known = known;
  s.emitted_code = emitted;
  s.learned_code = learned;
  if (!s.prefix || !s.candidate) {
    datamunge_free(s.prefix);
    datamunge_free(s.candidate);
    return no_memory();
  }
  trace->steps[trace->step_count++] = s;
  return DATAMUNGE_OK;
}

static datamunge_status encode_run(const char* data, size_t n, datamunge_algorithms_LZWEncodeTrace* trace, size_t quota,
                                   encoder* e, datamunge_algorithms_LZWEncodeAnalysis* out) {
  if (trace) {
    DATAMUNGE_TRY(admit(&trace->captured_entries, n, quota));
    trace->input = dup_bytes(data, n);
    if (!trace->input) return no_memory();
    trace->input_size = n;
  }
  size_t next_code = 256;
  out->work.dictionary_bytes = 256;
  e->w_code = -1;
  for (size_t position = 0; position < n; ++position) {
    const char c = data[position];
    const unsigned char uc = (unsigned char)c;
    /* candidate = w + c, built in place at the end of the w buffer */
    DATAMUNGE_TRY(reserve((void**)&e->w, &e->w_cap, e->w_size + 1, 1));
    e->w[e->w_size] = c;
    const size_t candidate_size = e->w_size + 1;
    DATAMUNGE_TRY(increase(&out->work.input_bytes, 1));
    DATAMUNGE_TRY(increase(&out->work.lookups, 1));
    DATAMUNGE_TRY(increase(&out->work.candidate_bytes, candidate_size));
    int candidate_code = -1;
    if (e->w_size == 0) candidate_code = uc;
    else {
      size_t found = 0;
      if (datamunge_u64map_find(&e->dict, ((uint64_t)(unsigned)e->w_code << 8) | uc, &found))
        candidate_code = (int)found;
    }
    const bool known = candidate_code >= 0;
    int emitted = -1, learned = -1;
    if (!known) {
      if (next_code > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZW: integer dictionary code exhausted");
      emitted = e->w_code;
      learned = (int)next_code++;
      DATAMUNGE_TRY(reserve((void**)&out->codes, &e->code_cap, out->code_count + 1, sizeof *out->codes));
      out->codes[out->code_count++] = emitted;
      DATAMUNGE_TRY(increase(&out->work.emissions, 1));
      size_t existing = 0;
      int inserted = 0;
      DATAMUNGE_TRY(datamunge_u64map_emplace(&e->dict, ((uint64_t)(unsigned)e->w_code << 8) | uc, (size_t)learned,
                                             &existing, &inserted));
      DATAMUNGE_TRY(increase(&out->work.insertions, 1));
      DATAMUNGE_TRY(increase(&out->work.dictionary_bytes, candidate_size));
    }
    if (trace) {
      DATAMUNGE_TRY(admit(&trace->captured_entries, 1, quota));
      DATAMUNGE_TRY(admit(&trace->captured_entries, e->w_size, quota));
      DATAMUNGE_TRY(admit(&trace->captured_entries, candidate_size, quota));
      DATAMUNGE_TRY(push_encode_step(trace, e, position, uc, false, e->w, candidate_size, known, emitted, learned));
    }
    if (known) {
      e->w_size = candidate_size;
      e->w_code = candidate_code;
    } else {
      e->w[0] = c;
      e->w_size = 1;
      e->w_code = uc;
    }
  }
  if (e->w_size) {
    const int emitted = e->w_code;
    DATAMUNGE_TRY(increase(&out->work.lookups, 1));
    DATAMUNGE_TRY(increase(&out->work.emissions, 1));
    DATAMUNGE_TRY(reserve((void**)&out->codes, &e->code_cap, out->code_count + 1, sizeof *out->codes));
    out->codes[out->code_count++] = emitted;
    if (trace) {
      DATAMUNGE_TRY(admit(&trace->captured_entries, 1, quota));
      DATAMUNGE_TRY(admit(&trace->captured_entries, e->w_size, quota));
      DATAMUNGE_TRY(push_encode_step(trace, e, n, 0, true, "", 0, false, emitted, -1));
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status encode(const char* data, size_t n, datamunge_algorithms_LZWEncodeTrace* trace, size_t quota,
                               datamunge_algorithms_LZWEncodeAnalysis* out) {
  encoder e;
  memset(&e, 0, sizeof e);
  datamunge_u64map_init(&e.dict);
  datamunge_status st = encode_run(data, n, trace, quota, &e, out);
  datamunge_u64map_free(&e.dict);
  datamunge_free(e.w);
  return st;
}

static datamunge_status validate(const int* codes, size_t count) {
  if (!count) return DATAMUNGE_OK;
  if (count > (size_t)INT_MAX - 254) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZW: integer dictionary geometry");
  if (codes[0] < 0 || codes[0] > 255) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LZW: first code is not a seed byte");
  for (size_t k = 1; k < count; ++k)
    if (codes[k] < 0 || (size_t)codes[k] > 255 + k)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LZW: unavailable future dictionary code");
  return DATAMUNGE_OK;
}

typedef struct word {
  size_t begin, size; /* range in the output */
} word;

static datamunge_status decode_run(const int* codes, size_t count, size_t output_cap,
                                   datamunge_algorithms_LZWDecodeTrace* trace, size_t quota, word* dict,
                                   datamunge_algorithms_LZWDecodeAnalysis* out) {
  size_t data_cap = 0, step_cap = 0, dict_size = 0;
  out->data = (char*)datamunge_alloc(1);
  if (!out->data) return no_memory();
  data_cap = 1;
  out->data[0] = '\0';
  if (!count) {
    out->work.dictionary_bytes = 0;
    return DATAMUNGE_OK;
  }
  dict_size = 256; /* seed words are implicit */
  out->work.dictionary_bytes = 256;
  word w = {0, 0};
  for (size_t k = 0; k < count; ++k) {
    const int code = codes[k];
    const bool special = (size_t)code == dict_size;
    size_t entry_size;
    if (special) entry_size = w.size + 1;
    else if (code < 256) entry_size = 1;
    else entry_size = dict[code - 256].size;
    const size_t learned_size = k ? w.size + 1 : 0;
    const int learned_code = k ? (int)dict_size : -1;
    const size_t begin = out->size;
    size_t end = begin;
    DATAMUNGE_TRY(increase(&end, entry_size));
    if (end > (size_t)PTRDIFF_MAX - 1 || (output_cap && end > output_cap))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LZW: decoded output cap");
    /* Append the entry to the output; its bytes come from earlier output (or the seed byte). */
    DATAMUNGE_TRY(reserve((void**)&out->data, &data_cap, end + 1, 1));
    char* d = out->data;
    if (special) {
      memcpy(d + begin, d + w.begin, w.size);
      d[begin + w.size] = d[w.begin];
    } else if (code < 256) d[begin] = (char)code;
    else memcpy(d + begin, d + dict[code - 256].begin, entry_size);
    d[end] = '\0';
    /* The learned word is the previous word followed by this entry's first byte, which is
       contiguous in the output: [w.begin, w.begin + w.size + 1). */
    if (trace) {
      DATAMUNGE_TRY(admit(&trace->captured_entries, 1, quota));
      DATAMUNGE_TRY(admit(&trace->captured_entries, entry_size, quota));
      DATAMUNGE_TRY(admit(&trace->captured_entries, learned_size, quota));
      DATAMUNGE_TRY(reserve((void**)&trace->steps, &step_cap, trace->step_count + 1, sizeof *trace->steps));
      datamunge_algorithms_LZWDecodeStep s;
      memset(&s, 0, sizeof s);
      s.input_index = k;
      s.code = code;
      s.special = special;
      s.entry = dup_bytes(d + begin, entry_size);
      s.entry_size = entry_size;
      s.learned_code = learned_code;
      s.learned_entry = dup_bytes(d + w.begin, learned_size);
      s.learned_entry_size = learned_size;
      s.output_begin = begin;
      s.output_end = end;
      if (!s.entry || !s.learned_entry) {
        datamunge_free(s.entry);
        datamunge_free(s.learned_entry);
        return no_memory();
      }
      trace->steps[trace->step_count++] = s;
    }
    out->size = end;
    DATAMUNGE_TRY(increase(&out->work.codes, 1));
    DATAMUNGE_TRY(increase(&out->work.emitted_bytes, entry_size));
    out->work.special_cases += special;
    if (k) {
      DATAMUNGE_TRY(increase(&out->work.dictionary_bytes, learned_size));
      DATAMUNGE_TRY(increase(&out->work.insertions, 1));
      word learned = {w.begin, learned_size};
      dict[dict_size++ - 256] = learned;
    }
    w.begin = begin;
    w.size = entry_size;
  }
  return DATAMUNGE_OK;
}

static datamunge_status decode(const int* codes, size_t count, size_t output_cap,
                               datamunge_algorithms_LZWDecodeTrace* trace, size_t quota,
                               datamunge_algorithms_LZWDecodeAnalysis* out) {
  DATAMUNGE_TRY(validate(codes, count));
  if (trace) {
    DATAMUNGE_TRY(admit(&trace->captured_entries, count, quota));
    trace->input = (int*)datamunge_alloc(count * sizeof(int));
    if (!trace->input) return no_memory();
    if (count) memcpy(trace->input, codes, count * sizeof(int));
    trace->input_count = count;
  }
  word* dict = (word*)datamunge_alloc((count ? count : 1) * sizeof(word));
  if (!dict) return no_memory();
  datamunge_status st = decode_run(codes, count, output_cap, trace, quota, dict, out);
  datamunge_free(dict);
  return st;
}

void datamunge_algorithms_LZWEncodeAnalysis_free(datamunge_algorithms_LZWEncodeAnalysis* p) {
  if (!p) return;
  datamunge_free(p->codes);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZWEncodeTrace_free(datamunge_algorithms_LZWEncodeTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  for (size_t i = 0; i < p->step_count; ++i) {
    datamunge_free(p->steps[i].prefix);
    datamunge_free(p->steps[i].candidate);
  }
  datamunge_free(p->steps);
  datamunge_algorithms_LZWEncodeAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZWDecodeAnalysis_free(datamunge_algorithms_LZWDecodeAnalysis* p) {
  if (!p) return;
  datamunge_free(p->data);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LZWDecodeTrace_free(datamunge_algorithms_LZWDecodeTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  for (size_t i = 0; i < p->step_count; ++i) {
    datamunge_free(p->steps[i].entry);
    datamunge_free(p->steps[i].learned_entry);
  }
  datamunge_free(p->steps);
  datamunge_algorithms_LZWDecodeAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_lzw_encode_analyze(const char* data, size_t n,
                                                         datamunge_algorithms_LZWEncodeAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = encode(data, n, NULL, 0, out);
  if (st) datamunge_algorithms_LZWEncodeAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lzw_encode_trace(const char* data, size_t n, size_t max_entries,
                                                       datamunge_algorithms_LZWEncodeTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = encode(data, n, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LZWEncodeTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lzw_decode_analyze(const int* codes, size_t count, size_t max_output_bytes,
                                                         datamunge_algorithms_LZWDecodeAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = decode(codes, count, max_output_bytes, NULL, 0, out);
  if (st) datamunge_algorithms_LZWDecodeAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lzw_decode_trace(const int* codes, size_t count, size_t max_output_bytes,
                                                       size_t max_entries, datamunge_algorithms_LZWDecodeTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = decode(codes, count, max_output_bytes, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LZWDecodeTrace_free(out);
  return st;
}

const char* datamunge_algorithms_lzw_classic_text(void) { return "TOBEORNOTTOBEORTOBEORNOT"; }
