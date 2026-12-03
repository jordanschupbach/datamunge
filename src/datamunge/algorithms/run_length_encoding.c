/** @file run_length_encoding.c
 *  @brief Raw-byte run scanners and checked append producer. */
#include <datamunge/algorithms/run_length_encoding.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/* Largest byte count a std::string could hold in the original implementation. */
#define RLE_MAX_TEXT ((size_t)PTRDIFF_MAX - 1)
#define RLE_MAX_STEPS ((size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_RLEStep))

static datamunge_status grow(void** data, size_t* capacity, size_t size, size_t elem) {
  if (size < *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity * 2 : 8;
  void* p = datamunge_realloc(*data, cap * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *capacity = cap;
  return DATAMUNGE_OK;
}

static datamunge_status admit(const datamunge_algorithms_RLERun* r, datamunge_algorithms_RLEOptions o, int capture) {
  if (capture && (r->steps_size == RLE_MAX_STEPS || (o.max_trace_entries && r->steps_size >= o.max_trace_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: history policy");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rle_encode_run(datamunge_text text, datamunge_algorithms_RLEOptions o, int capture,
                                                     datamunge_algorithms_RLERun* out) {
  if (o.max_bytes && text.size > o.max_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: source policy");
  memset(out, 0, sizeof *out);
  out->text = (char*)datamunge_alloc(text.size + 1);
  if (!out->text) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  if (text.size) memcpy(out->text, text.data, text.size);
  out->text[text.size] = '\0';
  out->text_size = text.size;
  size_t runs_cap = 0, steps_cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  const char* s = text.data;
  for (size_t i = 0; i < text.size;) {
    if (o.max_runs && out->runs_size >= o.max_runs) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: run policy");
      goto fail;
    }
    if ((st = admit(out, o, capture)) != DATAMUNGE_OK) goto fail;
    size_t j = i, tests = 0;
    while (j < text.size) {
      if (out->comparisons == SIZE_MAX) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: comparison capacity");
        goto fail;
      }
      ++out->comparisons;
      ++tests;
      if (s[j] != s[i]) break;
      ++j;
    }
    const size_t id = out->runs_size;
    if ((st = grow((void**)&out->runs, &runs_cap, out->runs_size, sizeof *out->runs)) != DATAMUNGE_OK) goto fail;
    out->runs[out->runs_size].symbol = s[i];
    out->runs[out->runs_size].count = j - i;
    ++out->runs_size;
    if (capture) {
      if ((st = grow((void**)&out->steps, &steps_cap, out->steps_size, sizeof *out->steps)) != DATAMUNGE_OK) goto fail;
      datamunge_algorithms_RLEStep* step = &out->steps[out->steps_size++];
      step->run_index = id;
      step->begin = i;
      step->end = j;
      step->symbol = s[i];
      step->comparisons = tests;
    }
    i = j;
  }
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_RLERun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_rle_decode_run(const datamunge_algorithms_Run* runs, size_t count,
                                                     datamunge_algorithms_RLEOptions o, int capture,
                                                     datamunge_algorithms_RLERun* out) {
  if (o.max_runs && count > o.max_runs) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: input run policy");
  if (capture && o.max_trace_entries && count > o.max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: history policy");
  size_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    if (runs[i].count > SIZE_MAX - total) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: decoded count capacity");
    total += runs[i].count;
    if ((o.max_bytes && total > o.max_bytes) || total > RLE_MAX_TEXT)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: decoded byte policy");
  }
  memset(out, 0, sizeof *out);
  out->decoding = true;
  if (count) {
    out->runs = (datamunge_algorithms_Run*)datamunge_alloc(count * sizeof *runs);
    if (!out->runs) goto nomem;
    memcpy(out->runs, runs, count * sizeof *runs);
    out->runs_size = count;
  }
  out->text = (char*)datamunge_alloc(total + 1);
  if (!out->text) goto nomem;
  if (capture && count) {
    out->steps = (datamunge_algorithms_RLEStep*)datamunge_alloc(count * sizeof *out->steps);
    if (!out->steps) goto nomem;
  }
  for (size_t i = 0; i < count; ++i) {
    datamunge_status st = admit(out, o, capture);
    if (st != DATAMUNGE_OK) {
      datamunge_algorithms_RLERun_free(out);
      return st;
    }
    const size_t begin = out->text_size;
    memset(out->text + begin, (unsigned char)runs[i].symbol, runs[i].count);
    out->text_size += runs[i].count;
    out->emitted_bytes += runs[i].count;
    if (capture) {
      datamunge_algorithms_RLEStep* step = &out->steps[out->steps_size++];
      step->run_index = i;
      step->begin = begin;
      step->end = out->text_size;
      step->symbol = runs[i].symbol;
      step->comparisons = 0;
    }
  }
  out->text[out->text_size] = '\0';
  return DATAMUNGE_OK;
nomem:
  datamunge_algorithms_RLERun_free(out);
  return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
}

void datamunge_algorithms_RLERun_free(datamunge_algorithms_RLERun* run) {
  if (!run) return;
  datamunge_free(run->text);
  datamunge_free(run->runs);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_rle_example_pattern(size_t size, int alternating, size_t max_bytes, char* out) {
  if ((max_bytes && size > max_bytes) || size > RLE_MAX_TEXT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RLE: fixture policy");
  if (size) memset(out, 'A', size);
  if (alternating)
    for (size_t i = 1; i < size; i += 2) out[i] = 'B';
  return DATAMUNGE_OK;
}
