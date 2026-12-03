/* One checked strict minimal-tail LIS producer with comparison/update/link capture. */
#include <datamunge/algorithms/lis.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 8;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status add(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LIS count overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

static unsigned bit_width(size_t n) {
  unsigned w = 0;
  while (n) {
    ++w;
    n >>= 1;
  }
  return w;
}

static datamunge_status geometry(size_t n) {
  if (n == SIZE_MAX || n > (size_t)PTRDIFF_MAX / sizeof(size_t) || (n && bit_width(n) > SIZE_MAX / n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LIS complete vector/work geometry");
  return DATAMUNGE_OK;
}

static datamunge_status admit(datamunge_algorithms_LISTrace* trace, size_t amount, size_t cap) {
  if (!trace) return DATAMUNGE_OK;
  if (cap && (trace->captured_entries > cap || amount > cap - trace->captured_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LIS actual capture quota");
  return add(&trace->captured_entries, amount);
}

static size_t* dup_sizes(const size_t* p, size_t n) {
  size_t* q = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (q && n) memcpy(q, p, n * sizeof(size_t));
  return q;
}

void datamunge_algorithms_LISAnalysis_free(datamunge_algorithms_LISAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->sequence);
  datamunge_free(analysis->indices);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_LISTrace_free(datamunge_algorithms_LISTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->predecessor);
  datamunge_free(trace->final_tails);
  datamunge_free(trace->probes);
  for (size_t i = 0; i < trace->insertion_count; ++i) {
    datamunge_free(trace->insertions[i].before);
    datamunge_free(trace->insertions[i].after);
  }
  datamunge_free(trace->insertions);
  datamunge_algorithms_LISAnalysis_free(&trace->analysis);
  memset(trace, 0, sizeof *trace);
}

/* Runs the producer; on failure the caller frees out (and trace). tails/prev are owned here
   unless moved into the trace. */
static datamunge_status run(const int* input, size_t n, datamunge_algorithms_LISTrace* trace, size_t cap,
                            datamunge_algorithms_LISAnalysis* out) {
  datamunge_status st = DATAMUNGE_OK;
  size_t *tails = NULL, *prev = NULL, ntails = 0, tails_cap = 0;
  size_t probe_cap = 0, ins_cap = 0;
  prev = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!prev) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) prev[i] = SIZE_MAX;
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = ntails;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      const bool less = input[tails[mid]] < input[i];
      if ((st = add(&out->work.comparisons, 1))) goto fail;
      if (trace) {
        if ((st = admit(trace, 1, cap))) goto fail;
        if ((st = reserve((void**)&trace->probes, &probe_cap, trace->probe_count + 1, sizeof *trace->probes)))
          goto fail;
        datamunge_algorithms_LISProbe p = {i, lo, hi, mid, tails[mid], input[tails[mid]], less};
        trace->probes[trace->probe_count++] = p;
      }
      if (less) lo = mid + 1;
      else hi = mid;
    }
    if (lo) prev[i] = tails[lo - 1];
    const bool append = lo == ntails;
    datamunge_algorithms_LISInsertion record;
    memset(&record, 0, sizeof record);
    if (trace) {
      size_t records = 1;
      if ((st = add(&records, ntails))) goto fail;
      if ((st = add(&records, ntails + append))) goto fail;
      if ((st = admit(trace, records, cap))) goto fail;
      if ((st = reserve((void**)&trace->insertions, &ins_cap, trace->insertion_count + 1,
                        sizeof *trace->insertions)))
        goto fail;
      record.input_index = i;
      record.length_class = lo;
      record.predecessor = prev[i];
      record.before = dup_sizes(tails, ntails);
      record.before_count = ntails;
      if (!record.before) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        goto fail;
      }
    }
    if (append) {
      if ((st = reserve((void**)&tails, &tails_cap, ntails + 1, sizeof *tails))) {
        datamunge_free(record.before);
        goto fail;
      }
      tails[ntails++] = i;
      if ((st = add(&out->work.appends, 1))) {
        datamunge_free(record.before);
        goto fail;
      }
    } else {
      tails[lo] = i;
      if ((st = add(&out->work.replacements, 1))) {
        datamunge_free(record.before);
        goto fail;
      }
    }
    if (trace) {
      record.after = dup_sizes(tails, ntails);
      record.after_count = ntails;
      if (!record.after) {
        datamunge_free(record.before);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        goto fail;
      }
      trace->insertions[trace->insertion_count++] = record;
    }
  }
  if (ntails) {
    size_t len = 0;
    for (size_t k = tails[ntails - 1]; k != SIZE_MAX; k = prev[k]) ++len;
    out->sequence = (int*)datamunge_alloc(len * sizeof(int));
    out->indices = (size_t*)datamunge_alloc(len * sizeof(size_t));
    if (!out->sequence || !out->indices) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto fail;
    }
    out->length = len;
    size_t pos = len;
    for (size_t k = tails[ntails - 1]; k != SIZE_MAX; k = prev[k]) {
      --pos;
      out->sequence[pos] = input[k];
      out->indices[pos] = k;
      if ((st = add(&out->work.backtrack, 1))) goto fail;
    }
  }
  if (trace) {
    if ((st = admit(trace, ntails, cap))) goto fail;
    trace->predecessor = prev;
    trace->final_tails = tails;
    trace->final_tail_count = ntails;
    return DATAMUNGE_OK;
  }
  datamunge_free(prev);
  datamunge_free(tails);
  return DATAMUNGE_OK;
fail:
  datamunge_free(prev);
  datamunge_free(tails);
  return st;
}

datamunge_status datamunge_algorithms_lis_analyze(const int* input, size_t n, datamunge_algorithms_LISAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(geometry(n));
  datamunge_status st = run(input, n, NULL, 0, out);
  if (st) datamunge_algorithms_LISAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_lis_trace(const int* input, size_t n, size_t max_entries,
                                                datamunge_algorithms_LISTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(geometry(n));
  if (n > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LIS input capture geometry");
  DATAMUNGE_TRY(admit(out, 2 * n, max_entries));
  out->input = (int*)datamunge_alloc(n * sizeof(int));
  if (!out->input) {
    datamunge_algorithms_LISTrace_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (n) memcpy(out->input, input, n * sizeof(int));
  out->input_count = n;
  datamunge_status st = run(input, n, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_LISTrace_free(out);
  return st;
}
