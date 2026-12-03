/* Shared tagged-byte mirror-radius producer with frontier/expansion capture. */
#include <datamunge/algorithms/manacher.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdio.h>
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

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "Manacher: count overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status admit(datamunge_algorithms_ManacherTrace* trace, size_t amount, size_t quota) {
  if (!trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(add(trace->captured_entries, amount, &trace->captured_entries));
  if (quota && trace->captured_entries > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Manacher: capture quota");
  return DATAMUNGE_OK;
}

static datamunge_status produce(const char* s, size_t n, datamunge_algorithms_ManacherTrace* trace, size_t quota,
                                datamunge_algorithms_ManacherAnalysis* out) {
  if (n > (SIZE_MAX - 3) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Manacher: transform overflow");
  const size_t m = 2 * n + 3;
  if (m > (size_t)PTRDIFF_MAX / sizeof(int) || m > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Manacher: transform/radius container geometry");
  size_t center_cap = 0, comparison_cap = 0;
  if (trace) {
    size_t t1 = 0, t2 = 0;
    DATAMUNGE_TRY(add(m, m, &t1));
    DATAMUNGE_TRY(add(n, t1, &t2));
    DATAMUNGE_TRY(admit(trace, t2, quota));
    trace->input = (char*)datamunge_alloc(n + 1);
    if (!trace->input) return no_memory();
    if (n) memcpy(trace->input, s, n);
    trace->input[n] = '\0';
    trace->input_size = n;
  }
  int* symbols = (int*)datamunge_alloc(m * sizeof(int));
  if (!symbols) return no_memory();
  size_t k = 0;
  symbols[k++] = 257;
  for (size_t i = 0; i < n; ++i) {
    symbols[k++] = 256;
    symbols[k++] = (unsigned char)s[i];
  }
  symbols[k++] = 256;
  symbols[k++] = 258;
  if (trace) {
    trace->symbols = symbols;
    trace->symbol_count = m;
  }
  datamunge_status st = DATAMUNGE_OK;
  out->radii = (size_t*)datamunge_calloc(m, sizeof(size_t));
  if (!out->radii) {
    st = no_memory();
    goto done;
  }
  out->radius_count = m;
  size_t* radii = out->radii;
  size_t center = 0, right = 0;
  for (size_t i = 1; i + 1 < m; ++i) {
    ++out->work.centers;
    const size_t center_before = center, right_before = right;
    const bool reused = i < right;
    size_t mirror = SIZE_MAX, mirror_radius = 0, bound = 0;
    if (reused) {
      ++out->work.mirror_reuses;
      const size_t distance = i - center;
      if (distance > center) {
        st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "Manacher: invalid mirror invariant");
        goto done;
      }
      mirror = center - distance;
      mirror_radius = radii[mirror];
      bound = right - i;
      radii[i] = bound < mirror_radius ? bound : mirror_radius;
    }
    const size_t initial = radii[i];
    while (radii[i] < i && radii[i] + 1 < m - i) {
      const size_t left = i - radii[i] - 1, r = i + radii[i] + 1;
      const bool equal = symbols[left] == symbols[r];
      ++out->work.comparisons;
      if (trace) {
        if ((st = admit(trace, 1, quota))) goto done;
        if ((st = reserve((void**)&trace->comparisons, &comparison_cap, trace->comparison_count + 1,
                          sizeof *trace->comparisons)))
          goto done;
        datamunge_algorithms_ManacherComparison c = {i, radii[i], left, r, symbols[left], symbols[r], equal};
        trace->comparisons[trace->comparison_count++] = c;
      }
      if (!equal) break;
      ++radii[i];
      ++out->work.expansions;
    }
    const bool update = i + radii[i] > right;
    if (update) {
      center = i;
      right = i + radii[i];
      ++out->work.frontier_updates;
    }
    const bool best = radii[i] > out->longest.length;
    if (best) {
      out->best_center = i;
      out->longest.start = (i - radii[i]) / 2;
      out->longest.length = radii[i];
      ++out->work.best_updates;
    }
    if (trace) {
      if ((st = admit(trace, 1, quota))) goto done;
      if ((st = reserve((void**)&trace->centers, &center_cap, trace->center_count + 1, sizeof *trace->centers)))
        goto done;
      datamunge_algorithms_ManacherCenter c = {i,       center_before, right_before, reused, mirror, mirror_radius,
                                               bound,   initial,       radii[i],     update, center, right,
                                               best};
      trace->centers[trace->center_count++] = c;
    }
  }
done:
  if (!trace) datamunge_free(symbols);
  return st;
}

void datamunge_algorithms_ManacherAnalysis_free(datamunge_algorithms_ManacherAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->radii);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_ManacherTrace_free(datamunge_algorithms_ManacherTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->symbols);
  datamunge_free(trace->centers);
  datamunge_free(trace->comparisons);
  datamunge_algorithms_ManacherAnalysis_free(&trace->analysis);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_manacher_analyze(const char* s, size_t n,
                                                       datamunge_algorithms_ManacherAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(s, n, NULL, 0, out);
  if (st) datamunge_algorithms_ManacherAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_manacher_trace(const char* s, size_t n, size_t max_entries,
                                                     datamunge_algorithms_ManacherTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(s, n, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_ManacherTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_manacher_symbol_label(int symbol, char* buffer, size_t size) {
  if (symbol < 0 || symbol > 258)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Manacher: symbol outside byte/tag domain");
  const char* fixed = symbol == 256 ? "separator" : symbol == 257 ? "left guard" : symbol == 258 ? "right guard" : NULL;
  char tmp[16];
  if (fixed) snprintf(tmp, sizeof tmp, "%s", fixed);
  else snprintf(tmp, sizeof tmp, "byte0x%02X", (unsigned)symbol);
  const size_t len = strlen(tmp);
  if (!buffer || size <= len) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Manacher: label buffer too small");
  memcpy(buffer, tmp, len + 1);
  return DATAMUNGE_OK;
}
