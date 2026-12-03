/** @file samplesort_impl.h
 *  @brief Per-type samplesort kernel of samplesort.h, instantiated by samplesort.c.
 *
 *  Define before including: SS_T (element type), SS_S (suffix), SS_FLOAT (1 for floating types).
 *  The macros are undefined at the end.
 */
#define SS_CAT_(a, b) a##b
#define SS_CAT(a, b) SS_CAT_(a, b)
#define SS_SFX(name) SS_CAT(name, SS_CAT(_, SS_S))
#define SS_STEP SS_SFX(datamunge_algorithms_SampleSortStep)
#define SS_RUN SS_SFX(datamunge_algorithms_SampleSortRun)
#define SS_WORKER SS_SFX(ss_worker)

typedef struct SS_WORKER {
  SS_T* a;
  datamunge_algorithms_SampleSortOptions o;
  int capture;
  SS_RUN* out;
  size_t retained;
  size_t steps_cap;
} SS_WORKER;

static datamunge_status SS_SFX(ss_less)(SS_WORKER* w, SS_T x, SS_T y, size_t* category, bool* result) {
  if (w->out->comparisons == SIZE_MAX || (w->o.max_comparisons && w->out->comparisons >= w->o.max_comparisons))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "samplesort: comparison policy");
  ++w->out->comparisons;
  ++*category;
  *result = x < y;
  return DATAMUNGE_OK;
}

/* Counted top-down merge sort of a[0..n) using tmp[0..n). */
static datamunge_status SS_SFX(ss_merge_sort)(SS_WORKER* w, SS_T* a, size_t n, SS_T* tmp, size_t* category) {
  if (n < 2) return DATAMUNGE_OK;
  const size_t mid = n / 2;
  DATAMUNGE_TRY(SS_SFX(ss_merge_sort)(w, a, mid, tmp, category));
  DATAMUNGE_TRY(SS_SFX(ss_merge_sort)(w, a + mid, n - mid, tmp, category));
  size_t i = 0, j = mid, k = 0;
  while (i < mid && j < n) {
    bool lt = false;
    DATAMUNGE_TRY(SS_SFX(ss_less)(w, a[j], a[i], category, &lt));
    if (lt)
      tmp[k++] = a[j++];
    else
      tmp[k++] = a[i++];
  }
  while (i < mid) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
  return DATAMUNGE_OK;
}

static datamunge_status SS_SFX(ss_sort_counted)(SS_WORKER* w, SS_T* a, size_t n, size_t* category) {
  if (n < 2) return DATAMUNGE_OK;
  SS_T* tmp = (SS_T*)datamunge_alloc(n * sizeof *tmp);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  const datamunge_status st = SS_SFX(ss_merge_sort)(w, a, n, tmp, category);
  datamunge_free(tmp);
  return st;
}

static datamunge_status SS_SFX(ss_admit)(SS_WORKER* w, size_t n) {
  if (n > SIZE_MAX - w->retained ||
      (w->o.max_trace_entries && (w->retained > w->o.max_trace_entries || n > w->o.max_trace_entries - w->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "samplesort: trace policy");
  w->retained += n;
  return DATAMUNGE_OK;
}

static void SS_SFX(ss_step_free)(SS_STEP* s) {
  datamunge_free(s->before);
  datamunge_free(s->after);
  datamunge_free(s->sample);
  datamunge_free(s->splitters);
  datamunge_free(s->sample_indices);
  datamunge_free(s->bucket_sizes);
  memset(s, 0, sizeof *s);
}

static datamunge_status SS_SFX(ss_copy)(SS_T** dst, size_t* dst_size, const SS_T* src, size_t n) {
  *dst = NULL;
  *dst_size = 0;
  if (!n) return DATAMUNGE_OK;
  *dst = (SS_T*)datamunge_alloc(n * sizeof **dst);
  if (!*dst) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memcpy(*dst, src, n * sizeof **dst);
  *dst_size = n;
  return DATAMUNGE_OK;
}

static datamunge_status SS_SFX(ss_copy_sizes)(size_t** dst, size_t* dst_size, const size_t* src, size_t n) {
  *dst = (size_t*)datamunge_alloc(n * sizeof **dst);
  if (!*dst) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memcpy(*dst, src, n * sizeof **dst);
  *dst_size = n;
  return DATAMUNGE_OK;
}

static datamunge_status SS_SFX(ss_push)(SS_WORKER* w, SS_STEP* event) {
  if (w->out->steps_size == w->steps_cap) {
    const size_t cap = w->steps_cap ? 2 * w->steps_cap : 8;
    SS_STEP* p = (SS_STEP*)datamunge_realloc(w->out->steps, cap * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    w->out->steps = p;
    w->steps_cap = cap;
  }
  w->out->steps[w->out->steps_size++] = *event;
  memset(event, 0, sizeof *event);
  return DATAMUNGE_OK;
}

#define SS_TRY(expr)                              \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status SS_SFX(ss_sort)(SS_WORKER* w, size_t lo, size_t hi, size_t depth, bool forced) {
  SS_T* a = w->a;
  SS_RUN* out = w->out;
  const size_t n = hi - lo;
  if (out->maximum_depth < depth) out->maximum_depth = depth;
  datamunge_status st = DATAMUNGE_OK;
  SS_STEP event;
  memset(&event, 0, sizeof event);
  SS_T* tmp = NULL;
  unsigned char* ids = NULL;
  event.offset = lo;
  event.depth = depth;
  const bool leaf = n <= 16 || forced || depth >= w->o.depth_limit;
  event.stage = n <= 16                   ? DATAMUNGE_ALGORITHMS_SAMPLESORT_INSERTION
                : forced                  ? DATAMUNGE_ALGORITHMS_SAMPLESORT_WHOLE_BUCKET_FALLBACK
                : depth >= w->o.depth_limit ? DATAMUNGE_ALGORITHMS_SAMPLESORT_DEPTH_FALLBACK
                                          : DATAMUNGE_ALGORITHMS_SAMPLESORT_PARTITION;
  if (w->capture) {
    if (n > (SIZE_MAX - 1) / 2) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "samplesort: capture geometry");
      goto done;
    }
    SS_TRY(SS_SFX(ss_admit)(w, 2 * n + 1));
    SS_TRY(SS_SFX(ss_copy)(&event.before, &event.before_size, a + lo, n));
  }
  if (leaf) {
    if (n <= 16) {
      for (size_t i = lo + (n ? 1 : 0); i < hi; ++i) {
        const SS_T key = a[i];
        size_t j = i;
        while (j > lo) {
          bool lt = false;
          SS_TRY(SS_SFX(ss_less)(w, key, a[j - 1], &out->leaf_comparisons, &lt));
          if (!lt) break;
          a[j] = a[j - 1];
          --j;
        }
        a[j] = key;
      }
    } else {
      ++out->fallbacks;
      SS_TRY(SS_SFX(ss_sort_counted)(w, a + lo, n, &out->leaf_comparisons));
    }
    if (w->capture) {
      SS_TRY(SS_SFX(ss_copy)(&event.after, &event.after_size, a + lo, n));
      SS_TRY(SS_SFX(ss_push)(w, &event));
    }
    goto done;
  }
  ++out->partitions;
  SS_T sample[24];
  size_t indices[24];
  for (size_t i = 1; i <= 24; ++i) {
    const size_t index = lo + i * (n / 25) + (i * (n % 25)) / 25;
    sample[i - 1] = a[index];
    indices[i - 1] = index;
    ++out->sample_reads;
  }
  {
    SS_T sample_tmp[24];
    SS_TRY(SS_SFX(ss_merge_sort)(w, sample, 24, sample_tmp, &out->sample_comparisons));
  }
  SS_T splitters[7];
  for (size_t i = 1; i < 8; ++i) splitters[i - 1] = sample[3 * i];
  tmp = (SS_T*)datamunge_alloc(n * sizeof *tmp);
  ids = (unsigned char*)datamunge_alloc(n);
  if (!tmp || !ids) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto done;
  }
  size_t sizes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (size_t i = lo; i < hi; ++i) {
    size_t left = 0, count = 7;
    while (count) {
      const size_t half = count / 2, mid = left + half;
      bool lt = false;
      SS_TRY(SS_SFX(ss_less)(w, a[i], splitters[mid], &out->splitter_comparisons, &lt));
      if (lt)
        count = half;
      else {
        left = mid + 1;
        count -= half + 1;
      }
    }
    ids[i - lo] = (unsigned char)left;
    ++sizes[left];
    ++out->classification_writes;
  }
  {
    size_t starts[8], pos = 0;
    for (size_t b = 0; b < 8; ++b) {
      starts[b] = pos;
      pos += sizes[b];
    }
    for (size_t i = lo; i < hi; ++i) tmp[starts[ids[i - lo]]++] = a[i];
    for (size_t i = 0; i < n; ++i) {
      a[lo + i] = tmp[i];
      ++out->classification_writes;
    }
  }
  datamunge_free(tmp);
  datamunge_free(ids);
  tmp = NULL;
  ids = NULL;
  if (w->capture) {
    SS_TRY(SS_SFX(ss_admit)(w, 24 + 24 + 7 + 8));
    SS_TRY(SS_SFX(ss_copy)(&event.sample, &event.sample_size, sample, 24));
    SS_TRY(SS_SFX(ss_copy_sizes)(&event.sample_indices, &event.sample_indices_size, indices, 24));
    SS_TRY(SS_SFX(ss_copy)(&event.splitters, &event.splitters_size, splitters, 7));
    SS_TRY(SS_SFX(ss_copy_sizes)(&event.bucket_sizes, &event.bucket_sizes_size, sizes, 8));
    SS_TRY(SS_SFX(ss_copy)(&event.after, &event.after_size, a + lo, n));
    SS_TRY(SS_SFX(ss_push)(w, &event));
  }
  {
    size_t pos = lo;
    for (size_t b = 0; b < 8; ++b) {
      if (sizes[b]) SS_TRY(SS_SFX(ss_sort)(w, pos, pos + sizes[b], depth + 1, sizes[b] == n));
      pos += sizes[b];
    }
  }
done:
  datamunge_free(tmp);
  datamunge_free(ids);
  SS_SFX(ss_step_free)(&event);
  return st;
}
#undef SS_TRY

datamunge_status SS_SFX(datamunge_algorithms_samplesort_run)(SS_T* values, size_t size,
                                                             datamunge_algorithms_SampleSortOptions o, int capture,
                                                             SS_RUN* out) {
  if (!o.depth_limit || o.depth_limit > 256) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "samplesort: depth policy");
  if ((o.max_keys && size > o.max_keys) || size > SIZE_MAX / 512)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "samplesort: input/work capacity");
#if SS_FLOAT
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "samplesort: finite keys required");
#endif
  SS_RUN local;
  SS_RUN* run = out ? out : &local;
  memset(run, 0, sizeof *run);
  SS_WORKER w;
  w.a = values;
  w.o = o;
  w.capture = capture && out;
  w.out = run;
  w.retained = 0;
  w.steps_cap = 0;
  const datamunge_status st = SS_SFX(ss_sort)(&w, 0, size, 0, false);
  if (st != DATAMUNGE_OK || run == &local) SS_CAT(SS_RUN, _free)(run);
  return st;
}

void SS_CAT(SS_RUN, _free)(SS_RUN* run) {
  if (!run) return;
  for (size_t i = 0; i < run->steps_size; ++i) SS_SFX(ss_step_free)(&run->steps[i]);
  datamunge_free(run->steps);
  run->steps = NULL;
  run->steps_size = 0;
}

#undef SS_WORKER
#undef SS_RUN
#undef SS_STEP
#undef SS_SFX
#undef SS_CAT
#undef SS_CAT_
#undef SS_T
#undef SS_S
#undef SS_FLOAT
