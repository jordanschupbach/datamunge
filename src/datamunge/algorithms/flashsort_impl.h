/** @file flashsort_impl.h
 *  @brief The per-type Flashsort routines of flashsort.h, instantiated by flashsort.c.
 *
 *  Define before including: DM_T (element type), DM_S (suffix), DM_FLOAT (1 for floating types),
 *  DM_U (unsigned type of the same width, integers) or DM_TMAX (largest finite value, floats).
 *  The macros are undefined at the end.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_MOVE DM_SFX(datamunge_algorithms_FlashsortMove)
#define DM_TRACE DM_SFX(datamunge_algorithms_FlashsortTrace)
#define DM_MAP DM_SFX(fs_map)

/** @brief Prepared monotone classifier. */
typedef struct DM_MAP {
  DM_T minimum, maximum;
  size_t classes;
  double coefficient;
  bool scaled;
  long double scale, scaled_minimum, scaled_span;
} DM_MAP;

static datamunge_status DM_SFX(fs_finite)(DM_T value) {
#if DM_FLOAT
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Flashsort requires finite values");
#else
  (void)value;
#endif
  return DATAMUNGE_OK;
}

#if !DM_FLOAT
static double DM_SFX(fs_integer_difference)(DM_T value, DM_T minimum) {
  const DM_U difference = (DM_U)((DM_U)value - (DM_U)minimum);
  return (double)difference;
}
#endif

static size_t DM_SFX(fs_index)(const DM_MAP* map, DM_T value) {
  if (map->minimum == map->maximum || map->classes == 1) return 0;
  long double position;
  if (map->scaled) {
    position = (long double)(map->classes - 1) *
               (((long double)value / map->scale - map->scaled_minimum) / map->scaled_span);
  } else {
    double difference;
#if DM_FLOAT
    difference = (double)(DM_T)(value - map->minimum);
#else
    difference = DM_SFX(fs_integer_difference)(value, map->minimum);
#endif
    position = map->coefficient * difference;
  }
  if (position <= 0) return 0;
  if (position >= (long double)(map->classes - 1)) return map->classes - 1;
  return (size_t)position;
}

static DM_MAP DM_SFX(fs_make_map)(DM_T minimum, DM_T maximum, size_t classes) {
  DM_MAP map;
  memset(&map, 0, sizeof map);
  map.minimum = minimum;
  map.maximum = maximum;
  map.classes = classes;
  map.scale = 1;
  map.scaled_span = 1;
  if (minimum == maximum || classes == 1) return map;
  double span = 0;
#if DM_FLOAT
  {
    const bool overflow = minimum < 0 && maximum > (DM_T)(DM_TMAX + minimum);
    if (!overflow) {
      const DM_T difference = (DM_T)(maximum - minimum);
      if ((long double)difference <= (long double)DBL_MAX) span = (double)difference;
    }
  }
#else
  span = DM_SFX(fs_integer_difference)(maximum, minimum);
#endif
  if (span > 0 && isfinite(span) && span >= (double)(classes - 1) / DBL_MAX) {
    map.coefficient = (double)(classes - 1) / span;
    if (isfinite(map.coefficient) && map.coefficient > 0) return map;
  }
  map.scaled = true;
  {
    const long double a = fabsl((long double)minimum), b = fabsl((long double)maximum);
    map.scale = a < b ? b : a;
  }
  map.scaled_minimum = (long double)minimum / map.scale;
  map.scaled_span = (long double)maximum / map.scale - map.scaled_minimum;
  return map;
}

/** @brief Validation and min/max scan result. */
typedef struct DM_SFX(fs_prepared) {
  DM_MAP map;
  datamunge_algorithms_FlashsortWork work;
  DM_T minimum, maximum;
} DM_SFX(fs_prepared);

static datamunge_status DM_SFX(fs_prepare)(const DM_T* a, size_t n, DM_SFX(fs_prepared) * p) {
  size_t classes = 0;
  DATAMUNGE_TRY(datamunge_algorithms_flashsort_class_count(n, &classes));
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(DM_SFX(fs_finite)(a[i]));
  memset(p, 0, sizeof *p);
  p->work.shortcut = true;
  p->map.scale = 1;
  p->map.scaled_span = 1;
  p->work.n = n;
  if (!n) return DATAMUNGE_OK;
  p->minimum = p->maximum = a[0];
  for (size_t i = 1; i < n; ++i) {
    if (a[i] < p->minimum) p->minimum = a[i];
    if (a[i] > p->maximum) p->maximum = a[i];
    p->work.minmax_comparisons += 2;
  }
  if (!(p->minimum < p->maximum)) return DATAMUNGE_OK;
  p->work.shortcut = false;
  p->work.class_count = classes;
  p->map = DM_SFX(fs_make_map)(p->minimum, p->maximum, p->work.class_count);
  p->work.scaled_classification = p->map.scaled;
  return DATAMUNGE_OK;
}

/** @brief Carry permutation and insertion finish; @p capture arrays are preallocated. */
static datamunge_status DM_SFX(fs_kernel)(DM_T* a, const DM_SFX(fs_prepared) * prepared, DM_TRACE* capture,
                                          datamunge_algorithms_FlashsortWork* result) {
  datamunge_algorithms_FlashsortWork work = prepared->work;
  if (work.shortcut) {
    *result = work;
    return DATAMUNGE_OK;
  }
  const int n = (int)work.n, m = (int)work.class_count;
  int* L = (int*)datamunge_calloc(work.class_count, sizeof *L);
  if (!L) return datamunge_error(DATAMUNGE_NO_MEMORY, "Flashsort: out of memory");
#define DM_CLASSIFY(v) (++work.classifications, (int)DM_SFX(fs_index)(&prepared->map, (v)))
  for (int i = 0; i < n; ++i) {
    const int k = DM_CLASSIFY(a[i]);
    ++L[k];
    if (capture) capture->class_of_input[i] = (size_t)k;
  }
  for (int k = 0; k < m; ++k) {
    const size_t count = (size_t)L[k];
    if (count) ++work.nonempty_classes;
    if (work.max_occupancy < count) work.max_occupancy = count;
    work.occupancy_square_sum += (uint64_t)count * count;
    if (capture) capture->class_counts[k] = count;
  }
  for (int k = 1; k < m; ++k) L[k] += L[k - 1];
  if (capture)
    for (int k = 0; k < m; ++k) capture->class_ends[k] = (size_t)L[k];
  int move = 0, j = 0, k = m - 1;
  while (move < n - 1) {
    while (j > L[k] - 1) {
      if (++j >= n) {
        datamunge_free(L);
        return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Flashsort leader boundary invariant");
      }
      k = DM_CLASSIFY(a[j]);
    }
    DM_T flash = a[j];
    while (j != L[k]) {
      k = DM_CLASSIFY(flash);
      if (L[k] <= 0 || move >= n) {
        datamunge_free(L);
        return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Flashsort class placement invariant");
      }
      const int idx = --L[k];
      if (capture) {
        DM_MOVE* rec = &capture->moves[capture->move_count++];
        rec->cycle_start = (size_t)j;
        rec->class_index = (size_t)k;
        rec->destination = (size_t)idx;
        rec->carried = flash;
        rec->displaced = a[idx];
      }
      const DM_T tmp = flash;
      flash = a[idx];
      a[idx] = tmp;
      ++move;
      ++work.permutation_writes;
    }
  }
#undef DM_CLASSIFY
  datamunge_free(L);
  if (capture) memcpy(capture->classified, a, work.n * sizeof *a);
  for (int i = 1; i < n; ++i) {
    const DM_T key = a[i];
    int p = i - 1;
    while (p >= 0) {
      ++work.insertion_comparisons;
      if (!(a[p] > key)) break;
      a[p + 1] = a[p];
      --p;
      ++work.insertion_shifts;
    }
    a[p + 1] = key;
    ++work.insertion_placements;
  }
  *result = work;
  return DATAMUNGE_OK;
}

void DM_CAT(DM_TRACE, _free)(DM_TRACE* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->classified);
  datamunge_free(trace->output);
  datamunge_free(trace->class_of_input);
  datamunge_free(trace->class_counts);
  datamunge_free(trace->class_ends);
  datamunge_free(trace->moves);
  memset(trace, 0, sizeof *trace);
}

datamunge_status DM_SFX(datamunge_algorithms_flashsort_class_index)(DM_T value, DM_T minimum, DM_T maximum,
                                                                    size_t classes, size_t* out) {
  DATAMUNGE_TRY(DM_SFX(fs_finite)(value));
  DATAMUNGE_TRY(DM_SFX(fs_finite)(minimum));
  DATAMUNGE_TRY(DM_SFX(fs_finite)(maximum));
  if (maximum < minimum || value < minimum || value > maximum || !classes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Flashsort classifier domain");
  if (classes > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Flashsort class index domain");
  const DM_MAP map = DM_SFX(fs_make_map)(minimum, maximum, classes);
  *out = DM_SFX(fs_index)(&map, value);
  return DATAMUNGE_OK;
}

datamunge_status DM_SFX(datamunge_algorithms_flashsort)(DM_T* data, size_t n, datamunge_algorithms_FlashsortWork* work) {
  DM_SFX(fs_prepared) p;
  datamunge_algorithms_FlashsortWork w;
  DATAMUNGE_TRY(DM_SFX(fs_prepare)(data, n, &p));
  DATAMUNGE_TRY(DM_SFX(fs_kernel)(data, &p, NULL, &w));
  if (work) *work = w;
  return DATAMUNGE_OK;
}

datamunge_status DM_SFX(datamunge_algorithms_flashsort_trace)(const DM_T* data, size_t n, size_t max_entries,
                                                              DM_TRACE* out) {
  DM_SFX(fs_prepared) p;
  DATAMUNGE_TRY(DM_SFX(fs_prepare)(data, n, &p));
  /* n <= INT_MAX, so 5n + 2m fits 64 bits. */
  const uint64_t count = (uint64_t)n * (p.work.shortcut ? 2u : 5u) + (uint64_t)p.work.class_count * 2u;
  if (count > (uint64_t)SIZE_MAX || (max_entries && count > (uint64_t)max_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Flashsort complete capture budget");
  DM_TRACE t;
  memset(&t, 0, sizeof t);
  const size_t bytes = n ? n * sizeof(DM_T) : 1;
  t.input = (DM_T*)datamunge_alloc(bytes);
  t.output = (DM_T*)datamunge_alloc(bytes);
  int failed = !t.input || !t.output;
  if (!failed && !p.work.shortcut) {
    t.classified = (DM_T*)datamunge_alloc(bytes);
    t.class_of_input = (size_t*)datamunge_alloc(n * sizeof(size_t));
    t.class_counts = (size_t*)datamunge_alloc(p.work.class_count * sizeof(size_t));
    t.class_ends = (size_t*)datamunge_alloc(p.work.class_count * sizeof(size_t));
    t.moves = (DM_MOVE*)datamunge_alloc(n * sizeof(DM_MOVE));
    failed = !t.classified || !t.class_of_input || !t.class_counts || !t.class_ends || !t.moves;
  }
  if (failed) {
    DM_CAT(DM_TRACE, _free)(&t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Flashsort: out of memory");
  }
  if (n) {
    memcpy(t.input, data, n * sizeof(DM_T));
    memcpy(t.output, data, n * sizeof(DM_T));
  }
  t.size = n;
  t.minimum = p.minimum;
  t.maximum = p.maximum;
  if (!p.work.shortcut) {
    t.classified_size = n;
    t.class_size = p.work.class_count;
  }
  const datamunge_status st = DM_SFX(fs_kernel)(t.output, &p, p.work.shortcut ? NULL : &t, &t.work);
  if (st != DATAMUNGE_OK) {
    DM_CAT(DM_TRACE, _free)(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_MOVE
#undef DM_TRACE
#undef DM_MAP
#undef DM_T
#undef DM_S
#undef DM_FLOAT
#ifdef DM_U
#undef DM_U
#endif
#ifdef DM_TMAX
#undef DM_TMAX
#endif
