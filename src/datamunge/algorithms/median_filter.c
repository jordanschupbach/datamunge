/* Canonical median filter with optional sample/pixel capture. */
#include <datamunge/algorithms/median_filter.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <stdbool.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "median-filter geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "median-filter geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static size_t offset(size_t position, int64_t delta, size_t length) {
  if (delta < 0) {
    const size_t n = (size_t)(-delta);
    return n > position ? 0 : position - n;
  }
  const size_t n = (size_t)delta;
  return n >= length - 1 - position ? length - 1 : position + n;
}

static datamunge_status count_less(size_t* comparisons, int a, int b, bool* out) {
  DATAMUNGE_TRY(add(*comparisons, 1, comparisons));
  *out = a < b;
  return DATAMUNGE_OK;
}

/* Value of rank k (0-based) in v[0..n) by three-way quickselect; every comparison is counted. */
static datamunge_status select_rank(int* v, size_t n, size_t k, size_t* comparisons, int* out) {
  size_t lo = 0, hi = n; /* active range [lo, hi) contains rank k */
  while (hi - lo > 1) {
    const int pivot = v[lo + (hi - lo) / 2];
    size_t lt = lo, i = lo, gt = hi; /* [lo,lt) < pivot, [lt,i) == pivot, [gt,hi) > pivot */
    while (i < gt) {
      bool below = false, above = false;
      DATAMUNGE_TRY(count_less(comparisons, v[i], pivot, &below));
      if (below) {
        const int t = v[lt];
        v[lt++] = v[i];
        v[i++] = t;
        continue;
      }
      DATAMUNGE_TRY(count_less(comparisons, pivot, v[i], &above));
      if (above) {
        const int t = v[--gt];
        v[gt] = v[i];
        v[i] = t;
      } else {
        ++i;
      }
    }
    if (k < lt) hi = lt;
    else if (k >= gt) lo = gt;
    else {
      *out = pivot;
      return DATAMUNGE_OK;
    }
  }
  *out = v[lo];
  return DATAMUNGE_OK;
}


static datamunge_status produce(const int* image, size_t rows, size_t cols, int radius,
                                datamunge_algorithms_MedianFilterTrace* trace, size_t limit,
                                datamunge_algorithms_MedianFilterAnalysis* out) {
  if (radius < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "median-filter negative radius");
  size_t p = 0, twice = 0, side = 0, w = 0, samples = 0, triple = 0, capture = 0;
  DATAMUNGE_TRY(multiply(rows, cols, &p));
  DATAMUNGE_TRY(multiply(2, (size_t)radius, &twice));
  DATAMUNGE_TRY(add(twice, 1, &side));
  DATAMUNGE_TRY(multiply(side, side, &w));
  if (w > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "median-filter window geometry");
  DATAMUNGE_TRY(multiply(p, w, &samples));
  DATAMUNGE_TRY(multiply(3, p, &triple));
  DATAMUNGE_TRY(add(triple, samples, &capture));
  if (trace && limit && capture > limit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "median-filter complete capture quota");
  if (p > SIZE_MAX / sizeof(int)) return no_memory();
  out->image = (int*)datamunge_alloc(p * sizeof(int));
  if (!out->image) return no_memory();
  if (p) memcpy(out->image, image, p * sizeof(int));
  out->rows = rows;
  out->cols = cols;
  if (trace) {
    trace->input = (int*)datamunge_alloc(p * sizeof(int));
    if (!trace->input) return no_memory();
    if (p) memcpy(trace->input, image, p * sizeof(int));
    trace->radius = radius;
    trace->captured_entries = capture;
    if (samples > SIZE_MAX / sizeof *trace->samples || p > SIZE_MAX / sizeof *trace->pixels) return no_memory();
    trace->samples = (datamunge_algorithms_MedianFilterSample*)datamunge_alloc(samples * sizeof *trace->samples);
    trace->pixels = (datamunge_algorithms_MedianFilterPixel*)datamunge_alloc(p * sizeof *trace->pixels);
    if (!trace->samples || !trace->pixels) return no_memory();
  }
  if (!p) return DATAMUNGE_OK;
  int* window = (int*)datamunge_alloc(w * sizeof(int));
  if (!window) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < rows && !st; ++i)
    for (size_t j = 0; j < cols; ++j) {
      size_t count = 0;
      const size_t first = trace ? trace->sample_count : 0;
      for (int64_t di = -(int64_t)radius; di <= radius; ++di)
        for (int64_t dj = -(int64_t)radius; dj <= radius; ++dj) {
          const size_t sr = offset(i, di, rows), sc = offset(j, dj, cols);
          const int value = image[sr * cols + sc];
          window[count++] = value;
          ++out->work.samples;
          if (trace) {
            datamunge_algorithms_MedianFilterSample s = {i, j, sr, sc, value};
            trace->samples[trace->sample_count++] = s;
          }
        }
      int value = 0;
      if ((st = select_rank(window, w, w / 2, &out->work.comparisons, &value))) break;
      out->image[i * cols + j] = value;
      ++out->work.pixels;
      if (trace) {
        datamunge_algorithms_MedianFilterPixel px = {i, j, first, w, value};
        trace->pixels[trace->pixel_count++] = px;
      }
    }
  datamunge_free(window);
  return st;
}

void datamunge_algorithms_MedianFilterAnalysis_free(datamunge_algorithms_MedianFilterAnalysis* p) {
  if (!p) return;
  datamunge_free(p->image);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MedianFilterTrace_free(datamunge_algorithms_MedianFilterTrace* p) {
  if (!p) return;
  datamunge_free(p->input);
  datamunge_free(p->samples);
  datamunge_free(p->pixels);
  datamunge_algorithms_MedianFilterAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MedianFilterDemo_free(datamunge_algorithms_MedianFilterDemo* p) {
  if (!p) return;
  datamunge_free(p->clean);
  datamunge_free(p->noisy);
  datamunge_algorithms_MedianFilterAnalysis_free(&p->filtered);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_median_filter_analyze(const int* image, size_t rows, size_t cols, int radius,
                                                            datamunge_algorithms_MedianFilterAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(image, rows, cols, radius, NULL, 0, out);
  if (st) datamunge_algorithms_MedianFilterAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_median_filter_trace(const int* image, size_t rows, size_t cols, int radius,
                                                          size_t max_entries,
                                                          datamunge_algorithms_MedianFilterTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(image, rows, cols, radius, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_MedianFilterTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_median_filter_compare(const int* reference, size_t reference_rows,
                                                            size_t reference_cols, const int* candidate,
                                                            size_t candidate_rows, size_t candidate_cols,
                                                            datamunge_algorithms_MedianFilterImageSummary* out) {
  size_t p = 0, q = 0;
  DATAMUNGE_TRY(multiply(reference_rows, reference_cols, &p));
  DATAMUNGE_TRY(multiply(candidate_rows, candidate_cols, &q));
  if (reference_rows != candidate_rows || (reference_rows && reference_cols != candidate_cols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "median-filter comparison shape");
  memset(out, 0, sizeof *out);
  out->pixels = p;
  long double total = 0;
  for (size_t k = 0; k < p; ++k) {
    const int value = candidate[k];
    out->changed += value != reference[k];
    out->extremes += value == 0 || value == 255;
    const int64_t difference = (int64_t)value - reference[k];
    const uint64_t absolute = (uint64_t)(difference < 0 ? -difference : difference);
    total += absolute;
    out->maximum_absolute_error = out->maximum_absolute_error < absolute ? absolute : out->maximum_absolute_error;
  }
  out->mean_absolute_error = p ? (double)(total / p) : 0;
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

static datamunge_status demo(datamunge_algorithms_MedianFilterDemo* out) {
  out->clean = (int*)datamunge_alloc(1600 * sizeof(int));
  out->noisy = (int*)datamunge_alloc(1600 * sizeof(int));
  if (!out->clean || !out->noisy) return no_memory();
  for (int i = 0; i < 40; ++i)
    for (int j = 0; j < 40; ++j) out->clean[i * 40 + j] = j < 20 ? 60 : 200;
  memcpy(out->noisy, out->clean, 1600 * sizeof(int));
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 7);
  datamunge_random_Source source = datamunge_random_source(mt_next, &engine);
  for (int i = 0; i < 40; ++i)
    for (int j = 0; j < 40; ++j) {
      double u = 0;
      DATAMUNGE_TRY(datamunge_random_uniform(&source, 0, 1, &u));
      if (u < .15) {
        double v = 0;
        DATAMUNGE_TRY(datamunge_random_uniform(&source, 0, 1, &v));
        out->noisy[i * 40 + j] = v < .5 ? 0 : 255;
        ++out->corruptions;
      }
    }
  DATAMUNGE_TRY(produce(out->noisy, 40, 40, 1, NULL, 0, &out->filtered));
  DATAMUNGE_TRY(datamunge_algorithms_median_filter_compare(out->clean, 40, 40, out->noisy, 40, 40, &out->noisy_summary));
  return datamunge_algorithms_median_filter_compare(out->clean, 40, 40, out->filtered.image, 40, 40,
                                                    &out->filtered_summary);
}

datamunge_status datamunge_algorithms_median_filter_demo(datamunge_algorithms_MedianFilterDemo* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = demo(out);
  if (st) datamunge_algorithms_MedianFilterDemo_free(out);
  return st;
}
