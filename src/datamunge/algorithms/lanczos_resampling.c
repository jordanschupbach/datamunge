/** @file lanczos_resampling.c
 *  @brief Checked raw/normalized windowed-sinc tap producer with exact integer zeros (see lanczos_resampling.h). */
#include <datamunge/algorithms/lanczos_resampling.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief pi rounded to double (std::numbers::pi). */
static const double lr_pi = 3.141592653589793238462643383279502884;

/** @brief Validates samples and lobes; @p taps receives 2a. */
static datamunge_status lr_validate(const double* samples, size_t n, int a, size_t* taps) {
  if (n == 0 || a <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos resampling samples/lobes");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(samples[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos resampling finite samples");
  const uintmax_t width = (uintmax_t)a;
  const uintmax_t limit = (uintmax_t)PTRDIFF_MAX < 9007199254740991ULL ? (uintmax_t)PTRDIFF_MAX : 9007199254740991ULL;
  if (width > SIZE_MAX / 2 || width > limit || n - 1 > limit - width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos resampling coordinate geometry");
  if (taps) *taps = 2 * (size_t)a;
  return DATAMUNGE_OK;
}

/** @brief Tiny-center sinc with exact integer zeros. */
static double lr_sinc(double x) {
  if (fabs(x) < 1e-12) return 1;
  if (x == trunc(x)) return 0;
  const double px = lr_pi * x;
  return sin(px) / px;
}

/** @brief Raw window weight (zero at and outside the support). */
static double lr_weight(double x, int a) {
  if (x <= -(double)a || x >= a) return 0;
  return lr_sinc(x) * lr_sinc(x / a);
}

/** @brief Nonfinite arithmetic status. */
static datamunge_status lr_nonfinite(void) {
  return datamunge_error(DATAMUNGE_OVERFLOW, "Lanczos resampling nonfinite arithmetic");
}

/** @brief One query; @p taps (capacity 2a) is filled when non-NULL. */
static datamunge_status lr_run(const double* samples, size_t n, double p, int a, bool normalize,
                               datamunge_algorithms_LanczosResampleTap* taps,
                               datamunge_algorithms_LanczosResampleAnalysis* out) {
  memset(out, 0, sizeof *out);
  out->position = p;
  const double hi = (double)(n - 1);
  out->effective_position = p < 0. ? 0. : (hi < p ? hi : p);
  out->lobes = a;
  out->normalized = normalize;
  const ptrdiff_t fl = (ptrdiff_t)floor(out->effective_position);
  const ptrdiff_t first = fl - (ptrdiff_t)a + 1, last = fl + (ptrdiff_t)a;
  size_t t = 0;
  for (ptrdiff_t k = first;; ++k) {
    const size_t kc = k < 0 ? 0 : (size_t)k >= n ? n - 1 : (size_t)k;
    const double w = lr_weight(out->effective_position - (double)k, a);
    const double product = samples[kc] * w, before = out->raw_sum;
    if (!isfinite(product)) return lr_nonfinite();
    const double sum = out->raw_sum + product;
    if (!isfinite(sum)) return lr_nonfinite();
    out->raw_sum = sum;
    const double wsum = out->weight_sum + w;
    if (!isfinite(wsum)) return lr_nonfinite();
    out->weight_sum = wsum;
    ++out->work.taps;
    out->work.clamped_taps += k < 0 || (size_t)k >= n;
    out->work.negative_weights += w < 0;
    if (taps) {
      const datamunge_algorithms_LanczosResampleTap tap = {k, kc, samples[kc], w, product, before, out->raw_sum,
                                                           out->weight_sum};
      taps[t++] = tap;
    }
    if (k == last) break;
  }
  if (normalize && out->weight_sum == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Lanczos resampling zero normalization weight");
  if (normalize) {
    const double v = out->raw_sum / out->weight_sum;
    if (!isfinite(v)) return lr_nonfinite();
    out->value = v;
  } else {
    out->value = out->raw_sum;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lanczos_kernel_weight(double distance, int lobes, double* out) {
  if (!isfinite(distance) || lobes <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos kernel finite distance/positive lobes");
  *out = lr_weight(distance, lobes);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lanczos_resample(const double* samples, size_t n, const double* positions,
                                                       size_t count, int a, double* out) {
  DATAMUNGE_TRY(lr_validate(samples, n, a, NULL));
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(positions[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos resampling finite positions");
  for (size_t i = 0; i < count; ++i) {
    datamunge_algorithms_LanczosResampleAnalysis r;
    DATAMUNGE_TRY(lr_run(samples, n, positions[i], a, false, NULL, &r));
    out[i] = r.value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lanczos_resample_analyze(const double* samples, size_t n, double p, int a,
                                                               bool normalize,
                                                               datamunge_algorithms_LanczosResampleAnalysis* out) {
  DATAMUNGE_TRY(lr_validate(samples, n, a, NULL));
  if (!isfinite(p)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos resampling finite query");
  return lr_run(samples, n, p, a, normalize, NULL, out);
}

datamunge_status datamunge_algorithms_lanczos_resample_trace(const double* samples, size_t n, double p, int a,
                                                             bool normalize, size_t max_entries,
                                                             datamunge_algorithms_LanczosResampleTrace* out) {
  memset(out, 0, sizeof *out);
  size_t taps = 0;
  DATAMUNGE_TRY(lr_validate(samples, n, a, &taps));
  if (!isfinite(p)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lanczos resampling finite query");
  if (taps > SIZE_MAX - n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos resampling capture count");
  const size_t capture = n + taps;
  if (max_entries && capture > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lanczos resampling trace quota");
  if (taps > (size_t)PTRDIFF_MAX / sizeof *out->taps) return DATAMUNGE_NO_MEMORY;
  out->taps = datamunge_alloc(taps * sizeof *out->taps);
  if (!out->taps) return DATAMUNGE_NO_MEMORY;
  const datamunge_status st = lr_run(samples, n, p, a, normalize, out->taps, &out->analysis);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LanczosResampleTrace_free(out);
    return st;
  }
  out->tap_count = taps;
  out->captured_entries = capture;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LanczosResampleTrace_free(datamunge_algorithms_LanczosResampleTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->taps);
  memset(trace, 0, sizeof *trace);
}
