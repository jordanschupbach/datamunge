/** @file hausman_test.c
 *  @brief Covariance-difference specification test behind datamunge/stats/hausman_test.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/hausman_test.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Hausman test: out of memory"); }

#define COV(m, i, j) ((m)->covariance.data[(ptrdiff_t)(i) * (m)->covariance.row_stride + (ptrdiff_t)(j) * (m)->covariance.col_stride])

/** @brief std::string_view ordering. */
static int text_cmp(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : (a.size > b.size ? 1 : 0);
}

/** @brief Stable merge sort of term indices by name. */
static void sort_terms(size_t* a, size_t* tmp, size_t n, const datamunge_text* t) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_terms(a, tmp, h, t);
  sort_terms(a + h, tmp, n - h, t);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = text_cmp(t[a[j]], t[a[i]]) < 0 ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Validates a model; on success *sorted holds its term indices sorted by name. */
static datamunge_status index_terms(const datamunge_stats_HausmanEstimates* fit, size_t** sorted) {
  const size_t count = fit->count;
  *sorted = NULL;
  int bad = count == 0 || fit->term_count != count || fit->covariance.rows != count || fit->covariance.cols != count;
  for (size_t i = 0; !bad && i < count; ++i) bad = !isfinite(fit->coefficients[i]);
  for (size_t i = 0; !bad && i < count; ++i)
    for (size_t j = 0; !bad && j < count; ++j) bad = !isfinite(COV(fit, i, j));
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hausman test: invalid model coefficients or covariance");
  size_t* idx = (size_t*)datamunge_alloc(count * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(count * sizeof(size_t));
  unsigned char* dup = (unsigned char*)datamunge_calloc(count, 1);
  datamunge_status st = DATAMUNGE_OK;
  if (!idx || !tmp || !dup) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < count; ++i) idx[i] = i;
  sort_terms(idx, tmp, count, fit->terms);
  /* Stable order: an index equal to its predecessor's name has an earlier duplicate. */
  for (size_t k = 1; k < count; ++k)
    if (text_cmp(fit->terms[idx[k - 1]], fit->terms[idx[k]]) == 0) dup[idx[k]] = 1;
  for (size_t i = 0; i < count; ++i) {
    if (fit->terms[i].size == 0 || dup[i]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hausman test: terms must be nonempty and unique within a model");
      goto done;
    }
    if (COV(fit, i, i) < 0) {
      st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hausman test: a model covariance has a negative variance");
      goto done;
    }
  }
  for (size_t i = 0; i < count; ++i)
    for (size_t j = 0; j < i; ++j) {
      const long double a = COV(fit, i, j), b = COV(fit, j, i);
      const long double diagonal_scale = sqrtl((long double)COV(fit, i, i)) * sqrtl((long double)COV(fit, j, j));
      long double m = fabsl(a);
      if (m < fabsl(b)) m = fabsl(b);
      if (m < diagonal_scale) m = diagonal_scale;
      if (fabsl(a - b) > 64 * DBL_EPSILON * m) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hausman test: a model covariance is not symmetric");
        goto done;
      }
    }
done:
  datamunge_free(tmp);
  datamunge_free(dup);
  if (st != DATAMUNGE_OK) datamunge_free(idx);
  else *sorted = idx;
  return st;
}

/** @brief Midpoint of two long doubles without overflow (P0811R3 reference algorithm). */
static long double midpoint_ld(long double a, long double b) {
  const long double lo = LDBL_MIN * 2, hi = LDBL_MAX / 2;
  const long double abs_a = fabsl(a), abs_b = fabsl(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static long double covariance_entry(const datamunge_stats_HausmanEstimates* m, size_t i, size_t j) {
  return midpoint_ld((long double)COV(m, i, j), (long double)COV(m, j, i));
}

/** @brief Checks PSD on the shared subspace; returns max(1, largest eigenvalue). */
static datamunge_status psd_scale(const long double* cov, size_t n, long double precision, long double* scale) {
  long double* vals = (long double*)datamunge_alloc(n * sizeof(long double));
  long double* vecs = (long double*)datamunge_alloc(n * n * sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!vals || !vecs) {
    st = no_memory();
    goto done;
  }
  {
    datamunge_cmat_ld a = {cov, n, n, (ptrdiff_t)n, 1};
    datamunge_mat_ld v = {vecs, n, n, (ptrdiff_t)n, 1};
    if ((st = datamunge_linalg_symmetric_eigen_ld(a, vals, v)) != DATAMUNGE_OK) goto done;
  }
  *scale = 1.0L < vals[0] ? vals[0] : 1.0L;
  if (vals[n - 1] < -precision * *scale)
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hausman test: a model covariance is indefinite on the common terms");
done:
  datamunge_free(vals);
  datamunge_free(vecs);
  return st;
}

/** @brief Checked conversion of a reported value. */
static datamunge_status output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Hausman test: difference exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

void datamunge_stats_HausmanTestResult_free(datamunge_stats_HausmanTestResult* r) {
  if (!r) return;
  datamunge_free(r->fixed_index);
  datamunge_free(r->difference);
  datamunge_free(r->covariance_difference);
  datamunge_free(r->untested_difference);
  memset(r, 0, sizeof *r);
}

#define TRYH(expr)                     \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done

datamunge_status datamunge_stats_hausman_test(const datamunge_stats_HausmanEstimates* fe,
                                              const datamunge_stats_HausmanEstimates* re, double relative_tolerance,
                                              datamunge_stats_HausmanTestResult* out) {
  memset(out, 0, sizeof *out);
  if (!(relative_tolerance > 0 && relative_tolerance < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Hausman test: relative tolerance must lie strictly between zero and one");
  size_t* fixed_sorted = NULL;
  size_t* random_sorted = NULL;
  DATAMUNGE_TRY(index_terms(fe, &fixed_sorted));
  datamunge_free(fixed_sorted);
  DATAMUNGE_TRY(index_terms(re, &random_sorted));
  datamunge_status st = DATAMUNGE_OK;
  size_t* rmatch = NULL;
  long double *fixed = NULL, *random = NULL, *difference = NULL, *scales = NULL, *sdiff = NULL, *untested = NULL,
              *vals = NULL, *vecs = NULL;
  const size_t fn = fe->count, rn = re->count;
  out->fixed_index = (size_t*)datamunge_alloc(fn * sizeof(size_t));
  rmatch = (size_t*)datamunge_alloc(fn * sizeof(size_t));
  if (!out->fixed_index || !rmatch) {
    st = no_memory();
    goto done;
  }
  size_t n = 0;
  for (size_t i = 0; i < fn; ++i) {
    size_t lo = 0, hi = rn;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (text_cmp(re->terms[random_sorted[mid]], fe->terms[i]) < 0) lo = mid + 1;
      else hi = mid;
    }
    if (lo < rn && text_cmp(re->terms[random_sorted[lo]], fe->terms[i]) == 0) {
      out->fixed_index[n] = i;
      rmatch[n] = random_sorted[lo];
      ++n;
    }
  }
  out->count = n;
  if (n == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hausman test: models have no common terms");
    goto done;
  }
  if (n > SIZE_MAX / sizeof(long double) / n) {
    st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hausman test: covariance workspace exceeds storage capacity");
    goto done;
  }
  fixed = (long double*)datamunge_alloc(n * n * sizeof(long double));
  random = (long double*)datamunge_alloc(n * n * sizeof(long double));
  difference = (long double*)datamunge_alloc(n * n * sizeof(long double));
  vecs = (long double*)datamunge_alloc(n * n * sizeof(long double));
  scales = (long double*)datamunge_alloc(n * sizeof(long double));
  sdiff = (long double*)datamunge_alloc(n * sizeof(long double));
  untested = (long double*)datamunge_calloc(n, sizeof(long double));
  vals = (long double*)datamunge_alloc(n * sizeof(long double));
  out->difference = (double*)datamunge_alloc(n * sizeof(double));
  out->covariance_difference = (double*)datamunge_calloc(n * n, sizeof(double));
  out->untested_difference = (double*)datamunge_alloc(n * sizeof(double));
  if (!fixed || !random || !difference || !vecs || !scales || !sdiff || !untested || !vals || !out->difference ||
      !out->covariance_difference || !out->untested_difference) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t f = out->fixed_index[i], r = rmatch[i];
    const double vf = COV(fe, f, f), vr = COV(re, r, r);
    const double variance = vf < vr ? vr : vf;
    scales[i] = variance > 0 ? sqrtl((long double)variance) : 1;
    const long double delta = (long double)fe->coefficients[f] - re->coefficients[r];
    TRYH(output(delta, &out->difference[i]));
    sdiff[i] = delta / scales[i];
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t f = out->fixed_index[i], r = rmatch[i];
    for (size_t j = 0; j <= i; ++j) {
      const size_t of = out->fixed_index[j], orr = rmatch[j];
      const long double a = covariance_entry(fe, f, of);
      const long double b = covariance_entry(re, r, orr);
      const long double scale = scales[i] * scales[j];
      fixed[i * n + j] = fixed[j * n + i] = a / scale;
      random[i * n + j] = random[j * n + i] = b / scale;
      difference[i * n + j] = difference[j * n + i] = (a - b) / scale;
    }
  }
  const long double precision = 64.0L * n * (long double)DBL_EPSILON;
  long double s_fixed = 0, s_random = 0;
  TRYH(psd_scale(fixed, n, precision, &s_fixed));
  TRYH(psd_scale(random, n, precision, &s_random));
  const long double scale = s_fixed < s_random ? s_random : s_fixed;
  const long double rt = (long double)relative_tolerance;
  const long double cutoff = (precision < rt ? rt : precision) * scale;
  {
    datamunge_cmat_ld a = {difference, n, n, (ptrdiff_t)n, 1};
    datamunge_mat_ld v = {vecs, n, n, (ptrdiff_t)n, 1};
    TRYH(datamunge_linalg_symmetric_eigen_ld(a, vals, v));
  }
  if (vals[n - 1] < -cutoff) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hausman test: covariance difference is indefinite");
    goto done;
  }
  long double statistic = 0;
  for (size_t mode = 0; mode < n; ++mode) {
    const long double value = vals[mode];
    long double projection = 0;
    for (size_t i = 0; i < n; ++i) projection += vecs[i * n + mode] * sdiff[i];
    if (value > cutoff) {
      statistic += projection * projection / value;
      ++out->df;
    } else {
      for (size_t i = 0; i < n; ++i) untested[i] += projection * vecs[i * n + mode];
    }
  }
  if (out->df == 0) {
    st = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Hausman test: covariance difference has zero numerical rank");
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    TRYH(output(untested[i] * scales[i], &out->untested_difference[i]));
    for (size_t j = 0; j <= i; ++j) {
      double v = 0;
      TRYH(output(difference[i * n + j] * scales[i] * scales[j], &v));
      out->covariance_difference[i * n + j] = out->covariance_difference[j * n + i] = v;
    }
  }
  out->statistic = statistic > DBL_MAX ? INFINITY : (double)statistic;
  out->p_value = datamunge_stats_detail_chi_squared_test_survival(out->statistic, (double)out->df);
done:
  datamunge_free(random_sorted);
  datamunge_free(rmatch);
  datamunge_free(fixed);
  datamunge_free(random);
  datamunge_free(difference);
  datamunge_free(vecs);
  datamunge_free(scales);
  datamunge_free(sdiff);
  datamunge_free(untested);
  datamunge_free(vals);
  if (st != DATAMUNGE_OK) datamunge_stats_HausmanTestResult_free(out);
  return st;
}
