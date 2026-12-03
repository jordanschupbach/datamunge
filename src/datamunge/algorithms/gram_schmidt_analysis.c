/** @file gram_schmidt_analysis.c
 *  @brief Gram-Schmidt fixture, quality diagnostics, centering and score plot
 *         (see gram_schmidt_analysis.h). */
#include <datamunge/algorithms/gram_schmidt_analysis.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

datamunge_status datamunge_algorithms_gram_schmidt_near_parallel(double e, double* out) {
  if (!isfinite(e) || e <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "positive finite perturbation required");
  for (int i = 0; i < 12; ++i) out[i] = 0;
  for (int r = 0; r < 3; ++r) {
    out[4 * r] = 1;
    out[4 * r + r + 1] = e;
  }
  return DATAMUNGE_OK;
}

/** @brief Width and finiteness checks of one row set. */
static datamunge_status gs_rows(const double* const* rows, const size_t* sizes, size_t n, size_t d) {
  for (size_t i = 0; i < n; ++i) {
    if (sizes[i] != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quality needs equal row widths");
    for (size_t k = 0; k < d; ++k)
      if (!isfinite(rows[i][k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quality needs finite rows");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gram_schmidt_quality(const double* const* vectors, const size_t* vector_sizes,
                                                          size_t nvectors, const double* const* basis,
                                                          const size_t* basis_sizes, size_t nbasis, double out[5]) {
  const size_t d = nvectors ? vector_sizes[0] : (nbasis ? basis_sizes[0] : 0);
  DATAMUNGE_TRY(gs_rows(vectors, vector_sizes, nvectors, d));
  DATAMUNGE_TRY(gs_rows(basis, basis_sizes, nbasis, d));
  double error = 0;
  for (size_t i = 0; i < nbasis; ++i)
    for (size_t j = 0; j < nbasis; ++j) {
      double dot = 0;
      for (size_t k = 0; k < d; ++k) dot += basis[i][k] * basis[j][k];
      if (!isfinite(dot)) return datamunge_error(DATAMUNGE_OVERFLOW, "quality Gram overflow");
      const double dev = fabs(dot - (i == j ? 1. : 0.));
      error = error < dev ? dev : error;
    }
  double input_norm = 0, residual_norm = 0;
  if (nvectors) {
    double* projection = (double*)datamunge_alloc((d ? d : 1) * sizeof(double));
    if (!projection) return datamunge_error(DATAMUNGE_NO_MEMORY, "Gram-Schmidt quality");
    for (size_t r = 0; r < nvectors; ++r) {
      const double* row = vectors[r];
      for (size_t k = 0; k < d; ++k) projection[k] = 0;
      for (size_t q = 0; q < nbasis; ++q) {
        double dot = 0;
        for (size_t k = 0; k < d; ++k) dot += row[k] * basis[q][k];
        for (size_t k = 0; k < d; ++k) projection[k] += dot * basis[q][k];
      }
      for (size_t k = 0; k < d; ++k) {
        input_norm = hypot(input_norm, row[k]);
        residual_norm = hypot(residual_norm, row[k] - projection[k]);
      }
    }
    datamunge_free(projection);
  }
  if (!isfinite(input_norm) || !isfinite(residual_norm))
    return datamunge_error(DATAMUNGE_OVERFLOW, "quality projection overflow");
  out[0] = (double)nvectors;
  out[1] = (double)d;
  out[2] = (double)nbasis;
  out[3] = error;
  out[4] = input_norm ? residual_norm / input_norm : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gram_schmidt_center(double* values, size_t n, bool center) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "centered columns need finite values");
    if (center) sum += values[i];
  }
  if (center && n) {
    const double mean = sum / (double)n;
    if (!isfinite(mean)) return datamunge_error(DATAMUNGE_OVERFLOW, "column mean overflow");
    for (size_t i = 0; i < n; ++i) {
      values[i] -= mean;
      if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "centered value overflow");
    }
  }
  return DATAMUNGE_OK;
}

/** @brief std::string ordering: bytes as unsigned char, then length. */
static int gs_less(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  return c < 0 || (c == 0 && a.size < b.size);
}

/** @brief Stable bottom-up merge sort of @p idx by label. */
static void gs_sort(size_t* idx, size_t* tmp, size_t n, const datamunge_text* labels) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = gs_less(labels[idx[j]], labels[idx[i]]) ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

datamunge_status datamunge_algorithms_gram_schmidt_scores_plot(datamunge_plot_PlotBuilder* p, const double* q1,
                                                              size_t n1, const double* q2, size_t n2, size_t nbasis,
                                                              const datamunge_text* labels, size_t nlabels) {
  if (nbasis < 2 || n1 != n2 || n1 != nlabels || nlabels == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "score plot needs two rows and matching labels");
  const size_t n = nlabels;
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(q1[i]) || !isfinite(q2[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "finite scores required");
  size_t* idx = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  double* xy = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!idx || !xy) {
    datamunge_free(idx);
    datamunge_free(xy);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Gram-Schmidt score plot");
  }
  for (size_t i = 0; i < n; ++i) idx[i] = i;
  gs_sort(idx, idx + n, n, labels);
  static const datamunge_plot_RGB colors[4] = {
      {37, 99, 235, 1.0}, {220, 38, 38, 1.0}, {5, 150, 105, 1.0}, {202, 138, 4, 1.0}};
  datamunge_status s = DATAMUNGE_OK;
  size_t group = 0;
  for (size_t lo = 0; lo < n && s == DATAMUNGE_OK; ++group) {
    size_t hi = lo + 1;
    while (hi < n && !gs_less(labels[idx[lo]], labels[idx[hi]])) ++hi;
    const size_t m = hi - lo;
    for (size_t k = 0; k < m; ++k) {
      xy[k] = q1[idx[lo + k]];
      xy[m + k] = q2[idx[lo + k]];
    }
    s = datamunge_plot_points(p, xy, m, xy + m, m, labels[idx[lo]], colors[group % 4], 4);
    lo = hi;
  }
  datamunge_free(idx);
  datamunge_free(xy);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                        datamunge_text_of("Ordered Gram-Schmidt coordinates: first two directions")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("q1 coordinate per observation")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("q2 coordinate per observation"));
}
