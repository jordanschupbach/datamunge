/** @file compositional.c
 *  @brief Log-ratio transforms, Aitchison-geometry summaries and zero replacement (compositional.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/compositional.h>
#include <math.h>
#include <string.h>

#define CO_AT(m, i, j) datamunge_cmat_f64_get((m), (i), (j))

datamunge_stats_CountZeroOptions datamunge_stats_CountZeroOptions_default(void) {
  datamunge_stats_CountZeroOptions o = {DATAMUNGE_STATS_COUNT_ZERO_GEOMETRIC_BAYESIAN, 0.65, 0.5, 1};
  return o;
}

/** @brief Rejects entries that are not strictly positive and finite. */
static datamunge_status co_require_positive(datamunge_cmat_f64 x, const char* who) {
  size_t i, j;
  for (i = 0; i < x.rows; ++i)
    for (j = 0; j < x.cols; ++j) {
      const double v = CO_AT(x, i, j);
      if (!(v > 0) || !isfinite(v))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "%s: parts must be strictly positive and finite (replace zeros first)", who);
    }
  return DATAMUNGE_OK;
}

/** @brief Rejects nonfinite entries. */
static datamunge_status co_require_finite(datamunge_cmat_f64 x, const char* who) {
  size_t i, j;
  for (i = 0; i < x.rows; ++i)
    for (j = 0; j < x.cols; ++j)
      if (!isfinite(CO_AT(x, i, j))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: input must be finite", who);
  return DATAMUNGE_OK;
}

/** @brief Resolves the alr reference index. */
static datamunge_status co_reference(size_t reference, size_t parts, size_t* out) {
  const size_t r = reference == DATAMUNGE_STATS_LAST_PART ? parts - 1 : reference;
  if (r >= parts) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alr: reference part out of range");
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief clr of one strided row into @p z. */
static void co_clr_row(const double* v, size_t n, ptrdiff_t stride, double* z) {
  double mean = 0;
  size_t j;
  for (j = 0; j < n; ++j) mean += log(v[(ptrdiff_t)j * stride]) / (double)n;
  for (j = 0; j < n; ++j) z[j] = log(v[(ptrdiff_t)j * stride]) - mean;
}

/** @brief clr of validated input (no checks). */
static void co_clr_unchecked(datamunge_cmat_f64 x, double* out) {
  size_t i;
  for (i = 0; i < x.rows; ++i) co_clr_row(x.data + (ptrdiff_t)i * x.row_stride, x.cols, x.col_stride, out + i * x.cols);
}

/** @brief Row softmax of finite input (no checks). */
static void co_clr_inverse_unchecked(datamunge_cmat_f64 z, double* x) {
  size_t i, j;
  for (i = 0; i < z.rows; ++i) {
    double  m = -INFINITY, s = 0;
    double* row = x + i * z.cols;
    for (j = 0; j < z.cols; ++j) {
      const double v = CO_AT(z, i, j);
      if (m < v) m = v;
    }
    for (j = 0; j < z.cols; ++j) s += (row[j] = exp(CO_AT(z, i, j) - m));
    for (j = 0; j < z.cols; ++j) row[j] /= s;
  }
}

datamunge_status datamunge_stats_closure(datamunge_cmat_f64 x, double total, double* out) {
  size_t i, j;
  if (!(total > 0) || !isfinite(total)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closure: total must be positive");
  for (i = 0; i < x.rows; ++i) {
    double s = 0;
    for (j = 0; j < x.cols; ++j) {
      const double v = CO_AT(x, i, j);
      if (!(v >= 0) || !isfinite(v))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closure: entries must be nonnegative and finite");
      s += v;
    }
    if (!(s > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "closure: every row needs a positive sum");
    for (j = 0; j < x.cols; ++j) out[i * x.cols + j] = total * CO_AT(x, i, j) / s;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_clr(datamunge_cmat_f64 x, double* out) {
  DATAMUNGE_TRY(co_require_positive(x, "clr"));
  co_clr_unchecked(x, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_clr_inverse(datamunge_cmat_f64 z, double* out) {
  DATAMUNGE_TRY(co_require_finite(z, "clr_inverse"));
  co_clr_inverse_unchecked(z, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_alr(datamunge_cmat_f64 x, size_t reference, double* out) {
  size_t r = 0, i, j, k;
  DATAMUNGE_TRY(co_require_positive(x, "alr"));
  if (x.cols < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alr: need at least 2 parts");
  DATAMUNGE_TRY(co_reference(reference, x.cols, &r));
  for (i = 0; i < x.rows; ++i)
    for (j = 0, k = 0; j < x.cols; ++j)
      if (j != r) out[i * (x.cols - 1) + k++] = log(CO_AT(x, i, j) / CO_AT(x, i, r));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_alr_inverse(datamunge_cmat_f64 z, size_t reference, double* out) {
  const size_t parts = z.cols + 1;
  size_t       r = 0, i, j, k;
  double*      c;
  DATAMUNGE_TRY(co_require_finite(z, "alr_inverse"));
  DATAMUNGE_TRY(co_reference(reference, parts, &r));
  c = (double*)datamunge_alloc((z.rows * parts + 1) * sizeof(double));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "alr_inverse: out of memory");
  for (i = 0; i < z.rows; ++i)
    for (j = 0, k = 0; j < parts; ++j) c[i * parts + j] = j == r ? 0.0 : CO_AT(z, i, k++);
  co_clr_inverse_unchecked(datamunge_cmat_f64_of(c, z.rows, parts), out);
  datamunge_free(c);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ilr_basis(size_t parts, datamunge_stats_IlrBasis basis, double* out) {
  const double d = (double)parts;
  size_t       i, j;
  if (parts < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ilr_basis: need at least 2 parts");
  memset(out, 0, parts * (parts - 1) * sizeof(double));
#define V(a, b) out[(a) * (parts - 1) + (b)]
  for (j = 0; j + 1 < parts; ++j) {
    const double k = (double)j;
    if (basis == DATAMUNGE_STATS_ILR_HELMERT) {
      const double norm = sqrt((k + 1) * (k + 2));
      for (i = 0; i <= j; ++i) V(i, j) = -1 / norm;
      V(j + 1, j) = (k + 1) / norm;
    } else {
      const double m = d - k;
      V(j, j)        = sqrt((m - 1) / m);
      for (i = j + 1; i < parts; ++i) V(i, j) = -1 / sqrt(m * (m - 1));
    }
  }
#undef V
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_balance_basis(datamunge_cmat_f64 partition, double* out) {
  const size_t parts = partition.rows;
  size_t       i, j;
  if (parts < 2 || partition.cols != parts - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "balance_basis: partition must be D x (D - 1)");
  for (j = 0; j + 1 < parts; ++j) {
    double r = 0, s = 0, scale;
    for (i = 0; i < parts; ++i) {
      const double p = CO_AT(partition, i, j);
      if (p != 1 && p != -1 && p != 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "balance_basis: entries must be -1, 0 or 1");
      r += p == 1;
      s += p == -1;
    }
    if (r == 0 || s == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "balance_basis: each balance needs parts on both sides");
    scale = sqrt(r * s / (r + s));
    for (i = 0; i < parts; ++i) {
      const double p              = CO_AT(partition, i, j);
      out[i * (parts - 1) + j] = p == 1 ? scale / r : p == -1 ? -scale / s : 0.0;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ilr(datamunge_cmat_f64 x, datamunge_cmat_f64 basis, double* out) {
  size_t  i, j, k;
  double* c;
  if (basis.rows != x.cols || basis.cols + 1 != x.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ilr: basis must be D x (D - 1)");
  DATAMUNGE_TRY(co_require_positive(x, "clr"));
  c = (double*)datamunge_alloc((x.rows * x.cols + 1) * sizeof(double));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "ilr: out of memory");
  co_clr_unchecked(x, c);
  for (i = 0; i < x.rows; ++i)
    for (k = 0; k < basis.cols; ++k) {
      double z = 0.0;
      for (j = 0; j < x.cols; ++j) z += c[i * x.cols + j] * CO_AT(basis, j, k);
      out[i * basis.cols + k] = z;
    }
  datamunge_free(c);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ilr_inverse(datamunge_cmat_f64 z, datamunge_cmat_f64 basis, double* out) {
  size_t  i, j, k;
  double* c;
  if (basis.cols != z.cols || basis.rows != z.cols + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ilr_inverse: basis must be D x (D - 1) with D - 1 = coordinates");
  DATAMUNGE_TRY(co_require_finite(z, "ilr_inverse"));
  c = (double*)datamunge_alloc((z.rows * basis.rows + 1) * sizeof(double));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "ilr_inverse: out of memory");
  for (i = 0; i < z.rows; ++i)
    for (j = 0; j < basis.rows; ++j) {
      double v = 0.0;
      for (k = 0; k < z.cols; ++k) v += CO_AT(z, i, k) * CO_AT(basis, j, k);
      c[i * basis.rows + j] = v;
    }
  /* clr_inverse re-checks finiteness of the product, as the C++ composition did. */
  {
    const datamunge_status st = datamunge_stats_clr_inverse(datamunge_cmat_f64_of(c, z.rows, basis.rows), out);
    datamunge_free(c);
    return st;
  }
}

datamunge_status datamunge_stats_aitchison_distance(const double* a, size_t a_size, const double* b, size_t b_size,
                                                    double* out) {
  double *za, s = 0;
  size_t  j;
  if (a_size != b_size || a_size == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "aitchison_distance: compositions must have the same nonzero length");
  for (j = 0; j < a_size; ++j)
    if (!(a[j] > 0) || !(b[j] > 0) || !isfinite(a[j]) || !isfinite(b[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "aitchison_distance: parts must be strictly positive and finite");
  za = (double*)datamunge_alloc(2 * a_size * sizeof(double));
  if (!za) return datamunge_error(DATAMUNGE_NO_MEMORY, "aitchison_distance: out of memory");
  co_clr_row(a, a_size, 1, za);
  co_clr_row(b, a_size, 1, za + a_size);
  for (j = 0; j < a_size; ++j) s += (za[j] - za[a_size + j]) * (za[j] - za[a_size + j]);
  datamunge_free(za);
  *out = sqrt(s);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_aitchison_distances(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows, d = x.cols;
  size_t       i, k, j;
  double*      c;
  DATAMUNGE_TRY(co_require_positive(x, "clr"));
  c = (double*)datamunge_alloc((n * d + 1) * sizeof(double));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "aitchison_distances: out of memory");
  co_clr_unchecked(x, c);
  for (i = 0; i < n; ++i) out[i * n + i] = 0.0;
  for (i = 0; i < n; ++i)
    for (k = i + 1; k < n; ++k) {
      double s = 0;
      for (j = 0; j < d; ++j) s += (c[i * d + j] - c[k * d + j]) * (c[i * d + j] - c[k * d + j]);
      out[i * n + k] = out[k * n + i] = sqrt(s);
    }
  datamunge_free(c);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_compositional_center(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows, d = x.cols;
  size_t       i, j;
  double *     c, *mean;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "compositional_center: no rows");
  DATAMUNGE_TRY(co_require_positive(x, "clr"));
  c = (double*)datamunge_alloc((n * d + d + 1) * sizeof(double));
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "compositional_center: out of memory");
  mean = c + n * d;
  co_clr_unchecked(x, c);
  for (j = 0; j < d; ++j) mean[j] = 0.0;
  for (i = 0; i < n; ++i)
    for (j = 0; j < d; ++j) mean[j] += c[i * d + j] / (double)n;
  {
    const datamunge_status st = datamunge_stats_clr_inverse(datamunge_cmat_f64_of(mean, 1, d), out);
    datamunge_free(c);
    return st;
  }
}

datamunge_status datamunge_stats_variation_matrix(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows, d = x.cols;
  size_t       i, j, k;
  DATAMUNGE_TRY(co_require_positive(x, "variation_matrix"));
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "variation_matrix: need at least 2 rows");
  for (j = 0; j < d; ++j) out[j * d + j] = 0.0;
  for (j = 0; j < d; ++j)
    for (k = j + 1; k < d; ++k) {
      double m = 0, s = 0;
      for (i = 0; i < n; ++i) m += log(CO_AT(x, i, j) / CO_AT(x, i, k)) / (double)n;
      for (i = 0; i < n; ++i) {
        const double e = log(CO_AT(x, i, j) / CO_AT(x, i, k)) - m;
        s += e * e;
      }
      out[j * d + k] = out[k * d + j] = s / (double)(n - 1);
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_total_variance(datamunge_cmat_f64 x, double* out) {
  const size_t     d = x.cols;
  double *         t, s = 0;
  size_t           j;
  datamunge_status st;
  t = (double*)datamunge_alloc((d * d + 1) * sizeof(double));
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "total_variance: out of memory");
  st = datamunge_stats_variation_matrix(x, t);
  if (st == DATAMUNGE_OK) {
    for (j = 0; j < d * d; ++j) s += t[j];
    *out = s / (2 * (double)d);
  }
  datamunge_free(t);
  return st;
}

datamunge_status datamunge_stats_multiplicative_replacement(datamunge_cmat_f64 x, const double* detection_limits,
                                                            size_t limit_count, double fraction, double* out) {
  const size_t     n = x.rows, d = x.cols;
  double *         totals, mean_total = 0;
  int              closed = 1;
  size_t           i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (!(fraction > 0 && fraction <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiplicative_replacement: fraction must be in (0, 1]");
  if (limit_count != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiplicative_replacement: one detection limit per column");
  totals = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!totals) return datamunge_error(DATAMUNGE_NO_MEMORY, "multiplicative_replacement: out of memory");
  for (i = 0; i < n; ++i) {
    totals[i] = 0.0;
    for (j = 0; j < d; ++j) {
      const double v = CO_AT(x, i, j);
      if (!(v >= 0) || !isfinite(v)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiplicative_replacement: data must be nonnegative and finite");
        goto done;
      }
      totals[i] += v;
    }
  }
  /* Closed data (all row totals equal, as zCompositions tests) keep their total. */
  if (n) {
    double sum = 0.0;
    for (i = 0; i < n; ++i) sum += totals[i];
    mean_total = sum / (double)n;
  }
  for (i = 0; i < n && closed; ++i) closed = fabs(totals[i] - mean_total) < pow(2.0, -52 * 0.3);
  for (i = 0; i < n; ++i)
    for (j = 0; j < d; ++j) out[i * d + j] = CO_AT(x, i, j);
  for (i = 0; i < n; ++i) {
    double  sum_delta = 0, adjustment, s = 0;
    double* row = out + i * d;
    for (j = 0; j < d; ++j)
      if (CO_AT(x, i, j) == 0) {
        if (!(detection_limits[j] > 0) || !isfinite(detection_limits[j])) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "multiplicative_replacement: detection limits for zeros must be positive");
          goto done;
        }
        sum_delta += fraction * detection_limits[j];
      }
    adjustment = 1 - sum_delta / totals[i];
    if (!(adjustment > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiplicative_replacement: replacements reach the row total");
      goto done;
    }
    for (j = 0; j < d; ++j) {
      if (CO_AT(x, i, j) == 0) row[j] = fraction * detection_limits[j] / adjustment;
      s += row[j];
    }
    if (closed)
      for (j = 0; j < d; ++j) row[j] *= totals[0] / s;
  }
done:
  datamunge_free(totals);
  return st;
}

datamunge_status datamunge_stats_count_zero_replacement(datamunge_cmat_f64 counts,
                                                        const datamunge_stats_CountZeroOptions* options, double* out) {
  const size_t     n = counts.rows, d = counts.cols;
  double *         buf, *row_sum, *col_sum, *colmin, *t;
  size_t           i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (n < 2 || d < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_zero_replacement: need at least 2 rows and 2 columns");
  buf = (double*)datamunge_alloc((n + 3 * d) * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "count_zero_replacement: out of memory");
  row_sum = buf;
  col_sum = buf + n;
  colmin  = col_sum + d;
  t       = colmin + d;
  for (i = 0; i < n; ++i) row_sum[i] = 0.0;
  for (j = 0; j < d; ++j) col_sum[j] = 0.0, colmin[j] = INFINITY;
  for (i = 0; i < n; ++i)
    for (j = 0; j < d; ++j) {
      const double v = CO_AT(counts, i, j);
      if (!(v >= 0) || !isfinite(v)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_zero_replacement: counts must be nonnegative and finite");
        goto done;
      }
      row_sum[i] += v, col_sum[j] += v;
    }
  for (i = 0; i < n; ++i)
    if (!(row_sum[i] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_zero_replacement: every row needs a positive total");
      goto done;
    }
  for (j = 0; j < d; ++j)
    if (!(col_sum[j] > 0)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "count_zero_replacement: a column is entirely zero");
      goto done;
    }
  for (i = 0; i < n; ++i)
    for (j = 0; j < d; ++j)
      if (CO_AT(counts, i, j) > 0) {
        const double p = CO_AT(counts, i, j) / row_sum[i];
        if (p < colmin[j]) colmin[j] = p;
      }
  for (i = 0; i < n * d; ++i) out[i] = 0.0;
  for (i = 0; i < n; ++i) {
    double  tsum = 0, s = 0, replaced = 0;
    int     any_zero = 0;
    double* row      = out + i * d;
    for (j = 0; j < d; ++j) tsum += (t[j] = col_sum[j] - CO_AT(counts, i, j));
    for (j = 0; j < d; ++j) t[j] /= tsum;
    switch (options->method) {
    case DATAMUNGE_STATS_COUNT_ZERO_GEOMETRIC_BAYESIAN: {
      double lg = 0;
      for (j = 0; j < d; ++j) {
        if (!(t[j] > 0)) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "count_zero_replacement: GBM needs positive prior proportions");
          goto done;
        }
        lg += log(t[j]) / (double)d;
      }
      s = exp(-lg);
      break;
    }
    case DATAMUNGE_STATS_COUNT_ZERO_SQUARE_ROOT: s = sqrt(row_sum[i]); break;
    case DATAMUNGE_STATS_COUNT_ZERO_BAYES_LAPLACE: s = (double)d; break;
    case DATAMUNGE_STATS_COUNT_ZERO_MULTIPLICATIVE: break;
    }
    for (j = 0; j < d; ++j) {
      double r;
      if (CO_AT(counts, i, j) > 0) continue;
      any_zero = 1;
      r        = options->method == DATAMUNGE_STATS_COUNT_ZERO_MULTIPLICATIVE
                     ? options->fraction * options->threshold / row_sum[i]
                     : t[j] * s / (row_sum[i] + s);
      if (options->adjust && r > colmin[j]) r = options->fraction * colmin[j];
      row[j] = r, replaced += r;
    }
    for (j = 0; j < d; ++j)
      if (CO_AT(counts, i, j) > 0) row[j] = (any_zero ? 1 - replaced : 1.0) * CO_AT(counts, i, j) / row_sum[i];
  }
done:
  datamunge_free(buf);
  return st;
}
