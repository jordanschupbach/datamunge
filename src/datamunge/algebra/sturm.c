/** @file sturm.c
 *  @brief Sturm sequences, real-root counting, isolation and refinement.
 */
#include <datamunge/algebra/sturm.h>

#include "detail/poly_buf.h"

#include <math.h>
#include <string.h>

void datamunge_algebra_SturmSequence_free(datamunge_algebra_SturmSequence* seq) {
  if (!seq) return;
  datamunge_free(seq->coefficients);
  datamunge_free(seq->offsets);
  memset(seq, 0, sizeof *seq);
}

void datamunge_algebra_RealRootIntervals_free(datamunge_algebra_RealRootIntervals* intervals) {
  if (!intervals) return;
  datamunge_free(intervals->lower);
  datamunge_free(intervals->upper);
  memset(intervals, 0, sizeof *intervals);
}

/** @brief Grows an array of @p elem-byte items to hold at least @p need. */
static datamunge_status grow(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 8;
  while (next < need) next *= 2;
  void* p = datamunge_realloc(*data, next * elem);
  if (!p) return dm_poly_no_memory();
  *data = p;
  *cap = next;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_sturm_sequence(const double* c, size_t n, datamunge_algebra_SturmSequence* out) {
  dm_poly* seq = NULL;
  size_t count = 0, cap = 0;
  datamunge_status s = grow((void**)&seq, &cap, 2, sizeof(dm_poly));
  if (s == DATAMUNGE_OK) {
    seq[0] = (dm_poly)DM_POLY_INIT;
    seq[1] = (dm_poly)DM_POLY_INIT;
    count = 2;
    s = dm_poly_from(&seq[0], c, n);
    if (s == DATAMUNGE_OK) s = dm_poly_derivative(&seq[1], &seq[0]);
  }
  while (s == DATAMUNGE_OK && !dm_poly_is_zero(&seq[count - 1]) && dm_poly_degree(&seq[count - 1]) > 0) {
    s = grow((void**)&seq, &cap, count + 1, sizeof(dm_poly));
    if (s != DATAMUNGE_OK) break;
    seq[count] = (dm_poly)DM_POLY_INIT;
    ++count;
    s = dm_poly_divmod(NULL, &seq[count - 1], &seq[count - 3], &seq[count - 2]);
    if (s == DATAMUNGE_OK) s = dm_poly_negate(&seq[count - 1], &seq[count - 1]);
  }
  if (s == DATAMUNGE_OK) {
    size_t total = 0;
    for (size_t i = 0; i < count; ++i) total += seq[i].n;
    out->coefficients = (double*)datamunge_alloc(total * sizeof(double));
    out->offsets = (size_t*)datamunge_alloc((count + 1) * sizeof(size_t));
    out->count = count;
    if (!out->coefficients || !out->offsets) {
      datamunge_algebra_SturmSequence_free(out);
      s = dm_poly_no_memory();
    } else {
      size_t at = 0;
      for (size_t i = 0; i < count; ++i) {
        out->offsets[i] = at;
        memcpy(out->coefficients + at, seq[i].c, seq[i].n * sizeof(double));
        at += seq[i].n;
      }
      out->offsets[count] = at;
    }
  }
  for (size_t i = 0; i < count; ++i) dm_poly_free(&seq[i]);
  datamunge_free(seq);
  return s;
}

int datamunge_algebra_sturm_sign_changes(const datamunge_algebra_SturmSequence* seq, double x) {
  int changes = 0;
  int prev_sign = 0;
  for (size_t i = 0; i < seq->count; ++i) {
    const double v = datamunge_algebra_polynomial_evaluate(seq->coefficients + seq->offsets[i],
                                                           seq->offsets[i + 1] - seq->offsets[i], x);
    if (v == 0.0) continue;
    const int s = v > 0 ? 1 : -1;
    if (prev_sign != 0 && s != prev_sign) ++changes;
    prev_sign = s;
  }
  return changes;
}

/** @brief Reads (c, n) as a trimmed polynomial without copying. */
static void view(const double** c, size_t* n) {
  static const double zero[1] = {0.0};
  if (!*n) {
    *c = zero;
    *n = 1;
  }
  *n = datamunge_algebra_polynomial_trim(*c, *n);
}

double datamunge_algebra_cauchy_root_bound(const double* c, size_t nc) {
  view(&c, &nc);
  const int n = (int)nc - 1;
  if (n <= 0) return 0.0;
  const double lead = fabs(c[n]);
  double max_ratio = 0.0;
  for (int i = 0; i < n; ++i) {
    const double r = fabs(c[i]) / lead;
    max_ratio = max_ratio < r ? r : max_ratio;
  }
  return 1.0 + max_ratio;
}

/** @brief sturm_root_count over a prebuilt sequence. */
static int root_count(const datamunge_algebra_SturmSequence* seq, double a, double b) {
  return datamunge_algebra_sturm_sign_changes(seq, a) - datamunge_algebra_sturm_sign_changes(seq, b);
}

datamunge_status datamunge_algebra_sturm_root_count(const double* c, size_t n, double a, double b, int* out) {
  datamunge_algebra_SturmSequence seq;
  DATAMUNGE_TRY(datamunge_algebra_sturm_sequence(c, n, &seq));
  *out = root_count(&seq, a, b);
  datamunge_algebra_SturmSequence_free(&seq);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_isolate_real_roots(const double* c, size_t n,
                                                      datamunge_algebra_RealRootIntervals* out) {
  view(&c, &n);
  out->lower = NULL;
  out->upper = NULL;
  out->count = 0;
  if (n <= 1) return DATAMUNGE_OK;
  datamunge_algebra_SturmSequence seq;
  DATAMUNGE_TRY(datamunge_algebra_sturm_sequence(c, n, &seq));
  const double bound = datamunge_algebra_cauchy_root_bound(c, n);
  double* stack = NULL; /* (lo, hi) pairs */
  size_t depth = 0, stack_cap = 0, lower_cap = 0, upper_cap = 0;
  datamunge_status s = grow((void**)&stack, &stack_cap, 2, sizeof(double));
  if (s == DATAMUNGE_OK) {
    stack[0] = -bound;
    stack[1] = bound;
    depth = 1;
  }
  while (s == DATAMUNGE_OK && depth > 0) {
    --depth;
    const double lo = stack[2 * depth], hi = stack[2 * depth + 1];
    const int count = root_count(&seq, lo, hi);
    if (count == 0) continue;
    if (count == 1) {
      s = grow((void**)&out->lower, &lower_cap, out->count + 1, sizeof(double));
      if (s == DATAMUNGE_OK) s = grow((void**)&out->upper, &upper_cap, out->count + 1, sizeof(double));
      if (s != DATAMUNGE_OK) break;
      out->lower[out->count] = lo;
      out->upper[out->count] = hi;
      ++out->count;
      continue;
    }
    const double mid = (lo + hi) / 2.0;
    s = grow((void**)&stack, &stack_cap, 2 * (depth + 2), sizeof(double));
    if (s != DATAMUNGE_OK) break;
    stack[2 * depth] = lo;
    stack[2 * depth + 1] = mid;
    stack[2 * depth + 2] = mid;
    stack[2 * depth + 3] = hi;
    depth += 2;
  }
  datamunge_free(stack);
  datamunge_algebra_SturmSequence_free(&seq);
  if (s != DATAMUNGE_OK) datamunge_algebra_RealRootIntervals_free(out);
  return s;
}

double datamunge_algebra_refine_root(const double* c, size_t n, double lo, double hi, double tolerance) {
  view(&c, &n);
  double flo = datamunge_algebra_polynomial_evaluate(c, n, lo);
  while (hi - lo > tolerance) {
    const double mid = (lo + hi) / 2.0;
    const double fmid = datamunge_algebra_polynomial_evaluate(c, n, mid);
    if (fmid == 0.0) return mid;
    if ((fmid > 0) == (flo > 0)) {
      lo = mid;
      flo = fmid;
    } else {
      hi = mid;
    }
  }
  return (lo + hi) / 2.0;
}

datamunge_status datamunge_algebra_real_roots(const double* c, size_t n, double tolerance, double** out,
                                              size_t* count) {
  datamunge_algebra_RealRootIntervals iv;
  DATAMUNGE_TRY(datamunge_algebra_isolate_real_roots(c, n, &iv));
  double* roots = NULL;
  if (iv.count) {
    roots = (double*)datamunge_alloc(iv.count * sizeof(double));
    if (!roots) {
      datamunge_algebra_RealRootIntervals_free(&iv);
      return dm_poly_no_memory();
    }
    for (size_t i = 0; i < iv.count; ++i) roots[i] = datamunge_algebra_refine_root(c, n, iv.lower[i], iv.upper[i], tolerance);
  }
  *out = roots;
  *count = iv.count;
  datamunge_algebra_RealRootIntervals_free(&iv);
  return DATAMUNGE_OK;
}
