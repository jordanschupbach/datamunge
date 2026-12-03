/** @file multi_objective.c
 *  @brief Dominance, fronts, hypervolume and SBX / polynomial mutation. */
#include <datamunge/optim/multi_objective.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

int datamunge_optim_dominates(const double* a, const double* b, size_t m) {
  int strictly_better_somewhere = 0;
  for (size_t k = 0; k < m; ++k) {
    if (a[k] > b[k]) return 0;
    if (a[k] < b[k]) strictly_better_somewhere = 1;
  }
  return strictly_better_somewhere;
}

void datamunge_optim_non_dominated_front(const double* const* objectives, const size_t* sizes, size_t n,
                                         size_t* indices, size_t* count) {
  size_t c = 0;
  for (size_t i = 0; i < n; ++i) {
    int dominated = 0;
    for (size_t j = 0; j < n; ++j)
      if (i != j && datamunge_optim_dominates(objectives[j], objectives[i], sizes[j])) {
        dominated = 1;
        break;
      }
    if (!dominated) indices[c++] = i;
  }
  *count = c;
}

/* Lexicographic (x, y) merge sort. */
static int pair_less(const double* a, const double* b) { return a[0] < b[0] || (!(b[0] < a[0]) && a[1] < b[1]); }

static void sort_pairs(double* p, double* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_pairs(p, tmp, h);
  sort_pairs(p + 2 * h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    const double* src = pair_less(p + 2 * j, p + 2 * i) ? p + 2 * j++ : p + 2 * i++;
    tmp[2 * k] = src[0];
    tmp[2 * k + 1] = src[1];
    ++k;
  }
  while (i < h) {
    tmp[2 * k] = p[2 * i];
    tmp[2 * k + 1] = p[2 * i + 1];
    ++k, ++i;
  }
  while (j < n) {
    tmp[2 * k] = p[2 * j];
    tmp[2 * k + 1] = p[2 * j + 1];
    ++k, ++j;
  }
  memcpy(p, tmp, 2 * n * sizeof(double));
}

/* Area dominated by 2-D points inside the reference box (p is sorted in place; tmp holds 2n). */
static double hypervolume_2d(double* p, double* tmp, size_t n, double r0, double r1) {
  sort_pairs(p, tmp, n);
  double area = 0, floor_y = r1;
  for (size_t i = 0; i < n; ++i)
    if (p[2 * i + 1] < floor_y) area += (r0 - p[2 * i]) * (floor_y - p[2 * i + 1]), floor_y = p[2 * i + 1];
  return area;
}

/* Merge sort of row pointers by their third objective. */
static void sort_by_z(const double** a, const double** tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_by_z(a, tmp, h);
  sort_by_z(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j][2] < a[i][2] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

datamunge_status datamunge_optim_hypervolume(const double* const* objectives, const size_t* sizes, size_t n,
                                             const double* reference, size_t m, double* out) {
  if (m != 2 && m != 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypervolume: exact hypervolume supports 2 or 3 objectives");
  for (size_t k = 0; k < m; ++k)
    if (!isfinite(reference[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypervolume: non-finite reference");
  const double** inside = (const double**)datamunge_alloc(2 * (n ? n : 1) * sizeof(const double*));
  double* pts = (double*)datamunge_alloc(4 * (n ? n : 1) * sizeof(double));
  if (!inside || !pts) {
    datamunge_free((void*)inside);
    datamunge_free(pts);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  size_t ni = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
    const double* y = objectives[i];
    if (sizes[i] != m) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypervolume: objective length differs from the reference");
      break;
    }
    int in = 1;
    for (size_t k = 0; k < m; ++k) {
      if (!isfinite(y[k])) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hypervolume: non-finite objective");
        break;
      }
      in = in && y[k] < reference[k];
    }
    if (status == DATAMUNGE_OK && in) inside[ni++] = y;
  }
  if (status == DATAMUNGE_OK) {
    double* tmp = pts + 2 * (n ? n : 1);
    if (m == 2) {
      for (size_t i = 0; i < ni; ++i) {
        pts[2 * i] = inside[i][0];
        pts[2 * i + 1] = inside[i][1];
      }
      *out = hypervolume_2d(pts, tmp, ni, reference[0], reference[1]);
    } else {
      /* Sweep along the third objective: between consecutive levels the dominated slice is the
         2-D hypervolume of every point at or below the lower level. */
      sort_by_z(inside, inside + (n ? n : 1), ni);
      double volume = 0;
      double* slice = (double*)datamunge_alloc(2 * (ni ? ni : 1) * sizeof(double));
      if (!slice) {
        status = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      } else {
        for (size_t i = 0; i < ni; ++i) {
          slice[2 * i] = inside[i][0];
          slice[2 * i + 1] = inside[i][1];
          const double next = i + 1 < ni ? inside[i + 1][2] : reference[2];
          if (next > inside[i][2]) {
            memcpy(pts, slice, 2 * (i + 1) * sizeof(double));
            volume += hypervolume_2d(pts, tmp, i + 1, reference[0], reference[1]) * (next - inside[i][2]);
          }
        }
        datamunge_free(slice);
        *out = volume;
      }
    }
  }
  datamunge_free((void*)inside);
  datamunge_free(pts);
  return status;
}

#define MO_EPS 1e-14

static double clampd(double v, double lo, double hi) { return v < lo ? lo : (v > hi ? hi : v); }

datamunge_status datamunge_optim_sbx_crossover(const double* p1, const double* p2, double* c1, double* c2, size_t n,
                                               const double* lower, const double* upper, double crossover_rate,
                                               double eta_c, datamunge_random_Source* source) {
  if (c1 != p1) memmove(c1, p1, n * sizeof(double));
  if (c2 != p2) memmove(c2, p2, n * sizeof(double));
  double u = 0;
  DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
  if (u > crossover_rate) return DATAMUNGE_OK; /* parents pass through unchanged */
  const double exp1 = 1.0 / (eta_c + 1.0);
  for (size_t j = 0; j < n; ++j) {
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
    if (u > 0.5) continue;                       /* per-variable crossover probability */
    if (fabs(p1[j] - p2[j]) <= MO_EPS) continue; /* identical genes: nothing to spread */
    const double lo = lower[j], hi = upper[j];
    const double y1 = p2[j] < p1[j] ? p2[j] : p1[j];
    const double y2 = p1[j] < p2[j] ? p2[j] : p1[j];
    double rand = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &rand));
    /* Child 1 (spread toward the lower bound). */
    double beta = 1.0 + 2.0 * (y1 - lo) / (y2 - y1);
    double alpha = 2.0 - pow(beta, -(eta_c + 1.0));
    double betaq = (rand <= 1.0 / alpha) ? pow(rand * alpha, exp1) : pow(1.0 / (2.0 - rand * alpha), exp1);
    double child1 = 0.5 * ((y1 + y2) - betaq * (y2 - y1));
    /* Child 2 (spread toward the upper bound). */
    beta = 1.0 + 2.0 * (hi - y2) / (y2 - y1);
    alpha = 2.0 - pow(beta, -(eta_c + 1.0));
    betaq = (rand <= 1.0 / alpha) ? pow(rand * alpha, exp1) : pow(1.0 / (2.0 - rand * alpha), exp1);
    double child2 = 0.5 * ((y1 + y2) + betaq * (y2 - y1));
    child1 = clampd(child1, lo, hi);
    child2 = clampd(child2, lo, hi);
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
    if (u <= 0.5) { /* random parent-to-child assignment */
      const double t = child1;
      child1 = child2;
      child2 = t;
    }
    c1[j] = child1;
    c2[j] = child2;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_polynomial_mutation(double* x, size_t n, const double* lower, const double* upper,
                                                     double mutation_rate, double eta_m,
                                                     datamunge_random_Source* source) {
  const double mut_pow = 1.0 / (eta_m + 1.0);
  for (size_t j = 0; j < n; ++j) {
    double u = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &u));
    if (u > mutation_rate) continue;
    const double lo = lower[j], hi = upper[j];
    const double span = hi - lo;
    if (span <= MO_EPS) continue;
    const double y = x[j];
    const double delta1 = (y - lo) / span;
    const double delta2 = (hi - y) / span;
    double rnd = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(source, &rnd));
    double deltaq;
    if (rnd < 0.5) {
      const double xy = 1.0 - delta1;
      const double val = 2.0 * rnd + (1.0 - 2.0 * rnd) * pow(xy, eta_m + 1.0);
      deltaq = pow(val, mut_pow) - 1.0;
    } else {
      const double xy = 1.0 - delta2;
      const double val = 2.0 * (1.0 - rnd) + 2.0 * (rnd - 0.5) * pow(xy, eta_m + 1.0);
      deltaq = 1.0 - pow(val, mut_pow);
    }
    x[j] = clampd(y + deltaq * span, lo, hi);
  }
  return DATAMUNGE_OK;
}
