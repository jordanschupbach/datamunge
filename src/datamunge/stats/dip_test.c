/** @file dip_test.c
 *  @brief AS 217 dip computation (with the diptest package's corrections) and uniform calibration. */
#include <datamunge/stats/dip_test.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Merge sort of doubles by `<` (stable). */
static void merge_sort(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(a, tmp, h);
  merge_sort(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

static double dmax(double a, double b) { return a < b ? b : a; }

/* Dip of sorted one-based data x[1..n], times 2n; work holds 4n + 6 ints. */
static double dip_kernel(const double* x, int n, int* work, int* low_out, int* high_out) {
  int low = 1, high = n;
  double dip = 1;
  *low_out = low;
  *high_out = high;
  if (n < 2 || x[n] == x[1]) return dip;
  int *mn = work, *mj = work + (n + 1), *gcm = work + 2 * (n + 1), *lcm = work + 3 * (n + 1) + 1;
  /* Indices for the greatest convex minorant. */
  mn[1] = 1;
  for (int j = 2; j <= n; ++j) {
    mn[j] = j - 1;
    for (;;) {
      const int mnj = mn[j], mnmnj = mn[mnj];
      if (mnj == 1 || (x[j] - x[mnj]) * (mnj - mnmnj) < (x[mnj] - x[mnmnj]) * (j - mnj)) break;
      mn[j] = mnmnj;
    }
  }
  /* Indices for the least concave majorant. */
  mj[n] = n;
  for (int k = n - 1; k >= 1; --k) {
    mj[k] = k + 1;
    for (;;) {
      const int mjk = mj[k], mjmjk = mj[mjk];
      if (mjk == n || (x[k] - x[mjk]) * (mjk - mjmjk) < (x[mjk] - x[mjmjk]) * (k - mjk)) break;
      mj[k] = mjmjk;
    }
  }
  for (;;) {
    int i;
    gcm[1] = high;
    for (i = 1; gcm[i] > low; ++i) gcm[i + 1] = mn[gcm[i]];
    const int l_gcm = i;
    int ig = l_gcm, ix = ig - 1;
    lcm[1] = low;
    for (i = 1; lcm[i] < high; ++i) lcm[i + 1] = mj[lcm[i]];
    const int l_lcm = i;
    int ih = l_lcm, iv = 2;
    long double d = 0;
    if (l_gcm != 2 || l_lcm != 2) {
      do {
        long double dx;
        const int gcmix = gcm[ix], lcmiv = lcm[iv];
        if (gcmix > lcmiv) {
          const int gcmi1 = gcm[ix + 1];
          dx = (lcmiv - gcmi1 + 1) -
               ((long double)x[lcmiv] - x[gcmi1]) * (gcmix - gcmi1) / (x[gcmix] - x[gcmi1]);
          ++iv;
          if (dx >= d) {
            d = dx;
            ig = ix + 1;
            ih = iv - 1;
          }
        } else {
          const int lcmiv1 = lcm[iv - 1];
          dx = ((long double)x[gcmix] - x[lcmiv1]) * (lcmiv - lcmiv1) / (x[lcmiv] - x[lcmiv1]) -
               (gcmix - lcmiv1 - 1);
          --ix;
          if (dx >= d) {
            d = dx;
            ig = ix + 1;
            ih = iv;
          }
        }
        ix = ix < 1 ? 1 : ix;
        iv = l_lcm < iv ? l_lcm : iv;
      } while (gcm[ix] != lcm[iv]);
    } else {
      d = 1;
    }
    if (d < dip) break;
    /* Dips of the convex minorant and concave majorant on the current modal interval. */
    double dip_l = 0, dip_u = 0;
    for (int j = ig; j < l_gcm; ++j) {
      double max_t = 1;
      const int jb = gcm[j + 1], je = gcm[j];
      if (je - jb > 1 && x[je] != x[jb]) {
        const double c = (je - jb) / (x[je] - x[jb]);
        for (int jj = jb; jj <= je; ++jj) max_t = dmax(max_t, (jj - jb + 1) - (x[jj] - x[jb]) * c);
      }
      dip_l = dmax(dip_l, max_t);
    }
    for (int j = ih; j < l_lcm; ++j) {
      double max_t = 1;
      const int jb = lcm[j], je = lcm[j + 1];
      if (je - jb > 1 && x[je] != x[jb]) {
        const double c = (je - jb) / (x[je] - x[jb]);
        for (int jj = jb; jj <= je; ++jj) max_t = dmax(max_t, (x[jj] - x[jb]) * c - (jj - jb - 1));
      }
      dip_u = dmax(dip_u, max_t);
    }
    dip = dmax(dip, dmax(dip_u, dip_l));
    *low_out = low;
    *high_out = high;
    if (low == gcm[ig] && high == lcm[ih]) break;
    low = gcm[ig];
    high = lcm[ih];
    *low_out = low;
    *high_out = high;
  }
  return dip;
}

/* Dip of one_based[1..n] (sorted); one_based[0] is a dummy. */
static datamunge_stats_DipStatistic dip_of_sorted(const double* one_based, int n, int* work) {
  int low = 1, high = 1;
  const double dip = dip_kernel(one_based, n, work, &low, &high);
  datamunge_stats_DipStatistic s;
  s.statistic = dip / (2.0 * n);
  s.modal_lower = one_based[low];
  s.modal_upper = one_based[high];
  return s;
}

/* Sorted one-based copy of x, plus the kernel work area. */
static datamunge_status sorted_dip(const double* x, size_t n, datamunge_stats_DipStatistic* out) {
  double* buf = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  int* work = (int*)datamunge_alloc((4 * n + 6) * sizeof(int));
  if (!buf || !work) {
    datamunge_free(buf);
    datamunge_free(work);
    return no_memory();
  }
  buf[0] = 0.0;
  memcpy(buf + 1, x, n * sizeof(double));
  merge_sort(buf + 1, buf + 1 + n, n);
  *out = dip_of_sorted(buf, (int)n, work);
  datamunge_free(buf);
  datamunge_free(work);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_dip_statistic(const double* x, size_t n, datamunge_stats_DipStatistic* out) {
  int finite = n > 0;
  for (size_t i = 0; i < n && finite; ++i) finite = isfinite(x[i]);
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dip_statistic: need nonempty finite values");
  return sorted_dip(x, n, out);
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_dip_test(const double* x, size_t n, const datamunge_stats_DipTestOptions* options,
                                          datamunge_stats_DipTestResult* out) {
  if (n < 4) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dip_test: need at least four observations");
  if (options->replicates == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dip_test: need at least one replicate");
  datamunge_stats_DipTestResult result;
  DATAMUNGE_TRY(datamunge_stats_dip_statistic(x, n, &result.dip));
  result.replicates = options->replicates;
  datamunge_random_MersenneTwister64* engine =
      (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(datamunge_random_MersenneTwister64));
  double* buf = (double*)datamunge_alloc((2 * n + 1) * sizeof(double));
  int* work = (int*)datamunge_alloc((4 * n + 6) * sizeof(int));
  if (!engine || !buf || !work) {
    datamunge_free(engine);
    datamunge_free(buf);
    datamunge_free(work);
    return no_memory();
  }
  datamunge_random_MersenneTwister64_seed(engine, options->seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  buf[0] = 0.0;
  size_t exceed = 0;
  for (size_t b = 0; b < options->replicates; ++b) {
    for (size_t i = 0; i < n; ++i) datamunge_random_uniform01(&source, &buf[1 + i]);
    merge_sort(buf + 1, buf + 1 + n, n);
    exceed += dip_of_sorted(buf, (int)n, work).statistic >= result.dip.statistic;
  }
  result.p_value = (1.0 + (double)exceed) / (1.0 + (double)options->replicates);
  datamunge_free(engine);
  datamunge_free(buf);
  datamunge_free(work);
  *out = result;
  return DATAMUNGE_OK;
}
