/** @file structured_svm_analysis.c
 *  @brief Seeded Gaussian cohorts and two-feature decision grids (C port of
 *         structured_svm_analysis.cpp). */
#include <datamunge/algorithms/structured_svm_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

void datamunge_algorithms_StructuredSVMCohort_free(datamunge_algorithms_StructuredSVMCohort* cohort) {
  if (!cohort) return;
  datamunge_free(cohort->features);
  datamunge_free(cohort->labels);
  memset(cohort, 0, sizeof *cohort);
}

void datamunge_algorithms_StructuredSVMRegions_free(datamunge_algorithms_StructuredSVMRegions* regions) {
  if (!regions) return;
  datamunge_free(regions->x);
  datamunge_free(regions->y);
  datamunge_free(regions->counts);
  memset(regions, 0, sizeof *regions);
}

datamunge_status datamunge_algorithms_structured_svm_example_cohort(size_t per_class, uint64_t seed,
                                                                    datamunge_algorithms_StructuredSVMCohort* out) {
  if (per_class > 100000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SVM cohort count");
  datamunge_algorithms_StructuredSVMCohort r;
  r.rows = 3 * per_class;
  r.features = (double*)datamunge_alloc((r.rows ? r.rows : 1) * 2 * sizeof(double));
  r.labels = (int*)datamunge_alloc((r.rows ? r.rows : 1) * sizeof(int));
  if (!r.features || !r.labels) {
    datamunge_algorithms_StructuredSVMCohort_free(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SVM cohort: out of memory");
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  static const double centers[3][2] = {{0, 0}, {6, 0}, {3, 6}};
  size_t row = 0;
  for (int c = 0; c < 3; ++c)
    for (size_t i = 0; i < per_class; ++i, ++row) {
      double jx = 0, jy = 0;
      datamunge_status s = datamunge_random_normal_scaled(&src, 0, .5, &jx);
      if (s == DATAMUNGE_OK) s = datamunge_random_normal_scaled(&src, 0, .5, &jy);
      if (s != DATAMUNGE_OK) {
        datamunge_algorithms_StructuredSVMCohort_free(&r);
        return s;
      }
      r.features[2 * row] = centers[c][0] + jx;
      r.features[2 * row + 1] = centers[c][1] + jy;
      r.labels[row] = c;
    }
  *out = r;
  return DATAMUNGE_OK;
}

/** @brief Linear interpolation per P0811R3 (exact at the ends, monotonic, a + t(b - a) otherwise). */
static double lerp(double a, double b, double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

datamunge_status datamunge_algorithms_structured_svm_regions(const datamunge_algorithms_StructuredSVMModelView* model,
                                                             double low, double high, size_t points,
                                                             datamunge_algorithms_StructuredSVMRegions* out) {
  if (model->dim != 2 || !isfinite(low) || !isfinite(high) || !(low < high) || points < 2 || points > 1000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVM two-dimensional grid");
  const double probe[2] = {low, low};
  size_t cls = 0;
  DATAMUNGE_TRY(datamunge_algorithms_structured_svm_predict(model, probe, 2, &cls));
  const size_t k = model->num_classes, total = points * points;
  datamunge_algorithms_StructuredSVMRegions r;
  memset(&r, 0, sizeof r);
  r.num_classes = k;
  r.points = total;
  r.x = (double*)datamunge_alloc(total * sizeof(double));
  r.y = (double*)datamunge_alloc(total * sizeof(double));
  r.counts = (size_t*)datamunge_alloc((k ? k : 1) * sizeof(size_t));
  size_t* labels = (size_t*)datamunge_alloc(total * sizeof(size_t));
  double* gx = (double*)datamunge_alloc(total * sizeof(double));
  double* gy = (double*)datamunge_alloc(total * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!r.x || !r.y || !r.counts || !labels || !gx || !gy) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "SVM regions: out of memory");
    goto done;
  }
  for (size_t c = 0; c < k; ++c) r.counts[c] = 0;
  for (size_t i = 0, p = 0; i < points; ++i)
    for (size_t j = 0; j < points; ++j, ++p) {
      const double xy[2] = {lerp(low, high, (double)i / (double)(points - 1)),
                            lerp(low, high, (double)j / (double)(points - 1))};
      s = datamunge_algorithms_structured_svm_predict(model, xy, 2, &cls);
      if (s != DATAMUNGE_OK) goto done;
      gx[p] = xy[0];
      gy[p] = xy[1];
      labels[p] = cls;
      ++r.counts[cls];
    }
  {
    /* Stable grouping by class. */
    size_t offset = 0;
    for (size_t c = 0; c < k; ++c) {
      const size_t n = r.counts[c];
      r.counts[c] = offset;
      offset += n;
    }
    for (size_t p = 0; p < total; ++p) {
      const size_t at = r.counts[labels[p]]++;
      r.x[at] = gx[p];
      r.y[at] = gy[p];
    }
    for (size_t c = k; c-- > 1;) r.counts[c] -= r.counts[c - 1];
  }
done:
  datamunge_free(labels);
  datamunge_free(gx);
  datamunge_free(gy);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_StructuredSVMRegions_free(&r);
    return s;
  }
  *out = r;
  return DATAMUNGE_OK;
}
