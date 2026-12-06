/** @file gaussian_blobs.c
 *  @brief Native labelled spherical Gaussian clouds. */
#include <datamunge/datasets/gaussian_blobs.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>

void datamunge_datasets_GaussianBlobs_free(datamunge_datasets_GaussianBlobs* result) {
  if (result) {
    datamunge_free(result->features.data);
    datamunge_free(result->labels.data);
    *result = (datamunge_datasets_GaussianBlobs){0};
  }
}

datamunge_status datamunge_datasets_gaussian_blobs_with_draws(
    const datamunge_cvec_f64* centres, size_t count, size_t rows_per_centre, double sd,
    datamunge_datasets_GaussianDraw draw, void* context, datamunge_datasets_GaussianBlobs* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: null output");
  *out = (datamunge_datasets_GaussianBlobs){0};
  if (!isfinite(sd) || sd < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: invalid sd");
  if (count && !centres)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: invalid centre shape");
  const size_t dimension = count ? centres[0].size : 0;
  if (count > INT32_MAX || dimension > PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gaussian_blobs: row/label capacity exceeded");
  for (size_t c = 0; c < count; ++c) {
    if (!dimension || centres[c].size != dimension || !centres[c].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: invalid centre shape");
    for (size_t j = 0; j < dimension; ++j)
      if (!isfinite(datamunge_cvec_f64_get(centres[c], j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: nonfinite centre");
  }

  if (count && rows_per_centre > SIZE_MAX / count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gaussian_blobs: row/label capacity exceeded");
  const size_t rows = count * rows_per_centre;
  if (!rows) {
    out->features = datamunge_mat_f64_of(NULL, 0, dimension);
    return DATAMUNGE_OK;
  }
  if (sd > 0.0 && !draw)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gaussian_blobs: missing random draw callback");
  if (rows > (size_t)PTRDIFF_MAX / sizeof(double) / dimension)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gaussian_blobs: row/label capacity exceeded");
  double* features = datamunge_alloc(rows * dimension * sizeof *features);
  int32_t* labels = features ? datamunge_alloc(rows * sizeof *labels) : NULL;
  if (!labels) {
    datamunge_free(features);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "gaussian_blobs: cannot allocate result");
  }

  datamunge_status status = DATAMUNGE_OK;
  size_t row = 0;
  for (size_t c = 0; c < count; ++c) {
    for (size_t i = 0; i < rows_per_centre; ++i, ++row) {
      labels[row] = (int32_t)c;
      for (size_t j = 0; j < dimension; ++j) {
        double value = datamunge_cvec_f64_get(centres[c], j);
        if (sd > 0.0) {
          double noise;
          status = draw(context, sd, &noise);
          if (status != DATAMUNGE_OK) goto failure;
          value += noise;
          if (!isfinite(value)) {
            status = datamunge_error(DATAMUNGE_OVERFLOW, "gaussian_blobs: nonfinite draw");
            goto failure;
          }
        }
        features[row * dimension + j] = value;
      }
    }
  }
  out->features = datamunge_mat_f64_of(features, rows, dimension);
  out->labels = datamunge_vec_i32_of(labels, rows);
  return DATAMUNGE_OK;

failure:
  datamunge_free(features);
  datamunge_free(labels);
  return status;
}

/** @brief Draw one native scaled normal and use the Gaussian generator's overflow diagnostic. */
static datamunge_status native_draw(void* context, double sd, double* value) {
  const datamunge_status status = datamunge_random_normal_scaled(context, 0.0, sd, value);
  return status == DATAMUNGE_OVERFLOW
      ? datamunge_error(status, "gaussian_blobs: nonfinite draw") : status;
}

datamunge_status datamunge_datasets_gaussian_blobs(
    const datamunge_cvec_f64* centres, size_t count, size_t rows_per_centre,
    double sd, uint64_t seed, datamunge_datasets_GaussianBlobs* out) {
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&mt);
  return datamunge_datasets_gaussian_blobs_with_draws(centres, count, rows_per_centre, sd,
                                                      native_draw, &source, out);
}
