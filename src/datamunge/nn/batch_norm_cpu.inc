/** @file batch_norm_cpu.inc
 *  @brief Typed dense batch normalization and its training adjoints. */

/** @brief Accumulate the requested per-channel statistics in row order. */
static inline datamunge_status BN_SUFFIX(
    norm_accumulate)(NormJob* job, int64_t first, int64_t last, NormReduction reduction) {
  const BN_TYPE* restrict input = job->input;
  const BN_TYPE* dy             = job->gradient;
  const BN_TYPE* mean           = job->mean;
  const BN_TYPE* inverse        = job->inv_std;
  const int64_t  channels       = job->channels;
  for (int64_t chunk = first; chunk < last; ++chunk) {
    double* first_sum  = job->sum;
    double* second_sum = job->square_sum;
    if (job->partials) {
      first_sum  = job->partials + chunk * job->partial_stride;
      second_sum = reduction == NORM_GRAD ? first_sum + job->partial_stride / 2 : first_sum;
    }
    double* restrict a   = first_sum;
    double* restrict b   = second_sum;
    const int64_t begin  = chunk * job->step;
    const int64_t end    = begin + conv_min(job->step, job->rows - begin);
    const double* center = job->sum;
    if (channels == 1 && reduction != NORM_GRAD) {
      if (reduction == NORM_MEAN) {
        double total = *a;
        for (int64_t r = begin; r < end; ++r)
          total += (double)input[r];
        *a = total;
      } else {
        double       total = *b;
        const double mu    = *center;
        for (int64_t r = begin; r < end; ++r) {
          const double d = (double)input[r] - mu;
          total += d * d;
        }
        *b = total;
      }
      continue;
    }
    int64_t r = begin;
    if (channels >= 16 && reduction != NORM_GRAD) {
      for (; end - r >= 4; r += 4) {
        const BN_TYPE* row0 = input + r * channels;
        const BN_TYPE* row1 = row0 + channels;
        const BN_TYPE* row2 = row1 + channels;
        const BN_TYPE* row3 = row2 + channels;
        if (reduction == NORM_MEAN) {
          for (int64_t k = 0; k < channels; ++k) {
            double total = a[k];
            total += (double)row0[k];
            total += (double)row1[k];
            total += (double)row2[k];
            total += (double)row3[k];
            a[k] = total;
          }
        } else {
          for (int64_t k = 0; k < channels; ++k) {
            const double mu    = center[k];
            const double d0    = (double)row0[k] - mu;
            const double d1    = (double)row1[k] - mu;
            const double d2    = (double)row2[k] - mu;
            const double d3    = (double)row3[k] - mu;
            double       total = b[k];
            total += d0 * d0;
            total += d1 * d1;
            total += d2 * d2;
            total += d3 * d3;
            b[k] = total;
          }
        }
      }
    }
    for (; r < end; ++r) {
      const int64_t offset = r * channels;
      for (int64_t k = 0; k < channels; ++k) {
        if (reduction == NORM_MEAN) {
          a[k] += (double)input[offset + k];
        } else if (reduction == NORM_VARIANCE) {
          const double d = (double)input[offset + k] - center[k];
          b[k] += d * d;
        } else {
          const double d = dy[offset + k];
          a[k] += d;
          b[k] += d * ((double)input[offset + k] - mean[k]) * inverse[k];
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Accumulate the per-channel sum for each worker region. */
static datamunge_status BN_SUFFIX(norm_sum)(void* context, int64_t first, int64_t last) {
  return BN_SUFFIX(norm_accumulate)(context, first, last, NORM_MEAN);
}

/** @brief Accumulate squared deviations around the computed mean. */
static datamunge_status BN_SUFFIX(norm_deviations)(void* context, int64_t first, int64_t last) {
  return BN_SUFFIX(norm_accumulate)(context, first, last, NORM_VARIANCE);
}

/** @brief Accumulate the two per-channel sums needed by the training adjoint. */
static datamunge_status BN_SUFFIX(norm_grad_sums)(void* context, int64_t first, int64_t last) {
  return BN_SUFFIX(norm_accumulate)(context, first, last, NORM_GRAD);
}

/** @brief Apply the per-channel affine coefficients to dense input rows. */
static datamunge_status BN_SUFFIX(norm_apply)(void* context, int64_t first, int64_t last) {
  const NormJob* job   = context;
  const BN_TYPE *input = job->input, *scale = job->scale, *shift = job->shift;
  BN_TYPE* restrict output = job->output;
  const int64_t c          = job->channels;
  if (c == 1) {
    const BN_TYPE a = *scale, b = *shift;
    for (int64_t r = first; r < last; ++r)
      output[r] = input[r] * a + b;
    return DATAMUNGE_OK;
  }
  for (int64_t r = first; r < last; ++r)
    for (int64_t k = 0; k < c; ++k)
      output[r * c + k] = input[r * c + k] * scale[k] + shift[k];
  return DATAMUNGE_OK;
}

/** @brief Finish the training adjoint using the ordered channel reductions. */
static datamunge_status BN_SUFFIX(norm_apply_grad)(void* context, int64_t first, int64_t last) {
  const NormJob* job = context;
  const BN_TYPE *x = job->input, *dy = job->gradient, *mean = job->mean;
  const BN_TYPE *inv = job->inv_std, *gamma = job->gamma;
  BN_TYPE* restrict dx = job->output;
  const int64_t c = job->channels, rows = job->rows;
  for (int64_t r = first; r < last; ++r)
    for (int64_t k = 0; k < c; ++k) {
      const int64_t i     = r * c + k;
      const double  xhat  = ((double)x[i] - mean[k]) * inv[k];
      const BN_TYPE scale = gamma[k] * inv[k] / (BN_TYPE)rows;
      dx[i] = (BN_TYPE)(scale * (rows * (double)dy[i] - job->sum[k] - xhat * job->square_sum[k]));
    }
  return DATAMUNGE_OK;
}

/** @brief Compute ordered channel statistics, then apply the training transform. */
static datamunge_status BN_SUFFIX(norm_train)(NormJob* job, double epsilon) {
  DATAMUNGE_TRY(norm_reduce(job, BN_SUFFIX(norm_sum), NORM_MEAN));
  const int64_t c = job->channels, rows = job->rows;
  for (int64_t k = 0; k < c; ++k)
    job->sum[k] = rows > 0 ? job->sum[k] / rows : 0.0;
  DATAMUNGE_TRY(norm_reduce(job, BN_SUFFIX(norm_deviations), NORM_VARIANCE));

  BN_TYPE  coefficients[2 * NORM_STACK_CHANNELS];
  BN_TYPE* scale = coefficients;
  if (c > NORM_STACK_CHANNELS) {
    scale = datamunge_alloc(2 * (size_t)c * sizeof(BN_TYPE));
    if (!scale)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "batch normalization: affine workspace");
  }
  BN_TYPE*       shift = scale + c;
  const BN_TYPE *gamma = job->gamma, *beta = job->beta;
  BN_TYPE *      mean = job->saved_mean, *variance = job->variance, *inv_std = job->saved_inv_std;
  for (int64_t k = 0; k < c; ++k) {
    const double mu = job->sum[k], sum = job->square_sum[k];
    const double var     = rows > 0 ? sum / rows : 0.0;
    const double inverse = 1.0 / sqrt(var + epsilon);
    mean[k]              = (BN_TYPE)mu;
    variance[k]          = (BN_TYPE)(rows > 1 ? sum / (rows - 1) : var);
    inv_std[k]           = (BN_TYPE)inverse;
    scale[k]             = (BN_TYPE)(gamma[k] * inverse);
    shift[k]             = (BN_TYPE)(beta[k] - mu * gamma[k] * inverse);
  }
  job->scale                    = scale;
  job->shift                    = shift;
  const datamunge_status status = norm_apply_rows(job, BN_SUFFIX(norm_apply));
  if (scale != coefficients)
    datamunge_free(scale);
  return status;
}

/** @brief Dispatch the first-order adjoint and write the scale and offset gradients. */
static datamunge_status BN_SUFFIX(norm_grad)(NormJob* job) {
  DATAMUNGE_TRY(norm_reduce(job, BN_SUFFIX(norm_grad_sums), NORM_GRAD));
  DATAMUNGE_TRY(norm_apply_rows(job, BN_SUFFIX(norm_apply_grad)));
  BN_TYPE *dg = job->gamma_gradient, *db = job->beta_gradient;
  for (int64_t k = 0; k < job->channels; ++k) {
    dg[k] = (BN_TYPE)job->square_sum[k];
    db[k] = (BN_TYPE)job->sum[k];
  }
  return DATAMUNGE_OK;
}
