/** @file avg_pool_cpu.inc
 *  @brief Typed average pooling and its adjoint, included for both floating dtypes. */

/** @brief Reuse channel loads across three neighboring taps. */
static inline void CV_SUFFIX(avg_pool_add_three)(
    CV_TYPE* restrict adjoint,
    const CV_TYPE* gradient,
    int64_t        channels,
    CV_TYPE        inv) {
  for (int64_t c = 0; c < channels; ++c) {
    adjoint[c] += gradient[c] * inv;
    adjoint[channels + c] += gradient[c] * inv;
    adjoint[2 * channels + c] += gradient[c] * inv;
  }
}

/** @brief Average one row of pooling windows or add its contribution to the input adjoint. */
static inline void CV_SUFFIX(avg_pool_row)(
    const PoolJob* job,
    int64_t        n,
    int64_t        oz,
    int64_t        oy,
    bool           volume,
    bool           backward,
    int            taps) {
  const datamunge_nn_ConvGeometry* g = job->plan;
  const CV_TYPE* restrict source     = job->source;
  CV_TYPE* restrict destination      = job->destination;
  const int64_t first_z              = volume ? oz * g->sd - g->pf : 0;
  const int64_t first_y              = oy * g->sh - g->pt;
  const int64_t z0                   = volume && first_z > 0 ? first_z : 0;
  const int64_t z1                   = volume ? conv_min(first_z + g->kd, g->d) : 1;
  const int64_t y0                   = first_y > 0 ? first_y : 0;
  const int64_t y1                   = conv_min(first_y + g->kh, g->h);
  const int64_t row                  = volume ? (n * g->od + oz) * g->oh + oy : n * g->oh + oy;
  const int64_t base                 = volume ? n * g->d : n;
  for (int64_t ox = 0; ox < g->ow; ++ox) {
    const int64_t  first_x  = ox * g->sw - g->pl;
    const int64_t  x0       = first_x > 0 ? first_x : 0;
    const int64_t  x1       = conv_min(first_x + g->kw, g->w);
    const int64_t  index    = (row * g->ow + ox) * g->c;
    CV_TYPE*       pixel    = backward ? NULL : destination + index;
    const CV_TYPE* gradient = backward ? source + index : NULL;
    const int64_t  count    = conv_positive((z1 - z0) * (y1 - y0) * (x1 - x0));
    const CV_TYPE  inv      = (CV_TYPE)1 / (CV_TYPE)count;
    if (!backward)
      memset(pixel, 0, (size_t)g->c * sizeof(CV_TYPE));
    for (int64_t iz = z0; iz < z1; ++iz) {
      const int64_t plane = volume ? base + iz : base;
      for (int64_t iy = y0; iy < y1; ++iy) {
        int64_t offset = ((plane * g->h + iy) * g->w + x0) * g->c;
        int64_t ix     = x0;
        // Reuse channel loads across adjacent taps of a pooling window.
        if (backward && taps != 2) {
          if (taps == 3 && x1 - x0 == 3) {
            CV_SUFFIX(avg_pool_add_three)(destination + offset, gradient, g->c, inv);
            continue;
          }
          if (!taps)
            for (; x1 - ix >= 3; ix += 3, offset += 3 * g->c)
              CV_SUFFIX(avg_pool_add_three)(destination + offset, gradient, g->c, inv);
        }
        if (backward && x1 - ix == 2) {
          CV_TYPE* adjoint = destination + offset;
          for (int64_t c = 0; c < g->c; ++c) {
            adjoint[c] += gradient[c] * inv;
            adjoint[g->c + c] += gradient[c] * inv;
          }
          continue;
        }
        for (; ix < x1; ++ix, offset += g->c) {
          if (backward) {
            CV_TYPE* adjoint = destination + offset;
            for (int64_t c = 0; c < g->c; ++c)
              adjoint[c] += gradient[c] * inv;
          } else {
            const CV_TYPE* input = source + offset;
            for (int64_t c = 0; c < g->c; ++c)
              pixel[c] += input[c];
          }
        }
      }
    }
    if (!backward)
      for (int64_t c = 0; c < g->c; ++c)
        pixel[c] *= inv;
  }
}

/** @brief Average disjoint output rows in 2-D. */
static datamunge_status CV_SUFFIX(avg_pool_2d_rows)(void* context, int64_t first, int64_t last) {
  const PoolJob* job    = context;
  const int64_t  height = job->plan->oh;
  for (int64_t row = first; row < last; ++row)
    CV_SUFFIX(avg_pool_row)(job, row / height, 0, row % height, false, false, 0);
  return DATAMUNGE_OK;
}

/** @brief Average disjoint output rows in 3-D. */
static datamunge_status CV_SUFFIX(avg_pool_3d_rows)(void* context, int64_t first, int64_t last) {
  const PoolJob* job    = context;
  const int64_t  height = job->plan->oh, depth = job->plan->od;
  for (int64_t row = first; row < last; ++row) {
    const int64_t plane = row / height;
    CV_SUFFIX(avg_pool_row)(job, plane / depth, plane % depth, row % height, true, false, 0);
  }
  return DATAMUNGE_OK;
}

/** @brief Accumulate all rows of one output plane, using fixed-width loops for small windows. */
static inline void CV_SUFFIX(
    avg_pool_plane_adjoint)(const PoolJob* job, int64_t n, int64_t oz, bool volume) {
  const int64_t width = job->plan->kw, height = job->plan->oh;
  if (width == 2) {
    for (int64_t oy = 0; oy < height; ++oy)
      CV_SUFFIX(avg_pool_row)(job, n, oz, oy, volume, true, 2);
  } else if (width == 3) {
    for (int64_t oy = 0; oy < height; ++oy)
      CV_SUFFIX(avg_pool_row)(job, n, oz, oy, volume, true, 3);
  } else {
    for (int64_t oy = 0; oy < height; ++oy)
      CV_SUFFIX(avg_pool_row)(job, n, oz, oy, volume, true, 0);
  }
}

/** @brief Accumulate the adjoint in disjoint batches in output order. */
static datamunge_status CV_SUFFIX(avg_pool_2d_adjoint)(void* context, int64_t first, int64_t last) {
  const PoolJob* job = context;
  for (int64_t n = first; n < last; ++n)
    CV_SUFFIX(avg_pool_plane_adjoint)(job, n, 0, false);
  return DATAMUNGE_OK;
}

/** @brief Accumulate one 3-D output plane during a nonoverlapping depth phase. */
static datamunge_status CV_SUFFIX(avg_pool_3d_adjoint)(void* context, int64_t plane) {
  const PoolJob* job   = context;
  const int64_t  depth = job->plan->od;
  CV_SUFFIX(avg_pool_plane_adjoint)(job, plane / depth, plane % depth, true);
  return DATAMUNGE_OK;
}
