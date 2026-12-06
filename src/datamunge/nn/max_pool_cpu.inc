/** @file max_pool_cpu.inc
 *  @brief Typed CPU maximum pooling and gradient routing. */

/** @brief Save the first winning spatial tap for each channel in an output row. */
static inline datamunge_status MP_SUFFIX(
    max_pool_rows)(const MaxPoolJob* job, int64_t first, int64_t last, bool volume, bool compact) {
  const datamunge_nn_ConvGeometry* g      = job->plan;
  const MP_TYPE*                   input  = job->source;
  MP_TYPE*                         output = job->destination;
  const int64_t                    block  = compact ? 64 : 16;
  for (int64_t row = first; row < last; ++row) {
    const int64_t   plane = row / g->oh, oy = row % g->oh;
    const int64_t   n = volume ? plane / g->od : plane, oz = volume ? plane % g->od : 0;
    const PoolRange z = pool_range(oz, g->sd, g->pf, g->kd, g->d);
    const PoolRange y = pool_range(oy, g->sh, g->pt, g->kh, g->h);
    for (int64_t ox = 0; ox < g->ow; ++ox) {
      const PoolRange x      = pool_range(ox, g->sw, g->pl, g->kw, g->w);
      const int64_t   offset = (row * g->ow + ox) * g->c;
      MP_TYPE*        dst    = output + offset;
      int64_t*        argmax = compact ? NULL : job->argmax + offset;
      uint8_t*        taps   = compact ? job->taps + offset : NULL;
      if (z.first >= z.last || y.first >= y.last || x.first >= x.last) {
        for (int64_t c = 0; c < g->c; ++c) {
          dst[c] = -((MP_TYPE)INFINITY);
          if (compact)
            taps[c] = UINT8_MAX;
          else
            argmax[c] = -1;
        }
        continue;
      }
      for (int64_t c0 = 0; c0 < g->c;) {
        const int64_t cn = conv_min(block, g->c - c0);
        MP_TYPE       best[64];
        int64_t       index[16];
        uint8_t       tap[64];
        bool          seed = true;
        for (int64_t iz = z.first; iz < z.last; ++iz)
          for (int64_t iy = y.first; iy < y.last; ++iy)
            for (int64_t ix = x.first; ix < x.last; ++ix) {
              const int64_t  image     = volume ? n * g->d + iz : n;
              const int64_t  base      = ((image * g->h + iy) * g->w + ix) * g->c + c0;
              const MP_TYPE* candidate = input + base;
              const uint8_t  t = compact ? (uint8_t)((iy - y.origin) * g->kw + ix - x.origin) : 0;
              if (seed) {
                for (int64_t c = 0; c < cn; ++c) {
                  best[c] = candidate[c];
                  if (compact)
                    tap[c] = t;
                  else
                    index[c] = base + c;
                }
                seed = false;
              } else {
                for (int64_t c = 0; c < cn; ++c) {
                  const bool better = candidate[c] > best[c];
                  best[c]           = better ? candidate[c] : best[c];
                  if (compact)
                    tap[c] = better ? t : tap[c];
                  else
                    index[c] = better ? base + c : index[c];
                }
              }
            }
        memcpy(dst + c0, best, (size_t)cn * sizeof(MP_TYPE));
        if (compact)
          memcpy(taps + c0, tap, (size_t)cn);
        else
          memcpy(argmax + c0, index, (size_t)cn * sizeof(int64_t));
        c0 += cn;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Pool 2-D output rows and save compact switches. */
static datamunge_status MP_SUFFIX(max_pool_tap_rows)(void* context, int64_t first, int64_t last) {
  return MP_SUFFIX(max_pool_rows)(context, first, last, false, true);
}

/** @brief Pool complete, disjoint 2-by-2 windows with compact switches. */
static datamunge_status MP_SUFFIX(
    max_pool_disjoint_2x2)(void* context, int64_t first, int64_t last) {
  const MaxPoolJob*                job = context;
  const datamunge_nn_ConvGeometry* g   = job->plan;
  const MP_TYPE* restrict input        = job->source;
  MP_TYPE* restrict output             = job->destination;
  uint8_t* restrict taps               = job->taps;
  const int64_t channels = g->c, pitch = g->w * channels;
  for (int64_t row = first; row < last; ++row) {
    const int64_t  n = row / g->oh, iy = 2 * (row % g->oh);
    const MP_TYPE* top    = input + (n * g->h + iy) * pitch;
    const MP_TYPE* bottom = top + pitch;
    for (int64_t ox = 0; ox < g->ow; ++ox) {
      const int64_t input_offset  = 2 * ox * channels;
      const int64_t output_offset = (row * g->ow + ox) * channels;
      for (int64_t c = 0; c < channels; ++c) {
        const int64_t i    = input_offset + c;
        MP_TYPE       best = top[i];
        uint8_t       tap  = 0;
        if (top[i + channels] > best) {
          best = top[i + channels];
          tap  = 1;
        }
        if (bottom[i] > best) {
          best = bottom[i];
          tap  = 2;
        }
        if (bottom[i + channels] > best) {
          best = bottom[i + channels];
          tap  = 3;
        }
        output[output_offset + c] = best;
        taps[output_offset + c]   = tap;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Pool 2-D output rows and save global indices. */
static datamunge_status MP_SUFFIX(max_pool_image_rows)(void* context, int64_t first, int64_t last) {
  return MP_SUFFIX(max_pool_rows)(context, first, last, false, false);
}

/** @brief Pool 3-D output rows and save global indices. */
static datamunge_status MP_SUFFIX(
    max_pool_volume_rows)(void* context, int64_t first, int64_t last) {
  return MP_SUFFIX(max_pool_rows)(context, first, last, true, false);
}

/** @brief Route compact switches, processing each image in output order. */
static datamunge_status MP_SUFFIX(max_pool_tap_grad)(void* context, int64_t first, int64_t last) {
  const MaxPoolJob*                job      = context;
  const datamunge_nn_ConvGeometry* g        = job->plan;
  const MP_TYPE*                   gradient = job->source;
  MP_TYPE*                         dx       = job->destination;
  for (int64_t n = first; n < last; ++n) {
    MP_TYPE* image = dx + n * job->image_elements;
    memset(image, 0, (size_t)job->image_elements * sizeof(MP_TYPE));
    for (int64_t oy = 0; oy < g->oh; ++oy) {
      const PoolRange y = pool_range(oy, g->sh, g->pt, g->kh, g->h);
      for (int64_t ox = 0; ox < g->ow; ++ox) {
        const PoolRange x            = pool_range(ox, g->sw, g->pl, g->kw, g->w);
        const int64_t   offset       = ((n * g->oh + oy) * g->ow + ox) * g->c;
        const MP_TYPE* restrict seed = gradient + offset;
        const uint8_t* restrict taps = job->saved_taps + offset;
        for (int64_t iy = y.first; iy < y.last; ++iy) {
          for (int64_t ix = x.first; ix < x.last; ++ix) {
            const uint8_t t       = (uint8_t)((iy - y.origin) * g->kw + ix - x.origin);
            MP_TYPE* restrict dst = image + (iy * g->w + ix) * g->c;
            for (int64_t c = 0; c < g->c; ++c) {
              const MP_TYPE v = seed[c];
              dst[c] += taps[c] == t ? v : (MP_TYPE)0;
            }
          }
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Scatter one or more independent images in pooled element order. */
static inline datamunge_status MP_SUFFIX(
    max_pool_scatter_rows)(void* context, int64_t first, int64_t last, bool validate) {
  const MaxPoolJob* job         = context;
  const MP_TYPE*    source      = job->source;
  MP_TYPE*          destination = job->destination;
  for (int64_t n = first; n < last; ++n) {
    const int64_t base       = n * job->pooled_elements;
    const int64_t image_base = n * job->image_elements;
    if (job->image_elements)
      memset(destination + image_base, 0, (size_t)job->image_elements * sizeof(MP_TYPE));
    for (int64_t i = base, end = base + job->pooled_elements; i < end; ++i) {
      const int64_t at = job->saved_argmax[i];
      if (validate) {
        if ((uint64_t)at - (uint64_t)image_base < (uint64_t)job->image_elements)
          destination[at] += source[i];
        else if (at != -1)
          return max_pool_index_error();
      } else if (at != -1) {
        destination[at] += source[i];
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Scatter indices already validated by the public route. */
static datamunge_status MP_SUFFIX(max_pool_scatter)(void* context, int64_t first, int64_t last) {
  return MP_SUFFIX(max_pool_scatter_rows)(context, first, last, false);
}

/** @brief Check each index while scattering into a newly allocated result. */
static datamunge_status MP_SUFFIX(
    max_pool_scatter_checked)(void* context, int64_t first, int64_t last) {
  return MP_SUFFIX(max_pool_scatter_rows)(context, first, last, true);
}

/** @brief Gather disjoint pooled element ranges from the saved input positions. */
static datamunge_status MP_SUFFIX(max_pool_gather)(void* context, int64_t first, int64_t last) {
  const MaxPoolJob* job         = context;
  const MP_TYPE*    source      = job->source;
  MP_TYPE*          destination = job->destination;
  for (int64_t i = first; i < last; ++i) {
    const int64_t at = job->saved_argmax[i];
    destination[i]   = at == -1 ? (MP_TYPE)0 : source[at];
  }
  return DATAMUNGE_OK;
}
