/** @file conv_cpu.inc
 *  @brief Typed CPU convolution scheduling, included for both floating dtypes. */

/** @brief Execute one native GEMM with the existing provider and parallelism rules. */
static inline datamunge_status CV_SUFFIX(product)(
    const ConvJob* job,
    bool           local,
    bool           ta,
    bool           tb,
    int64_t        m,
    int64_t        n,
    int64_t        k,
    const CV_TYPE* a,
    int64_t        lda,
    const CV_TYPE* b,
    int64_t        ldb,
    CV_TYPE        beta,
    CV_TYPE*       c,
    int64_t        ldc) {
  if (m <= 0 || n <= 0)
    return DATAMUNGE_OK;
  return CV_GEMM(
      ta,
      tb,
      m,
      n,
      k,
      (CV_TYPE)1,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      local ? NULL : &conv_executor,
      job->resource ? job->resource->blas : NULL,
      local ? NULL : conv_gemm_workers,
      local ? GEMM_LOCAL : GEMM_PARALLEL);
}

/** @brief Apply the fused activation to one pitched block of output pixels. */
static inline void CV_SUFFIX(
    epilogue)(CV_TYPE* output, int64_t rows, int64_t channels, int64_t pitch, const CV_TYPE* bias) {
  for (int64_t r = 0; r < rows; ++r) {
    CV_TYPE* row = output + r * pitch;
    for (int64_t c = 0; c < channels; ++c) {
      const CV_TYPE x = row[c] + bias[c];
      row[c]          = x > 0 ? x : (CV_TYPE)0;
    }
  }
}

/** @brief Convolve nonoverlapping 2-D output tiles, with an optional fused activation. */
static datamunge_status CV_SUFFIX(
    forward_tiles)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  const datamunge_nn_ConvCall*     a      = job->args;
  const datamunge_nn_ConvGeometry* g      = a->plan;
  const CV_TYPE*                   input  = a->input;
  const CV_TYPE*                   filter = a->filter;
  const CV_TYPE*                   bias   = a->bias;
  CV_TYPE*                         output = a->output;
  const bool                       fused  = a->mode == CONV_FUSED_FORWARD;
  const int64_t                    pitch  = fused ? a->output_pitch : g->o;
  if (g->pointwise) {
    for (int64_t t = first; t < last; ++t) {
      const int64_t r = t * job->flat, rows = conv_min(job->pixels - r, job->flat);
      DATAMUNGE_TRY(CV_SUFFIX(product)(
          job,
          true,
          false,
          false,
          rows,
          g->o,
          g->c,
          input + r * g->c,
          g->c,
          filter,
          g->o,
          0,
          output + r * pitch,
          pitch));
      CV_SUFFIX(epilogue)(output + r * pitch, rows, g->o, pitch, bias);
    }
    return DATAMUNGE_OK;
  }
  void* buffer;
  DATAMUNGE_TRY(conv_borrow(scratch, CONV_PATCH, job->columns, sizeof(CV_TYPE), &buffer));
  CV_TYPE* patches = buffer;
  for (int64_t t = first; t < last; ++t) {
    const int64_t image = t / job->blocks, y0 = (t % job->blocks) * job->block;
    const int64_t height = conv_min(g->oh - y0, job->block), rows = height * g->ow;
    CV_TYPE*      dst = output + ((image * g->oh + y0) * g->ow) * pitch;
    for (int64_t group = 0; group < g->groups; ++group) {
      CV_PACK(g, input, image, y0, y0 + height, group, patches);
      DATAMUNGE_TRY(CV_SUFFIX(product)(
          job,
          true,
          false,
          false,
          rows,
          g->og,
          g->columns,
          patches,
          g->columns,
          filter + group * g->og,
          g->o,
          0,
          dst + group * g->og,
          pitch));
    }
    if (fused)
      CV_SUFFIX(epilogue)(dst, rows, g->o, pitch, bias);
  }
  return DATAMUNGE_OK;
}

/** @brief Compute the 2-D input adjoint in image order within each worker. */
static datamunge_status CV_SUFFIX(
    input_tiles)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  const datamunge_nn_ConvCall*     a      = job->args;
  const datamunge_nn_ConvGeometry* g      = a->plan;
  const CV_TYPE*                   filter = a->filter;
  const CV_TYPE*                   grad   = a->gradient;
  CV_TYPE*                         dest   = a->input_gradient;
  void*                            buffer;
  DATAMUNGE_TRY(conv_borrow(scratch, CONV_PATCH, job->columns, sizeof(CV_TYPE), &buffer));
  CV_TYPE* patches = buffer;
  for (int64_t image = first; image < last; ++image) {
    memset(dest + image * job->image, 0, (size_t)job->image * sizeof(CV_TYPE));
    for (int64_t block = 0; block < job->blocks; ++block) {
      const int64_t  y0 = block * job->block, height = conv_min(g->oh - y0, job->block);
      const int64_t  rows   = height * g->ow;
      const CV_TYPE* source = grad + ((image * g->oh + y0) * g->ow) * g->o;
      for (int64_t group = 0; group < g->groups; ++group) {
        DATAMUNGE_TRY(CV_SUFFIX(product)(
            job,
            true,
            false,
            true,
            rows,
            g->columns,
            g->og,
            source + group * g->og,
            g->o,
            filter + group * g->og,
            g->o,
            0,
            patches,
            g->columns));
        CV_FOLD(g, patches, image, y0, y0 + height, group, dest);
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Count the ordered filter or bias partials owned by the workers. */
static inline int64_t CV_SUFFIX(part_count)(const ConvJob* job) {
  const datamunge_nn_ConvCall*     a = job->args;
  const datamunge_nn_ConvGeometry* g = a->plan;
  int64_t                          tasks;
  if (a->mode == CONV_FUSED_BACKWARD)
    tasks = g->pointwise ? 1 + (job->pixels - 1) / job->flat : g->n;
  else
    tasks = g->n * job->blocks;
  return conv_positive(conv_min(tasks, CONV_PARTS));
}

/** @brief Assign filter tiles to fixed partial indices, summing in tile order. */
static datamunge_status CV_SUFFIX(
    filter_tiles)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  const datamunge_nn_ConvCall*     a       = job->args;
  const datamunge_nn_ConvGeometry* g       = a->plan;
  const CV_TYPE*                   input   = a->input;
  const CV_TYPE*                   grad    = a->gradient;
  CV_TYPE*                         partial = job->partial;
  const int64_t                    parts = CV_SUFFIX(part_count)(job), tasks = g->n * job->blocks;
  void*                            buffer;
  DATAMUNGE_TRY(conv_borrow(scratch, CONV_PATCH, job->columns, sizeof(CV_TYPE), &buffer));
  CV_TYPE* patches = buffer;
  for (int64_t p = first; p < last; ++p) {
    CV_TYPE* accum = partial + p * job->kernel;
    for (int64_t t = p; t < tasks; t += parts) {
      const int64_t  image = t / job->blocks, y0 = (t % job->blocks) * job->block;
      const int64_t  height = conv_min(g->oh - y0, job->block), rows = height * g->ow;
      const CV_TYPE* source = grad + ((image * g->oh + y0) * g->ow) * g->o;
      for (int64_t group = 0; group < g->groups; ++group) {
        CV_PACK(g, input, image, y0, y0 + height, group, patches);
        DATAMUNGE_TRY(CV_SUFFIX(product)(
            job,
            true,
            true,
            false,
            g->columns,
            g->og,
            rows,
            patches,
            g->columns,
            source + group * g->og,
            g->o,
            t == p ? (CV_TYPE)0 : (CV_TYPE)1,
            accum + group * g->og,
            g->o));
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Sum filter partials in increasing index order using the element dtype. */
static datamunge_status CV_SUFFIX(
    reduce_filter)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  (void)scratch;
  const datamunge_nn_ConvGeometry* g       = job->args->plan;
  const CV_TYPE*                   partial = job->partial;
  CV_TYPE*                         filter  = job->args->filter_gradient;
  const int64_t                    parts   = CV_SUFFIX(part_count)(job);
  for (int64_t r = first; r < last; ++r) {
    CV_TYPE* dst = filter + r * g->o;
    memcpy(dst, partial + r * g->o, (size_t)g->o * sizeof(CV_TYPE));
    for (int64_t p = 1; p < parts; ++p) {
      const CV_TYPE* src = partial + p * job->kernel + r * g->o;
      for (int64_t c = 0; c < g->o; ++c)
        dst[c] += src[c];
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Zero a disjoint range of input adjoints. */
static datamunge_status CV_SUFFIX(
    zero_input)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  (void)scratch;
  CV_TYPE* dst = job->args->input_gradient;
  memset(dst + first, 0, (size_t)(last - first) * sizeof(CV_TYPE));
  return DATAMUNGE_OK;
}

/** @brief Share the original volume chunk order across the three GEMM operations. */
static datamunge_status CV_SUFFIX(volume)(ConvJob* job, ConvScratch* scratch) {
  const datamunge_nn_ConvCall*     a      = job->args;
  const datamunge_nn_ConvGeometry* g      = a->plan;
  const CV_TYPE*                   input  = a->input;
  const CV_TYPE*                   filter = a->filter;
  const CV_TYPE*                   grad   = a->gradient;
  CV_TYPE*                         output = a->output;
  CV_TYPE*                         dx     = a->input_gradient;
  CV_TYPE*                         df     = a->filter_gradient;
  if (a->mode == CONV_INPUT)
    DATAMUNGE_TRY(conv_launch(job, g->n * job->image, INT64_C(1) << 18, CV_SUFFIX(zero_input)));
  if (a->mode == CONV_FILTER)
    memset(df, 0, (size_t)job->kernel * sizeof(CV_TYPE));
  void* buffer;
  DATAMUNGE_TRY(conv_borrow(scratch, CONV_PATCH, job->columns, sizeof(CV_TYPE), &buffer));
  CV_TYPE* patches = buffer;
  for (int64_t u0 = 0; u0 < g->planes;) {
    const int64_t count = conv_min(g->planes - u0, job->chunk), u1 = u0 + count;
    const int64_t rows = count * g->rows, base = u0 * g->rows * g->o;
    for (int64_t group = 0; group < g->groups; ++group) {
      const int64_t channel = group * g->og;
      if (a->mode == CONV_INPUT) {
        DATAMUNGE_TRY(CV_SUFFIX(product)(
            job,
            false,
            false,
            true,
            rows,
            g->columns,
            g->og,
            grad + base + channel,
            g->o,
            filter + channel,
            g->o,
            0,
            patches,
            g->columns));
        DATAMUNGE_TRY(datamunge_nn_conv_fold_planes(g, a->dtype, patches, u0, u1, group, dx));
      } else {
        DATAMUNGE_TRY(datamunge_nn_conv_pack_planes(g, a->dtype, input, u0, u1, group, patches));
        if (a->mode == CONV_FORWARD) {
          DATAMUNGE_TRY(CV_SUFFIX(product)(
              job,
              false,
              false,
              false,
              rows,
              g->og,
              g->columns,
              patches,
              g->columns,
              filter + channel,
              g->o,
              0,
              output + base + channel,
              g->o));
        } else {
          DATAMUNGE_TRY(CV_SUFFIX(product)(
              job,
              false,
              true,
              false,
              g->columns,
              g->og,
              rows,
              patches,
              g->columns,
              grad + base + channel,
              g->o,
              1,
              df + channel,
              g->o));
        }
      }
    }
    u0 = u1;
  }
  return DATAMUNGE_OK;
}

/** @brief Prepare one fused mask tile and accumulate its bias gradient in row order. */
static void CV_SUFFIX(
    mask)(const ConvJob* job, int64_t r0, int64_t rows, CV_TYPE* mask, double* bias) {
  const datamunge_nn_ConvCall* a        = job->args;
  const CV_TYPE*               y        = a->activation;
  const CV_TYPE*               grad     = a->gradient;
  const int64_t                channels = a->plan->o;
  for (int64_t r = 0; r < rows; ++r) {
    const CV_TYPE* yr  = y + (r0 + r) * a->output_pitch;
    const CV_TYPE* gr  = grad + (r0 + r) * a->gradient_pitch;
    CV_TYPE*       out = mask + r * channels;
    for (int64_t c = 0; c < channels; ++c)
      out[c] = yr[c] > 0 ? gr[c] : (CV_TYPE)0;
  }
  if (bias)
    for (int64_t r = 0; r < rows; ++r)
      for (int64_t c = 0; c < channels; ++c)
        bias[c] += (double)mask[r * channels + c];
}

/** @brief Apply pointwise fused adjoints, assigning each tile to a fixed partial. */
static datamunge_status CV_SUFFIX(
    fused_pointwise)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  const datamunge_nn_ConvCall*     a       = job->args;
  const datamunge_nn_ConvGeometry* g       = a->plan;
  const CV_TYPE*                   input   = a->input;
  const CV_TYPE*                   filter  = a->filter;
  CV_TYPE*                         dx      = a->input_gradient;
  CV_TYPE*                         partial = job->partial;
  const int64_t parts = CV_SUFFIX(part_count)(job), tasks = 1 + (job->pixels - 1) / job->flat;
  void*         buffer;
  DATAMUNGE_TRY(conv_borrow(scratch, CONV_MASK, job->flat * g->o, sizeof(CV_TYPE), &buffer));
  CV_TYPE* mask = buffer;
  for (int64_t p = first; p < last; ++p) {
    CV_TYPE* accum = partial ? partial + p * job->kernel : NULL;
    double*  bias  = job->bias_partial ? job->bias_partial + p * g->o : NULL;
    for (int64_t t = p; t < tasks; t += parts) {
      const int64_t r0 = t * job->flat, rows = conv_min(job->pixels - r0, job->flat);
      CV_SUFFIX(mask)(job, r0, rows, mask, bias);
      if (accum)
        DATAMUNGE_TRY(CV_SUFFIX(product)(
            job,
            true,
            true,
            false,
            g->c,
            g->o,
            rows,
            input + r0 * g->c,
            g->c,
            mask,
            g->o,
            t == p ? (CV_TYPE)0 : (CV_TYPE)1,
            accum,
            g->o));
      if (dx)
        DATAMUNGE_TRY(CV_SUFFIX(product)(
            job,
            true,
            false,
            true,
            rows,
            g->c,
            g->o,
            mask,
            g->o,
            filter,
            g->o,
            a->accumulate_input ? (CV_TYPE)1 : (CV_TYPE)0,
            dx + r0 * g->c,
            g->c));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Apply tiled fused adjoints, assigning each image to a fixed partial. */
static datamunge_status CV_SUFFIX(
    fused_tiles)(const ConvJob* job, ConvScratch* scratch, int64_t first, int64_t last) {
  const datamunge_nn_ConvCall*     a           = job->args;
  const datamunge_nn_ConvGeometry* g           = a->plan;
  const CV_TYPE*                   input       = a->input;
  const CV_TYPE*                   filter      = a->filter;
  CV_TYPE*                         dx          = a->input_gradient;
  CV_TYPE*                         partial     = job->partial;
  void*                            forward_buf = NULL;
  void*                            adjoint_buf = NULL;
  void*                            mask_buf;
  if (partial)
    DATAMUNGE_TRY(conv_borrow(scratch, CONV_PATCH, job->columns, sizeof(CV_TYPE), &forward_buf));
  if (dx)
    DATAMUNGE_TRY(
        conv_borrow(scratch, CONV_PATCH_ADJOINT, job->columns, sizeof(CV_TYPE), &adjoint_buf));
  DATAMUNGE_TRY(
      conv_borrow(scratch, CONV_MASK, job->block * g->ow * g->o, sizeof(CV_TYPE), &mask_buf));
  CV_TYPE*      cols  = forward_buf;
  CV_TYPE*      cols2 = adjoint_buf;
  CV_TYPE*      mask  = mask_buf;
  const int64_t parts = CV_SUFFIX(part_count)(job);
  for (int64_t p = first; p < last; ++p) {
    CV_TYPE* accum = partial ? partial + p * job->kernel : NULL;
    double*  bias  = job->bias_partial ? job->bias_partial + p * g->o : NULL;
    for (int64_t image = p; image < g->n; image += parts) {
      if (dx && !a->accumulate_input && job->image)
        memset(dx + image * job->image, 0, (size_t)job->image * sizeof(CV_TYPE));
      for (int64_t block = 0; block < job->blocks; ++block) {
        const int64_t y0 = block * job->block, height = conv_min(g->oh - y0, job->block);
        const int64_t rows = height * g->ow;
        CV_SUFFIX(mask)(job, (image * g->oh + y0) * g->ow, rows, mask, bias);
        if (accum) {
          CV_PACK(g, input, image, y0, y0 + height, 0, cols);
          DATAMUNGE_TRY(CV_SUFFIX(product)(
              job,
              true,
              true,
              false,
              g->columns,
              g->o,
              rows,
              cols,
              g->columns,
              mask,
              g->o,
              image == p && block == 0 ? (CV_TYPE)0 : (CV_TYPE)1,
              accum,
              g->o));
        }
        if (dx) {
          DATAMUNGE_TRY(CV_SUFFIX(product)(
              job,
              true,
              false,
              true,
              rows,
              g->columns,
              g->o,
              mask,
              g->o,
              filter,
              g->o,
              0,
              cols2,
              g->columns));
          CV_FOLD(g, cols2, image, y0, y0 + height, 0, dx);
        }
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Allocate ordered partials, execute workers and finalize requested gradients. */
static datamunge_status CV_SUFFIX(partial_driver)(ConvJob* job, ConvScratch* scratch, bool fused) {
  const datamunge_nn_ConvCall*     a     = job->args;
  const datamunge_nn_ConvGeometry* g     = a->plan;
  const int64_t                    parts = CV_SUFFIX(part_count)(job);
  if (a->filter_gradient) {
    int64_t elements;
    if (!conv_mul_i64(parts, job->kernel, &elements))
      return conv_overflow();
    DATAMUNGE_TRY(conv_borrow(scratch, CONV_PARTIAL, elements, sizeof(CV_TYPE), &job->partial));
  }
  if (a->bias_gradient) {
    int64_t elements;
    if (!conv_mul_i64(parts, g->o, &elements))
      return conv_overflow();
    void* buffer;
    DATAMUNGE_TRY(conv_borrow(scratch, CONV_BIAS_PARTIAL, elements, sizeof(double), &buffer));
    job->bias_partial = buffer;
    memset(buffer, 0, (size_t)elements * sizeof(double));
  }
  const ConvWorker worker =
      fused ? (g->pointwise ? CV_SUFFIX(fused_pointwise) : CV_SUFFIX(fused_tiles))
            : CV_SUFFIX(filter_tiles);
  DATAMUNGE_TRY(conv_launch(job, parts, 1, worker));
  if (a->filter_gradient)
    DATAMUNGE_TRY(conv_launch(
        job, g->columns, conv_positive(16384 / conv_positive(g->o)), CV_SUFFIX(reduce_filter)));
  if (a->bias_gradient) {
    CV_TYPE* bias = a->bias_gradient;
    for (int64_t c = 0; c < g->o; ++c) {
      double total = 0.0;
      for (int64_t p = 0; p < parts; ++p)
        total += job->bias_partial[p * g->o + c];
      bias[c] = (CV_TYPE)total;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Clear optional destinations when the output or filter contributes no elements. */
static void CV_SUFFIX(empty_adjoints)(const ConvJob* job) {
  const datamunge_nn_ConvCall*     a = job->args;
  const datamunge_nn_ConvGeometry* g = a->plan;
  if (a->input_gradient && !a->accumulate_input && job->image && g->n)
    memset(a->input_gradient, 0, (size_t)g->n * job->image * sizeof(CV_TYPE));
  if (a->filter_gradient && job->kernel)
    memset(a->filter_gradient, 0, (size_t)job->kernel * sizeof(CV_TYPE));
  if (a->bias_gradient && g->o)
    memset(a->bias_gradient, 0, (size_t)g->o * sizeof(CV_TYPE));
}

/** @brief Dispatch the typed convolution or fused operation selected by the caller. */
static datamunge_status CV_SUFFIX(cpu_execute)(ConvJob* job, ConvScratch* scratch) {
  const datamunge_nn_ConvCall*     a            = job->args;
  const datamunge_nn_ConvGeometry* g            = a->plan;
  const bool                       output_empty = !job->pixels || !g->o;
  if (a->mode == CONV_FORWARD || a->mode == CONV_FUSED_FORWARD) {
    if (output_empty)
      return DATAMUNGE_OK;
    if (!g->columns) {
      CV_TYPE*       output = a->output;
      const CV_TYPE* bias   = a->bias;
      const int64_t  pitch  = a->mode == CONV_FUSED_FORWARD ? a->output_pitch : g->o;
      for (int64_t r = 0; r < job->pixels; ++r)
        for (int64_t c = 0; c < g->o; ++c) {
          const CV_TYPE v       = bias ? bias[c] : 0;
          output[r * pitch + c] = v > 0 ? v : (CV_TYPE)0;
        }
      return DATAMUNGE_OK;
    }
  } else if (
      output_empty || (a->mode == CONV_INPUT && !job->image) ||
      (a->mode == CONV_FILTER && !job->kernel)) {
    CV_SUFFIX(empty_adjoints)(job);
    return DATAMUNGE_OK;
  }
  if (a->mode == CONV_FUSED_FORWARD) {
    const int64_t tasks = g->pointwise ? 1 + (job->pixels - 1) / job->flat : g->n * job->blocks;
    return conv_launch(job, tasks, 1, CV_SUFFIX(forward_tiles));
  }
  if (a->mode == CONV_FUSED_BACKWARD) {
    if (!a->input_gradient && !a->filter_gradient && !a->bias_gradient)
      return DATAMUNGE_OK;
    if (!g->columns) {
      // No image or patch writes; the masked bias adjoint can still be nonzero.
      CV_SUFFIX(empty_adjoints)(job);
      datamunge_nn_ConvCall bias_only = *a;
      bias_only.input_gradient        = NULL;
      bias_only.filter_gradient       = NULL;
      ConvJob copy                    = *job;
      copy.args                       = &bias_only;
      return bias_only.bias_gradient ? CV_SUFFIX(partial_driver)(&copy, scratch, true)
                                     : DATAMUNGE_OK;
    }
    return CV_SUFFIX(partial_driver)(job, scratch, true);
  }
  if (g->pointwise) {
    switch (a->mode) {
      case CONV_FORWARD:
        return CV_SUFFIX(product)(
            job,
            false,
            false,
            false,
            job->pixels,
            g->o,
            g->c,
            a->input,
            g->c,
            a->filter,
            g->o,
            0,
            a->output,
            g->o);
      case CONV_INPUT:
        return CV_SUFFIX(product)(
            job,
            false,
            false,
            true,
            job->pixels,
            g->c,
            g->o,
            a->gradient,
            g->o,
            a->filter,
            g->o,
            0,
            a->input_gradient,
            g->c);
      default:
        return CV_SUFFIX(product)(
            job,
            false,
            true,
            false,
            g->c,
            g->o,
            job->pixels,
            a->input,
            g->c,
            a->gradient,
            g->o,
            0,
            a->filter_gradient,
            g->o);
    }
  }
  if (a->axes == 3)
    return CV_SUFFIX(volume)(job, scratch);
  switch (a->mode) {
    case CONV_FORWARD:
      return conv_launch(job, g->n * job->blocks, 1, CV_SUFFIX(forward_tiles));
    case CONV_INPUT:
      return conv_launch(job, g->n, 1, CV_SUFFIX(input_tiles));
    default:
      return CV_SUFFIX(partial_driver)(job, scratch, false);
  }
}
