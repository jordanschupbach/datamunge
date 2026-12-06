/** @file attention_cpu.inc
 *  @brief Typed online-softmax attention and recomputed tiled gradients. */

/** @brief Use the same packed GEMM provider and executor as the Tensor path. */
static inline datamunge_status AT_SUFFIX(attn_product)(
    const AttentionJob* job,
    bool                ta,
    bool                tb,
    int64_t             m,
    int64_t             n,
    int64_t             k,
    AT_TYPE             alpha,
    const AT_TYPE*      a,
    int64_t             lda,
    const AT_TYPE*      b,
    int64_t             ldb,
    AT_TYPE             beta,
    AT_TYPE*            c,
    int64_t             ldc) {
  if (m <= 0 || n <= 0)
    return DATAMUNGE_OK;
  return AT_GEMM(
      ta,
      tb,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      &attn_executor,
      job->memory,
      attn_gemm_workers,
      GEMM_PARALLEL);
}

/** @brief Add the bias and mask excluded scores in a rectangular tile. */
static void AT_SUFFIX(attn_mask)(
    const datamunge_nn_AttentionProblem* p,
    AT_TYPE*                             scores,
    int64_t                              batch,
    int64_t                              i0,
    int64_t                              nq,
    int64_t                              j0,
    int64_t                              nk) {
  const datamunge_nn_AttentionRead* bias      = &p->bias;
  const datamunge_nn_AttentionRead* keep      = &p->keep;
  const AT_TYPE*                    bias_data = bias->data;
  const unsigned char*              keep_data = keep->data;
  if (!bias_data && !keep_data && !p->causal)
    return;
  if (bias_data)
    bias_data += (bias->batch_offsets ? bias->batch_offsets[batch] : 0) + j0 * bias->key_stride;
  if (keep_data)
    keep_data += (keep->batch_offsets ? keep->batch_offsets[batch] : 0) + j0 * keep->key_stride;
  const int64_t causal_end = p->keys - (p->queries - i0 - 1) - j0;
  for (int64_t r = 0; r < nq; ++r) {
    AT_TYPE*      row = scores + r * nk;
    const int64_t i   = i0 + r;
    if (bias_data) {
      const AT_TYPE* b = bias_data + i * bias->query_stride;
      for (int64_t c = 0; c < nk; ++c)
        row[c] += b[c * bias->key_stride];
    }
    if (keep_data) {
      const unsigned char* k = keep_data + i * keep->query_stride;
      for (int64_t c = 0; c < nk; ++c)
        if (!k[c * keep->key_stride])
          row[c] = -(AT_TYPE)INFINITY;
    }
    if (p->causal) {
      const int64_t first_excluded = causal_end + r;
      for (int64_t c = first_excluded > 0 ? first_excluded : 0; c < nk; ++c)
        row[c] = -(AT_TYPE)INFINITY;
    }
  }
}

/** @brief Evaluate online softmax for a range of independent query tiles. */
static datamunge_status AT_SUFFIX(
    forward_range)(const AttentionJob* job, AT_TYPE* scores, int64_t first, int64_t last) {
  const datamunge_nn_AttentionProblem* p       = job->problem;
  const AT_TYPE*                       q_data  = p->query;
  const AT_TYPE*                       k_data  = p->key;
  const AT_TYPE*                       v_data  = p->value;
  AT_TYPE*                             output  = job->output;
  AT_TYPE*                             lse     = job->logsumexp;
  AT_TYPE*                             acc     = scores + job->scores;
  AT_TYPE*                             maxima  = acc + job->tile_rows * p->value_width;
  AT_TYPE*                             sums    = maxima + job->tile_rows;
  const int64_t                        qblocks = job->query_blocks;
  const int64_t                        d = p->key_width, dv = p->value_width;
  const AT_TYPE                        scale = (AT_TYPE)p->scale;
  for (int64_t task = first; task < last; ++task) {
    const int64_t  b = task / qblocks, i0 = (task % qblocks) * ATTENTION_QUERY_BLOCK;
    const int64_t  nq        = attn_min(ATTENTION_QUERY_BLOCK, p->queries - i0);
    const int64_t  first_row = b * p->queries + i0;
    const AT_TYPE* q         = q_data + first_row * d;
    for (int64_t r = 0; r < nq; ++r)
      maxima[r] = -(AT_TYPE)INFINITY;
    memset(sums, 0, (size_t)nq * sizeof(AT_TYPE));
    memset(acc, 0, (size_t)(nq * dv) * sizeof(AT_TYPE));
    const int64_t limit = attn_key_limit(p, i0, nq);
    for (int64_t j0 = 0; j0 < limit;) {
      const int64_t nk      = attn_min(ATTENTION_KEY_BLOCK, limit - j0);
      const int64_t key_row = b * p->keys + j0;
      DATAMUNGE_TRY(AT_SUFFIX(attn_product)(
          job, false, true, nq, nk, d, scale, q, d, k_data + key_row * d, d, 0, scores, nk));
      AT_SUFFIX(attn_mask)(p, scores, b, i0, nq, j0, nk);
      for (int64_t r = 0; r < nq; ++r) {
        AT_TYPE* row  = scores + r * nk;
        AT_TYPE  rmax = -(AT_TYPE)INFINITY;
        for (int64_t c = 0; c < nk; ++c)
          if (rmax < row[c])
            rmax = row[c];
        const AT_TYPE mnew = maxima[r] < rmax ? rmax : maxima[r];
        if (mnew == -(AT_TYPE)INFINITY) {
          memset(row, 0, (size_t)nk * sizeof(AT_TYPE));
          continue;
        }
        const AT_TYPE alpha = AT_EXP(maxima[r] - mnew);
        AT_TYPE       sum   = 0;
        for (int64_t c = 0; c < nk; ++c) {
          row[c] = AT_EXP(row[c] - mnew);
          sum += row[c];
        }
        sums[r]   = sums[r] * alpha + sum;
        maxima[r] = mnew;
        if (alpha != (AT_TYPE)1) {
          AT_TYPE* a = acc + r * dv;
          for (int64_t c = 0; c < dv; ++c)
            a[c] *= alpha;
        }
      }
      DATAMUNGE_TRY(AT_SUFFIX(attn_product)(
          job,
          false,
          false,
          nq,
          dv,
          nk,
          1,
          scores,
          nk,
          dv ? v_data + key_row * dv : v_data,
          dv,
          1,
          acc,
          dv));
      j0 += nk;
    }
    for (int64_t r = 0; r < nq; ++r) {
      AT_TYPE*       out = dv ? output + (first_row + r) * dv : output;
      const AT_TYPE* a   = acc + r * dv;
      if (sums[r] > 0) {
        const AT_TYPE inverse = (AT_TYPE)1 / sums[r];
        for (int64_t c = 0; c < dv; ++c)
          out[c] = a[c] * inverse;
        lse[first_row + r] = maxima[r] + AT_LOG(sums[r]);
      } else {
        if (dv)
          memset(out, 0, (size_t)dv * sizeof(AT_TYPE));
        lse[first_row + r] = (AT_TYPE)INFINITY;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Own and release one forward workspace per worker range. */
static datamunge_status AT_SUFFIX(forward_tiles)(void* context, int64_t first, int64_t last) {
  const AttentionJob* job     = context;
  AT_TYPE*            scratch = attn_alloc(job->forward_scratch, job->width);
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "attention: forward tile workspace");
  const datamunge_status status = AT_SUFFIX(forward_range)(job, scratch, first, last);
  datamunge_free(scratch);
  return status;
}

/** @brief Compute the output/gradient dot product for each query row. */
static datamunge_status AT_SUFFIX(backward_delta)(void* context, int64_t first, int64_t last) {
  const AttentionJob* job = context;
  const AT_TYPE*      out = job->saved_output;
  const AT_TYPE*      go  = job->gradient;
  AT_TYPE* restrict delta = job->delta;
  const int64_t dv        = job->problem->value_width;
  for (int64_t r = first; r < last; ++r) {
    AT_TYPE sum = 0;
    for (int64_t c = 0; c < dv; ++c)
      sum += go[r * dv + c] * out[r * dv + c];
    delta[r] = sum;
  }
  return DATAMUNGE_OK;
}

/** @brief Recompute one score tile, then accumulate the requested adjoints. */
static datamunge_status AT_SUFFIX(backward_tile)(
    const AttentionJob* job,
    AT_TYPE*            weights,
    int64_t             b,
    int64_t             i0,
    int64_t             nq,
    int64_t             j0,
    int64_t             nk,
    bool                do_kv,
    bool                do_q) {
  const datamunge_nn_AttentionProblem* p = job->problem;
  const int64_t                        d = p->key_width, dv = p->value_width;
  const int64_t                        first_row = b * p->queries + i0, key_row = b * p->keys + j0;
  const AT_TYPE*                       q = (const AT_TYPE*)p->query + first_row * d;
  const AT_TYPE*                       k = (const AT_TYPE*)p->key + key_row * d;
  const AT_TYPE*                       v = dv ? (const AT_TYPE*)p->value + key_row * dv : p->value;
  const AT_TYPE* go    = dv ? (const AT_TYPE*)job->gradient + first_row * dv : job->gradient;
  const AT_TYPE* lse   = job->saved_lse;
  const AT_TYPE* delta = job->delta;
  AT_TYPE*       ds    = weights + job->scores;
  const AT_TYPE  scale = (AT_TYPE)p->scale;
  DATAMUNGE_TRY(
      AT_SUFFIX(attn_product)(job, false, true, nq, nk, d, scale, q, d, k, d, 0, weights, nk));
  AT_SUFFIX(attn_mask)(p, weights, b, i0, nq, j0, nk);
  for (int64_t r = 0; r < nq; ++r) {
    const AT_TYPE normalizer = lse[first_row + r];
    AT_TYPE*      row        = weights + r * nk;
    for (int64_t c = 0; c < nk; ++c)
      row[c] = AT_EXP(row[c] - normalizer);
  }
  DATAMUNGE_TRY(AT_SUFFIX(attn_product)(job, false, true, nq, nk, dv, 1, go, dv, v, dv, 0, ds, nk));
  for (int64_t r = 0; r < nq; ++r) {
    const AT_TYPE offset                = delta[first_row + r];
    const AT_TYPE* restrict probability = weights + r * nk;
    AT_TYPE* restrict derivative        = ds + r * nk;
    for (int64_t c = 0; c < nk; ++c)
      derivative[c] = probability[c] * (derivative[c] - offset);
  }
  if (do_kv) {
    AT_TYPE* value_grad = dv ? (AT_TYPE*)job->dv + key_row * dv : job->dv;
    DATAMUNGE_TRY(AT_SUFFIX(attn_product)(
        job, true, false, nk, dv, nq, 1, weights, nk, go, dv, 1, value_grad, dv));
    DATAMUNGE_TRY(AT_SUFFIX(attn_product)(
        job, true, false, nk, d, nq, scale, ds, nk, q, d, 1, (AT_TYPE*)job->dk + key_row * d, d));
  }
  if (do_q)
    DATAMUNGE_TRY(AT_SUFFIX(attn_product)(
        job,
        false,
        false,
        nq,
        d,
        nk,
        scale,
        ds,
        nk,
        k,
        d,
        1,
        (AT_TYPE*)job->dq + first_row * d,
        d));
  return DATAMUNGE_OK;
}

/** @brief Accumulate query tiles in order for complete heads or independent query blocks. */
static datamunge_status AT_SUFFIX(backward_query_range)(
    const AttentionJob* job,
    AT_TYPE*            scratch,
    int64_t             first,
    int64_t             last,
    bool                whole_head) {
  const datamunge_nn_AttentionProblem* p = job->problem;
  for (int64_t task = first; task < last; ++task) {
    const int64_t b     = whole_head ? task : task / job->query_blocks;
    const int64_t start = whole_head ? 0 : (task % job->query_blocks) * ATTENTION_QUERY_BLOCK;
    const int64_t end =
        whole_head ? p->queries : start + attn_min(ATTENTION_QUERY_BLOCK, p->queries - start);
    for (int64_t i0 = start; i0 < end;) {
      const int64_t nq    = attn_min(ATTENTION_QUERY_BLOCK, p->queries - i0);
      const int64_t limit = attn_key_limit(p, i0, nq);
      for (int64_t j0 = 0; j0 < limit;) {
        const int64_t nk = attn_min(ATTENTION_KEY_BLOCK, limit - j0);
        DATAMUNGE_TRY(AT_SUFFIX(backward_tile)(job, scratch, b, i0, nq, j0, nk, whole_head, true));
        j0 += nk;
      }
      i0 += nq;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Accumulate disjoint key and value blocks in ascending query order. */
static datamunge_status AT_SUFFIX(
    backward_key_range)(const AttentionJob* job, AT_TYPE* scratch, int64_t first, int64_t last) {
  const datamunge_nn_AttentionProblem* p = job->problem;
  for (int64_t task = first; task < last; ++task) {
    const int64_t b        = task / job->key_blocks;
    const int64_t j0       = (task % job->key_blocks) * ATTENTION_KEY_BLOCK;
    const int64_t capacity = attn_min(ATTENTION_KEY_BLOCK, p->keys - j0);
    for (int64_t i0 = 0; i0 < p->queries;) {
      const int64_t nq    = attn_min(ATTENTION_QUERY_BLOCK, p->queries - i0);
      const int64_t limit = attn_key_limit(p, i0, nq);
      if (limit > j0)
        DATAMUNGE_TRY(AT_SUFFIX(backward_tile)(
            job, scratch, b, i0, nq, j0, attn_min(capacity, limit - j0), true, false));
      i0 += nq;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Select the backward pass performed by a worker. */
typedef enum AT_SUFFIX(AttentionPass) {
  AT_SUFFIX(ATTENTION_WHOLE_HEAD), /**< Compute all adjoints per head. */
  AT_SUFFIX(ATTENTION_KEYS),       /**< Compute key and value adjoints by blocks. */
  AT_SUFFIX(ATTENTION_QUERIES)     /**< Compute query adjoints by blocks. */
} AT_SUFFIX(AttentionPass);

/** @brief Own and release a backward tile workspace around one worker range. */
static datamunge_status AT_SUFFIX(
    backward_tiles)(void* context, int64_t first, int64_t last, AT_SUFFIX(AttentionPass) pass) {
  const AttentionJob* job     = context;
  AT_TYPE*            scratch = attn_alloc(2 * job->scores, job->width);
  if (!scratch)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "attention: backward tile workspace");
  const datamunge_status status =
      pass == AT_SUFFIX(ATTENTION_KEYS)
          ? AT_SUFFIX(backward_key_range)(job, scratch, first, last)
          : AT_SUFFIX(backward_query_range)(
                job, scratch, first, last, pass == AT_SUFFIX(ATTENTION_WHOLE_HEAD));
  datamunge_free(scratch);
  return status;
}

/** @brief Run the complete-head reduction order. */
static datamunge_status AT_SUFFIX(backward_heads)(void* context, int64_t first, int64_t last) {
  return AT_SUFFIX(backward_tiles)(context, first, last, AT_SUFFIX(ATTENTION_WHOLE_HEAD));
}

/** @brief Run the independent key-block pass. */
static datamunge_status AT_SUFFIX(backward_keys)(void* context, int64_t first, int64_t last) {
  return AT_SUFFIX(backward_tiles)(context, first, last, AT_SUFFIX(ATTENTION_KEYS));
}

/** @brief Run the independent query-block pass. */
static datamunge_status AT_SUFFIX(backward_queries)(void* context, int64_t first, int64_t last) {
  return AT_SUFFIX(backward_tiles)(context, first, last, AT_SUFFIX(ATTENTION_QUERIES));
}

/** @brief Preserve the original pass assignment and sum order for each gradient. */
static datamunge_status AT_SUFFIX(backward)(AttentionJob* job) {
  DATAMUNGE_TRY(attn_schedule(job->rows, 32768, AT_SUFFIX(backward_delta), job));
  const int64_t batches = job->problem->batches;
  int           threads = 1;
  DATAMUNGE_TRY(datamunge_nn_get_num_threads(&threads));
  if (batches >= threads)
    return attn_schedule(batches, 1, AT_SUFFIX(backward_heads), job);
  DATAMUNGE_TRY(attn_schedule(batches * job->key_blocks, 1, AT_SUFFIX(backward_keys), job));
  return attn_schedule(batches * job->query_blocks, 1, AT_SUFFIX(backward_queries), job);
}
