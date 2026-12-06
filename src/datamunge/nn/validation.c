/** @file validation.c
 *  @brief Native fold construction, stratification and sample-weighted scores.
 */
#include <datamunge/nn/validation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief Error for an unavailable or unrepresentable workspace. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "cross-validation allocation");
}

void datamunge_nn_Folds_clear(datamunge_nn_Folds* folds) {
  if (folds) {
    datamunge_free(folds->data);
    datamunge_free(folds->indices);
    *folds = (datamunge_nn_Folds){0};
  }
}

/** @brief Copies validation views and builds sorted complements into one result buffer. */
static datamunge_status complete_folds(size_t rows, const datamunge_cvec_sz* validation,
                                       size_t count, datamunge_nn_Folds* out) {
  if (!count)
    return rows ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "each row must be held out exactly once")
                : DATAMUNGE_OK;
  if (!validation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing validation folds");
  if (rows > SIZE_MAX / count || rows * count > SIZE_MAX / sizeof(size_t))
    return no_memory();
  datamunge_nn_Folds result = {
      count, datamunge_calloc(count, sizeof *result.data), datamunge_alloc(rows * count * sizeof(size_t))};
  size_t* seen = datamunge_calloc(rows, sizeof *seen);
  datamunge_status status = DATAMUNGE_OK;
  size_t unique = 0;
  int repeated = 0;
  if (!result.data || !result.indices || !seen) {
    status = no_memory();
    goto done;
  }
  for (size_t fold = 0; fold < count; ++fold) {
    const datamunge_cvec_sz ids = validation[fold];
    const size_t stamp = fold + 1;
    size_t* block = result.indices + fold * rows;
    if (!ids.size) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "validation fold must be nonempty");
      goto done;
    }
    if (!ids.data) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid validation index");
      goto done;
    }
    for (size_t i = 0; i < ids.size; ++i) {
      const size_t row = datamunge_cvec_sz_get(ids, i);
      if (row >= rows || seen[row] == stamp) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid validation index");
        goto done;
      }
      unique += seen[row] == 0;
      repeated |= seen[row] != 0;
      seen[row] = stamp;
    }
    if (ids.size == rows) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "training fold must be nonempty");
      goto done;
    }
    size_t used = 0;
    for (size_t row = 0; row < rows; ++row) {
      // Validation is nonempty, so the speculative store stays inside the block.
      block[used] = row;
      used += seen[row] != stamp;
    }
    if (ids.stride == 1)
      memcpy(block + used, ids.data, ids.size * sizeof *block);
    else
      for (size_t i = 0; i < ids.size; ++i)
        block[used + i] = datamunge_cvec_sz_get(ids, i);
    result.data[fold].validation = datamunge_cvec_sz_of(block + used, ids.size);
    result.data[fold].training = datamunge_cvec_sz_of(block, used);
  }
  if (repeated || unique != rows)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "each row must be held out exactly once");

done:
  datamunge_free(seen);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_nn_Folds_clear(&result);
  return status;
}

datamunge_status datamunge_nn_complete_folds(size_t rows, const datamunge_cvec_sz* validation,
                                           size_t count, datamunge_nn_Folds* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing fold output");
  *out = (datamunge_nn_Folds){0};
  return complete_folds(rows, validation, count, out);
}

/** @brief Default Fisher-Yates permutation using the native MT19937-64 stream. */
static datamunge_status shuffle_rows(size_t* indices, size_t size, void* context) {
  datamunge_random_Source* engine = context;
  for (size_t i = size; i > 1; --i) {
    uint64_t j;
    datamunge_status status = datamunge_random_uniform_u64(engine, 0, i - 1, &j);
    if (status != DATAMUNGE_OK)
      return status;
    const size_t saved = indices[i - 1];
    indices[i - 1] = indices[j];
    indices[j] = saved;
  }
  return DATAMUNGE_OK;
}

/** @brief Partitions a contiguous buffer into balanced validation views. */
static void balanced_views(const size_t* indices, size_t rows, size_t k, datamunge_cvec_sz* views) {
  for (size_t fold = 0; fold < k; ++fold) {
    const size_t size = rows / k + (fold < rows % k);
    views[fold] = datamunge_cvec_sz_of(indices, size);
    indices += size;
  }
}

datamunge_status datamunge_nn_kfold(size_t rows, int k, uint64_t seed, int shuffle,
                                  datamunge_nn_FoldShuffle permute, void* context, datamunge_nn_Folds* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing fold output");
  *out = (datamunge_nn_Folds){0};
  if (k < 2 || (size_t)k > rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "k must be in [2, rows]");
  size_t* indices = datamunge_calloc(rows, sizeof *indices);
  datamunge_cvec_sz* views = datamunge_calloc((size_t)k, sizeof *views);
  datamunge_status status;
  if (!indices || !views) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < rows; ++i)
    indices[i] = i;
  if (shuffle) {
    if (permute) {
      status = permute(indices, rows, context);
    } else {
      datamunge_random_MersenneTwister64 engine;
      datamunge_random_MersenneTwister64_seed(&engine, seed);
      datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
      status = shuffle_rows(indices, rows, &source);
    }
    if (status != DATAMUNGE_OK)
      goto done;
  }
  balanced_views(indices, rows, (size_t)k, views);
  status = complete_folds(rows, views, (size_t)k, out);

done:
  datamunge_free(views);
  datamunge_free(indices);
  return status;
}

/** @brief Stably groups row indices by ascending signed labels using byte buckets.
 *  @param labels Class ID for each source row.
 *  @param rows Number of labels.
 *  @param members Receives row indices in class order, then source order.
 *  @param scratch Temporary row-index buffer of the same size.
 */
static void group_classes(const int* labels, size_t rows, size_t* members, size_t* scratch) {
  int minimum = labels[0], maximum = labels[0];
  for (size_t row = 1; row < rows; ++row) {
    if (labels[row] < minimum)
      minimum = labels[row];
    if (labels[row] > maximum)
      maximum = labels[row];
  }
  const unsigned base = (unsigned)minimum;
  unsigned span = (unsigned)maximum - base;
  size_t counts[256] = {0};
  for (size_t row = 0; row < rows; ++row)
    ++counts[((unsigned)labels[row] - base) & 255u];
  for (size_t bucket = 0, offset = 0; bucket < 256; ++bucket) {
    const size_t count = counts[bucket];
    counts[bucket] = offset;
    offset += count;
  }
  for (size_t row = 0; row < rows; ++row)
    members[counts[((unsigned)labels[row] - base) & 255u]++] = row;

  size_t* from = members;
  size_t* to = scratch;
  for (unsigned shift = 8; (span >>= 8) != 0; shift += 8) {
    memset(counts, 0, sizeof counts);
    for (size_t row = 0; row < rows; ++row)
      ++counts[(((unsigned)labels[from[row]] - base) >> shift) & 255u];
    for (size_t bucket = 0, offset = 0; bucket < 256; ++bucket) {
      const size_t count = counts[bucket];
      counts[bucket] = offset;
      offset += count;
    }
    for (size_t row = 0; row < rows; ++row) {
      const size_t index = from[row];
      to[counts[(((unsigned)labels[index] - base) >> shift) & 255u]++] = index;
    }
    size_t* swap = from;
    from = to;
    to = swap;
  }
  if (from != members)
    memcpy(members, from, rows * sizeof *members);
}

datamunge_status datamunge_nn_stratified_kfold(const int* labels, size_t rows, int k,
    uint64_t seed, datamunge_nn_FoldShuffle permute, void* context, datamunge_nn_Folds* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing fold output");
  *out = (datamunge_nn_Folds){0};
  if (k < 2 || !rows || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stratification needs labels and k >= 2");
  const size_t folds = (size_t)k;
  if (rows < folds)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "each class needs at least k rows");
  size_t* members = datamunge_calloc(rows, sizeof *members);
  size_t* indices = datamunge_calloc(rows, sizeof *indices);
  size_t* counts = datamunge_calloc(folds, sizeof *counts);
  datamunge_cvec_sz* views = datamunge_calloc(folds, sizeof *views);
  datamunge_status status;
  if (!members || !indices || !counts || !views) {
    status = no_memory();
    goto done;
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  if (!permute) {
    datamunge_random_MersenneTwister64_seed(&engine, seed);
    source = datamunge_random_MersenneTwister64_source(&engine);
    permute = shuffle_rows;
    context = &source;
  }
  group_classes(labels, rows, members, indices);
  balanced_views(indices, rows, folds, views);
  size_t fold = 0;
  for (size_t first = 0; first < rows;) {
    const int label = labels[members[first]];
    size_t end = first + 1;
    while (end < rows && labels[members[end]] == label)
      ++end;
    if (end - first < folds) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "each class needs at least k rows");
      goto done;
    }
    status = permute(members + first, end - first, context);
    if (status != DATAMUNGE_OK)
      goto done;
    for (size_t i = first; i < end; ++i) {
      const size_t start = (size_t)(views[fold].data - indices);
      indices[start + counts[fold]++] = members[i];
      if (++fold == folds)
        fold = 0;
    }
    first = end;
  }
  status = complete_folds(rows, views, folds, out);

done:
  datamunge_free(views);
  datamunge_free(counts);
  datamunge_free(indices);
  datamunge_free(members);
  return status;
}

datamunge_status datamunge_nn_cross_validate(const datamunge_nn_Fold* folds, size_t count,
    datamunge_nn_FoldEvaluate evaluate, void* context, datamunge_vec_f64 losses, double* mean) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross-validation needs folds");
  if (!folds || !evaluate || !mean || !losses.data || losses.size != count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid cross-validation inputs");
  size_t samples = 0;
  double sum = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_Fold fold = folds[i];
    if (!fold.training.size || !fold.validation.size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fold partitions must be nonempty");
    if (!fold.training.data || !fold.validation.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid cross-validation inputs");
    double loss = NAN;
    const datamunge_status status = evaluate(i, fold, &loss, context);
    if (status != DATAMUNGE_OK)
      return status;
    if (!isfinite(loss))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "nonfinite validation loss");
    if (fold.validation.size > SIZE_MAX - samples)
      return datamunge_error(DATAMUNGE_OVERFLOW, "cross-validation row count");
    *datamunge_vec_f64_at(losses, i) = loss;
    sum += loss * (double)fold.validation.size;
    samples += fold.validation.size;
  }
  *mean = sum / (double)samples;
  return DATAMUNGE_OK;
}
