/** @file bucket_sort.c
 *  @brief Checked scatter/insertion/gather kernel for integer bucket sort, with optional records. */
#include <datamunge/algorithms/bucket_sort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "bucket sort: out of memory"); }

/* Exact floor(offset * count / span) without overflow (span <= 2^32). */
static size_t scatter_index(int value, int minimum, uint64_t span, size_t count) {
  const uint64_t offset = (uint64_t)((int64_t)value - minimum);
  const uint64_t k = (uint64_t)count;
  return (size_t)(offset * (k / span) + (offset * (k % span)) / span);
}

static datamunge_status add(size_t* target, size_t amount) {
  if (amount > SIZE_MAX - *target) return datamunge_error(DATAMUNGE_OVERFLOW, "bucket sort trace counter overflow");
  *target += amount;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bucket_sort_index(int value, int minimum, int maximum, size_t bucket_count,
                                                        size_t* out) {
  if (!bucket_count || minimum > maximum || value < minimum || value > maximum)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bucket sort requires a positive bucket count and an in-range value");
  const uint64_t span = (uint64_t)((int64_t)maximum - minimum) + 1;
  *out = scatter_index(value, minimum, span, bucket_count);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BucketSortTrace_free(datamunge_algorithms_BucketSortTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->output);
  datamunge_free(trace->bucket_of_input);
  datamunge_free(trace->scattered);
  datamunge_free(trace->buckets);
  memset(trace, 0, sizeof *trace);
}

/* Sorts values[0..n) in place. When t is non-NULL, fills its bounds and (if not a shortcut)
 * its scatter and work records; t->input/output are handled by the caller. */
static datamunge_status sort(int* values, size_t n, datamunge_algorithms_BucketSortTrace* t) {
  int minimum = 0, maximum = 0;
  uint64_t span = 0;
  if (n) {
    minimum = maximum = values[0];
    for (size_t i = 1; i < n; ++i) {
      if (values[i] < minimum) minimum = values[i];
      if (!(values[i] < maximum)) maximum = values[i];
    }
    span = (uint64_t)((int64_t)maximum - minimum) + 1;
  }
  if (t) {
    t->minimum = minimum;
    t->maximum = maximum;
    t->span = span;
    t->shortcut = true;
  }
  if (n <= 1 || minimum == maximum) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  const size_t count = n;
  size_t* destination = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* start = (size_t*)datamunge_calloc(count + 1, sizeof(size_t));
  int* scattered = (int*)datamunge_alloc(n * sizeof(int));
  datamunge_algorithms_BucketSortBucket* records = NULL;
  if (t) records = (datamunge_algorithms_BucketSortBucket*)datamunge_calloc(count, sizeof *records);
  if (!destination || !start || !scattered || (t && !records)) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    destination[i] = scatter_index(values[i], minimum, span, count);
    ++start[destination[i] + 1];
  }
  for (size_t b = 0; b < count; ++b) start[b + 1] += start[b];
  {
    /* Stable scatter: each bucket keeps encounter order. */
    size_t* fill = (size_t*)datamunge_alloc(count * sizeof(size_t));
    if (!fill) {
      status = no_memory();
      goto done;
    }
    memcpy(fill, start, count * sizeof(size_t));
    for (size_t i = 0; i < n; ++i) scattered[fill[destination[i]]++] = values[i];
    datamunge_free(fill);
  }
  memcpy(values, scattered, n * sizeof(int));
  for (size_t b = 0; b < count; ++b) {
    int* bucket = values + start[b];
    const size_t size = start[b + 1] - start[b];
    datamunge_algorithms_BucketSortBucket* record = t ? &records[b] : NULL;
    if (t) {
      record->offset = start[b];
      record->size = size;
      if (size) ++t->nonempty_buckets;
      if (t->max_occupancy < size) t->max_occupancy = size;
      if (size && size > SIZE_MAX / size) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "bucket sort occupancy square overflow");
        goto done;
      }
      if ((status = add(&t->occupancy_square_sum, size * size)) != DATAMUNGE_OK) goto done;
    }
    for (size_t i = 1; i < size; ++i) {
      const int key = bucket[i];
      size_t j = i;
      while (j > 0) {
        if (t && (status = add(&record->key_comparisons, 1)) != DATAMUNGE_OK) goto done;
        if (!(bucket[j - 1] > key)) break;
        bucket[j] = bucket[j - 1];
        --j;
        if (t && (status = add(&record->shifts, 1)) != DATAMUNGE_OK) goto done;
      }
      bucket[j] = key;
      if (t && (status = add(&record->placements, 1)) != DATAMUNGE_OK) goto done;
    }
    if (t) {
      if ((status = add(&t->key_comparisons, record->key_comparisons)) != DATAMUNGE_OK) goto done;
      if ((status = add(&t->shifts, record->shifts)) != DATAMUNGE_OK) goto done;
      if ((status = add(&t->placements, record->placements)) != DATAMUNGE_OK) goto done;
    }
  }
  if (t) {
    t->shortcut = false;
    t->bucket_count = count;
    t->bucket_of_input = destination;
    t->scattered = scattered;
    t->buckets = records;
    destination = NULL;
    scattered = NULL;
    records = NULL;
  }
done:
  datamunge_free(destination);
  datamunge_free(start);
  datamunge_free(scattered);
  datamunge_free(records);
  return status;
}

datamunge_status datamunge_algorithms_bucket_sort(int* values, size_t n) {
  if (n <= 1) return DATAMUNGE_OK;
  int* work = (int*)datamunge_alloc(n * sizeof(int));
  if (!work) return no_memory();
  memcpy(work, values, n * sizeof(int));
  const datamunge_status status = sort(work, n, NULL);
  if (status == DATAMUNGE_OK) memcpy(values, work, n * sizeof(int));
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_algorithms_bucket_sort_trace(const int* values, size_t n, datamunge_algorithms_BucketSortTrace* out) {
  memset(out, 0, sizeof *out);
  out->size = n;
  out->input = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  out->output = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!out->input || !out->output) {
    datamunge_algorithms_BucketSortTrace_free(out);
    return no_memory();
  }
  if (n) {
    memcpy(out->input, values, n * sizeof(int));
    memcpy(out->output, values, n * sizeof(int));
  }
  const datamunge_status status = sort(out->output, n, out);
  if (status != DATAMUNGE_OK) datamunge_algorithms_BucketSortTrace_free(out);
  return status;
}


datamunge_status datamunge_algorithms_bucket_sort_workloads(size_t count, uint32_t seed, int* uniform, int* clustered) {
  datamunge_random_MersenneTwister32* engine = (datamunge_random_MersenneTwister32*)datamunge_alloc(sizeof *engine);
  if (!engine) return no_memory();
  datamunge_random_MersenneTwister32_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(engine);
  for (size_t i = 0; i < count; ++i) {
    uint64_t u = 0;
    double z = 0;
    datamunge_random_uniform_u64(&source, 0, 999, &u);
    uniform[i] = (int)u;
    datamunge_random_normal_scaled(&source, 500.0, 4.0, &z);
    /* Clamp before conversion as well, so even an extreme draw cannot overflow int. */
    clustered[i] = (int)(z < 0.0 ? 0.0 : (999.0 < z ? 999.0 : z));
  }
  if (count >= 2) {
    clustered[0] = 0;
    clustered[1] = 999;
  }
  datamunge_free(engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bucket_sort_collision_input(size_t cluster_size, bool descending, int** out,
                                                                  size_t* count) {
  *out = NULL;
  *count = 0;
  const size_t limit = (size_t)INT_MAX;
  if (cluster_size > limit - 2 || cluster_size + 2 > limit / (cluster_size + 1))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "bucket sort collision endpoint does not fit int");
  const size_t endpoint = (cluster_size + 2) * (cluster_size + 1);
  int* result = (int*)datamunge_alloc((cluster_size + 2) * sizeof(int));
  if (!result) return no_memory();
  size_t k = 0;
  result[k++] = 0;
  for (size_t i = 0; i < cluster_size; ++i) result[k++] = (int)(descending ? cluster_size - i : i + 1);
  result[k++] = (int)endpoint;
  *out = result;
  *count = k;
  return DATAMUNGE_OK;
}
