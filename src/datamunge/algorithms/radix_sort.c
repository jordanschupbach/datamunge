/** @file radix_sort.c
 *  @brief Stable byte-LSD producer over sign-biased words (see radix_sort.h). */
#include <datamunge/algorithms/radix_sort.h>
#include <datamunge/base/alloc.h>
#include <string.h>

static datamunge_status rx_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "radix_sort: out of memory"); }

/** @brief Two's-complement reinterpretation of a biased word. */
static int64_t rx_decode(uint64_t key) {
  int64_t v;
  key ^= (uint64_t)1 << 63;
  memcpy(&v, &key, sizeof v);
  return v;
}

void datamunge_algorithms_RadixSortResult_free(datamunge_algorithms_RadixSortResult* result) {
  if (!result) return;
  datamunge_free(result->values);
  datamunge_free(result->origins);
  datamunge_free(result->passes);
  datamunge_free(result->pass_values);
  datamunge_free(result->pass_origins);
  memset(result, 0, sizeof *result);
}

static datamunge_status rx_solve(const int64_t* data, size_t n, const datamunge_algorithms_RadixSortOptions* o,
                                 bool capture, datamunge_algorithms_RadixSortResult* r, uint64_t* keys,
                                 uint64_t* buffer, size_t* origin_buffer) {
  const uint64_t bias = (uint64_t)1 << 63;
  for (size_t i = 0; i < n; ++i) keys[i] = (uint64_t)data[i] ^ bias;
  size_t history = 0;
  size_t* origins = r->origins;
  for (unsigned shift = 0; shift < 64; shift += 8) {
    if (capture) {
      if (n > (SIZE_MAX - 514) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "radix_sort: history capacity");
      const size_t cost = 2 * n + 514;
      if (cost > SIZE_MAX - history ||
          (o->max_trace_entries && (history > o->max_trace_entries || cost > o->max_trace_entries - history)))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "radix_sort: history policy");
      history += cost;
    }
    size_t count[257] = {0};
    for (size_t i = 0; i < n; ++i) {
      ++count[((keys[i] >> shift) & 255) + 1];
      ++r->digit_reads;
    }
    datamunge_algorithms_RadixSortPass* pass = capture ? &r->passes[r->pass_count] : NULL;
    if (pass) {
      pass->shift = shift;
      for (size_t i = 0; i < 256; ++i) pass->counts[i] = count[i + 1];
    }
    for (size_t i = 0; i < 256; ++i) {
      count[i + 1] += count[i];
      ++r->prefix_steps;
    }
    if (pass) memcpy(pass->offsets, count, sizeof count);
    for (size_t i = 0; i < n; ++i) {
      const uint64_t bucket = (keys[i] >> shift) & 255;
      ++r->digit_reads;
      const size_t j = count[bucket]++;
      buffer[j] = keys[i];
      origin_buffer[j] = origins[i];
      ++r->scatters;
    }
    uint64_t* tk = keys;
    keys = buffer;
    buffer = tk;
    size_t* to = origins;
    origins = origin_buffer;
    origin_buffer = to;
    if (pass) {
      memcpy(r->pass_origins + r->pass_count * n, origins, n * sizeof(size_t));
      for (size_t i = 0; i < n; ++i) r->pass_values[r->pass_count * n + i] = rx_decode(keys[i]);
      ++r->pass_count;
    }
  }
  /* Eight swaps: keys/origins are back in the caller-provided first buffers. */
  for (size_t i = 0; i < n; ++i) r->values[i] = rx_decode(keys[i]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_radix_sort_run(const int64_t* data, size_t n,
                                                     const datamunge_algorithms_RadixSortOptions* options, bool capture,
                                                     datamunge_algorithms_RadixSortResult* out) {
  memset(out, 0, sizeof *out);
  if ((options->max_keys && n > options->max_keys) || n > SIZE_MAX / 16)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "radix_sort: input/work capacity");
  const size_t bytes = n ? n * sizeof(uint64_t) : 1;
  out->values = (int64_t*)datamunge_alloc(bytes);
  out->origins = (size_t*)datamunge_alloc(bytes);
  if (!out->values || !out->origins) {
    datamunge_algorithms_RadixSortResult_free(out);
    return rx_oom();
  }
  out->size = n;
  for (size_t i = 0; i < n; ++i) out->origins[i] = i;
  if (n < 2) {
    if (n) out->values[0] = data[0];
    return DATAMUNGE_OK;
  }
  datamunge_status st = DATAMUNGE_OK;
  uint64_t* keys = (uint64_t*)datamunge_alloc(bytes);
  uint64_t* buffer = (uint64_t*)datamunge_alloc(bytes);
  size_t* origin_buffer = (size_t*)datamunge_alloc(bytes);
  if (!keys || !buffer || !origin_buffer) st = rx_oom();
  if (st == DATAMUNGE_OK && capture) {
    /* Storage for all eight passes; the history policy is still checked pass by pass. */
    if (n <= SIZE_MAX / 8 / sizeof(uint64_t)) {
      out->passes = (datamunge_algorithms_RadixSortPass*)datamunge_alloc(8 * sizeof *out->passes);
      out->pass_values = (int64_t*)datamunge_alloc(8 * n * sizeof(int64_t));
      out->pass_origins = (size_t*)datamunge_alloc(8 * n * sizeof(size_t));
      if (!out->passes || !out->pass_values || !out->pass_origins) st = rx_oom();
    } else {
      st = rx_oom();
    }
  }
  if (st == DATAMUNGE_OK) st = rx_solve(data, n, options, capture, out, keys, buffer, origin_buffer);
  datamunge_free(keys);
  datamunge_free(buffer);
  datamunge_free(origin_buffer);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RadixSortResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_radix_sort(int64_t* data, size_t n) {
  const datamunge_algorithms_RadixSortOptions o = {0, 0};
  datamunge_algorithms_RadixSortResult r;
  DATAMUNGE_TRY(datamunge_algorithms_radix_sort_run(data, n, &o, false, &r));
  if (n) memcpy(data, r.values, n * sizeof *data);
  datamunge_algorithms_RadixSortResult_free(&r);
  return DATAMUNGE_OK;
}
