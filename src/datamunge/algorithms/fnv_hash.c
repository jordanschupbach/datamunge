/** @file fnv_hash.c
 *  @brief FNV-1a byte-update kernel shared by the hashes and the trace.
 */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#define FNV64_BASIS 14695981039346656037ULL
#define FNV64_PRIME 1099511628211ULL
#define FNV32_BASIS 2166136261u
#define FNV32_PRIME 16777619u

/** @brief One XOR/multiply loop; @p mask is 2^bits - 1; @p steps may be NULL. */
static uint64_t fnv_hash(datamunge_text data, uint64_t basis, uint64_t prime, uint64_t mask,
                         datamunge_algorithms_FNVStep* steps) {
  uint64_t h = basis;
  for (size_t index = 0; index < data.size; ++index) {
    const unsigned char byte = (unsigned char)data.data[index];
    const uint64_t before = h;
    const uint64_t xored = h ^ byte;
    h = (xored * prime) & mask;
    if (steps) {
      steps[index].index = index;
      steps[index].byte = byte;
      steps[index].before = before;
      steps[index].xored = xored;
      steps[index].after = h;
    }
  }
  return h;
}

void datamunge_algorithms_FNVTrace_free(datamunge_algorithms_FNVTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

uint64_t datamunge_algorithms_fnv1a_64(datamunge_text data) {
  return fnv_hash(data, FNV64_BASIS, FNV64_PRIME, UINT64_MAX, NULL);
}

uint32_t datamunge_algorithms_fnv1a_32(datamunge_text data) {
  return (uint32_t)fnv_hash(data, FNV32_BASIS, FNV32_PRIME, UINT32_MAX, NULL);
}

datamunge_status datamunge_algorithms_fnv1a_trace(datamunge_text data, unsigned bits, size_t max_records,
                                                  datamunge_algorithms_FNVTrace* out) {
  if (bits != 32 && bits != 64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fnv1a_trace: bits must be 32 or 64");
  if ((max_records && data.size > max_records) || data.size > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FNVStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "fnv1a_trace: complete byte-record quota");
  datamunge_algorithms_FNVTrace t;
  memset(&t, 0, sizeof t);
  t.bits = bits;
  if (data.size) {
    t.steps = (datamunge_algorithms_FNVStep*)datamunge_alloc(data.size * sizeof *t.steps);
    if (!t.steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "fnv1a_trace: out of memory");
  }
  t.value = bits == 32 ? fnv_hash(data, FNV32_BASIS, FNV32_PRIME, UINT32_MAX, t.steps)
                       : fnv_hash(data, FNV64_BASIS, FNV64_PRIME, UINT64_MAX, t.steps);
  t.step_count = data.size;
  *out = t;
  return DATAMUNGE_OK;
}
