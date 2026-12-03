/** @file crc32.c
 *  @brief Table-driven reflected CRC-32, byte traces and bit-corruption censuses (see crc32.h). */
#include <datamunge/algorithms/crc32.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief The reflected table, generated at compile time. */
#define CRC_R(c) (((c) >> 1) ^ (0xEDB88320u & (~((c) & 1u) + 1u)))
#define CRC_R8(n) CRC_R(CRC_R(CRC_R(CRC_R(CRC_R(CRC_R(CRC_R(CRC_R((uint32_t)(n)))))))))
#define CRC_4(n) CRC_R8(n), CRC_R8((n) + 1), CRC_R8((n) + 2), CRC_R8((n) + 3)
#define CRC_16(n) CRC_4(n), CRC_4((n) + 4), CRC_4((n) + 8), CRC_4((n) + 12)
#define CRC_64(n) CRC_16(n), CRC_16((n) + 16), CRC_16((n) + 32), CRC_16((n) + 48)
static const uint32_t crc32_table[256] = {CRC_64(0), CRC_64(64), CRC_64(128), CRC_64(192)};

const uint32_t* datamunge_algorithms_crc32_table(void) { return crc32_table; }

uint32_t datamunge_algorithms_crc32_fold(uint32_t raw, datamunge_text data, datamunge_algorithms_Crc32ByteStep* events) {
  const unsigned char* bytes = (const unsigned char*)data.data;
  for (size_t index = 0; index < data.size; ++index) {
    const unsigned char byte = bytes[index];
    const uint32_t before = raw;
    const uint8_t address = (uint8_t)((raw ^ byte) & 0xFFu);
    const uint32_t value = crc32_table[address];
    raw = (raw >> 8) ^ value;
    if (events) {
      datamunge_algorithms_Crc32ByteStep e = {index, byte, before, address, value, raw};
      events[index] = e;
    }
  }
  return raw;
}

uint32_t datamunge_algorithms_crc32(datamunge_text data) {
  return datamunge_algorithms_crc32_fold(0xFFFFFFFFu, data, NULL) ^ 0xFFFFFFFFu;
}

datamunge_status datamunge_algorithms_crc32_trace(datamunge_text data, size_t max_bytes,
                                                  datamunge_algorithms_Crc32Trace* out) {
  memset(out, 0, sizeof *out);
  out->raw = 0xFFFFFFFFu;
  if (max_bytes && data.size > max_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRC-32: complete byte trace cap exceeded");
  if (data.size) {
    if (data.size > SIZE_MAX / sizeof *out->steps) return DATAMUNGE_NO_MEMORY;
    out->steps = datamunge_alloc(data.size * sizeof *out->steps);
    if (!out->steps) return DATAMUNGE_NO_MEMORY;
  }
  out->step_count = data.size;
  out->raw = datamunge_algorithms_crc32_fold(0xFFFFFFFFu, data, out->steps);
  out->checksum = out->raw ^ 0xFFFFFFFFu;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_Crc32Trace_free(datamunge_algorithms_Crc32Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

/** @brief Number of message bits, checked. */
static datamunge_status crc32_bits(size_t bytes, size_t* out) {
  if (bytes > SIZE_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRC-32: bit count overflow");
  *out = bytes * 8;
  return DATAMUNGE_OK;
}

/** @brief Toggles one validated bit. */
static void crc32_toggle(char* data, size_t bit) {
  data[bit / 8] = (char)((unsigned char)data[bit / 8] ^ (1u << (bit % 8)));
}

/** @brief Population count. */
static unsigned crc32_population(uint32_t value) {
  unsigned count = 0;
  while (value) {
    value &= value - 1;
    ++count;
  }
  return count;
}

datamunge_status datamunge_algorithms_crc32_flip_bits(datamunge_text data, const size_t* bits, size_t bit_count,
                                                      char* out) {
  size_t count = 0;
  DATAMUNGE_TRY(crc32_bits(data.size, &count));
  for (size_t i = 0; i < bit_count; ++i)
    if (bits[i] >= count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CRC-32: bit outside message");
  if (data.size) memcpy(out, data.data, data.size);
  for (size_t i = 0; i < bit_count; ++i) crc32_toggle(out, bits[i]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_crc32_flip_scan(datamunge_text data, size_t max_bytes_processed,
                                                      datamunge_algorithms_Crc32FlipScan* out) {
  memset(out, 0, sizeof *out);
  size_t bits = 0;
  DATAMUNGE_TRY(crc32_bits(data.size, &bits));
  if (bits == SIZE_MAX || (data.size && bits + 1 > SIZE_MAX / data.size))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRC-32: complete byte-fold count overflow");
  const size_t work = data.size * (bits + 1);
  if (max_bytes_processed && work > max_bytes_processed)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CRC-32: complete byte-fold budget exceeded");
  char* scratch = NULL;
  if (bits) {
    if (bits > SIZE_MAX / sizeof *out->flips) return DATAMUNGE_NO_MEMORY;
    out->flips = datamunge_alloc(bits * sizeof *out->flips);
    scratch = datamunge_alloc(data.size);
    if (!out->flips || !scratch) {
      datamunge_free(scratch);
      datamunge_algorithms_Crc32FlipScan_free(out);
      return DATAMUNGE_NO_MEMORY;
    }
    memcpy(scratch, data.data, data.size);
  }
  out->checksum = datamunge_algorithms_crc32(data);
  out->has_flips = bits != 0;
  if (bits) out->minimum_changed_bits = 32;
  long double total = 0;
  for (size_t bit = 0; bit < bits; ++bit) {
    crc32_toggle(scratch, bit);
    const uint32_t changed = datamunge_algorithms_crc32(datamunge_text_n(scratch, data.size));
    crc32_toggle(scratch, bit);
    const uint32_t syndrome = changed ^ out->checksum;
    const unsigned count = crc32_population(syndrome);
    datamunge_algorithms_Crc32Flip f = {bit, changed, syndrome, count};
    out->flips[bit] = f;
    out->detected += syndrome != 0;
    if (count < out->minimum_changed_bits) out->minimum_changed_bits = count;
    if (out->maximum_changed_bits < count) out->maximum_changed_bits = count;
    total += count;
  }
  out->flip_count = bits;
  if (bits) out->mean_changed_bits = (double)(total / bits);
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_Crc32FlipScan_free(datamunge_algorithms_Crc32FlipScan* scan) {
  if (!scan) return;
  datamunge_free(scan->flips);
  memset(scan, 0, sizeof *scan);
}
