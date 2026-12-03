/** @file crc32.h
 *  @brief Reflected CRC-32 (polynomial 0xEDB88320, IEEE 802.3 / zlib): checksums, byte traces,
 *         bit corruption and single-bit flip censuses.
 *
 *  C++: datamunge/algorithms/crc32.hpp wraps this API (datamunge::algorithms::crc32, crc32_trace,
 *  crc32_flip_bits, crc32_flip_scan).
 *
 *  Reference: Peterson and Brown (1961), Cyclic Codes for Error Detection, Proc. IRE 49(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_CRC32_H
#define DATAMUNGE_ALGORITHMS_CRC32_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One byte folded through the table kernel. */
typedef struct datamunge_algorithms_Crc32ByteStep {
  size_t index;          /**< Byte position. */
  uint8_t byte;          /**< Input byte. */
  uint32_t raw_before;   /**< Register before this byte. */
  uint8_t lookup_index;  /**< Table address (low byte of register XOR byte). */
  uint32_t table_value;  /**< Table entry used. */
  uint32_t raw_after;    /**< Register after this byte. */
} datamunge_algorithms_Crc32ByteStep;

/** @brief Checksum and byte events. Release with datamunge_algorithms_Crc32Trace_free(). */
typedef struct datamunge_algorithms_Crc32Trace {
  uint32_t checksum;                        /**< Finalized CRC. */
  uint32_t raw;                             /**< Register before the final XOR. */
  datamunge_algorithms_Crc32ByteStep* steps; /**< step_count events in input order. */
  size_t step_count;                        /**< Number of events (the message length). */
} datamunge_algorithms_Crc32Trace;

/** @brief CRC of one single-bit corruption. */
typedef struct datamunge_algorithms_Crc32Flip {
  size_t bit;            /**< Bit address (byte-major, LSB first). */
  uint32_t checksum;     /**< CRC of the corrupted message. */
  uint32_t syndrome;     /**< XOR against the original CRC. */
  unsigned changed_bits; /**< Popcount of the syndrome. */
} datamunge_algorithms_Crc32Flip;

/** @brief Every single-bit corruption of a message. Release with datamunge_algorithms_Crc32FlipScan_free(). */
typedef struct datamunge_algorithms_Crc32FlipScan {
  uint32_t checksum;                     /**< Original CRC. */
  size_t detected;                       /**< Nonzero syndromes. */
  bool has_flips;                        /**< Whether any input bit exists. */
  unsigned minimum_changed_bits;         /**< Smallest syndrome popcount (0 if no bits). */
  unsigned maximum_changed_bits;         /**< Largest syndrome popcount (0 if no bits). */
  double mean_changed_bits;              /**< Mean syndrome popcount (0 if no bits). */
  datamunge_algorithms_Crc32Flip* flips; /**< flip_count records in bit order. */
  size_t flip_count;                     /**< Eight times the message length. */
} datamunge_algorithms_Crc32FlipScan;

/** @brief The 256-entry table of the reflected polynomial 0xEDB88320.
 *  @return Static table. */
DATAMUNGE_C_API const uint32_t* datamunge_algorithms_crc32_table(void);

/** @brief Folds bytes into an uncomplemented register.
 *  @param raw Register before the bytes.
 *  @param data Bytes.
 *  @param events NULL, or a buffer of data.size events to fill.
 *  @return Register after the bytes. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_crc32_fold(uint32_t raw, datamunge_text data,
                                                         datamunge_algorithms_Crc32ByteStep* events);

/** @brief Finalized CRC-32 of @p data ("123456789" gives 0xCBF43926).
 *  @param data Bytes.
 *  @return The checksum. */
DATAMUNGE_C_API uint32_t datamunge_algorithms_crc32(datamunge_text data);

/** @brief Checksum with one event per byte.
 *  @param data Bytes.
 *  @param max_bytes Budget on the message length; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("CRC-32: complete byte trace cap exceeded");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crc32_trace(datamunge_text data, size_t max_bytes,
                                                                  datamunge_algorithms_Crc32Trace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_Crc32Trace_free(datamunge_algorithms_Crc32Trace* trace);

/** @brief Copies @p data with the listed bits toggled (a bit listed twice toggles back).
 *  @param data Bytes.
 *  @param bits Bit addresses (byte-major, LSB first).
 *  @param bit_count Number of addresses.
 *  @param out Buffer of data.size bytes (no terminator is written).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("CRC-32: bit outside message");
 *          DATAMUNGE_LENGTH_ERROR ("CRC-32: bit count overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crc32_flip_bits(datamunge_text data, const size_t* bits,
                                                                      size_t bit_count, char* out);

/** @brief CRC of every single-bit corruption of @p data.
 *  @param data Bytes.
 *  @param max_bytes_processed Budget on bytes folded, n*(8n+1); zero disables it.
 *  @param out Receives the scan (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("CRC-32: complete byte-fold count overflow",
 *          "CRC-32: complete byte-fold budget exceeded", "CRC-32: bit count overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crc32_flip_scan(datamunge_text data, size_t max_bytes_processed,
                                                                      datamunge_algorithms_Crc32FlipScan* out);

/** @brief Releases a scan and zeroes it (NULL is ignored).
 *  @param scan The scan. */
DATAMUNGE_C_API void datamunge_algorithms_Crc32FlipScan_free(datamunge_algorithms_Crc32FlipScan* scan);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CRC32_H */
