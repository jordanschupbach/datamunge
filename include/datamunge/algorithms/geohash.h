/** @file geohash.h
 *  @brief Geohash encoding by alternating longitude/latitude bisection, bit traces, decoding
 *         to cells, ideal resolution and common prefixes.
 *
 *  Keys use the lowercase alphabet "0123456789bcdefghjkmnpqrstuvwxyz"; bit k (from 1) bisects
 *  longitude when odd and latitude when even, choosing the upper half when coordinate >= midpoint.
 *
 *  C++: datamunge/algorithms/geohash.hpp wraps this API.
 *
 *  Reference: Niemeyer (2008), geohash.org.
 */
#ifndef DATAMUNGE_ALGORITHMS_GEOHASH_H
#define DATAMUNGE_ALGORITHMS_GEOHASH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Cell endpoints in degrees. */
typedef struct datamunge_algorithms_GeohashBounds {
  double lat_lo; /**< Southern endpoint. */
  double lat_hi; /**< Northern endpoint. */
  double lon_lo; /**< Western endpoint. */
  double lon_hi; /**< Eastern endpoint. */
} datamunge_algorithms_GeohashBounds;

/** @brief Encoding counts. */
typedef struct datamunge_algorithms_GeohashWork {
  size_t bisections;          /**< Midpoint computations. */
  size_t longitude_steps;     /**< Longitude bisections. */
  size_t latitude_steps;      /**< Latitude bisections. */
  size_t emissions;           /**< Characters appended. */
  size_t unchanged_intervals; /**< Steps leaving the selected interval unchanged. */
  size_t collapsed_intervals; /**< Steps ending with equal selected endpoints. */
} datamunge_algorithms_GeohashWork;

/** @brief Encoding result. Release with datamunge_algorithms_GeohashRun_free(). */
typedef struct datamunge_algorithms_GeohashRun {
  char* hash;                                /**< NUL-terminated key. */
  size_t length;                             /**< Key length. */
  datamunge_algorithms_GeohashBounds bounds; /**< Final endpoints. */
  datamunge_algorithms_GeohashWork work;     /**< Counts. */
  size_t first_unchanged_bit;                /**< First unchanged step, 0 if none. */
  size_t first_collapsed_bit;                /**< First collapsed step, 0 if none. */
} datamunge_algorithms_GeohashRun;

/** @brief One bisection. */
typedef struct datamunge_algorithms_GeohashBit {
  size_t step;         /**< One-based bit number. */
  bool longitude;      /**< Longitude (else latitude). */
  double lower_before; /**< Lower endpoint before. */
  double upper_before; /**< Upper endpoint before. */
  double midpoint;     /**< (lower + upper) / 2. */
  bool upper;          /**< coordinate >= midpoint. */
  double lower_after;  /**< Lower endpoint after. */
  double upper_after;  /**< Upper endpoint after. */
  int symbol_value;    /**< Partial five-bit accumulator. */
  int bit_in_symbol;   /**< Position 0..4 in the group. */
} datamunge_algorithms_GeohashBit;

/** @brief One appended character. */
typedef struct datamunge_algorithms_GeohashEmission {
  size_t bit_step;                           /**< Bit completing the symbol. */
  size_t characters;                         /**< Output length after appending. */
  int symbol_value;                          /**< Alphabet index 0..31. */
  char symbol;                               /**< Character. */
  datamunge_algorithms_GeohashBounds bounds; /**< Bounds after this emission. */
} datamunge_algorithms_GeohashEmission;

/** @brief Run with every bit and emission. Release with datamunge_algorithms_GeohashTrace_free(). */
typedef struct datamunge_algorithms_GeohashTrace {
  double latitude;                                  /**< Input latitude. */
  double longitude;                                 /**< Input longitude. */
  datamunge_algorithms_GeohashBounds initial_bounds; /**< Whole world. */
  datamunge_algorithms_GeohashRun run;              /**< The run. */
  datamunge_algorithms_GeohashBit* bits;            /**< Bisections. */
  size_t bit_count;                                 /**< Number of bisections. */
  datamunge_algorithms_GeohashEmission* emissions;  /**< Emissions. */
  size_t emission_count;                            /**< Number of emissions. */
  size_t captured_records;                          /**< 1 + bits + emissions. */
} datamunge_algorithms_GeohashTrace;

/** @brief Decoded cell. */
typedef struct datamunge_algorithms_GeohashCell {
  datamunge_algorithms_GeohashBounds bounds; /**< Endpoints. */
  double latitude;                           /**< Center latitude. */
  double longitude;                          /**< Center longitude. */
  double latitude_span;                      /**< lat_hi - lat_lo. */
  double longitude_span;                     /**< lon_hi - lon_lo. */
  size_t latitude_bits;                      /**< Latitude bits consumed. */
  size_t longitude_bits;                     /**< Longitude bits consumed. */
  bool limited;                              /**< Some interval stagnated or collapsed. */
} datamunge_algorithms_GeohashCell;

/** @brief Ideal resolution of a key length. */
typedef struct datamunge_algorithms_GeohashResolution {
  size_t longitude_bits;    /**< ceil(5p / 2). */
  size_t latitude_bits;     /**< floor(5p / 2). */
  double longitude_degrees; /**< 360 / 2^longitude_bits. */
  double latitude_degrees;  /**< 180 / 2^latitude_bits. */
  bool spans_positive;      /**< Both spans are positive. */
} datamunge_algorithms_GeohashResolution;

/** @brief Releases @p run and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GeohashRun_free(datamunge_algorithms_GeohashRun* run);
/** @brief Releases @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GeohashTrace_free(datamunge_algorithms_GeohashTrace* trace);

/** @brief Encodes with max(0, precision) characters (see datamunge_algorithms_geohash_encode_run()).
 *  @return DATAMUNGE_INVALID_ARGUMENT for nonfinite or out-of-range coordinates; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_encode(double lat, double lon, int precision,
                                                                     datamunge_algorithms_GeohashRun* out);
/** @brief Encodes @p precision characters with counts.
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid coordinates or a negative precision; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_encode_run(double lat, double lon, int precision,
                                                                         datamunge_algorithms_GeohashRun* out);
/** @brief 6 precision + 1.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a negative precision. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_trace_records(int precision, size_t* out);
/** @brief Encodes and records every bit and emission (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_geohash_encode_run(); DATAMUNGE_LENGTH_ERROR over the quota. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_encode_trace(double lat, double lon, int precision,
                                                                           size_t max_records,
                                                                           datamunge_algorithms_GeohashTrace* out);
/** @brief Decodes a key into its cell.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a byte outside the alphabet. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_decode(datamunge_text hash,
                                                                     datamunge_algorithms_GeohashCell* out);
/** @brief Ideal resolution of @p precision characters.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a negative precision. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_resolution(int precision,
                                                                         datamunge_algorithms_GeohashResolution* out);
/** @brief Length of the common prefix of two keys.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a byte outside the alphabet in either key. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_geohash_common_prefix(datamunge_text a, datamunge_text b,
                                                                            size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GEOHASH_H */
