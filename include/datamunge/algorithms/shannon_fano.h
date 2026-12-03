/** @file shannon_fano.h
 *  @brief Shannon-Fano byte codes from top-down minimum-imbalance partitions, with checked
 *         prefix-code encoding and decoding of ASCII '0'/'1' payloads.
 *
 *  A code maps bytes to ASCII '0'/'1' words. In C a code is a 256-entry table of present flags
 *  and offsets into concatenated word characters; symbols are visited in unsigned byte order.
 *
 *  C++: datamunge/algorithms/shannon_fano.hpp wraps this API (datamunge::algorithms::shannon_fano_*).
 *
 *  Reference: Fano (1949), The transmission of information, MIT RLE Technical Report 65.
 */
#ifndef DATAMUNGE_ALGORITHMS_SHANNON_FANO_H
#define DATAMUNGE_ALGORITHMS_SHANNON_FANO_H

#include <datamunge/algorithms/prefix_code_types.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Byte-to-word model (C++ ShannonFanoCode).
 *
 *  Byte s is in the code when present[s] is nonzero; its word is chars[offsets[s], offsets[s + 1]).
 *  Codes returned by the library own @ref chars (release with datamunge_algorithms_ShannonFanoCode_free()). */
typedef struct datamunge_algorithms_ShannonFanoCode {
  unsigned char present[256]; /**< Nonzero for bytes in the code. */
  size_t offsets[257];        /**< Word offsets into chars (offsets[0] = 0). */
  char* chars;                /**< Concatenated ASCII '0'/'1' words. */
} datamunge_algorithms_ShannonFanoCode;

/** @brief Policies (C++ ShannonFanoOptions; defaults 1000000, 10000000, 1000000, 20000000, 1000000;
 *  zero disables each). */
typedef struct datamunge_algorithms_ShannonFanoOptions {
  size_t max_bytes;             /**< Source or decoded byte count. */
  size_t max_bits;              /**< Codeword bits or payload bits. */
  size_t max_nodes;             /**< Codec trie nodes. */
  size_t max_split_comparisons; /**< Partition boundaries inspected. */
  size_t max_trace_entries;     /**< Sorted scalars and split records, or emitted words. */
} datamunge_algorithms_ShannonFanoOptions;

/** @brief One partition choice. */
typedef struct datamunge_algorithms_ShannonFanoSplit {
  size_t begin;       /**< Inclusive sorted range start. */
  size_t end;         /**< Exclusive sorted range end. */
  size_t middle;      /**< First right-group address. */
  uint64_t left;      /**< Left group frequency. */
  uint64_t right;     /**< Right group frequency. */
  uint64_t imbalance; /**< |left - right|. */
} datamunge_algorithms_ShannonFanoSplit;

/** @brief Construction result. Release with datamunge_algorithms_ShannonFanoRun_free(). */
typedef struct datamunge_algorithms_ShannonFanoRun {
  datamunge_algorithms_ShannonFanoCode code; /**< Final prefix code. */
  size_t frequencies[256];   /**< Byte counts. */
  size_t weighted_bits;      /**< Sum of frequency times word length. */
  double entropy;            /**< Empirical base-2 entropy per byte. */
  double average_bits;       /**< weighted_bits / source bytes. */
  size_t split_comparisons;  /**< Boundaries compared. */
  size_t code_bit_appends;   /**< Word-bit appends. */
  unsigned symbol_order[256]; /**< Bytes in descending frequency, then signed-char order. */
  size_t symbol_count;       /**< Distinct bytes. */
  size_t sorted_count;       /**< symbol_count when traced, else zero (sorted_symbols/frequencies). */
  datamunge_algorithms_ShannonFanoSplit* splits; /**< Preorder partitions (trace only). */
  size_t split_count;        /**< Number of partitions. */
} datamunge_algorithms_ShannonFanoRun;

/** @brief Encoding or decoding result. Release with datamunge_algorithms_ShannonFanoCodecRun_free(). */
typedef struct datamunge_algorithms_ShannonFanoCodecRun {
  char* bits;             /**< Encoded ASCII payload (encoding only; NUL-terminated). */
  size_t bit_count;       /**< Payload length. */
  char* text;             /**< Decoded bytes (decoding only; NUL-terminated). */
  size_t text_size;       /**< Decoded byte count. */
  size_t bit_visits;      /**< Copied or traversed bits. */
  size_t trie_nodes;      /**< Validated trie nodes. */
  datamunge_algorithms_PrefixWordSpan* words; /**< Emitted words (trace only). */
  size_t word_count;      /**< Number of words. */
} datamunge_algorithms_ShannonFanoCodecRun;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_algorithms_ShannonFanoOptions datamunge_algorithms_shannon_fano_default_options(void);

/** @brief Builds the code of @p size bytes (no records).
 *  @param options NULL for the defaults.
 *  @return DATAMUNGE_LENGTH_ERROR for a source, bit, split or weighted-length bound, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_build_run(
    const char* text, size_t size, const datamunge_algorithms_ShannonFanoOptions* options,
    datamunge_algorithms_ShannonFanoRun* out);

/** @brief As datamunge_algorithms_shannon_fano_build_run() with the sorted alphabet and splits. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_build_trace(
    const char* text, size_t size, const datamunge_algorithms_ShannonFanoOptions* options,
    datamunge_algorithms_ShannonFanoRun* out);

/** @brief Releases the owned members of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_ShannonFanoRun_free(datamunge_algorithms_ShannonFanoRun* run);

/** @brief Releases the word characters of a library-owned @p code (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_ShannonFanoCode_free(datamunge_algorithms_ShannonFanoCode* code);

/** @brief Encodes @p size bytes with @p code into an ASCII payload.
 *  @param capture Nonzero to record emitted words.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty or nonbinary word, a prefix conflict or an absent
 *          byte; DATAMUNGE_LENGTH_ERROR for a policy; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_encode_run(
    const datamunge_algorithms_ShannonFanoCode* code, const char* text, size_t size,
    const datamunge_algorithms_ShannonFanoOptions* options, int capture, datamunge_algorithms_ShannonFanoCodecRun* out);

/** @brief Decodes exactly @p count bytes from the ASCII payload @p bits.
 *  @param capture Nonzero to record emitted words.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a malformed model, nonbinary, truncated, extra or wrong-count
 *          payload; DATAMUNGE_LENGTH_ERROR for a policy; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_decode_run(
    const datamunge_algorithms_ShannonFanoCode* code, const char* bits, size_t bit_count, size_t count,
    const datamunge_algorithms_ShannonFanoOptions* options, int capture, datamunge_algorithms_ShannonFanoCodecRun* out);

/** @brief Releases the owned members of @p run (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_ShannonFanoCodecRun_free(datamunge_algorithms_ShannonFanoCodecRun* run);

/** @brief Average encoded bits per byte of @p text under @p code with default policies (no payload).
 *  @return As datamunge_algorithms_shannon_fano_encode_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_average_bits(
    const datamunge_algorithms_ShannonFanoCode* code, const char* text, size_t size, double* out);

/** @brief The fixed pangram example text (static, NUL-terminated). */
DATAMUNGE_C_API const char* datamunge_algorithms_shannon_fano_example_text(void);

/** @brief Text with counts[i] copies of byte i, in byte order.
 *  @param max_bytes Total byte policy; zero disables.
 *  @p out receives a library-allocated NUL-terminated string (datamunge_free()).
 *  @return DATAMUNGE_INVALID_ARGUMENT for more than 256 counts, DATAMUNGE_LENGTH_ERROR for the policy or
 *          capacity, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_shannon_fano_frequency_text(const size_t* counts, size_t n,
                                                                                  size_t max_bytes, char** out,
                                                                                  size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SHANNON_FANO_H */
