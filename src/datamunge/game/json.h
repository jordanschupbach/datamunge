/** @file json.h
 *  @brief Private: bounded RFC 8259 JSON parser with exact number tokens, for scene import and
 *         the SafeTensors header.
 *
 *  C++: json.hpp (datamunge::game::detail::Json, JsonParser, quote) wraps this API. Not
 *  installed; include with a path relative to src/datamunge/game/.
 */
#ifndef DATAMUNGE_GAME_JSON_H
#define DATAMUNGE_GAME_JSON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief JSON grammar alternatives (C++ Json::Kind, same order). */
typedef enum datamunge_game_detail_JsonKind {
  DATAMUNGE_GAME_JSON_NULL = 0,    /**< null literal. */
  DATAMUNGE_GAME_JSON_BOOLEAN = 1, /**< true / false. */
  DATAMUNGE_GAME_JSON_NUMBER = 2,  /**< Exact lexical number token. */
  DATAMUNGE_GAME_JSON_STRING = 3,  /**< Decoded scalar UTF-8 string. */
  DATAMUNGE_GAME_JSON_ARRAY = 4,   /**< Ordered sequence of values. */
  DATAMUNGE_GAME_JSON_OBJECT = 5   /**< Members with unique keys. */
} datamunge_game_detail_JsonKind;

/** @brief One parsed JSON value; release a root with datamunge_game_detail_Json_free(). */
typedef struct datamunge_game_detail_Json {
  datamunge_game_detail_JsonKind kind; /**< Active alternative. */
  int boolean;                         /**< Boolean payload (1 for true). */
  char* text;                          /**< String payload or number token (NUL-terminated; may hold NUL bytes). */
  size_t text_size;                    /**< Bytes of text. */
  struct datamunge_game_detail_Json* items; /**< Array elements, or object member values. */
  size_t count;                        /**< Number of items. */
  char** keys;                         /**< Object member keys parallel to items, in document order (unique). */
  size_t* key_sizes;                   /**< Bytes of each key. */
} datamunge_game_detail_Json;

/** @brief Largest accepted document (16 MiB). */
#define DATAMUNGE_GAME_JSON_MAX_BYTES ((size_t)16 * 1024 * 1024)

/** @brief Checks the document size limit.
 *  @param size Document bytes.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("scene JSON exceeds 16 MiB"). */
datamunge_status datamunge_game_detail_json_check_size(size_t size);

/** @brief Parses exactly one value with no trailing non-whitespace bytes.
 *
 *  At most 64 nested containers and 1M values. Strings are decoded (including surrogate pairs)
 *  and validated as scalar UTF-8.
 *  @param source Document bytes.  @param size Their count.
 *  @param out Receives the tree (untouched on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("scene JSON exceeds 16 MiB", "scene JSON
 *          nesting or value limit exceeded"); DATAMUNGE_INVALID_ARGUMENT ("invalid scene JSON at
 *          byte <offset>", "duplicate scene JSON key", or a datamunge_game_detail_utf8()
 *          message); or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_game_detail_json_parse(const char* source, size_t size, datamunge_game_detail_Json* out);

/** @brief Releases a parsed tree and clears it (NULL is allowed). */
void datamunge_game_detail_Json_free(datamunge_game_detail_Json* json);

/** @brief Converts a number token to a finite double (std::from_chars semantics).
 *  @param token Token bytes.  @param size Their count.  @param out Receives the value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("scene number outside finite range") for
 *          malformed, overflowing, underflowing-to-zero or non-finite tokens. */
datamunge_status datamunge_game_detail_json_number(const char* token, size_t size, double* out);

/** @brief Converts an exact nonnegative decimal integer token without rounding.
 *  @param token Token bytes.  @param size Their count.  @param out Receives the value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("scene ID must be an exact nonnegative
 *          integer token"). */
datamunge_status datamunge_game_detail_json_integer(const char* token, size_t size, uint64_t* out);

/** @brief Encodes scalar UTF-8 as a quoted JSON string, escaping quotes, backslashes and
 *         control characters (as \\u00XX).
 *  @param text UTF-8 bytes.  @param size Their count.
 *  @param out Receives the quoted string, released with datamunge_free().
 *  @param out_size Receives its length (may be NULL).
 *  @return DATAMUNGE_OK, a datamunge_game_detail_utf8() error or DATAMUNGE_NO_MEMORY. */
datamunge_status datamunge_game_detail_json_quote(const char* text, size_t size, char** out, size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GAME_JSON_H */
