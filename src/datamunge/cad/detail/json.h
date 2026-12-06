/** @file json.h
 *  @brief Private compact JSON codec for CAD documents and glTF.
 *  @see json.hpp for the C++ value adapter.
 */
#ifndef DATAMUNGE_CAD_DETAIL_JSON_H
#define DATAMUNGE_CAD_DETAIL_JSON_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Kind of a CAD JSON value. */
typedef enum datamunge_cad_JsonKind {
  DATAMUNGE_CAD_JSON_NULL,   /**< JSON null. */
  DATAMUNGE_CAD_JSON_BOOL,   /**< Boolean. */
  DATAMUNGE_CAD_JSON_NUMBER, /**< Double-precision number. */
  DATAMUNGE_CAD_JSON_STRING, /**< Decoded bytes, possibly containing NUL. */
  DATAMUNGE_CAD_JSON_ARRAY,  /**< Ordered elements. */
  DATAMUNGE_CAD_JSON_OBJECT  /**< Ordered members, including possible duplicate keys. */
} datamunge_cad_JsonKind;

/** @brief The active value or container metadata of one JSON node. */
typedef struct datamunge_cad_JsonValue {
  datamunge_cad_JsonKind kind; /**< Active alternative. */
  int boolean;               /**< Boolean payload. */
  double number;             /**< Numeric payload. */
  datamunge_text text;       /**< Borrowed string bytes. */
  size_t count;              /**< Child count for an array or object. */
} datamunge_cad_JsonValue;

/** @brief One parsed JSON node. Release a parsed root with datamunge_cad_json_free(). */
typedef struct datamunge_cad_Json {
  datamunge_cad_JsonValue value;          /**< Kind and payload. */
  struct datamunge_cad_JsonMember* items; /**< Child entries for either container. */
  size_t capacity;                       /**< Allocated child slots. */
} datamunge_cad_Json;

/** @brief A child of a parsed JSON container. */
typedef struct datamunge_cad_JsonMember {
  datamunge_text key;       /**< Decoded key in an object, empty in an array. */
  datamunge_cad_Json node;  /**< Child value. */
} datamunge_cad_JsonMember;

/** @brief Reads the first JSON value. The parser preserves the legacy CAD grammar, including
 *         trailing bytes after the root, duplicate keys, and lenient number tokens.
 *  @param source Borrowed document bytes.
 *  @param out Receives the tree on success. Release it before overwriting it.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input,
 *          DATAMUNGE_LENGTH_ERROR for an unrepresentable allocation, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_json_parse(datamunge_text source, datamunge_cad_Json* out);

/** @brief Releases a parsed tree and resets its root to null.
 *  @param node Parsed root, or NULL.
 */
DATAMUNGE_C_API void datamunge_cad_json_free(datamunge_cad_Json* node);

/** @brief Receives a parsed value. String payload bytes are borrowed for the call only.
 *  @param node Destination node supplied by the caller or the child callback.
 *  @param value Parsed payload. Containers initially have zero children.
 *  @return DATAMUNGE_OK or the callback's failure status.
 */
typedef datamunge_status (*datamunge_cad_JsonSet)(void* node, const datamunge_cad_JsonValue* value);

/** @brief Allocates a destination child before its payload is read.
 *  @param node Destination container.
 *  @param key Borrowed member key for an object, or NULL for an array element.
 *  @param child Receives the destination child, borrowed until it and its descendants are read.
 *  @return DATAMUNGE_OK or the callback's failure status.
 */
typedef datamunge_status (*datamunge_cad_JsonAdd)(void* node, const datamunge_text* key, void** child);

/** @brief Reads directly into a caller-owned tree using the same grammar as json_parse().
 *  On failure the caller releases any partial nodes created by the callbacks.
 *  @param source Borrowed document bytes.
 *  @param root Destination root.
 *  @param set Assigns a parsed payload.
 *  @param add Appends an object member or array element.
 *  @return A parse status as in json_parse(), or a callback's failure status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_json_read(
    datamunge_text source, void* root, datamunge_cad_JsonSet set, datamunge_cad_JsonAdd add);

/** @brief Projects a borrowed node to its active payload for serialization.
 *  @param node Borrowed node.
 *  @return Its value view.
 */
typedef datamunge_cad_JsonValue (*datamunge_cad_JsonInspect)(const void* node);

/** @brief Projects a borrowed container to one of its children.
 *  @param node Borrowed container.
 *  @param index Valid child index.
 *  @param key Receives the borrowed key for object children.
 *  @return The borrowed child.
 */
typedef const void* (*datamunge_cad_JsonChild)(const void* node, size_t index, datamunge_text* key);

/** @brief Writes compact JSON from a borrowed tree of parsed or caller-owned nodes.
 *         With both callbacks NULL, @p root points to a datamunge_cad_Json.
 *  @param root Borrowed root.
 *  @param inspect Reads a node's value view, or NULL for the native tree.
 *  @param child Reads a container's children, or NULL for the native tree.
 *  @param out Receives NUL-terminated bytes on success. Release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_json_dump(
    const void* root, datamunge_cad_JsonInspect inspect, datamunge_cad_JsonChild child, char** out);

DATAMUNGE_C_END
#endif
