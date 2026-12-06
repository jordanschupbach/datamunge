/** @file xml.h
 *  @brief Private CAD XML tree, lenient byte parser, and compact writer.
 */
#ifndef DATAMUNGE_CAD_DETAIL_XML_H
#define DATAMUNGE_CAD_DETAIL_XML_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief The kinds of nodes retained by the CAD XML tree. */
typedef enum datamunge_cad_XmlKind {
  DATAMUNGE_CAD_XML_NULL,        /**< Missing node or transparent container. */
  DATAMUNGE_CAD_XML_DOCUMENT,    /**< Document root. */
  DATAMUNGE_CAD_XML_ELEMENT,     /**< Named element. */
  DATAMUNGE_CAD_XML_PCDATA,      /**< Decoded text data. */
  DATAMUNGE_CAD_XML_CDATA,       /**< Literal CDATA section. */
  DATAMUNGE_CAD_XML_DECLARATION  /**< Declaration written by the application. */
} datamunge_cad_XmlKind;

/** @brief One opaque node. It owns its descendants and keeps a stable address until removed. */
typedef struct datamunge_cad_XmlNode datamunge_cad_XmlNode;

/** @brief A borrowed attribute handle, stable across additions to the owner. */
typedef struct datamunge_cad_XmlAttribute {
  datamunge_cad_XmlNode* owner; /**< Element owning the attribute, or NULL. */
  size_t index;                /**< Ordinal of the attribute within the owner. */
} datamunge_cad_XmlAttribute;

/** @brief Allocates an empty document.
 *  @param out Receives the root on success. Free it with datamunge_cad_xml_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_create(datamunge_cad_XmlNode** out);

/** @brief Parses borrowed XML bytes with the legacy CAD grammar.
 *  Tolerates incomplete tags, does not resolve external entities, and keeps
 *  prefix-qualified names as written. On DATAMUNGE_INVALID_ARGUMENT for an
 *  empty or element-free document, @p out still receives the resulting tree.
 *  @param source Borrowed input bytes.
 *  @param out Receives the root on success or on a content error. Free with datamunge_cad_xml_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_parse(datamunge_text source, datamunge_cad_XmlNode** out);

/** @brief Releases a tree or subtree, detaching it from its parent when present.
 *  @param root Node to release, or NULL.
 */
DATAMUNGE_C_API void datamunge_cad_xml_free(datamunge_cad_XmlNode* root);

/** @brief Receives a non-owning run of serialized XML bytes.
 *  @param bytes Borrowed until the callback returns.
 *  @param userdata Callback context.
 *  @return DATAMUNGE_OK to continue or a status to stop writing.
 */
typedef datamunge_status (*datamunge_cad_XmlWrite)(datamunge_text bytes, void* userdata);

/** @brief Serializes an XML node and its descendants to a callback.
 *  @param root Borrowed node, or NULL for an empty output.
 *  @param write Receives successive byte spans and must leave the tree intact.
 *  @param userdata Passed to each callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a missing callback, or its failure status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_save(
    const datamunge_cad_XmlNode* root, datamunge_cad_XmlWrite write, void* userdata);

/** @brief Returns the node kind, or DATAMUNGE_CAD_XML_NULL. */
DATAMUNGE_C_API datamunge_cad_XmlKind datamunge_cad_xml_kind(const datamunge_cad_XmlNode* node);

/** @brief Borrows a node name as NUL-terminated bytes. NULL gives an empty string. */
DATAMUNGE_C_API const char* datamunge_cad_xml_name(const datamunge_cad_XmlNode* node);

/** @brief Borrows a node value as NUL-terminated bytes. NULL gives an empty string. */
DATAMUNGE_C_API const char* datamunge_cad_xml_value(const datamunge_cad_XmlNode* node);

/** @brief Borrows the value of the first direct text or CDATA child, or an empty string. */
DATAMUNGE_C_API const char* datamunge_cad_xml_text(const datamunge_cad_XmlNode* node);

/** @brief Counts the direct children of a node. */
DATAMUNGE_C_API size_t datamunge_cad_xml_child_count(const datamunge_cad_XmlNode* node);

/** @brief Borrows the first direct child, or NULL. */
DATAMUNGE_C_API datamunge_cad_XmlNode* datamunge_cad_xml_first_child(const datamunge_cad_XmlNode* node);

/** @brief Borrows the next sibling, or NULL. */
DATAMUNGE_C_API datamunge_cad_XmlNode* datamunge_cad_xml_next(const datamunge_cad_XmlNode* node);

/** @brief Searches the sibling chain starting at @p first for an element with the given name.
 *  @param first Initial node, or NULL for an empty chain.
 *  @param name Exact NUL-terminated name, or NULL to accept any element.
 *  @return The first match or NULL.
 */
DATAMUNGE_C_API datamunge_cad_XmlNode* datamunge_cad_xml_find(datamunge_cad_XmlNode* first, const char* name);

/** @brief Adds a child before a direct child anchor or at the end.
 *  @param parent Destination parent, or NULL for an empty result.
 *  @param kind Child kind.
 *  @param name NUL-terminated name, or NULL for an unnamed node.
 *  @param anchor Optional insertion point. A foreign anchor is ignored.
 *  @param out Receives a borrowed child handle on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or an allocation or size error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_insert(
    datamunge_cad_XmlNode* parent, datamunge_cad_XmlKind kind, const char* name,
    datamunge_cad_XmlNode* anchor, datamunge_cad_XmlNode** out);

/** @brief Removes a direct child. Returns 1 on removal and 0 if the child was absent. */
DATAMUNGE_C_API int datamunge_cad_xml_remove(datamunge_cad_XmlNode* parent, datamunge_cad_XmlNode* child);

/** @brief Replaces a node value. A NULL node is a successful no-op. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_set_value(datamunge_cad_XmlNode* node, const char* value);

/** @brief Replaces the first direct text child's value, appending a text node when needed. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_set_text(datamunge_cad_XmlNode* node, const char* text);

/** @brief Finds the first attribute with a given name, or returns an empty handle. */
DATAMUNGE_C_API datamunge_cad_XmlAttribute datamunge_cad_xml_attribute(datamunge_cad_XmlNode* node, const char* name);

/** @brief Tests whether an attribute handle exists. */
DATAMUNGE_C_API int datamunge_cad_xml_attr_exists(datamunge_cad_XmlAttribute attr);

/** @brief Borrows an attribute value, or returns @p fallback when it is absent. */
DATAMUNGE_C_API const char* datamunge_cad_xml_attr_string(datamunge_cad_XmlAttribute attr, const char* fallback);

/** @brief Reads a decimal integer prefix, returning @p fallback when it cannot fit an int. */
DATAMUNGE_C_API int datamunge_cad_xml_attr_int(datamunge_cad_XmlAttribute attr, int fallback);

/** @brief Appends an attribute, allowing duplicate names. A NULL node gives an empty handle. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_append_attr(
    datamunge_cad_XmlNode* node, const char* name, datamunge_cad_XmlAttribute* out);

/** @brief Copies a NUL-terminated attribute value. A missing handle is a successful no-op. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_set_attr(datamunge_cad_XmlAttribute attr, const char* value);

/** @brief Writes a signed decimal integer into an attribute. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_set_attr_int(datamunge_cad_XmlAttribute attr, int value);

/** @brief Writes an unsigned decimal integer into an attribute. */
DATAMUNGE_C_API datamunge_status datamunge_cad_xml_set_attr_uint(datamunge_cad_XmlAttribute attr, unsigned int value);

DATAMUNGE_C_END

#endif
