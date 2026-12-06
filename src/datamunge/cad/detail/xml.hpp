// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file xml.hpp
/// @brief C++ handles for the native CAD XML tree and its compact writer.
#pragma once

#include "xml.h"

#include <cstddef>
#include <ostream>
#include <string>
#include <vector>

/// @brief CAD's lightweight XML handles for document import and assembly.
namespace datamunge::cad::detail::xml {

/// @brief Node types retained by the native XML tree.
enum xml_node_type {
    node_null = DATAMUNGE_CAD_XML_NULL,               ///< Missing node or transparent container.
    node_document = DATAMUNGE_CAD_XML_DOCUMENT,       ///< Document root.
    node_element = DATAMUNGE_CAD_XML_ELEMENT,         ///< Named element.
    node_pcdata = DATAMUNGE_CAD_XML_PCDATA,            ///< Decoded text.
    node_cdata = DATAMUNGE_CAD_XML_CDATA,              ///< Literal CDATA.
    node_declaration = DATAMUNGE_CAD_XML_DECLARATION  ///< Application-written declaration.
};

/// @brief Compatibility parse option.
enum xml_parse_flags {
    parse_default ///< Use the lenient default grammar.
};
/// @brief Compatibility encoding option.
enum xml_encoding {
    encoding_utf8 ///< Read UTF-8 bytes.
};
/// @brief Compatibility output option.
enum xml_format_flags {
    format_raw ///< Write compact XML.
};

/// @brief Native node behind the borrowed C++ handles.
using Node = datamunge_cad_XmlNode;

/// @brief Copyable attribute handle, invalidated when the owning node is removed.
class xml_attribute {
public:
    /// @brief Constructs an empty attribute handle.
    xml_attribute() = default;
    /// @brief Borrows an attribute by its ordinal within an owning node.
    /// @param owner Owning node, or null for an empty handle.
    /// @param index Attribute ordinal.
    xml_attribute(Node *owner, std::size_t index) : owner_(owner), index_(index) {}
    /// @brief Returns whether the handle refers to an attribute.
    explicit operator bool() const;
    /// @brief Returns whether the handle is empty.
    bool operator!() const { return !static_cast<bool>(*this); }
    /// @brief Borrows a value, using the supplied default for an empty handle.
    /// @param def Fallback, empty by default.
    /// @return NUL-terminated value or the fallback pointer.
    const char *as_string(const char *def = "") const;
    /// @brief Reads a decimal integer prefix from the value.
    /// @param def Fallback when no in-range integer is present, zero by default.
    /// @return The parsed integer or the fallback.
    int as_int(int def = 0) const;
    /// @brief Copies a value into the attribute.
    /// @param v NUL-terminated bytes, or null to clear the value.
    void set_value(const char *v);
    /// @brief Copies a string up to its first NUL into the attribute.
    /// @param v Source string.
    void set_value(const std::string &v) { set_value(v.c_str()); }
    /// @brief Writes a signed decimal value.
    /// @param v Integer to format.
    void set_value(int v);
    /// @brief Writes an unsigned decimal value.
    /// @param v Integer to format.
    void set_value(unsigned int v);

private:
    Node *owner_ = nullptr;                              ///< Borrowed owning node.
    std::size_t index_ = static_cast<std::size_t>(-1);     ///< Attribute ordinal.
};

/// @brief Handle for an element's first immediate text or CDATA child.
class xml_text {
public:
    /// @brief Borrows a node to access its text.
    /// @param n Node, or null for an empty text handle.
    explicit xml_text(Node *n) : node_(n) {}
    /// @brief Returns the text bytes, or an empty string when no child supplies text.
    const char *get() const;
    /// @brief Replaces the first text child's value, adding a child if needed.
    /// @param v NUL-terminated value, or null for an empty value.
    void set(const char *v);
    /// @brief Replaces the text using bytes up to the first NUL of the string.
    /// @param v Source string.
    void set(const std::string &v) { set(v.c_str()); }

private:
    Node *node_ = nullptr; ///< Borrowed parent.
};

/// @brief Copyable node handle valid until its node is removed or its document is replaced.
class xml_node {
public:
    /// @brief Constructs an empty node handle.
    xml_node() = default;
    /// @brief Borrows a native node.
    /// @param n Borrowed node or null.
    explicit xml_node(Node *n) : node_(n) {}
    /// @brief Returns whether the node exists.
    explicit operator bool() const { return node_ != nullptr; }
    /// @brief Returns whether the handle is empty.
    bool operator!() const { return node_ == nullptr; }
    /// @brief Returns whether the handle is empty.
    bool empty() const { return node_ == nullptr; }
    /// @brief Compares node identity.
    /// @param o Other borrowed handle.
    /// @return True when both handles refer to the same node or are both empty.
    bool operator==(const xml_node &o) const { return node_ == o.node_; }

    /// @brief Returns the borrowed node name, or an empty string.
    const char *name() const;
    /// @brief Returns the stored node value, or an empty string.
    const char *value() const;
    /// @brief Returns this node's kind or node_null for an empty handle.
    xml_node_type type() const;

    /// @brief Borrows the first direct element with the requested name.
    /// @param name Exact name.
    /// @return Borrowed child or an empty node.
    xml_node child(const char *name) const;
    /// @brief Returns all direct children in order, including text.
    std::vector<xml_node> children() const;
    /// @brief Returns direct elements of the given name in order.
    /// @param name Exact name.
    /// @return Borrowed matching handles.
    std::vector<xml_node> children(const char *name) const;
    /// @brief Returns the first direct child or an empty handle.
    xml_node first_child() const;
    /// @brief Returns the next sibling or an empty handle.
    xml_node next_sibling() const;

    /// @brief Finds the first exact attribute match.
    /// @param name Exact attribute name.
    /// @return Borrowed attribute or an empty handle.
    xml_attribute attribute(const char *name) const;
    /// @brief Returns a handle for the first immediate text child.
    xml_text text() const { return xml_text(node_); }

    /// @brief Appends an element.
    /// @param name New element name.
    /// @return The borrowed child, or an empty handle if the parent is empty.
    xml_node append_child(const char *name);
    /// @brief Appends a node of the requested kind.
    /// @param type Kind of child to create.
    /// @return The borrowed child, or an empty handle if the parent is empty.
    xml_node append_child(xml_node_type type);
    /// @brief Inserts an element before an anchor or appends if the anchor is absent.
    /// @param name New element name.
    /// @param anchor Optional existing direct child.
    /// @return Borrowed new child or an empty handle.
    xml_node insert_child_before(const char *name, const xml_node &anchor);
    /// @brief Appends an attribute with an empty value, allowing duplicate names.
    /// @param name New attribute's name.
    /// @return Borrowed attribute or an empty handle.
    xml_attribute append_attribute(const char *name);
    /// @brief Removes a direct child and its descendants.
    /// @param child Candidate direct child.
    /// @return True when a child was removed.
    bool remove_child(const xml_node &child);
    /// @brief Replaces this node's stored value.
    /// @param v NUL-terminated bytes or null to clear the value.
    void set_value(const char *v);

private:
    Node *node_ = nullptr; ///< Borrowed native node.
};

/// @brief Parse result with the legacy XML diagnostic on content errors.
class xml_parse_result {
public:
    /// @brief Constructs a result with an optional diagnostic.
    /// @param ok Whether the input contained an element.
    /// @param desc Description to copy, empty by default.
    explicit xml_parse_result(bool ok, const char *desc = "") : ok_(ok), description_(desc) {}
    /// @brief Returns whether the parse found an element.
    explicit operator bool() const { return ok_; }
    /// @brief Returns whether the parse failed to find an element.
    bool operator!() const { return !ok_; }
    /// @brief Returns the diagnostic, empty for success.
    const char *description() const { return description_.c_str(); }

private:
    bool ok_;                  ///< Whether the parse succeeded.
    std::string description_;  ///< Owned diagnostic bytes.
};

/// @brief Owns an XML tree and invalidates its handles when the document is replaced.
class xml_document {
public:
    /// @brief Constructs an empty document.
    xml_document();
    /// @brief Releases the native tree.
    ~xml_document();
    /// @brief An owning document cannot be copied.
    xml_document(const xml_document &) = delete;
    /// @brief An owning document cannot be copy-assigned.
    xml_document &operator=(const xml_document &) = delete;

    /// @brief Replaces this tree with the result of lenient XML parsing.
    /// @param data Borrowed document bytes.
    /// @param size Byte length of the input.
    /// @param flags Compatibility parameter. The parser always uses its default grammar.
    /// @param encoding Compatibility parameter. Only UTF-8 bytes are supported.
    /// @return Success when an element was found, or a diagnostic with the resulting partial tree retained.
    xml_parse_result load_buffer(const void *data, std::size_t size, xml_parse_flags flags = parse_default,
                                  xml_encoding encoding = encoding_utf8);

    /// @brief Finds the first top-level element of the given name.
    /// @param name Exact name.
    /// @return Borrowed matching node or an empty handle.
    xml_node child(const char *name) const;
    /// @brief Returns the first top-level element, or an empty handle.
    xml_node document_element() const;
    /// @brief Appends a top-level element.
    /// @param name New element's name.
    /// @return Borrowed new element.
    xml_node append_child(const char *name);
    /// @brief Appends a top-level node of the given kind.
    /// @param type Node kind.
    /// @return Borrowed new node.
    xml_node append_child(xml_node_type type);
    /// @brief Serializes compact XML to a stream.
    /// @param os Destination stream.
    /// @param indent Compatibility string, ignored.
    /// @param flags Compatibility option. Output is always compact.
    void save(std::ostream &os, const char *indent = "", xml_format_flags flags = format_raw) const;
    /// @brief Discards all content and starts a new empty tree.
    void reset();

private:
    Node *root_ = nullptr; ///< Owned native document root.
};

} // namespace datamunge::cad::detail::xml
