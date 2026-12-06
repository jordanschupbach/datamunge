// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file xml.cpp
/// @brief C++ XML handle and stream adapters over the CAD C tree.
#include "detail/xml.hpp"

#include <datamunge/base/bridge.hpp>
#include <string_view>

namespace datamunge::cad::detail::xml {

xml_attribute::operator bool() const { return datamunge_cad_xml_attr_exists({owner_, index_}) != 0; }

const char *xml_attribute::as_string(const char *def) const {
    return datamunge_cad_xml_attr_string({owner_, index_}, def);
}

int xml_attribute::as_int(int def) const { return datamunge_cad_xml_attr_int({owner_, index_}, def); }

void xml_attribute::set_value(const char *v) { base::check(datamunge_cad_xml_set_attr({owner_, index_}, v)); }
void xml_attribute::set_value(int v) { base::check(datamunge_cad_xml_set_attr_int({owner_, index_}, v)); }
void xml_attribute::set_value(unsigned int v) { base::check(datamunge_cad_xml_set_attr_uint({owner_, index_}, v)); }

const char *xml_text::get() const { return datamunge_cad_xml_text(node_); }
void xml_text::set(const char *v) { base::check(datamunge_cad_xml_set_text(node_, v)); }

const char *xml_node::name() const { return datamunge_cad_xml_name(node_); }
const char *xml_node::value() const { return datamunge_cad_xml_value(node_); }
xml_node_type xml_node::type() const { return static_cast<xml_node_type>(datamunge_cad_xml_kind(node_)); }

xml_node xml_node::child(const char *name) const {
    return xml_node(datamunge_cad_xml_find(datamunge_cad_xml_first_child(node_), name));
}

std::vector<xml_node> xml_node::children() const {
    std::vector<xml_node> children;
    children.reserve(datamunge_cad_xml_child_count(node_));
    for (auto child = datamunge_cad_xml_first_child(node_); child; child = datamunge_cad_xml_next(child)) {
        children.emplace_back(child);
    }
    return children;
}

std::vector<xml_node> xml_node::children(const char *name) const {
    std::vector<xml_node> children;
    for (auto child = datamunge_cad_xml_find(datamunge_cad_xml_first_child(node_), name); child;
         child = datamunge_cad_xml_find(datamunge_cad_xml_next(child), name)) {
        children.emplace_back(child);
    }
    return children;
}

xml_node xml_node::first_child() const { return xml_node(datamunge_cad_xml_first_child(node_)); }
xml_node xml_node::next_sibling() const { return xml_node(datamunge_cad_xml_next(node_)); }

xml_attribute xml_node::attribute(const char *name) const {
    const auto attr = datamunge_cad_xml_attribute(node_, name);
    return {attr.owner, attr.index};
}

xml_node xml_node::append_child(const char *name) { return insert_child_before(name, {}); }

xml_node xml_node::append_child(xml_node_type type) {
    Node *node = nullptr;
    base::check(datamunge_cad_xml_insert(node_, static_cast<datamunge_cad_XmlKind>(type), nullptr, nullptr, &node));
    return xml_node(node);
}

xml_node xml_node::insert_child_before(const char *name, const xml_node &anchor) {
    Node *node = nullptr;
    base::check(datamunge_cad_xml_insert(node_, DATAMUNGE_CAD_XML_ELEMENT, name, anchor.node_, &node));
    return xml_node(node);
}

xml_attribute xml_node::append_attribute(const char *name) {
    datamunge_cad_XmlAttribute attr{};
    base::check(datamunge_cad_xml_append_attr(node_, name, &attr));
    return {attr.owner, attr.index};
}

bool xml_node::remove_child(const xml_node &child) { return datamunge_cad_xml_remove(node_, child.node_) != 0; }

void xml_node::set_value(const char *v) { base::check(datamunge_cad_xml_set_value(node_, v)); }

xml_document::xml_document() { reset(); }
xml_document::~xml_document() { datamunge_cad_xml_free(root_); }

void xml_document::reset() {
    Node *root = nullptr;
    base::check(datamunge_cad_xml_create(&root));
    datamunge_cad_xml_free(root_);
    root_ = root;
}

xml_parse_result xml_document::load_buffer(const void *data, std::size_t size, xml_parse_flags, xml_encoding) {
    Node *root = nullptr;
    const auto status = datamunge_cad_xml_parse(datamunge_text_n(static_cast<const char *>(data), size), &root);
    if (status != DATAMUNGE_INVALID_ARGUMENT) base::check(status);
    datamunge_cad_xml_free(root_);
    root_ = root;
    return status == DATAMUNGE_OK ? xml_parse_result(true)
                                  : xml_parse_result(false, data && size ? "no element found" : "empty document");
}

xml_node xml_document::child(const char *name) const { return xml_node(root_).child(name); }

xml_node xml_document::document_element() const {
    return xml_node(datamunge_cad_xml_find(datamunge_cad_xml_first_child(root_), nullptr));
}

xml_node xml_document::append_child(const char *name) { return xml_node(root_).append_child(name); }
xml_node xml_document::append_child(xml_node_type type) { return xml_node(root_).append_child(type); }

/// @brief Streams one native XML byte span without propagating exceptions across C.
/// @param bytes Borrowed serialized bytes.
/// @param context The destination std::ostream.
/// @return DATAMUNGE_OK or the status carrying a stream exception.
static datamunge_status write_stream(datamunge_text bytes, void *context) noexcept {
    return base::guard([&] {
        auto &stream = *static_cast<std::ostream *>(context);
        if (stream.width()) {
            stream << std::string_view(bytes.data, bytes.size);
        } else {
            stream.write(bytes.data, static_cast<std::streamsize>(bytes.size));
        }
    });
}

void xml_document::save(std::ostream &os, const char *, xml_format_flags) const {
    base::check(datamunge_cad_xml_save(root_, write_stream, &os));
}

} // namespace datamunge::cad::detail::xml
