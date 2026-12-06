// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file xml.c
 *  @brief Native CAD XML DOM, parser, and serializer.
 */
#include "detail/xml.h"

#include <datamunge/base/alloc.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief XML bytes with inline storage for short names and values. */
typedef struct XmlString {
  size_t size; /**< Bytes used, excluding the terminator. */
  union {
    char small[16]; /**< Inline bytes, including the terminator. */
    char* heap;     /**< Allocated bytes for longer strings. */
  } storage;        /**< Selected by size. */
} XmlString;

/** @brief An ordered name and value pair in a node's attribute table. */
typedef struct XmlAttr {
  XmlString name;  /**< Exact attribute name. */
  XmlString value; /**< Decoded or assigned value. */
} XmlAttr;

/** @brief Heap-owned DOM node with stable address and direct sibling links. */
struct datamunge_cad_XmlNode {
  datamunge_cad_XmlKind kind;    /**< Node kind. */
  XmlString name;               /**< Element or declaration name. */
  XmlString value;              /**< Stored node value. */
  XmlAttr* attrs;               /**< Attributes in document order. */
  size_t attr_count;            /**< Number of stored attributes. */
  size_t attr_capacity;         /**< Number of allocated entries. */
  size_t child_count;           /**< Number of direct children. */
  datamunge_cad_XmlNode* parent; /**< Owning parent or NULL. */
  datamunge_cad_XmlNode* first;  /**< First child or NULL. */
  datamunge_cad_XmlNode* last;   /**< Last child or NULL. */
  datamunge_cad_XmlNode* prev;   /**< Previous sibling or NULL. */
  datamunge_cad_XmlNode* next;   /**< Next sibling or NULL. */
};

/** @brief Borrows the current NUL-terminated string bytes. */
static datamunge_text string_bytes(const XmlString* s) {
  const char* data = s->size < sizeof(s->storage.small) ? s->storage.small : s->storage.heap;
  return datamunge_text_n(data, s->size);
}

/** @brief Releases a string's optional external storage. */
static void free_string(XmlString* s) {
  if (s->size >= sizeof(s->storage.small)) datamunge_free(s->storage.heap);
}

/** @brief Replaces a stored string after the new copy is ready. */
static datamunge_status set_string(XmlString* s, datamunge_text bytes) {
  XmlString next = {0};
  next.size = bytes.size;
  if (bytes.size >= sizeof(next.storage.small)) {
    DATAMUNGE_TRY(datamunge_text_dup(bytes, &next.storage.heap));
  } else if (bytes.size) {
    memcpy(next.storage.small, bytes.data, bytes.size);
  }
  free_string(s);
  *s = next;
  return DATAMUNGE_OK;
}

/** @brief Appends an individual child before an anchor already known to be direct, or at the end. */
static void link_child(datamunge_cad_XmlNode* parent, datamunge_cad_XmlNode* child, datamunge_cad_XmlNode* anchor) {
  child->parent = parent;
  child->prev = anchor ? anchor->prev : parent->last;
  child->next = anchor;
  if (child->prev) child->prev->next = child;
  else parent->first = child;
  if (anchor) anchor->prev = child;
  else parent->last = child;
  ++parent->child_count;
}

/** @brief Detaches a node from its direct parent and sibling list. */
static void unlink_child(datamunge_cad_XmlNode* node) {
  datamunge_cad_XmlNode* parent = node->parent;
  if (!parent) return;
  if (node->prev) node->prev->next = node->next;
  else parent->first = node->next;
  if (node->next) node->next->prev = node->prev;
  else parent->last = node->prev;
  --parent->child_count;
  node->parent = node->prev = node->next = NULL;
}

/** @brief Allocates one node and initializes its optional name. */
static datamunge_status new_node(datamunge_cad_XmlKind kind, datamunge_text name, datamunge_cad_XmlNode** out) {
  datamunge_cad_XmlNode* node = datamunge_calloc(1, sizeof(*node));
  if (!node) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD XML node");
  node->kind = kind;
  const datamunge_status status = set_string(&node->name, name);
  if (status == DATAMUNGE_OK) *out = node;
  else datamunge_free(node);
  return status;
}

/** @brief Releases one node's own strings and attribute table. */
static void free_node(datamunge_cad_XmlNode* node) {
  free_string(&node->name);
  free_string(&node->value);
  for (size_t i = 0; i < node->attr_count; ++i) {
    free_string(&node->attrs[i].name);
    free_string(&node->attrs[i].value);
  }
  datamunge_free(node->attrs);
  datamunge_free(node);
}

void datamunge_cad_xml_free(datamunge_cad_XmlNode* root) {
  if (root) unlink_child(root);
  while (root) {
    if (root->first) {
      root = root->first;
    } else {
      datamunge_cad_XmlNode* parent = root->parent;
      unlink_child(root);
      free_node(root);
      root = parent;
    }
  }
}

datamunge_status datamunge_cad_xml_create(datamunge_cad_XmlNode** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD XML document output");
  return new_node(DATAMUNGE_CAD_XML_DOCUMENT, datamunge_text_n(NULL, 0), out);
}

datamunge_cad_XmlKind datamunge_cad_xml_kind(const datamunge_cad_XmlNode* node) {
  return node ? node->kind : DATAMUNGE_CAD_XML_NULL;
}

const char* datamunge_cad_xml_name(const datamunge_cad_XmlNode* node) {
  return node ? string_bytes(&node->name).data : "";
}

const char* datamunge_cad_xml_value(const datamunge_cad_XmlNode* node) {
  return node ? string_bytes(&node->value).data : "";
}

/** @brief Borrows the first immediate child that supplies text. */
static datamunge_cad_XmlNode* text_child(const datamunge_cad_XmlNode* node) {
  for (datamunge_cad_XmlNode* c = node ? node->first : NULL; c; c = c->next) {
    if (c->kind == DATAMUNGE_CAD_XML_PCDATA || c->kind == DATAMUNGE_CAD_XML_CDATA) return c;
  }
  return NULL;
}

const char* datamunge_cad_xml_text(const datamunge_cad_XmlNode* node) {
  return datamunge_cad_xml_value(text_child(node));
}

size_t datamunge_cad_xml_child_count(const datamunge_cad_XmlNode* node) {
  return node ? node->child_count : 0;
}

datamunge_cad_XmlNode* datamunge_cad_xml_first_child(const datamunge_cad_XmlNode* node) {
  return node ? node->first : NULL;
}

datamunge_cad_XmlNode* datamunge_cad_xml_next(const datamunge_cad_XmlNode* node) {
  return node ? node->next : NULL;
}

/** @brief Matches an input span to a NUL-terminated name or token. */
static int name_matches(datamunge_text name, const char* literal, size_t size) {
  return name.size == size && (!size || memcmp(name.data, literal, size) == 0);
}

datamunge_cad_XmlNode* datamunge_cad_xml_find(datamunge_cad_XmlNode* first, const char* name) {
  const size_t size = name ? strlen(name) : 0;
  for (; first; first = first->next) {
    if (first->kind == DATAMUNGE_CAD_XML_ELEMENT && (!name || name_matches(string_bytes(&first->name), name, size))) {
      return first;
    }
  }
  return NULL;
}

/** @brief Finds a direct child through handle identity alone. */
static datamunge_cad_XmlNode* direct_child(datamunge_cad_XmlNode* parent, datamunge_cad_XmlNode* candidate) {
  if (!candidate) return NULL;
  for (datamunge_cad_XmlNode* child = parent ? parent->first : NULL; child; child = child->next) {
    if (child == candidate) return child;
  }
  return NULL;
}

datamunge_status datamunge_cad_xml_insert(datamunge_cad_XmlNode* parent, datamunge_cad_XmlKind kind, const char* name,
                                         datamunge_cad_XmlNode* anchor, datamunge_cad_XmlNode** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD XML child output");
  if (!parent) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  datamunge_cad_XmlNode* child = NULL;
  DATAMUNGE_TRY(new_node(kind, datamunge_text_of(name), &child));
  link_child(parent, child, direct_child(parent, anchor));
  *out = child;
  return DATAMUNGE_OK;
}

int datamunge_cad_xml_remove(datamunge_cad_XmlNode* parent, datamunge_cad_XmlNode* child) {
  child = direct_child(parent, child);
  if (!child) return 0;
  unlink_child(child);
  datamunge_cad_xml_free(child);
  return 1;
}

datamunge_status datamunge_cad_xml_set_value(datamunge_cad_XmlNode* node, const char* value) {
  return node ? set_string(&node->value, datamunge_text_of(value)) : DATAMUNGE_OK;
}

datamunge_status datamunge_cad_xml_set_text(datamunge_cad_XmlNode* node, const char* text) {
  if (!node) return DATAMUNGE_OK;
  datamunge_cad_XmlNode* child = text_child(node);
  if (child) return datamunge_cad_xml_set_value(child, text);
  DATAMUNGE_TRY(new_node(DATAMUNGE_CAD_XML_PCDATA, datamunge_text_n(NULL, 0), &child));
  const datamunge_status status = datamunge_cad_xml_set_value(child, text);
  if (status == DATAMUNGE_OK) link_child(node, child, NULL);
  else free_node(child);
  return status;
}

datamunge_cad_XmlAttribute datamunge_cad_xml_attribute(datamunge_cad_XmlNode* node, const char* name) {
  if (node && name) {
    const size_t size = strlen(name);
    for (size_t i = 0; i < node->attr_count; ++i) {
      if (name_matches(string_bytes(&node->attrs[i].name), name, size)) return (datamunge_cad_XmlAttribute){node, i};
    }
  }
  return (datamunge_cad_XmlAttribute){NULL, SIZE_MAX};
}

int datamunge_cad_xml_attr_exists(datamunge_cad_XmlAttribute attr) {
  return attr.owner && attr.index < attr.owner->attr_count;
}

const char* datamunge_cad_xml_attr_string(datamunge_cad_XmlAttribute attr, const char* fallback) {
  return datamunge_cad_xml_attr_exists(attr) ? string_bytes(&attr.owner->attrs[attr.index].value).data : fallback;
}

int datamunge_cad_xml_attr_int(datamunge_cad_XmlAttribute attr, int fallback) {
  const char* value = datamunge_cad_xml_attr_string(attr, NULL);
  if (!value || !*value) return fallback;
  char* end;
  const int previous = errno;
  errno = 0;
  const long number = strtol(value, &end, 10);
  const int valid = errno != ERANGE && end != value && number >= INT_MIN && number <= INT_MAX;
  if (!errno) errno = previous;
  return valid ? (int)number : fallback;
}

/** @brief Reserves capacity for a new owned attribute. */
static datamunge_status reserve_attr(datamunge_cad_XmlNode* node) {
  if (node->attr_count < node->attr_capacity) return DATAMUNGE_OK;
  if (node->attr_capacity > SIZE_MAX / sizeof(*node->attrs) / 2) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD XML attribute table too large");
  }
  const size_t capacity = node->attr_capacity ? node->attr_capacity * 2 : 2;
  void* grown = datamunge_realloc(node->attrs, capacity * sizeof(*node->attrs));
  if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD XML attributes");
  node->attrs = grown;
  node->attr_capacity = capacity;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_xml_append_attr(datamunge_cad_XmlNode* node, const char* name,
                                              datamunge_cad_XmlAttribute* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD XML attribute output");
  if (!node) {
    *out = (datamunge_cad_XmlAttribute){NULL, SIZE_MAX};
    return DATAMUNGE_OK;
  }
  XmlAttr item = {0};
  /* Copy before growing the table because the name can point to an existing attribute. */
  DATAMUNGE_TRY(set_string(&item.name, datamunge_text_of(name)));
  const datamunge_status status = reserve_attr(node);
  if (status == DATAMUNGE_OK) {
    *out = (datamunge_cad_XmlAttribute){node, node->attr_count};
    node->attrs[node->attr_count++] = item;
  } else {
    free_string(&item.name);
  }
  return status;
}

datamunge_status datamunge_cad_xml_set_attr(datamunge_cad_XmlAttribute attr, const char* value) {
  return datamunge_cad_xml_attr_exists(attr) ?
      set_string(&attr.owner->attrs[attr.index].value, datamunge_text_of(value)) : DATAMUNGE_OK;
}

datamunge_status datamunge_cad_xml_set_attr_int(datamunge_cad_XmlAttribute attr, int value) {
  char text[sizeof(value) * CHAR_BIT + 2];
  datamunge_text_snprintf(text, sizeof(text), "%d", value);
  return datamunge_cad_xml_set_attr(attr, text);
}

datamunge_status datamunge_cad_xml_set_attr_uint(datamunge_cad_XmlAttribute attr, unsigned int value) {
  char text[sizeof(value) * CHAR_BIT + 1];
  datamunge_text_snprintf(text, sizeof(text), "%u", value);
  return datamunge_cad_xml_set_attr(attr, text);
}

/** @brief Scans for a literal separator, returning the input length if absent. */
static size_t find_token(datamunge_text source, size_t start, const char* token, size_t length) {
  while (length <= source.size - start) {
    const char* found = memchr(source.data + start, (unsigned char)token[0], source.size - start - length + 1);
    if (!found) break;
    if (memcmp(found, token, length) == 0) return (size_t)(found - source.data);
    start = (size_t)(found - source.data) + 1;
  }
  return source.size;
}

/** @brief Appends the legacy UTF-8 encoding of a numeric entity. */
static void append_codepoint(datamunge_text_buffer* out, unsigned long cp) {
  char bytes[4];
  size_t size;
  if (cp <= 0x7f) {
    bytes[0] = (char)cp;
    size = 1;
  } else if (cp <= 0x7ff) {
    bytes[0] = (char)(0xc0 | (cp >> 6));
    bytes[1] = (char)(0x80 | (cp & 0x3f));
    size = 2;
  } else if (cp <= 0xffff) {
    bytes[0] = (char)(0xe0 | (cp >> 12));
    bytes[1] = (char)(0x80 | ((cp >> 6) & 0x3f));
    bytes[2] = (char)(0x80 | (cp & 0x3f));
    size = 3;
  } else {
    bytes[0] = (char)(0xf0 | (cp >> 18));
    bytes[1] = (char)(0x80 | ((cp >> 12) & 0x3f));
    bytes[2] = (char)(0x80 | ((cp >> 6) & 0x3f));
    bytes[3] = (char)(0x80 | (cp & 0x3f));
    size = 4;
  }
  datamunge_text_append(out, datamunge_text_n(bytes, size));
}

/** @brief Decodes a numeric character reference using the old decimal or hexadecimal prefix rules. */
static datamunge_status append_numeric(datamunge_text_buffer* out, datamunge_text entity) {
  const int hex = entity.size > 1 && (entity.data[1] == 'x' || entity.data[1] == 'X');
  const size_t skip = hex ? 2 : 1;
  const datamunge_text digits = datamunge_text_n(entity.data + skip, entity.size - skip);
  char local[64];
  char* text = local;
  if (digits.size >= sizeof(local)) {
    DATAMUNGE_TRY(datamunge_text_dup(digits, &text));
  } else {
    memcpy(text, digits.data, digits.size);
    text[digits.size] = '\0';
  }
  const unsigned long cp = strtoul(text, NULL, hex ? 16 : 10);
  if (text != local) datamunge_free(text);
  append_codepoint(out, cp);
  return DATAMUNGE_OK;
}

/** @brief Decodes the five predefined entities and copies unknown entities as written. */
static datamunge_status append_entity(datamunge_text_buffer* out, datamunge_text entity) {
  char decoded;
  if (entity.size && entity.data[0] == '#') return append_numeric(out, entity);
  if (name_matches(entity, "amp", 3)) decoded = '&';
  else if (name_matches(entity, "lt", 2)) decoded = '<';
  else if (name_matches(entity, "gt", 2)) decoded = '>';
  else if (name_matches(entity, "quot", 4)) decoded = '"';
  else if (name_matches(entity, "apos", 4)) decoded = '\'';
  else {
    datamunge_text_append(out, datamunge_text_n(entity.data - 1, entity.size + 2));
    return DATAMUNGE_OK;
  }
  datamunge_text_append(out, datamunge_text_n(&decoded, 1));
  return DATAMUNGE_OK;
}

/** @brief Decodes an attribute or plain text span into the DOM's owned string. */
static datamunge_status decoded_string(XmlString* out, datamunge_text source) {
  const char* amp = source.size ? memchr(source.data, '&', source.size) : NULL;
  if (!amp) return set_string(out, source);
  datamunge_text_buffer buffer = {0};
  const char* next = source.data;
  const char* end = next + source.size;
  while (amp) {
    const char* semi = memchr(amp + 1, ';', (size_t)(end - amp - 1));
    if (!semi) break;
    datamunge_text_append(&buffer, datamunge_text_n(next, (size_t)(amp - next)));
    const datamunge_status status = append_entity(&buffer, datamunge_text_n(amp + 1, (size_t)(semi - amp - 1)));
    if (status != DATAMUNGE_OK) {
      datamunge_text_buffer_free(&buffer);
      return status;
    }
    next = semi + 1;
    amp = memchr(next, '&', (size_t)(end - next));
  }
  if (!buffer.data && !buffer.failed) return set_string(out, source);
  datamunge_text_append(&buffer, datamunge_text_n(next, (size_t)(end - next)));
  const size_t size = buffer.size;
  char* bytes;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &bytes));
  if (size < sizeof(out->storage.small)) {
    const datamunge_status status = set_string(out, datamunge_text_n(bytes, size));
    datamunge_free(bytes);
    return status;
  }
  free_string(out);
  out->size = size;
  out->storage.heap = bytes;
  return DATAMUNGE_OK;
}

/** @brief Appends one parser text node, copying or decoding its value as needed. */
static datamunge_status append_text(datamunge_cad_XmlNode* parent, datamunge_cad_XmlKind kind, datamunge_text text) {
  datamunge_cad_XmlNode* node = NULL;
  DATAMUNGE_TRY(new_node(kind, datamunge_text_n(NULL, 0), &node));
  link_child(parent, node, NULL);
  return kind == DATAMUNGE_CAD_XML_CDATA ? set_string(&node->value, text) : decoded_string(&node->value, text);
}

/** @brief The bounded cursor of the lenient byte parser. */
typedef struct XmlCursor {
  datamunge_text source; /**< Borrowed XML input bytes. */
  size_t pos;            /**< Offset of the next unread byte. */
} XmlCursor;

/** @brief Returns whether the source has a fixed literal at the cursor. */
static int starts_with(const XmlCursor* cursor, const char* literal, size_t size) {
  return cursor->source.size - cursor->pos >= size &&
      memcmp(cursor->source.data + cursor->pos, literal, size) == 0;
}

/** @brief Advances past a literal terminator, or to end of input. */
static void through(XmlCursor* cursor, size_t start, const char* terminator, size_t length) {
  const size_t index = find_token(cursor->source, start, terminator, length);
  cursor->pos = index == cursor->source.size ? index : index + length;
}

/** @brief Advances through the same byte whitespace recognized by the legacy parser. */
static void skip_space(XmlCursor* cursor) {
  while (cursor->pos < cursor->source.size && isspace((unsigned char)cursor->source.data[cursor->pos])) ++cursor->pos;
}

/** @brief Borrows a token of legacy name characters and advances the cursor. */
static datamunge_text scan_name(XmlCursor* cursor) {
  const size_t start = cursor->pos;
  while (cursor->pos < cursor->source.size) {
    const unsigned char byte = (unsigned char)cursor->source.data[cursor->pos];
    if (!(isalnum(byte) || byte == ':' || byte == '_' || byte == '-' || byte == '.')) break;
    ++cursor->pos;
  }
  return datamunge_text_n(cursor->source.data + start, cursor->pos - start);
}

/** @brief Skips leading whitespace, processing instructions, and comments. */
static void skip_misc(XmlCursor* cursor) {
  for (;;) {
    skip_space(cursor);
    if (starts_with(cursor, "<?", 2)) through(cursor, cursor->pos, "?>", 2);
    else if (starts_with(cursor, "<!--", 4)) through(cursor, cursor->pos, "-->", 3);
    else break;
  }
}

/** @brief Borrows an attribute's quoted payload, or an empty span for a missing value. */
static datamunge_text scan_attr_value(XmlCursor* cursor) {
  const datamunge_text input = cursor->source;
  skip_space(cursor);
  if (cursor->pos < input.size && input.data[cursor->pos] == '=') {
    ++cursor->pos;
    skip_space(cursor);
    if (cursor->pos < input.size && (input.data[cursor->pos] == '\'' || input.data[cursor->pos] == '"')) {
      const char quote = input.data[cursor->pos++];
      const size_t start = cursor->pos;
      const char* closing = memchr(input.data + start, (unsigned char)quote, input.size - start);
      cursor->pos = closing ? (size_t)(closing - input.data) + 1 : input.size;
      return datamunge_text_n(input.data + start, cursor->pos - start - (closing != NULL));
    }
  }
  return datamunge_text_n(NULL, 0);
}

/** @brief Reads an opening element, making it the parent only after a non-self-closing delimiter. */
static datamunge_status open_element(XmlCursor* cursor, datamunge_cad_XmlNode** parent) {
  ++cursor->pos;
  const datamunge_text name = scan_name(cursor);
  datamunge_cad_XmlNode* node = NULL;
  DATAMUNGE_TRY(new_node(DATAMUNGE_CAD_XML_ELEMENT, name, &node));
  link_child(*parent, node, NULL);
  const datamunge_text source = cursor->source;
  for (;;) {
    skip_space(cursor);
    if (cursor->pos == source.size) return DATAMUNGE_OK;
    if (starts_with(cursor, "/>", 2)) {
      cursor->pos += 2;
      return DATAMUNGE_OK;
    }
    if (source.data[cursor->pos] == '>') {
      ++cursor->pos;
      *parent = node;
      return DATAMUNGE_OK;
    }

    const datamunge_text attr_name = scan_name(cursor);
    if (!attr_name.size) {
      ++cursor->pos;
      continue;
    }
    const datamunge_text value = scan_attr_value(cursor);
    DATAMUNGE_TRY(reserve_attr(node));
    XmlAttr* attr = &node->attrs[node->attr_count++];
    *attr = (XmlAttr){0};
    DATAMUNGE_TRY(set_string(&attr->name, attr_name));
    DATAMUNGE_TRY(decoded_string(&attr->value, value));
  }
}

/** @brief Builds the tree iteratively, with any end tag closing the current node. */
static datamunge_status parse_children(datamunge_cad_XmlNode* root, datamunge_text source) {
  XmlCursor cursor = {source, 0};
  datamunge_cad_XmlNode* parent = root;
  skip_misc(&cursor);
  while (cursor.pos < source.size) {
    if (source.data[cursor.pos] != '<') {
      const char* tag = memchr(source.data + cursor.pos, '<', source.size - cursor.pos);
      /* The previous parser did not flush plain text at end of input. */
      if (!tag) break;
      const size_t end = (size_t)(tag - source.data);
      const datamunge_text text = datamunge_text_n(source.data + cursor.pos, end - cursor.pos);
      DATAMUNGE_TRY(append_text(parent, DATAMUNGE_CAD_XML_PCDATA, text));
      cursor.pos = end;
    }
    if (starts_with(&cursor, "<!--", 4)) {
      through(&cursor, cursor.pos, "-->", 3);
    } else if (starts_with(&cursor, "<![CDATA[", 9)) {
      const size_t start = cursor.pos + 9;
      const size_t end = find_token(source, cursor.pos, "]]>", 3);
      DATAMUNGE_TRY(append_text(parent, DATAMUNGE_CAD_XML_CDATA, datamunge_text_n(source.data + start, end - start)));
      cursor.pos = end == source.size ? end : end + 3;
    } else if (starts_with(&cursor, "<?", 2)) {
      through(&cursor, cursor.pos, "?>", 2);
    } else if (starts_with(&cursor, "</", 2)) {
      through(&cursor, cursor.pos, ">", 1);
      if (parent == root) break;
      parent = parent->parent;
    } else {
      DATAMUNGE_TRY(open_element(&cursor, &parent));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_xml_parse(datamunge_text source, datamunge_cad_XmlNode** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD XML document output");
  datamunge_cad_XmlNode* root = NULL;
  DATAMUNGE_TRY(datamunge_cad_xml_create(&root));
  if (!source.data || !source.size) {
    *out = root;
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty document");
  }
  const datamunge_status status = parse_children(root, source);
  if (status != DATAMUNGE_OK) {
    datamunge_cad_xml_free(root);
    return status;
  }
  *out = root;
  return datamunge_cad_xml_find(root->first, NULL) ? DATAMUNGE_OK :
      datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "no element found");
}

/** @brief Sink for the streaming XML serializer. */
typedef struct XmlWriter {
  datamunge_cad_XmlWrite write; /**< Called for complete byte spans. */
  void* userdata;              /**< Opaque caller context. */
  char buffer[4096];            /**< Pending consecutive markup and text. */
  size_t used;                 /**< Number of pending bytes. */
  int started;                 /**< Whether the first insertion has reached the sink. */
} XmlWriter;

/** @brief Sends any pending output to the sink. */
static datamunge_status flush(XmlWriter* writer) {
  if (!writer->used) return DATAMUNGE_OK;
  const datamunge_text bytes = datamunge_text_n(writer->buffer, writer->used);
  writer->used = 0;
  return writer->write(bytes, writer->userdata);
}

/** @brief Combines short spans and sends large spans directly. */
static datamunge_status emit(XmlWriter* writer, const char* data, size_t size) {
  if (!size) return DATAMUNGE_OK;
  if (!writer->started) {
    /* A formatted C++ stream applies its initial width to the first insertion. */
    writer->started = 1;
    return writer->write(datamunge_text_n(data, size), writer->userdata);
  }
  if (size > sizeof(writer->buffer) - writer->used) DATAMUNGE_TRY(flush(writer));
  if (size > sizeof(writer->buffer)) return writer->write(datamunge_text_n(data, size), writer->userdata);
  memcpy(writer->buffer + writer->used, data, size);
  writer->used += size;
  return DATAMUNGE_OK;
}

/** @brief Writes one XML string, escaping text and optionally attribute quotes. */
static datamunge_status escaped(XmlWriter* writer, datamunge_text value, int attribute) {
  size_t start = 0;
  for (size_t i = 0; i < value.size; ++i) {
    const char byte = value.data[i];
    const char* literal = NULL;
    size_t size = 0;
    if (byte == '&') { literal = "&amp;"; size = 5; }
    else if (byte == '<') { literal = "&lt;"; size = 4; }
    else if (attribute && byte == '"') { literal = "&quot;"; size = 6; }
    if (literal) {
      if (i > start) DATAMUNGE_TRY(emit(writer, value.data + start, i - start));
      DATAMUNGE_TRY(emit(writer, literal, size));
      start = i + 1;
    } else if (!i && !writer->started) {
      /* Keep the initial plain-text character as a distinct insertion for formatted C++ streams. */
      DATAMUNGE_TRY(emit(writer, value.data, 1));
      start = 1;
    }
  }
  return start < value.size ? emit(writer, value.data + start, value.size - start) : DATAMUNGE_OK;
}

/** @brief Writes attributes in storage order, optionally leaving their values unescaped. */
static datamunge_status write_attrs(XmlWriter* writer, const datamunge_cad_XmlNode* node, int escape) {
  for (size_t i = 0; i < node->attr_count; ++i) {
    const datamunge_text name = string_bytes(&node->attrs[i].name);
    const datamunge_text value = string_bytes(&node->attrs[i].value);
    DATAMUNGE_TRY(emit(writer, " ", 1));
    DATAMUNGE_TRY(emit(writer, name.data, name.size));
    DATAMUNGE_TRY(emit(writer, "=\"", 2));
    DATAMUNGE_TRY(escape ? escaped(writer, value, 1) : emit(writer, value.data, value.size));
    DATAMUNGE_TRY(emit(writer, "\"", 1));
  }
  return DATAMUNGE_OK;
}

/** @brief Writes a node opening or leaf and returns whether traversal should visit its children. */
static datamunge_status write_open(XmlWriter* writer, const datamunge_cad_XmlNode* node, int* descend) {
  *descend = 0;
  const datamunge_text name = string_bytes(&node->name);
  const datamunge_text value = string_bytes(&node->value);
  switch (node->kind) {
    case DATAMUNGE_CAD_XML_DECLARATION:
      DATAMUNGE_TRY(emit(writer, "<?", 2));
      DATAMUNGE_TRY(name.size ? emit(writer, name.data, name.size) : emit(writer, "xml", 3));
      DATAMUNGE_TRY(write_attrs(writer, node, 0));
      return emit(writer, "?>", 2);
    case DATAMUNGE_CAD_XML_PCDATA:
      return escaped(writer, value, 0);
    case DATAMUNGE_CAD_XML_CDATA:
      DATAMUNGE_TRY(emit(writer, "<![CDATA[", 9));
      DATAMUNGE_TRY(emit(writer, value.data, value.size));
      return emit(writer, "]]>", 3);
    case DATAMUNGE_CAD_XML_ELEMENT:
      DATAMUNGE_TRY(emit(writer, "<", 1));
      DATAMUNGE_TRY(emit(writer, name.data, name.size));
      DATAMUNGE_TRY(write_attrs(writer, node, 1));
      *descend = node->first != NULL;
      return *descend ? emit(writer, ">", 1) : emit(writer, "/>", 2);
    default:
      *descend = node->first != NULL;
      return DATAMUNGE_OK;
  }
}

/** @brief Closes a previously opened nonempty element. */
static datamunge_status write_close(XmlWriter* writer, const datamunge_cad_XmlNode* node) {
  const datamunge_text name = string_bytes(&node->name);
  DATAMUNGE_TRY(emit(writer, "</", 2));
  DATAMUNGE_TRY(emit(writer, name.data, name.size));
  return emit(writer, ">", 1);
}

datamunge_status datamunge_cad_xml_save(const datamunge_cad_XmlNode* root, datamunge_cad_XmlWrite write, void* userdata) {
  if (!write) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD XML writer");
  XmlWriter writer;
  writer.write = write;
  writer.userdata = userdata;
  writer.used = 0;
  writer.started = 0;
  const datamunge_cad_XmlNode* node = root;
  while (node) {
    int descend;
    DATAMUNGE_TRY(write_open(&writer, node, &descend));
    if (descend) {
      node = node->first;
      continue;
    }
    while (node != root && !node->next) {
      node = node->parent;
      if (node->kind == DATAMUNGE_CAD_XML_ELEMENT) DATAMUNGE_TRY(write_close(&writer, node));
    }
    node = node == root ? NULL : node->next;
  }
  return flush(&writer);
}
