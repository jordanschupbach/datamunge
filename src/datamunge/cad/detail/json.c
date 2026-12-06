/** @file json.c
 *  @brief Legacy CAD JSON grammar and compact writer.
 */
#include "json.h"

#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#if defined(DATAMUNGE_SOFTWARE_INT128) || defined(__TINYC__)
#define RYU_ONLY_64_BIT_OPS
#endif
#include "ryu/d2s.inc"

/** @brief A bounded cursor within the input bytes. */
typedef struct JsonCursor {
  const char* next; /**< Next unread byte. */
  const char* end;  /**< One past the last input byte. */
} JsonCursor;

/** @brief Advances over the four whitespace bytes in JSON. */
static void skip_space(JsonCursor* cursor) {
  while (cursor->next != cursor->end && (*cursor->next == ' ' || *cursor->next == '\t' ||
         *cursor->next == '\r' || *cursor->next == '\n')) {
    ++cursor->next;
  }
}

/** @brief Consumes @p byte if it is at the cursor. */
static int consume(JsonCursor* cursor, char byte) {
  if (cursor->next == cursor->end || *cursor->next != byte) return 0;
  ++cursor->next;
  return 1;
}

/** @brief Consumes the given literal prefix when present. */
static int consume_literal(JsonCursor* cursor, const char* literal, size_t size) {
  if ((size_t)(cursor->end - cursor->next) < size || memcmp(cursor->next, literal, size) != 0) return 0;
  cursor->next += size;
  return 1;
}

/** @brief Records a parse error. */
static datamunge_status malformed_json(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD JSON");
}

/** @brief Appends a Unicode code point as the legacy UTF-8 byte sequence. */
static void append_code_point(datamunge_text_buffer* buffer, unsigned code) {
  char bytes[4];
  size_t count;
  if (code < 0x80) {
    bytes[0] = (char)code;
    count = 1;
  } else if (code < 0x800) {
    bytes[0] = (char)(0xc0 | (code >> 6));
    bytes[1] = (char)(0x80 | (code & 0x3f));
    count = 2;
  } else if (code < 0x10000) {
    bytes[0] = (char)(0xe0 | (code >> 12));
    bytes[1] = (char)(0x80 | ((code >> 6) & 0x3f));
    bytes[2] = (char)(0x80 | (code & 0x3f));
    count = 3;
  } else {
    bytes[0] = (char)(0xf0 | (code >> 18));
    bytes[1] = (char)(0x80 | ((code >> 12) & 0x3f));
    bytes[2] = (char)(0x80 | ((code >> 6) & 0x3f));
    bytes[3] = (char)(0x80 | (code & 0x3f));
    count = 4;
  }
  datamunge_text_append(buffer, datamunge_text_n(bytes, count));
}

/** @brief Reads four escape bytes using the legacy hexadecimal prefix conversion. */
static unsigned hex_escape(const char* bytes) {
  char digits[5];
  memcpy(digits, bytes, 4);
  digits[4] = '\0';
  return (unsigned)strtoul(digits, NULL, 16);
}

/** @brief Decodes a string escape and advances past it. */
static int parse_escape(JsonCursor* cursor, datamunge_text_buffer* buffer) {
  if (cursor->next == cursor->end) return 0;
  char escape = *cursor->next++;
  switch (escape) {
    case '"': case '\\': case '/': break;
    case 'n': escape = '\n'; break;
    case 't': escape = '\t'; break;
    case 'r': escape = '\r'; break;
    case 'b': escape = '\b'; break;
    case 'f': escape = '\f'; break;
    case 'u': {
      if (cursor->end - cursor->next < 4) return 0;
      unsigned code = hex_escape(cursor->next);
      cursor->next += 4;
      if (code >= 0xd800 && code <= 0xdbff && cursor->end - cursor->next >= 6 &&
          cursor->next[0] == '\\' && cursor->next[1] == 'u') {
        const unsigned low = hex_escape(cursor->next + 2);
        if (low >= 0xdc00 && low <= 0xdfff) {
          code = 0x10000 + (code - 0xd800) * 0x400 + low - 0xdc00;
          cursor->next += 6;
        }
      }
      append_code_point(buffer, code);
      return 1;
    }
    default: return 0;
  }
  datamunge_text_append(buffer, datamunge_text_n(&escape, 1));
  return 1;
}

/** @brief Scans ordinary string bytes up to the next quote or backslash. */
static datamunge_text scan_string_bytes(JsonCursor* cursor) {
  const char* start = cursor->next;
  while (cursor->next != cursor->end && *cursor->next != '"' && *cursor->next != '\\') ++cursor->next;
  return datamunge_text_n(start, (size_t)(cursor->next - start));
}

/** @brief Reads a string, borrowing the source when no unescaping is needed.
 *  Decoded bytes are owned by the caller's scratch buffer.
 */
static datamunge_status parse_string(JsonCursor* cursor, datamunge_text_buffer* scratch, datamunge_text* result) {
  if (!consume(cursor, '"')) return malformed_json();
  const datamunge_text initial = scan_string_bytes(cursor);
  if (consume(cursor, '"')) {
    *result = initial;
    return DATAMUNGE_OK;
  }

  datamunge_text_append(scratch, initial);
  while (consume(cursor, '\\') && parse_escape(cursor, scratch)) {
    datamunge_text_append(scratch, scan_string_bytes(cursor));
    if (consume(cursor, '"')) {
      if (scratch->failed) return datamunge_error(DATAMUNGE_NO_MEMORY, "decoding CAD JSON string");
      *result = datamunge_text_n(scratch->data, scratch->size);
      return DATAMUNGE_OK;
    }
  }
  return malformed_json();
}

/** @brief Advances through ASCII decimal digits. */
static void scan_digits(JsonCursor* cursor) {
  while (cursor->next != cursor->end && *cursor->next >= '0' && *cursor->next <= '9') ++cursor->next;
}

/** @brief Reads the legacy decimal number token into a double. */
static datamunge_status parse_number(JsonCursor* cursor, double* number) {
  const char* start = cursor->next;
  consume(cursor, '-');
  const char* first_digit = cursor->next;
  scan_digits(cursor);
  if (cursor->next == first_digit) return malformed_json();
  if (consume(cursor, '.')) scan_digits(cursor);
  if (consume(cursor, 'e') || consume(cursor, 'E')) {
    if (!consume(cursor, '+')) consume(cursor, '-');
    scan_digits(cursor);
  }

  char local[64];
  const size_t size = (size_t)(cursor->next - start);
  char* token = local;
  if (size >= sizeof(local)) {
    DATAMUNGE_TRY(datamunge_text_dup(datamunge_text_n(start, size), &token));
  } else {
    memcpy(token, start, size);
    token[size] = '\0';
  }
  /* Match the legacy strtod conversion, including LC_NUMERIC and incomplete exponents. */
  *number = strtod(token, NULL);
  if (token != local) datamunge_free(token);
  return DATAMUNGE_OK;
}

void datamunge_cad_json_free(datamunge_cad_Json* node) {
  if (!node) return;
  for (size_t index = 0; index < node->value.count; ++index) {
    datamunge_free((void*)node->items[index].key.data);
    datamunge_cad_json_free(&node->items[index].node);
  }
  datamunge_free(node->items);
  datamunge_free((void*)node->value.text.data);
  memset(node, 0, sizeof(*node));
}

/** @brief Destination operations used by the grammar. */
typedef struct JsonReader {
  datamunge_cad_JsonSet set; /**< Assigns a payload. */
  datamunge_cad_JsonAdd add; /**< Creates a child node. */
} JsonReader;

/** @brief Parses one value into the chosen destination tree. */
static datamunge_status parse_value(JsonCursor* cursor, const JsonReader* reader, void* node);

/** @brief Reads an array or object after its opening delimiter. */
static datamunge_status parse_container(JsonCursor* cursor, const JsonReader* reader, void* node, int object) {
  const char end = object ? '}' : ']';
  datamunge_cad_JsonValue value = {0};
  value.kind = object ? DATAMUNGE_CAD_JSON_OBJECT : DATAMUNGE_CAD_JSON_ARRAY;
  DATAMUNGE_TRY(reader->set(node, &value));
  skip_space(cursor);
  if (consume(cursor, end)) return DATAMUNGE_OK;

  do {
    void* item = NULL;
    if (object) {
      datamunge_text key;
      datamunge_text_buffer scratch = {0};
      skip_space(cursor);
      datamunge_status status = parse_string(cursor, &scratch, &key);
      if (status == DATAMUNGE_OK) {
        skip_space(cursor);
        status = consume(cursor, ':') ? reader->add(node, &key, &item) : malformed_json();
      }
      if (scratch.data) datamunge_text_buffer_free(&scratch);
      if (status != DATAMUNGE_OK) return status;
    } else {
      DATAMUNGE_TRY(reader->add(node, NULL, &item));
    }
    DATAMUNGE_TRY(parse_value(cursor, reader, item));
    skip_space(cursor);
  } while (consume(cursor, ','));

  return consume(cursor, end) ? DATAMUNGE_OK : malformed_json();
}

static datamunge_status parse_value(JsonCursor* cursor, const JsonReader* reader, void* node) {
  skip_space(cursor);
  if (consume(cursor, '{')) return parse_container(cursor, reader, node, 1);
  if (consume(cursor, '[')) return parse_container(cursor, reader, node, 0);
  datamunge_cad_JsonValue value = {0};
  if (cursor->next != cursor->end && *cursor->next == '"') {
    datamunge_text_buffer scratch = {0};
    value.kind = DATAMUNGE_CAD_JSON_STRING;
    datamunge_status status = parse_string(cursor, &scratch, &value.text);
    if (status == DATAMUNGE_OK) status = reader->set(node, &value);
    if (scratch.data) datamunge_text_buffer_free(&scratch);
    return status;
  }
  if (consume_literal(cursor, "true", 4)) {
    value.kind = DATAMUNGE_CAD_JSON_BOOL;
    value.boolean = 1;
  } else if (consume_literal(cursor, "false", 5)) {
    value.kind = DATAMUNGE_CAD_JSON_BOOL;
  } else if (!consume_literal(cursor, "null", 4)) {
    value.kind = DATAMUNGE_CAD_JSON_NUMBER;
    DATAMUNGE_TRY(parse_number(cursor, &value.number));
  }
  return reader->set(node, &value);
}

datamunge_status datamunge_cad_json_read(datamunge_text source, void* root,
                                        datamunge_cad_JsonSet set, datamunge_cad_JsonAdd add) {
  if (!source.data || !source.size || !root || !set || !add) return malformed_json();
  JsonCursor cursor = {source.data, source.data + source.size};
  const JsonReader reader = {set, add};
  return parse_value(&cursor, &reader, root);
}

/** @brief Stores a parsed payload with its own copy of any string bytes. */
static datamunge_status native_set(void* context, const datamunge_cad_JsonValue* value) {
  datamunge_cad_Json* node = context;
  char* text = NULL;
  if (value->kind == DATAMUNGE_CAD_JSON_STRING) DATAMUNGE_TRY(datamunge_text_dup(value->text, &text));
  node->value = *value;
  node->value.text.data = text;
  return DATAMUNGE_OK;
}

/** @brief Allocates a child entry and copies the key if one is present. */
static datamunge_status native_add(void* context, const datamunge_text* key, void** child) {
  datamunge_cad_Json* node = context;
  if (node->value.count == node->capacity) {
    if (node->capacity > SIZE_MAX / sizeof(*node->items) / 2) {
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD JSON container too large");
    }
    const size_t capacity = node->capacity ? node->capacity * 2 : 4;
    void* items = datamunge_realloc(node->items, capacity * sizeof(*node->items));
    if (!items) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD JSON items");
    node->items = items;
    node->capacity = capacity;
  }
  char* text = NULL;
  if (key) DATAMUNGE_TRY(datamunge_text_dup(*key, &text));
  datamunge_cad_JsonMember* item = &node->items[node->value.count++];
  *item = (datamunge_cad_JsonMember){0};
  if (key) item->key = datamunge_text_n(text, key->size);
  *child = &item->node;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_json_parse(datamunge_text source, datamunge_cad_Json* out) {
  if (!out) return malformed_json();
  datamunge_cad_Json result = {0};
  const datamunge_status status = datamunge_cad_json_read(source, &result, native_set, native_add);
  if (status == DATAMUNGE_OK) *out = result;
  else datamunge_cad_json_free(&result);
  return status;
}

/** @brief Writes bytes, using the shared buffer growth path when capacity is exhausted. */
static inline void write_bytes(datamunge_text_buffer* buffer, const char* bytes, size_t size) {
  if (!buffer->failed && size < buffer->capacity - buffer->size) {
    memcpy(buffer->data + buffer->size, bytes, size);
    buffer->size += size;
  } else {
    datamunge_text_append(buffer, datamunge_text_n(bytes, size));
  }
}

/** @brief Writes one structural byte to the JSON output. */
static inline void append_byte(datamunge_text_buffer* buffer, char byte) {
  write_bytes(buffer, &byte, 1);
}

/** @brief Quotes arbitrary bytes using the escapes used in legacy CAD documents. */
static void dump_string(datamunge_text_buffer* buffer, datamunge_text text) {
  append_byte(buffer, '"');
  size_t start = 0;
  for (size_t index = 0; index < text.size; ++index) {
    const unsigned char byte = (unsigned char)text.data[index];
    if (byte >= 0x20 && byte != '"' && byte != '\\') continue;
    write_bytes(buffer, text.data + start, index - start);
    char escape[6] = {'\\'};
    size_t size = 2;
    switch (byte) {
      case '"': case '\\': escape[1] = (char)byte; break;
      case '\n': escape[1] = 'n'; break;
      case '\r': escape[1] = 'r'; break;
      case '\t': escape[1] = 't'; break;
      default: {
        const char hex[] = "0123456789abcdef";
        escape[1] = 'u';
        escape[2] = '0';
        escape[3] = '0';
        escape[4] = hex[byte >> 4];
        escape[5] = hex[byte & 15];
        size = 6;
        break;
      }
    }
    write_bytes(buffer, escape, size);
    start = index + 1;
  }
  if (start < text.size) write_bytes(buffer, text.data + start, text.size - start);
  append_byte(buffer, '"');
}

/** @brief Writes the digits of an unsigned integer, returning their start. */
static char* write_unsigned(char* end, uint64_t number) {
  while (number >= 100) {
    const uint64_t quotient = div100(number);
    const uint32_t remainder = (uint32_t)number - 100u * (uint32_t)quotient;
    end -= 2;
    memcpy(end, DIGIT_TABLE + 2 * remainder, 2);
    number = quotient;
  }
  if (number >= 10) {
    end -= 2;
    memcpy(end, DIGIT_TABLE + 2 * number, 2);
  } else {
    *--end = (char)('0' + number);
  }
  return end;
}

/** @brief Writes a nonzero finite double in the shorter of fixed and scientific notation.
 * Ryū supplies the shortest significand. Exact integral fixed output and the
 * tie rule match the CAD C++ serializer's std::to_chars format.
 * @see https://github.com/ulfjack/ryu
 */
static size_t shortest_number(double value, char* out) {
  const floating_decimal_64 decimal = cad_ryu_decimal(value);
  char digits[17];
  const char* part = write_unsigned(digits + sizeof(digits), decimal.mantissa);
  const size_t count = (size_t)(digits + sizeof(digits) - part);
  const size_t negative = value < 0;
  const int radix = decimal.exponent + (int)count;
  const int exponent = radix - 1;
  const unsigned magnitude = (unsigned)(exponent < 0 ? -exponent : exponent);
  const size_t exponent_digits = magnitude >= 100 ? 3 : 2;
  const size_t scientific_size = negative + count + (count > 1) + 2 + exponent_digits;
  const size_t fixed_size = negative + (radix <= 0 ? 2 + (size_t)(-radix) + count :
      (size_t)radix >= count ? (size_t)radix : count + 1);

  char* cursor = out;
  if (negative) *cursor++ = '-';
  if (scientific_size < fixed_size) {
    *cursor++ = *part++;
    if (count > 1) {
      *cursor++ = '.';
      memcpy(cursor, part, count - 1);
      cursor += count - 1;
    }
    *cursor++ = 'e';
    *cursor++ = exponent < 0 ? '-' : '+';
    if (magnitude < 10) *cursor++ = '0';
    write_unsigned(out + scientific_size, magnitude);
    return scientific_size;
  }
  if (radix > (int)count) {
    /* Fixed notation writes the exact integer, which can differ from the shortest significand. */
    const int size = datamunge_text_snprintf(out, 32, "%.0f", value);
    return size > 0 ? (size_t)size : 0;
  }
  if (radix <= 0) {
    *cursor++ = '0';
    *cursor++ = '.';
    memset(cursor, '0', (size_t)(-radix));
    memcpy(cursor - radix, part, count);
  } else {
    memcpy(cursor, part, (size_t)radix);
    if ((size_t)radix < count) {
      cursor[radix] = '.';
      memcpy(cursor + radix + 1, part + radix, count - (size_t)radix);
    }
  }
  return fixed_size;
}

/** @brief Writes small integral values in fixed notation and other finite doubles losslessly. */
static void dump_number(datamunge_text_buffer* buffer, double value) {
  if (!isfinite(value)) {
    write_bytes(buffer, "null", 4);
    return;
  }
  char digits[32];
  if (fabs(value) < 1e15 && value == (double)(int64_t)value) {
    const int64_t integer = (int64_t)value;
    const uint64_t magnitude = (uint64_t)(integer < 0 ? -integer : integer);
    char* end = digits + sizeof(digits);
    char* start = write_unsigned(end, magnitude);
    if (integer < 0) *--start = '-';
    write_bytes(buffer, start, (size_t)(end - start));
  } else {
    const size_t size = shortest_number(value, digits);
    if (!size) buffer->failed = 1;
    else write_bytes(buffer, digits, size);
  }
}

/** @brief Writes a compact JSON value via the supplied tree accessors. */
static void dump_value(datamunge_text_buffer* buffer, const void* node, datamunge_cad_JsonInspect inspect,
                       datamunge_cad_JsonChild child) {
  const datamunge_cad_JsonValue value = inspect(node);
  switch (value.kind) {
    case DATAMUNGE_CAD_JSON_NULL: write_bytes(buffer, "null", 4); return;
    case DATAMUNGE_CAD_JSON_BOOL:
      if (value.boolean) write_bytes(buffer, "true", 4);
      else write_bytes(buffer, "false", 5);
      return;
    case DATAMUNGE_CAD_JSON_NUMBER: dump_number(buffer, value.number); return;
    case DATAMUNGE_CAD_JSON_STRING: dump_string(buffer, value.text); return;
    case DATAMUNGE_CAD_JSON_ARRAY:
    case DATAMUNGE_CAD_JSON_OBJECT: {
      const int object = value.kind == DATAMUNGE_CAD_JSON_OBJECT;
      append_byte(buffer, object ? '{' : '[');
      for (size_t index = 0; index < value.count && !buffer->failed; ++index) {
        if (index) append_byte(buffer, ',');
        datamunge_text key = {0};
        const void* item = child(node, index, &key);
        if (object) {
          dump_string(buffer, key);
          append_byte(buffer, ':');
        }
        dump_value(buffer, item, inspect, child);
      }
      append_byte(buffer, object ? '}' : ']');
      return;
    }
  }
}

/** @brief Reads the payload of a native tree node. */
static datamunge_cad_JsonValue native_value(const void* node) {
  return ((const datamunge_cad_Json*)node)->value;
}

/** @brief Reads a native tree's indexed child and key. */
static const void* native_child(const void* node, size_t index, datamunge_text* key) {
  const datamunge_cad_JsonMember* item = &((const datamunge_cad_Json*)node)->items[index];
  *key = item->key;
  return &item->node;
}

datamunge_status datamunge_cad_json_dump(const void* root, datamunge_cad_JsonInspect inspect,
                                        datamunge_cad_JsonChild child, char** out) {
  if (!root || !out || (inspect == NULL) != (child == NULL)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD JSON output");
  }
  datamunge_text_buffer buffer = {0};
  dump_value(&buffer, root, inspect ? inspect : native_value, child ? child : native_child);
  return datamunge_text_take(&buffer, out);
}
