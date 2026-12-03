/** @file json.c
 *  @brief Private bounded RFC 8259 JSON parser with exact number tokens (json.h). */
#include "json.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "text.h"

/** @brief Parser state over one borrowed document. */
typedef struct Parser {
  const char* source; /**< Document bytes. */
  size_t size;        /**< Document length. */
  size_t offset;      /**< Next unread byte. */
  size_t nodes;       /**< Successfully started values. */
} Parser;

/** @brief Duplicate-key detector: open addressing over member indices (SIZE_MAX = empty). */
typedef struct KeySet {
  size_t* slots;    /**< Member index per slot. */
  size_t capacity;  /**< Slot count (a power of two, or 0). */
} KeySet;

/** @brief The syntax error at the current offset. */
static datamunge_status fail(const Parser* p) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid scene JSON at byte %zu", p->offset);
}

/** @brief Consumes the four whitespace bytes permitted by JSON. */
static void space(Parser* p) {
  while (p->offset < p->size && (p->source[p->offset] == ' ' || p->source[p->offset] == '\n' ||
                                 p->source[p->offset] == '\r' || p->source[p->offset] == '\t'))
    ++p->offset;
}

/** @brief Consumes @p c when it is next. */
static int take(Parser* p, char c) {
  if (p->offset < p->size && p->source[p->offset] == c) {
    ++p->offset;
    return 1;
  }
  return 0;
}

/** @brief Whether @p c is an ASCII decimal digit. */
static int digit(char c) { return c >= '0' && c <= '9'; }

/** @brief Reads one escaped UTF-16 code unit from exactly four hexadecimal digits. */
static datamunge_status hex(Parser* p, unsigned* out) {
  unsigned result = 0;
  int i;
  for (i = 0; i < 4; ++i) {
    char c;
    unsigned v;
    if (p->offset == p->size) return fail(p);
    c = p->source[p->offset++];
    if (c >= '0' && c <= '9') v = (unsigned)(c - '0');
    else if (c >= 'a' && c <= 'f') v = (unsigned)(c - 'a' + 10);
    else if (c >= 'A' && c <= 'F') v = (unsigned)(c - 'A' + 10);
    else return fail(p);
    result = (result << 4) | v;
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Appends one byte. */
static void put(datamunge_text_buffer* b, unsigned c) {
  const char byte = (char)(unsigned char)c;
  datamunge_text_append(b, datamunge_text_n(&byte, 1));
}

/** @brief Appends one validated Unicode scalar as UTF-8. */
static void append_code(datamunge_text_buffer* b, unsigned code) {
  if (code < 0x80) {
    put(b, code);
  } else if (code < 0x800) {
    put(b, 0xc0 | (code >> 6));
    put(b, 0x80 | (code & 63));
  } else if (code < 0x10000) {
    put(b, 0xe0 | (code >> 12));
    put(b, 0x80 | ((code >> 6) & 63));
    put(b, 0x80 | (code & 63));
  } else {
    put(b, 0xf0 | (code >> 18));
    put(b, 0x80 | ((code >> 12) & 63));
    put(b, 0x80 | ((code >> 6) & 63));
    put(b, 0x80 | (code & 63));
  }
}

/** @brief Decodes and validates a quoted string into a new allocation. */
static datamunge_status string(Parser* p, char** out, size_t* out_size) {
  datamunge_text_buffer b = {0};
  datamunge_status status = DATAMUNGE_OK;
  if (!take(p, '"')) return fail(p);
  while (p->offset < p->size) {
    const unsigned char c = (unsigned char)p->source[p->offset++];
    char escape;
    if (c == '"') {
      const size_t n = b.size;
      if (b.failed) break;
      if ((status = datamunge_game_detail_utf8(b.data, b.size)) != DATAMUNGE_OK) goto error;
      if ((status = datamunge_text_take(&b, out)) != DATAMUNGE_OK) return status;
      *out_size = n;
      return DATAMUNGE_OK;
    }
    if (c < 32) {
      status = fail(p);
      goto error;
    }
    if (c != '\\') {
      put(&b, c);
      continue;
    }
    if (p->offset == p->size) {
      status = fail(p);
      goto error;
    }
    escape = p->source[p->offset++];
    switch (escape) {
      case '"':
      case '\\':
      case '/': put(&b, (unsigned char)escape); break;
      case 'b': put(&b, '\b'); break;
      case 'f': put(&b, '\f'); break;
      case 'n': put(&b, '\n'); break;
      case 'r': put(&b, '\r'); break;
      case 't': put(&b, '\t'); break;
      case 'u': {
        unsigned code, low;
        if ((status = hex(p, &code)) != DATAMUNGE_OK) goto error;
        if (code >= 0xd800 && code <= 0xdbff) {
          if (!take(p, '\\') || !take(p, 'u')) {
            status = fail(p);
            goto error;
          }
          if ((status = hex(p, &low)) != DATAMUNGE_OK) goto error;
          if (low < 0xdc00 || low > 0xdfff) {
            status = fail(p);
            goto error;
          }
          code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        } else if (code >= 0xdc00 && code <= 0xdfff) {
          status = fail(p);
          goto error;
        }
        append_code(&b, code);
        break;
      }
      default: status = fail(p); goto error;
    }
  }
  if (b.failed) status = datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
  else status = fail(p);
error:
  datamunge_text_buffer_free(&b);
  return status;
}

/** @brief FNV-1a hash of a key. */
static size_t hash_key(const char* key, size_t size) {
  uint64_t h = 1469598103934665603u;
  size_t i;
  for (i = 0; i < size; ++i) {
    h ^= (unsigned char)key[i];
    h *= 1099511628211u;
  }
  return (size_t)(h ^ (h >> 32));
}

/** @brief Whether member @p index of @p object has the key (@p key, @p size). */
static int same_key(const datamunge_game_detail_Json* object, size_t index, const char* key, size_t size) {
  return object->key_sizes[index] == size && (size == 0 || memcmp(object->keys[index], key, size) == 0);
}

/** @brief Records member @p index (whose key is already stored) in @p set, growing it at half load. */
static datamunge_status keyset_insert(KeySet* set, const datamunge_game_detail_Json* object, size_t index) {
  size_t mask, at;
  if ((index + 1) * 2 > set->capacity) {
    const size_t capacity = set->capacity ? set->capacity * 2 : 16;
    size_t* slots = (size_t*)datamunge_alloc(capacity * sizeof(size_t));
    size_t i;
    if (!slots) return datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
    for (i = 0; i < capacity; ++i) slots[i] = (size_t)-1;
    for (i = 0; i < index; ++i) {
      at = hash_key(object->keys[i], object->key_sizes[i]) & (capacity - 1);
      while (slots[at] != (size_t)-1) at = (at + 1) & (capacity - 1);
      slots[at] = i;
    }
    datamunge_free(set->slots);
    set->slots = slots;
    set->capacity = capacity;
  }
  mask = set->capacity - 1;
  at = hash_key(object->keys[index], object->key_sizes[index]) & mask;
  while (set->slots[at] != (size_t)-1) at = (at + 1) & mask;
  set->slots[at] = index;
  return DATAMUNGE_OK;
}

/** @brief Whether @p object already has the key (@p key, @p size). */
static int keyset_contains(const KeySet* set, const datamunge_game_detail_Json* object, const char* key, size_t size) {
  size_t mask, at;
  if (!set->capacity) return 0;
  mask = set->capacity - 1;
  at = hash_key(key, size) & mask;
  while (set->slots[at] != (size_t)-1) {
    if (same_key(object, set->slots[at], key, size)) return 1;
    at = (at + 1) & mask;
  }
  return 0;
}

/** @brief Grows the item (and, for objects, key) arrays of @p json to hold one more entry. */
static datamunge_status reserve_item(datamunge_game_detail_Json* json, size_t* capacity, int with_keys) {
  if (json->count < *capacity) return DATAMUNGE_OK;
  {
    const size_t next = *capacity ? *capacity * 2 : 4;
    datamunge_game_detail_Json* items =
        (datamunge_game_detail_Json*)datamunge_realloc(json->items, next * sizeof(datamunge_game_detail_Json));
    if (!items) return datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
    json->items = items;
    if (with_keys) {
      char** keys = (char**)datamunge_realloc(json->keys, next * sizeof(char*));
      size_t* sizes;
      if (!keys) return datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
      json->keys = keys;
      sizes = (size_t*)datamunge_realloc(json->key_sizes, next * sizeof(size_t));
      if (!sizes) return datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
      json->key_sizes = sizes;
    }
    *capacity = next;
  }
  return DATAMUNGE_OK;
}

/** @brief Parses one value (out is zero-initialised; partially filled on failure). */
static datamunge_status value(Parser* p, size_t depth, datamunge_game_detail_Json* out) {
  char c;
  if (depth > 64 || ++p->nodes > 1000000)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "scene JSON nesting or value limit exceeded");
  space(p);
  if (p->offset == p->size) return fail(p);
  c = p->source[p->offset];
  if (c == '"') {
    out->kind = DATAMUNGE_GAME_JSON_STRING;
    return string(p, &out->text, &out->text_size);
  }
  if (take(p, '{')) {
    KeySet set = {NULL, 0};
    size_t capacity = 0;
    datamunge_status status = DATAMUNGE_OK;
    out->kind = DATAMUNGE_GAME_JSON_OBJECT;
    space(p);
    if (take(p, '}')) return DATAMUNGE_OK;
    do {
      char* key = NULL;
      size_t key_size = 0;
      datamunge_game_detail_Json child;
      memset(&child, 0, sizeof child);
      space(p);
      if ((status = string(p, &key, &key_size)) != DATAMUNGE_OK) goto object_done;
      space(p);
      if (!take(p, ':')) {
        datamunge_free(key);
        status = fail(p);
        goto object_done;
      }
      if ((status = value(p, depth + 1, &child)) != DATAMUNGE_OK ||
          (status = reserve_item(out, &capacity, 1)) != DATAMUNGE_OK) {
        datamunge_free(key);
        datamunge_game_detail_Json_free(&child);
        goto object_done;
      }
      if (keyset_contains(&set, out, key, key_size)) {
        datamunge_free(key);
        datamunge_game_detail_Json_free(&child);
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "duplicate scene JSON key");
        goto object_done;
      }
      out->items[out->count] = child;
      out->keys[out->count] = key;
      out->key_sizes[out->count] = key_size;
      ++out->count;
      if ((status = keyset_insert(&set, out, out->count - 1)) != DATAMUNGE_OK) goto object_done;
      space(p);
      if (take(p, '}')) goto object_done;
    } while (take(p, ','));
    status = fail(p);
  object_done:
    datamunge_free(set.slots);
    return status;
  }
  if (take(p, '[')) {
    size_t capacity = 0;
    out->kind = DATAMUNGE_GAME_JSON_ARRAY;
    space(p);
    if (take(p, ']')) return DATAMUNGE_OK;
    do {
      datamunge_game_detail_Json child;
      datamunge_status status;
      memset(&child, 0, sizeof child);
      if ((status = value(p, depth + 1, &child)) != DATAMUNGE_OK ||
          (status = reserve_item(out, &capacity, 0)) != DATAMUNGE_OK) {
        datamunge_game_detail_Json_free(&child);
        return status;
      }
      out->items[out->count++] = child;
      space(p);
      if (take(p, ']')) return DATAMUNGE_OK;
    } while (take(p, ','));
    return fail(p);
  }
  if (c == 't' || c == 'f' || c == 'n') {
    const char* token = c == 't' ? "true" : c == 'f' ? "false" : "null";
    const size_t len = strlen(token), rest = p->size - p->offset;
    if (rest < len || memcmp(p->source + p->offset, token, len) != 0) return fail(p);
    p->offset += len;
    out->kind = c == 'n' ? DATAMUNGE_GAME_JSON_NULL : DATAMUNGE_GAME_JSON_BOOLEAN;
    out->boolean = c == 't';
    return DATAMUNGE_OK;
  }
  {
    const size_t first = p->offset;
    out->kind = DATAMUNGE_GAME_JSON_NUMBER;
    take(p, '-');
    if (!take(p, '0')) {
      if (p->offset == p->size || p->source[p->offset] < '1' || p->source[p->offset] > '9') return fail(p);
      do {
        ++p->offset;
      } while (p->offset < p->size && digit(p->source[p->offset]));
    }
    if (take(p, '.')) {
      const size_t begin = p->offset;
      while (p->offset < p->size && digit(p->source[p->offset])) ++p->offset;
      if (begin == p->offset) return fail(p);
    }
    if (take(p, 'e') || take(p, 'E')) {
      size_t begin;
      if (!take(p, '+')) take(p, '-');
      begin = p->offset;
      while (p->offset < p->size && digit(p->source[p->offset])) ++p->offset;
      if (begin == p->offset) return fail(p);
    }
    return datamunge_text_dup(datamunge_text_n(p->source + first, p->offset - first), &out->text) == DATAMUNGE_OK
               ? (out->text_size = p->offset - first, DATAMUNGE_OK)
               : datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
  }
}

datamunge_status datamunge_game_detail_json_check_size(size_t size) {
  if (size > DATAMUNGE_GAME_JSON_MAX_BYTES) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "scene JSON exceeds 16 MiB");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_game_detail_json_parse(const char* source, size_t size, datamunge_game_detail_Json* out) {
  Parser p;
  datamunge_game_detail_Json root;
  datamunge_status status;
  DATAMUNGE_TRY(datamunge_game_detail_json_check_size(size));
  p.source = source;
  p.size = size;
  p.offset = 0;
  p.nodes = 0;
  memset(&root, 0, sizeof root);
  status = value(&p, 0, &root);
  if (status == DATAMUNGE_OK) {
    space(&p);
    if (p.offset != p.size) status = fail(&p);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_game_detail_Json_free(&root);
    return status;
  }
  *out = root;
  return DATAMUNGE_OK;
}

void datamunge_game_detail_Json_free(datamunge_game_detail_Json* json) {
  size_t i;
  if (!json) return;
  for (i = 0; i < json->count; ++i) {
    datamunge_game_detail_Json_free(&json->items[i]);
    if (json->keys) datamunge_free(json->keys[i]);
  }
  datamunge_free(json->items);
  datamunge_free(json->keys);
  datamunge_free(json->key_sizes);
  datamunge_free(json->text);
  memset(json, 0, sizeof *json);
}

/** @brief Whether @p token matches the std::from_chars general double grammar (finite forms):
 *         -?(D+(.D*)?|.D+)([eE][+-]?D+)? over the whole token. */
static int from_chars_shape(const char* token, size_t size) {
  size_t i = 0, digits = 0;
  if (i < size && token[i] == '-') ++i;
  while (i < size && digit(token[i])) ++i, ++digits;
  if (i < size && token[i] == '.') {
    ++i;
    while (i < size && digit(token[i])) ++i, ++digits;
  }
  if (digits == 0) return 0;
  if (i < size && (token[i] == 'e' || token[i] == 'E')) {
    size_t begin;
    ++i;
    if (i < size && (token[i] == '+' || token[i] == '-')) ++i;
    begin = i;
    while (i < size && digit(token[i])) ++i;
    if (i == begin) return 0;
  }
  return i == size;
}

datamunge_status datamunge_game_detail_json_number(const char* token, size_t size, double* out) {
  char local[64];
  char* buffer = local;
  double result;
  int range;
  /* Non-finite spellings (inf, nan) and malformed tokens fail exactly like std::from_chars. */
  if (!from_chars_shape(token, size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scene number outside finite range");
  if (size + 1 > sizeof local) {
    buffer = (char*)datamunge_alloc(size + 1);
    if (!buffer) return datamunge_error(DATAMUNGE_NO_MEMORY, "scene JSON: out of memory");
  }
  memcpy(buffer, token, size);
  buffer[size] = '\0';
  errno = 0;
  result = datamunge_text_strtod(buffer, NULL); /* '.' whatever the locale */
  range = errno == ERANGE;
  if (buffer != local) datamunge_free(buffer);
  /* from_chars reports overflow and underflow to zero as out of range (denormals are fine). */
  if (!isfinite(result) || (result == 0 && range))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scene number outside finite range");
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_game_detail_json_integer(const char* token, size_t size, uint64_t* out) {
  uint64_t result = 0;
  size_t i;
  if (size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scene ID must be an exact nonnegative integer token");
  for (i = 0; i < size; ++i) {
    const unsigned d = (unsigned)(unsigned char)token[i] - (unsigned)'0';
    if (d > 9 || result > (UINT64_MAX - d) / 10)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "scene ID must be an exact nonnegative integer token");
    result = result * 10 + d;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_game_detail_json_quote(const char* text, size_t size, char** out, size_t* out_size) {
  static const char hex_digits[] = "0123456789abcdef";
  datamunge_text_buffer b = {0};
  size_t i, n;
  DATAMUNGE_TRY(datamunge_game_detail_utf8(text, size));
  put(&b, '"');
  for (i = 0; i < size; ++i) {
    const unsigned char c = (unsigned char)text[i];
    if (c == '"' || c == '\\') {
      put(&b, '\\');
      put(&b, c);
    } else if (c < 32) {
      datamunge_text_append(&b, datamunge_text_of("\\u00"));
      put(&b, (unsigned char)hex_digits[c >> 4]);
      put(&b, (unsigned char)hex_digits[c & 15]);
    } else {
      put(&b, c);
    }
  }
  put(&b, '"');
  n = b.size;
  DATAMUNGE_TRY(datamunge_text_take(&b, out));
  if (out_size) *out_size = n;
  return DATAMUNGE_OK;
}
