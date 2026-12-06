// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file blend_file.c
 *  @brief Native Blender container, block directory, SDNA, and typed reads.
 */
#include "detail/blend_file.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdlib.h>

#include "../base/platform/file.h"
#include "detail/deflate.h"
#include "detail/model_read_util.h"
#include "detail/zstd_decode.h"

/** @brief One sorted name index entry. */
typedef struct NameIndex {
  datamunge_text name; /**< Name borrowed from owned file data or a field identifier. */
  size_t index;        /**< Original position, used to retain first-match behavior. */
} NameIndex;

/** @brief Range of name slots for one SDNA layout. */
typedef struct FieldLookup {
  size_t start; /**< First lookup slot. */
  size_t mask;  /**< Capacity minus one, or zero for a short layout. */
} FieldLookup;

/** @brief One row in a sorted saved-address directory. */
typedef struct AddressIndex {
  size_t group;     /**< Owning block group, zero for the global directories. */
  uint64_t address; /**< Saved address. */
  size_t index;     /**< Block index in original order. */
} AddressIndex;

/** @brief Saved-address rows used for one lookup tier. */
typedef struct AddressTable {
  AddressIndex* entries; /**< Allocated rows. */
  size_t count;          /**< Valid rows. */
} AddressTable;

/** @brief Native Blender parser state and complete owned result. */
struct datamunge_cad_BlendFile {
  unsigned char* data;                      /**< Owned uncompressed file bytes. */
  size_t size;                              /**< Number of readable uncompressed bytes. */
  datamunge_cad_BlendInfo info;              /**< File header and directory sizes. */
  datamunge_cad_BlendBlock* blocks;          /**< Complete block directory. */
  datamunge_cad_BlendStruct* structs;        /**< SDNA type layouts. */
  datamunge_cad_BlendField* fields;          /**< Contiguous SDNA fields. */
  size_t field_count;                       /**< Number of allocated field records. */
  NameIndex* struct_names;                  /**< SDNA structure names in order for binary search. */
  FieldLookup* field_lookup;                /**< Per-structure lookup ranges. */
  size_t* field_slots;                      /**< Field indices plus one, with zero as the empty slot. */
  AddressTable groups;                      /**< Group and saved-address lookup tier. */
  size_t* group_begin;                      /**< Start offsets of each group's range, plus its final end. */
  AddressTable ids;                         /**< ID-only saved-address lookup tier. */
  AddressTable all;                         /**< Saved-address fallback across all blocks. */
};

/** @brief Compares exact byte strings in lexicographical order. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t length = a.size < b.size ? a.size : b.size;
  const int compare = length ? memcmp(a.data, b.data, length) : 0;
  if (compare) return compare;
  return (a.size > b.size) - (a.size < b.size);
}

/** @brief Compares name rows by name and then original order. */
static int compare_names(const void* left, const void* right) {
  const NameIndex* a = left;
  const NameIndex* b = right;
  const int compare = compare_text(a->name, b->name);
  return compare ? compare : (a->index > b->index) - (a->index < b->index);
}

/** @brief Finds the first stored occurrence of an exact name. */
static size_t find_name(const NameIndex* entries, size_t count, datamunge_text name) {
  size_t start = 0, end = count;
  while (start < end) {
    const size_t mid = start + (end - start) / 2;
    if (compare_text(entries[mid].name, name) < 0) start = mid + 1;
    else end = mid;
  }
  return start < count && compare_text(entries[start].name, name) == 0 ? entries[start].index : SIZE_MAX;
}

/** @brief Compares a borrowed name with a NUL-terminated literal. */
static int name_is(datamunge_text name, const char* expected) {
  return compare_text(name, datamunge_text_of(expected)) == 0;
}

/** @brief Hashes a field identifier for its structure's local lookup table. */
static uint32_t field_hash(datamunge_text name) {
  uint32_t hash = UINT32_C(2166136261);
  for (size_t i = 0; i < name.size; ++i) hash = (hash ^ (unsigned char)name.data[i]) * UINT32_C(16777619);
  return hash;
}

/** @brief Uses no table for short layouts and at most half a table's capacity elsewhere. */
static size_t field_slot_count(size_t count) {
  if (count <= 4) return 0;
  size_t capacity = 16;
  while (capacity / 2 < count) capacity *= 2;
  return capacity;
}

/** @brief Locates an existing field name or its vacant insertion slot. */
static size_t find_field_slot(const datamunge_cad_BlendFile* file, FieldLookup lookup, datamunge_text name) {
  size_t slot = field_hash(name) & lookup.mask;
  for (;;) {
    const size_t stored = file->field_slots[lookup.start + slot];
    if (!stored || compare_text(file->fields[stored - 1].name, name) == 0) return lookup.start + slot;
    slot = (slot + 1) & lookup.mask;
  }
}

/** @brief Compares a block with its zero-padded four-byte identifier. */
static int block_is(const datamunge_cad_BlendBlock* block, const char* code) {
  return memcmp(block->code, code, 4) == 0;
}

/** @brief Reads one unsigned value with the selected file byte order. */
static uint64_t unsigned_bytes(const unsigned char* bytes, size_t width, int big_endian) {
  uint64_t value = 0;
  if (big_endian) {
    for (size_t i = 0; i < width; ++i) value = (value << 8) | bytes[i];
  } else {
    for (size_t i = width; i > 0; --i) value = (value << 8) | bytes[i - 1];
  }
  return value;
}

/** @brief Interprets an unsigned 64-bit word as signed two's complement. */
static int64_t signed_word(uint64_t value) {
  return value <= INT64_MAX ? (int64_t)value : -1 - (int64_t)(UINT64_MAX - value);
}

uint64_t datamunge_cad_blend_unsigned(const datamunge_cad_BlendFile* file, size_t offset, size_t bytes) {
  if (!file || !bytes || bytes > 8 || offset > file->size || bytes > file->size - offset) return 0;
  return unsigned_bytes(file->data + offset, bytes, file->info.big_endian);
}

int64_t datamunge_cad_blend_signed(const datamunge_cad_BlendFile* file, size_t offset, size_t bytes) {
  uint64_t value = datamunge_cad_blend_unsigned(file, offset, bytes);
  if (bytes && bytes < 8) {
    const uint64_t sign = UINT64_C(1) << (bytes * 8 - 1);
    if (value & sign) value |= ~((sign << 1) - 1);
  }
  return signed_word(value);
}

float datamunge_cad_blend_float(const datamunge_cad_BlendFile* file, size_t offset) {
  const uint32_t bits = (uint32_t)datamunge_cad_blend_unsigned(file, offset, 4);
  float value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

double datamunge_cad_blend_double(const datamunge_cad_BlendFile* file, size_t offset) {
  const uint64_t bits = datamunge_cad_blend_unsigned(file, offset, 8);
  double value;
  memcpy(&value, &bits, sizeof(value));
  return value;
}

datamunge_text datamunge_cad_blend_string(const datamunge_cad_BlendFile* file, size_t offset, size_t max) {
  if (!file || offset >= file->size) return datamunge_text_n(NULL, 0);
  const char* text = (const char*)file->data + offset;
  const size_t available = file->size - offset;
  const size_t count = max < available ? max : available;
  const char* end = memchr(text, '\0', count);
  return datamunge_text_n(text, end ? (size_t)(end - text) : count);
}

/** @brief Decodes the leading gzip members, preserving the CAD reader's trailer policy. */
static datamunge_status gunzip(datamunge_text bytes, unsigned char** out, size_t* out_size) {
  const unsigned char* input = (const unsigned char*)bytes.data;
  datamunge_text_buffer decoded = {0};
  datamunge_status status = DATAMUNGE_OK;
  size_t pos = 0;
  while (bytes.size - pos >= 18 && input[pos] == 0x1f && input[pos + 1] == 0x8b) {
    if (input[pos + 2] != 8) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gzip: unsupported compression method");
      break;
    }
    const unsigned flags = input[pos + 3];
    size_t start = pos + 10;
    if (flags & 4) {
      if (bytes.size - start < 2) break;
      const size_t extra = datamunge_cad_model_u16(input + start);
      start += 2;
      if (extra > bytes.size - start) break;
      start += extra;
    }
    if (flags & 8) {
      const unsigned char* end = memchr(input + start, 0, bytes.size - start);
      if (!end) break;
      start = (size_t)(end - input) + 1;
    }
    if (flags & 16) {
      const unsigned char* end = memchr(input + start, 0, bytes.size - start);
      if (!end) break;
      start = (size_t)(end - input) + 1;
    }
    if (flags & 2) {
      if (bytes.size - start < 2) break;
      start += 2;
    }
    if (start >= bytes.size) break;
    datamunge_cad_DeflateBuffer member = {0};
    size_t consumed = 0;
    status = datamunge_cad_inflate_raw(input + start, bytes.size - start, SIZE_MAX, &member, &consumed);
    if (status == DATAMUNGE_OK) {
      datamunge_text_append(&decoded, datamunge_text_n((const char*)member.data, member.size));
    } else if (status != DATAMUNGE_NO_MEMORY && status != DATAMUNGE_LENGTH_ERROR) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gzip: corrupt deflate stream");
    }
    datamunge_free(member.data);
    if (status != DATAMUNGE_OK || decoded.failed || bytes.size - start - consumed < 8) break;
    pos = start + consumed + 8;
  }
  if (status == DATAMUNGE_OK && decoded.failed) status = datamunge_error(DATAMUNGE_NO_MEMORY, "gzip: allocating output");
  if (status == DATAMUNGE_OK && !decoded.size) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gzip: no data");
  if (status != DATAMUNGE_OK) {
    datamunge_text_buffer_free(&decoded);
    return status;
  }
  *out_size = decoded.size;
  char* data = NULL;
  DATAMUNGE_TRY(datamunge_text_take(&decoded, &data));
  *out = (unsigned char*)data;
  return DATAMUNGE_OK;
}

/** @brief Transfers uncompressed input or decodes the compressed container. */
static datamunge_status decode_container(datamunge_cad_BlendFile* file, datamunge_text source, unsigned char* owned) {
  const unsigned char* data = (const unsigned char*)source.data;
  datamunge_status status = DATAMUNGE_OK;
  if (source.size >= 2 && data[0] == 0x1f && data[1] == 0x8b) {
    status = gunzip(source, &file->data, &file->size);
    file->info.compression = "gzip";
  } else if (datamunge_cad_zstd_matches(data, source.size)) {
    datamunge_cad_ZstdBuffer decoded = {0};
    status = datamunge_cad_zstd_decompress(data, source.size, 0, &decoded);
    file->data = decoded.data;
    file->size = decoded.size;
    file->info.compression = "zstd";
  } else if (owned) {
    file->data = owned;
    file->size = source.size;
    return DATAMUNGE_OK;
  } else if (source.size) {
    char* copy = NULL;
    status = datamunge_text_dup(source, &copy);
    file->data = (unsigned char*)copy;
    file->size = source.size;
  }
  datamunge_free(owned);
  return status;
}

/** @brief Tests for an ASCII decimal digit. */
static int ascii_digit(unsigned char byte) {
  return byte >= '0' && byte <= '9';
}

/** @brief Reads a short fixed-width decimal field, or returns -1 for invalid digits. */
static int read_digits(const unsigned char* data, size_t count) {
  int value = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!ascii_digit(data[i])) return -1;
    value = value * 10 + data[i] - '0';
  }
  return value;
}

/** @brief Records one invalid Blender input diagnostic. */
static datamunge_status bad(const char* message) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", message);
}

/** @brief Decodes classic and extended Blender header fields. */
static datamunge_status parse_header(datamunge_cad_BlendFile* file, size_t* end) {
  const unsigned char* data = file->data;
  if (file->size < 12 || memcmp(data, "BLENDER", 7) != 0) return bad("not a .blend file (bad header)");
  unsigned char endian;
  if (ascii_digit(data[7])) {
    const int header = read_digits(data + 7, 2);
    if (header < 17 || file->size < (size_t)header || data[9] != '-') return bad("bad .blend header");
    *end = (size_t)header;
    const int format = read_digits(data + 10, 2);
    if (format != 1) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "unsupported .blend file-format version %d", format);
    file->info.format_version = format;
    file->info.pointer_size = 8;
    endian = data[12];
    file->info.version = read_digits(data + 13, 4);
  } else {
    *end = 12;
    if (data[7] != '_' && data[7] != '-') return bad("bad .blend header");
    file->info.pointer_size = data[7] == '_' ? 4 : 8;
    endian = data[8];
    file->info.version = read_digits(data + 9, 3);
  }
  if (endian != 'v' && endian != 'V') return bad("bad .blend header");
  file->info.big_endian = endian == 'V';
  return file->info.version < 0 ? bad("bad .blend version") : DATAMUNGE_OK;
}

/** @brief Reads a single block header, including the two on-disk layout variants. */
static datamunge_status parse_block(const datamunge_cad_BlendFile* file, size_t pos, datamunge_cad_BlendBlock* block) {
  memcpy(block->code, file->data + pos, 4);
  int64_t length, instances;
  if (file->info.format_version == 1) {
    block->sdna = (uint32_t)datamunge_cad_blend_unsigned(file, pos + 4, 4);
    block->old = datamunge_cad_blend_unsigned(file, pos + 8, 8);
    length = datamunge_cad_blend_signed(file, pos + 16, 8);
    instances = datamunge_cad_blend_signed(file, pos + 24, 8);
  } else {
    const size_t pointer = file->info.pointer_size;
    length = datamunge_cad_blend_signed(file, pos + 4, 4);
    block->old = datamunge_cad_blend_unsigned(file, pos + 8, pointer);
    block->sdna = (uint32_t)datamunge_cad_blend_unsigned(file, pos + 8 + pointer, 4);
    instances = datamunge_cad_blend_signed(file, pos + 12 + pointer, 4);
  }
  if (length < 0 || instances < 0 || (uint64_t)length > SIZE_MAX || (uint64_t)instances > SIZE_MAX) {
    return bad("corrupt .blend block header");
  }
  block->len = (size_t)length;
  block->nr = (size_t)instances;
  return DATAMUNGE_OK;
}

/** @brief Walks block headers in file order, locating the last SDNA block. */
static datamunge_status parse_blocks(datamunge_cad_BlendFile* file, size_t pos, size_t* dna) {
  const size_t head = file->info.format_version == 1 ? 32 : file->info.pointer_size == 8 ? 24 : 20;
  size_t capacity = 0;
  size_t owner = 0;
  *dna = SIZE_MAX;
  while (pos < file->size) {
    if (head > file->size - pos) return bad("truncated .blend block header");
    datamunge_cad_BlendBlock block = {0};
    DATAMUNGE_TRY(parse_block(file, pos, &block));
    pos += head;
    if (block_is(&block, "ENDB")) break;
    if (block.len > file->size - pos) return bad("truncated .blend block");
    block.offset = pos;
    pos += block.len;
    const size_t index = file->info.block_count;
    if (index == capacity) {
      if (capacity > SIZE_MAX / sizeof(*file->blocks) / 2) {
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, ".blend block directory too large");
      }
      capacity = capacity ? capacity * 2 : 64;
      void* grown = datamunge_realloc(file->blocks, capacity * sizeof(*file->blocks));
      if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating .blend block directory");
      file->blocks = grown;
    }
    if (block_is(&block, "DNA1")) *dna = index;
    if (!block_is(&block, "DATA")) owner = index;
    block.group = owner;
    file->blocks[file->info.block_count++] = block;
  }
  return *dna != SIZE_MAX ? DATAMUNGE_OK : bad(".blend file has no DNA1 (SDNA) block");
}

/** @brief Bounded SDNA cursor within a DNA1 block. */
typedef struct Sdna {
  const datamunge_cad_BlendFile* file; /**< Parent file and endianness. */
  size_t base;                        /**< Start of the DNA1 payload. */
  size_t end;                         /**< One past the end of the DNA1 payload. */
  size_t pos;                         /**< Current byte offset. */
} Sdna;

/** @brief Raw offsets used to resolve structure references before decoding fields. */
typedef struct RawStruct {
  size_t type;    /**< Ordinal in the SDNA type list. */
  size_t count;   /**< Number of fields in the structure. */
  size_t offset;  /**< Absolute offset of its first raw field pair. */
} RawStruct;

/** @brief Temporary SDNA tables used during the two-pass catalogue parse. */
typedef struct SdnaTables {
  datamunge_text* names; /**< Borrowed names and declarators. */
  datamunge_text* types; /**< Borrowed type strings. */
  size_t name_count;     /**< Number of name strings. */
  size_t type_count;     /**< Number of type strings. */
  size_t lengths;        /**< Offset of the type-width table. */
  RawStruct* raw;        /**< Validated raw structure headers. */
  size_t* type_struct;   /**< First matching structure for each type ID. */
} SdnaTables;

/** @brief Records a diagnostic within the SDNA block. */
static datamunge_status bad_sdna(const char* message) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "SDNA: %s", message);
}

/** @brief Consumes a four-byte SDNA section tag. */
static int sdna_tag(Sdna* dna, const char* tag) {
  if (dna->end - dna->pos < 4 || memcmp(dna->file->data + dna->pos, tag, 4) != 0) return 0;
  dna->pos += 4;
  return 1;
}

/** @brief Consumes padding to a four-byte boundary relative to the start of SDNA. */
static int sdna_align(Sdna* dna) {
  const size_t padding = (4 - ((dna->pos - dna->base) & 3)) & 3;
  if (padding > dna->end - dna->pos) return 0;
  dna->pos += padding;
  return 1;
}

/** @brief Reads an SDNA count and borrows that many terminated strings. */
static datamunge_status sdna_strings(Sdna* dna, datamunge_text** strings, size_t* count, const char* diagnostic) {
  if (dna->end - dna->pos < 4) return bad_sdna(diagnostic);
  const int64_t total = datamunge_cad_blend_signed(dna->file, dna->pos, 4);
  dna->pos += 4;
  if (total < 0 || (uint64_t)total > dna->end - dna->pos) return bad_sdna(diagnostic);
  *count = (size_t)total;
  if (*count) {
    *strings = datamunge_calloc(*count, sizeof(**strings));
    if (!*strings) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA strings");
  }
  for (size_t i = 0; i < *count; ++i) {
    const char* start = (const char*)dna->file->data + dna->pos;
    const char* end = memchr(start, 0, dna->end - dna->pos);
    if (!end) return bad_sdna(diagnostic);
    (*strings)[i] = datamunge_text_n(start, (size_t)(end - start));
    dna->pos += (*strings)[i].size + 1;
  }
  /* Let the next section report its missing tag when the padding is truncated. */
  if (!sdna_align(dna)) dna->pos = dna->end;
  return DATAMUNGE_OK;
}

/** @brief Reads a type width from the validated TLEN table. */
static size_t type_width(const datamunge_cad_BlendFile* file, const SdnaTables* tables, size_t index) {
  return (size_t)datamunge_cad_blend_unsigned(file, tables->lengths + index * 2, 2);
}

/** @brief Validates the complete STRC section and records all raw structure ranges. */
static datamunge_status sdna_structures(Sdna* dna, SdnaTables* tables, size_t* count, size_t* fields) {
  if (!sdna_tag(dna, "STRC") || dna->end - dna->pos < 4) return bad_sdna("bad STRC section");
  const int64_t total = datamunge_cad_blend_signed(dna->file, dna->pos, 4);
  dna->pos += 4;
  if (total < 0) return bad_sdna("bad STRC section");
  if ((uint64_t)total > (dna->end - dna->pos) / 4) return bad_sdna("truncated STRC section");
  *count = (size_t)total;
  if (!*count) return DATAMUNGE_OK;

  tables->raw = datamunge_calloc(*count, sizeof(*tables->raw));
  if (tables->type_count) tables->type_struct = datamunge_calloc(tables->type_count, sizeof(*tables->type_struct));
  if (!tables->raw || (tables->type_count && !tables->type_struct)) {
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA structure directory");
  }
  for (size_t i = 0; i < tables->type_count; ++i) tables->type_struct[i] = SIZE_MAX;
  for (size_t s = 0; s < *count; ++s) {
    if (dna->end - dna->pos < 4) return bad_sdna("truncated STRC section");
    const size_t type = (size_t)datamunge_cad_blend_unsigned(dna->file, dna->pos, 2);
    const size_t members = (size_t)datamunge_cad_blend_unsigned(dna->file, dna->pos + 2, 2);
    dna->pos += 4;
    if (type >= tables->type_count || members > (dna->end - dna->pos) / 4) return bad_sdna("corrupt STRC entry");
    tables->raw[s] = (RawStruct){type, members, dna->pos};
    if (tables->type_struct[type] == SIZE_MAX) tables->type_struct[type] = s;
    *fields += members;
    for (size_t f = 0; f < members; ++f) {
      const size_t ft = (size_t)datamunge_cad_blend_unsigned(dna->file, dna->pos, 2);
      const size_t fn = (size_t)datamunge_cad_blend_unsigned(dna->file, dna->pos + 2, 2);
      if (ft >= tables->type_count || fn >= tables->name_count) return bad_sdna("corrupt STRC field");
      dna->pos += 4;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Parses a declarator's bare identifier, array count, and pointer depth. */
static datamunge_status decode_declarator(datamunge_cad_BlendField* field) {
  const datamunge_text decl = field->decl;
  field->name = decl;
  field->count = 1;
  if (!strpbrk(decl.data, "*[()")) return DATAMUNGE_OK;
  char* bare = datamunge_alloc(decl.size + 1);
  if (!bare) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA field name");
  field->name.data = bare;
  const int function = decl.size > 1 && decl.data[0] == '(' && decl.data[1] == '*';
  size_t length = 0;
  for (size_t i = 0; i < decl.size; ++i) {
    const unsigned char byte = (unsigned char)decl.data[i];
    if (byte == '*') {
      if (field->pointer_depth == INT_MAX) return bad_sdna("corrupt STRC field");
      ++field->pointer_depth;
    } else if (byte == '[') {
      const char* close = memchr(decl.data + i, ']', decl.size - i);
      if (!close) break;
      size_t dimension = 0;
      for (const char* digit = decl.data + i + 1; digit < close; ++digit) {
        if (ascii_digit((unsigned char)*digit)) {
          const unsigned value = (unsigned)(*digit - '0');
          if (dimension > (SIZE_MAX - value) / 10) return bad_sdna("corrupt STRC field");
          dimension = dimension * 10 + value;
        }
      }
      if (dimension && field->count > SIZE_MAX / dimension) return bad_sdna("corrupt STRC field");
      field->count *= dimension;
      i = (size_t)(close - decl.data);
    } else if (byte == '(' || byte == ')') {
      if (function && byte == ')' && length) break;
    } else {
      bare[length++] = (char)byte;
    }
  }
  if (function && !field->pointer_depth) field->pointer_depth = 1;
  bare[length] = '\0';
  field->name.size = length;
  return DATAMUNGE_OK;
}

/** @brief Materializes named SDNA fields, their offsets, and the sorted name indices. */
static datamunge_status build_sdna(datamunge_cad_BlendFile* file, const SdnaTables* tables, size_t count, size_t fields) {
  if (count) {
    file->structs = datamunge_calloc(count, sizeof(*file->structs));
    file->struct_names = datamunge_calloc(count, sizeof(*file->struct_names));
    file->field_lookup = datamunge_calloc(count, sizeof(*file->field_lookup));
    if (!file->structs || !file->struct_names || !file->field_lookup) {
      return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA layouts");
    }
  }
  if (fields) {
    file->fields = datamunge_calloc(fields, sizeof(*file->fields));
    if (!file->fields) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA fields");
    file->field_count = fields;
  }
  size_t slots = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t capacity = field_slot_count(tables->raw[i].count);
    if (!capacity) continue;
    if (capacity > SIZE_MAX - slots) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SDNA field index too large");
    file->field_lookup[i] = (FieldLookup){slots, capacity - 1};
    slots += capacity;
  }
  if (slots) {
    file->field_slots = datamunge_calloc(slots, sizeof(*file->field_slots));
    if (!file->field_slots) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating SDNA field index");
  }
  file->info.struct_count = count;
  size_t field_index = 0;
  for (size_t s = 0; s < count; ++s) {
    const RawStruct rs = tables->raw[s];
    datamunge_cad_BlendStruct* st = &file->structs[s];
    st->name = tables->types[rs.type];
    st->size = type_width(file, tables, rs.type);
    st->field_count = rs.count;
    st->fields = rs.count ? file->fields + field_index : NULL;
    file->struct_names[s] = (NameIndex){st->name, s};

    size_t offset = 0;
    size_t pos = rs.offset;
    for (size_t i = 0; i < rs.count; ++i) {
      const size_t ft = (size_t)datamunge_cad_blend_unsigned(file, pos, 2);
      const size_t fn = (size_t)datamunge_cad_blend_unsigned(file, pos + 2, 2);
      pos += 4;
      datamunge_cad_BlendField* field = &file->fields[field_index + i];
      field->type = tables->types[ft];
      field->decl = tables->names[fn];
      DATAMUNGE_TRY(decode_declarator(field));
      field->struct_index = -1;
      if (field->pointer_depth) {
        field->elem_size = file->info.pointer_size;
      } else {
        field->elem_size = type_width(file, tables, ft);
        field->is_float = name_is(field->type, "float") || name_is(field->type, "double");
        if (tables->type_struct[ft] != SIZE_MAX) field->struct_index = (int)tables->type_struct[ft];
      }
      if (field->elem_size && field->count > (SIZE_MAX - offset) / field->elem_size) {
        return bad_sdna("corrupt STRC field");
      }
      field->size = field->elem_size * field->count;
      field->offset = offset;
      offset += field->size;
      if (!i) st->is_id = !field->pointer_depth && name_is(field->type, "ID") && name_is(field->name, "id");
      if (file->field_lookup[s].mask) {
        const size_t slot = find_field_slot(file, file->field_lookup[s], field->name);
        if (!file->field_slots[slot]) file->field_slots[slot] = field_index + i + 1;
      }
    }
    field_index += rs.count;
  }
  if (count > 1) qsort(file->struct_names, count, sizeof(*file->struct_names), compare_names);
  return DATAMUNGE_OK;
}

/** @brief Reads and validates the whole DNA1 catalogue. */
static datamunge_status parse_sdna(datamunge_cad_BlendFile* file, const datamunge_cad_BlendBlock* dna_block) {
  Sdna dna = {file, dna_block->offset, dna_block->offset + dna_block->len, dna_block->offset};
  if (!sdna_tag(&dna, "SDNA") || !sdna_tag(&dna, "NAME")) return bad_sdna("bad NAME section");
  SdnaTables tables = {0};
  datamunge_status status = sdna_strings(&dna, &tables.names, &tables.name_count, "bad NAME section");
  if (status == DATAMUNGE_OK) {
    status = sdna_tag(&dna, "TYPE") ? sdna_strings(&dna, &tables.types, &tables.type_count, "bad TYPE section") :
                                    bad_sdna("bad TYPE section");
  }
  if (status == DATAMUNGE_OK) {
    if (!sdna_tag(&dna, "TLEN") || tables.type_count > (dna.end - dna.pos) / 2) {
      status = bad_sdna("bad TLEN section");
    } else {
      tables.lengths = dna.pos;
      dna.pos += tables.type_count * 2;
      if (!sdna_align(&dna)) status = bad_sdna("bad STRC section");
    }
  }
  if (status == DATAMUNGE_OK) {
    size_t count = 0, fields = 0;
    status = sdna_structures(&dna, &tables, &count, &fields);
    if (status == DATAMUNGE_OK) status = build_sdna(file, &tables, count, fields);
  }
  datamunge_free(tables.names);
  datamunge_free(tables.types);
  datamunge_free(tables.raw);
  datamunge_free(tables.type_struct);
  return status;
}

/** @brief Orders addresses by group and value, preferring the earliest block on ties. */
static int compare_addresses(const void* left, const void* right) {
  const AddressIndex* a = left;
  const AddressIndex* b = right;
  if (a->group != b->group) return a->group < b->group ? -1 : 1;
  if (a->address != b->address) return a->address < b->address ? -1 : 1;
  /* Lookup uses the rightmost row. Put the earliest index last for equal addresses. */
  return (a->index < b->index) - (a->index > b->index);
}

/** @brief Builds the sorted group, ID, and all-block address directories. */
static datamunge_status index_addresses(datamunge_cad_BlendFile* file) {
  size_t ids = 0, all = 0;
  for (size_t i = 0; i < file->info.block_count; ++i) {
    const datamunge_cad_BlendBlock* block = &file->blocks[i];
    if (block->old) {
      ++all;
      if (!block_is(block, "DATA")) ++ids;
    }
  }
  if (all) {
    file->groups.entries = datamunge_calloc(all, sizeof(*file->groups.entries));
    file->all.entries = datamunge_calloc(all, sizeof(*file->all.entries));
    file->group_begin = datamunge_calloc(file->info.block_count + 1, sizeof(*file->group_begin));
    if (!file->groups.entries || !file->all.entries || !file->group_begin) {
      return datamunge_error(DATAMUNGE_NO_MEMORY, "indexing .blend blocks");
    }
  }
  if (ids) {
    file->ids.entries = datamunge_calloc(ids, sizeof(*file->ids.entries));
    if (!file->ids.entries) return datamunge_error(DATAMUNGE_NO_MEMORY, "indexing .blend IDs");
  }
  for (size_t i = 0; i < file->info.block_count; ++i) {
    const datamunge_cad_BlendBlock* block = &file->blocks[i];
    if (!block->old) continue;
    file->groups.entries[file->groups.count++] = (AddressIndex){block->group, block->old, i};
    const AddressIndex entry = {0, block->old, i};
    file->all.entries[file->all.count++] = entry;
    if (!block_is(block, "DATA")) file->ids.entries[file->ids.count++] = entry;
  }
  if (all > 1) {
    qsort(file->groups.entries, all, sizeof(*file->groups.entries), compare_addresses);
    qsort(file->all.entries, all, sizeof(*file->all.entries), compare_addresses);
  }
  if (ids > 1) qsort(file->ids.entries, ids, sizeof(*file->ids.entries), compare_addresses);
  if (all) {
    size_t next = 0;
    for (size_t group = 0; group <= file->info.block_count; ++group) {
      while (next < all && file->groups.entries[next].group < group) ++next;
      file->group_begin[group] = next;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Resolves one address tier using the nearest preceding key. */
static size_t find_address(const datamunge_cad_BlendFile* file, const AddressTable* table,
                           uint64_t address, size_t group, size_t* inner) {
  size_t start = 0, end = table->count;
  while (start < end) {
    const size_t mid = start + (end - start) / 2;
    const AddressIndex* row = &table->entries[mid];
    if (row->group < group || (row->group == group && row->address <= address)) start = mid + 1;
    else end = mid;
  }
  if (!start) return SIZE_MAX;
  const AddressIndex* row = &table->entries[start - 1];
  if (row->group != group) return SIZE_MAX;
  const uint64_t delta = address - row->address;
  if (delta && delta >= file->blocks[row->index].len) return SIZE_MAX;
  if (inner) *inner = (size_t)delta;
  return row->index;
}

size_t datamunge_cad_blend_block_for(const datamunge_cad_BlendFile* file, uint64_t address,
                                    size_t group, size_t* inner, int want_id) {
  if (!file || !address) return SIZE_MAX;
  size_t index = want_id ? find_address(file, &file->ids, address, 0, inner) : SIZE_MAX;
  if (index == SIZE_MAX && file->group_begin && group < file->info.block_count) {
    const size_t begin = file->group_begin[group];
    const AddressTable local = {file->groups.entries + begin, file->group_begin[group + 1] - begin};
    index = find_address(file, &local, address, group, inner);
  }
  if (index == SIZE_MAX && !want_id) index = find_address(file, &file->ids, address, 0, inner);
  if (index == SIZE_MAX) index = find_address(file, &file->all, address, 0, inner);
  return index;
}

size_t datamunge_cad_blend_find_struct(const datamunge_cad_BlendFile* file, datamunge_text name) {
  return file ? find_name(file->struct_names, file->info.struct_count, name) : SIZE_MAX;
}

datamunge_cad_BlendInfo datamunge_cad_blend_info(const datamunge_cad_BlendFile* file) {
  return file ? file->info : (datamunge_cad_BlendInfo){0, 0, 0, 8, "", 0, 0};
}

datamunge_text datamunge_cad_blend_bytes(const datamunge_cad_BlendFile* file) {
  return file ? datamunge_text_n((const char*)file->data, file->size) : datamunge_text_n(NULL, 0);
}

const datamunge_cad_BlendBlock* datamunge_cad_blend_blocks(const datamunge_cad_BlendFile* file) {
  return file ? file->blocks : NULL;
}

const datamunge_cad_BlendStruct* datamunge_cad_blend_structs(const datamunge_cad_BlendFile* file) {
  return file ? file->structs : NULL;
}

void datamunge_cad_blend_free(datamunge_cad_BlendFile* file) {
  if (!file) return;
  for (size_t i = 0; i < file->field_count; ++i) {
    if (file->fields[i].name.data != file->fields[i].decl.data) datamunge_free((void*)file->fields[i].name.data);
  }
  datamunge_free(file->field_slots);
  datamunge_free(file->field_lookup);
  datamunge_free(file->fields);
  datamunge_free(file->struct_names);
  datamunge_free(file->structs);
  datamunge_free(file->groups.entries);
  datamunge_free(file->group_begin);
  datamunge_free(file->ids.entries);
  datamunge_free(file->all.entries);
  datamunge_free(file->blocks);
  datamunge_free(file->data);
  datamunge_free(file);
}

/** @brief Builds the document from a borrowed span or takes ownership of an allocated input. */
static datamunge_status parse_file(datamunge_text source, unsigned char* owned, datamunge_cad_BlendFile** out) {
  datamunge_cad_BlendFile* file = datamunge_calloc(1, sizeof(*file));
  if (!file) {
    datamunge_free(owned);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating .blend file");
  }
  file->info = datamunge_cad_blend_info(NULL);
  datamunge_status status = decode_container(file, source, owned);
  size_t header = 0, dna = SIZE_MAX;
  if (status == DATAMUNGE_OK) status = parse_header(file, &header);
  if (status == DATAMUNGE_OK) status = parse_blocks(file, header, &dna);
  if (status == DATAMUNGE_OK) status = parse_sdna(file, &file->blocks[dna]);
  if (status == DATAMUNGE_OK) status = index_addresses(file);
  if (status == DATAMUNGE_OK) *out = file;
  else datamunge_cad_blend_free(file);
  return status;
}

datamunge_status datamunge_cad_blend_parse(datamunge_text source, datamunge_cad_BlendFile** out) {
  if (!out || (source.size && !source.data)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing .blend input or output");
  }
  return parse_file(source, NULL, out);
}

datamunge_status datamunge_cad_blend_load(const char* path, datamunge_cad_BlendFile** out) {
  if (!path || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing .blend path or output");
  unsigned char* data = NULL;
  size_t size = 0;
  const datamunge_status status = datamunge_file_read_all(path, "Blender file", &data, &size);
  if (status == DATAMUNGE_RUNTIME_ERROR) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open %s", path);
  DATAMUNGE_TRY(status);
  return parse_file(datamunge_text_n((const char*)data, size), data, out);
}

/** @brief Returns the SDNA layout for this view, or NULL for an empty view. */
static const datamunge_cad_BlendStruct* view_struct(datamunge_cad_BlendView view) {
  return view.file && view.type < view.file->info.struct_count ? &view.file->structs[view.type] : NULL;
}

/** @brief Resolves a field within the view's type. */
static const datamunge_cad_BlendField* view_field(datamunge_cad_BlendView view, datamunge_text name) {
  const datamunge_cad_BlendStruct* st = view_struct(view);
  if (!st || !st->field_count) return NULL;
  const FieldLookup lookup = view.file->field_lookup[view.type];
  if (lookup.mask) {
    const size_t index = view.file->field_slots[find_field_slot(view.file, lookup, name)];
    return index ? &view.file->fields[index - 1] : NULL;
  }
  for (size_t i = 0; i < st->field_count; ++i) {
    if (compare_text(st->fields[i].name, name) == 0) return &st->fields[i];
  }
  return NULL;
}

/** @brief Computes a field's absolute byte offset without arithmetic overflow. */
static int field_offset(datamunge_cad_BlendView view, const datamunge_cad_BlendField* field,
                        size_t index, size_t* out) {
  if (index >= field->count || field->offset > SIZE_MAX - view.offset) return 0;
  const size_t base = view.offset + field->offset;
  if (field->elem_size && index > (SIZE_MAX - base) / field->elem_size) return 0;
  *out = base + index * field->elem_size;
  return 1;
}

/** @brief Checks the unsigned scalar spellings recognized by the CAD importer. */
static int unsigned_type(datamunge_text type) {
  return name_is(type, "char") || name_is(type, "uchar") || name_is(type, "ushort") ||
         name_is(type, "uint") || name_is(type, "uint8_t") || name_is(type, "uint16_t") ||
         name_is(type, "uint32_t") || name_is(type, "uint64_t") || name_is(type, "ulong");
}

/** @brief Converts a floating value to an integer with a fallback for unrepresentable data. */
static int64_t real_to_int(double value, int64_t fallback) {
  return value >= -0x1p63 && value < 0x1p63 ? (int64_t)value : fallback;
}

/** @brief Reads a floating-point field with the recorded width. */
static double field_real(datamunge_cad_BlendView view, const datamunge_cad_BlendField* field, size_t offset) {
  return field->elem_size == 8 ? datamunge_cad_blend_double(view.file, offset) :
                                (double)datamunge_cad_blend_float(view.file, offset);
}

/** @brief Reads an integer field with its recorded width and signedness. */
static int64_t field_int(datamunge_cad_BlendView view, const datamunge_cad_BlendField* field,
                         size_t offset, int64_t fallback) {
  if (field->is_float) return real_to_int(field_real(view, field, offset), fallback);
  if (!field->elem_size || field->elem_size > 8) return fallback;
  return unsigned_type(field->type) ? signed_word(datamunge_cad_blend_unsigned(view.file, offset, field->elem_size)) :
                                     datamunge_cad_blend_signed(view.file, offset, field->elem_size);
}

datamunge_cad_BlendView datamunge_cad_blend_view_at(const datamunge_cad_BlendFile* file,
                                                  uint64_t address, size_t group, datamunge_text type) {
  const datamunge_cad_BlendView empty = {0};
  if (!file) return empty;
  size_t target = type.size ? datamunge_cad_blend_find_struct(file, type) : SIZE_MAX;
  if (type.size && target == SIZE_MAX) return empty;
  const int want_id = target != SIZE_MAX && file->structs[target].is_id;
  size_t inner = 0;
  const size_t index = datamunge_cad_blend_block_for(file, address, group, &inner, want_id);
  if (index == SIZE_MAX) return empty;
  const datamunge_cad_BlendBlock* block = &file->blocks[index];
  if (target == SIZE_MAX) target = block->sdna;
  if (target >= file->info.struct_count || file->structs[target].size > block->len - inner) return empty;
  return (datamunge_cad_BlendView){file, target, block->offset + inner, block->group};
}

datamunge_cad_BlendView datamunge_cad_blend_view_block(const datamunge_cad_BlendFile* file, size_t index) {
  const datamunge_cad_BlendView empty = {0};
  if (!file || index >= file->info.block_count) return empty;
  const datamunge_cad_BlendBlock* block = &file->blocks[index];
  if (block->sdna >= file->info.struct_count || file->structs[block->sdna].size > block->len) return empty;
  return (datamunge_cad_BlendView){file, block->sdna, block->offset, block->group};
}

int datamunge_cad_blend_view_has(datamunge_cad_BlendView view, datamunge_text name) {
  return view_field(view, name) != NULL;
}

int64_t datamunge_cad_blend_view_int(datamunge_cad_BlendView view, datamunge_text name, int64_t fallback, size_t index) {
  const datamunge_cad_BlendField* field = view_field(view, name);
  size_t offset;
  if (!field || field->pointer_depth || !field_offset(view, field, index, &offset)) return fallback;
  return field_int(view, field, offset, fallback);
}

double datamunge_cad_blend_view_real(datamunge_cad_BlendView view, datamunge_text name, double fallback, size_t index) {
  const datamunge_cad_BlendField* field = view_field(view, name);
  size_t offset;
  if (!field || field->pointer_depth || !field_offset(view, field, index, &offset)) return fallback;
  if (field->is_float) return field_real(view, field, offset);
  if ((!field->elem_size || field->elem_size > 8) && !(fallback >= -0x1p63 && fallback < 0x1p63)) return fallback;
  return (double)field_int(view, field, offset, real_to_int(fallback, 0));
}

/** @brief Reads a resolved pointer field, checking the element offset. */
static uint64_t field_pointer(datamunge_cad_BlendView view, const datamunge_cad_BlendField* field, size_t index) {
  size_t offset;
  if (!field || !field->pointer_depth || !field_offset(view, field, index, &offset)) return 0;
  return datamunge_cad_blend_unsigned(view.file, offset, view.file->info.pointer_size);
}

uint64_t datamunge_cad_blend_view_pointer(datamunge_cad_BlendView view, datamunge_text name, size_t index) {
  return field_pointer(view, view_field(view, name), index);
}

datamunge_text datamunge_cad_blend_view_string(datamunge_cad_BlendView view, datamunge_text name) {
  const datamunge_cad_BlendField* field = view_field(view, name);
  if (!field || field->pointer_depth || field->offset > SIZE_MAX - view.offset) return datamunge_text_n(NULL, 0);
  return datamunge_cad_blend_string(view.file, view.offset + field->offset, field->size);
}

datamunge_cad_BlendView datamunge_cad_blend_view_sub(datamunge_cad_BlendView view, datamunge_text name) {
  const datamunge_cad_BlendField* field = view_field(view, name);
  if (!field || field->pointer_depth || field->struct_index < 0 || field->offset > SIZE_MAX - view.offset) {
    return (datamunge_cad_BlendView){0};
  }
  return (datamunge_cad_BlendView){view.file, (size_t)field->struct_index, view.offset + field->offset, view.group};
}

datamunge_cad_BlendView datamunge_cad_blend_view_deref(datamunge_cad_BlendView view, datamunge_text name, size_t index) {
  const datamunge_cad_BlendField* field = view_field(view, name);
  const uint64_t address = field_pointer(view, field, index);
  if (!address) return (datamunge_cad_BlendView){0};
  datamunge_text type = datamunge_text_n(NULL, 0);
  if (field->pointer_depth == 1 && datamunge_cad_blend_find_struct(view.file, field->type) != SIZE_MAX) {
    type = field->type;
  }
  return datamunge_cad_blend_view_at(view.file, address, view.group, type);
}

datamunge_cad_BlendView datamunge_cad_blend_view_array(datamunge_cad_BlendView view, size_t index) {
  const datamunge_cad_BlendStruct* st = view_struct(view);
  if (!st || view.offset > view.file->size || st->size > view.file->size - view.offset) {
    return (datamunge_cad_BlendView){0};
  }
  if (st->size && index > (view.file->size - view.offset - st->size) / st->size) {
    return (datamunge_cad_BlendView){0};
  }
  view.offset += index * st->size;
  return view;
}
