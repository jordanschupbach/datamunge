/** @file blend_file.h
 *  @brief Private Blender container, block, SDNA, and typed field reader.
 */
#ifndef DATAMUNGE_CAD_DETAIL_BLEND_FILE_H
#define DATAMUNGE_CAD_DETAIL_BLEND_FILE_H

#include <datamunge/base/text.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Opaque owned Blender file, including decompressed bytes and its SDNA catalogue. */
typedef struct datamunge_cad_BlendFile datamunge_cad_BlendFile;

/** @brief File header and directory properties. */
typedef struct datamunge_cad_BlendInfo {
  int version;               /**< Blender version encoded in the header. */
  int format_version;        /**< Zero for classic headers or one for extended headers. */
  int big_endian;            /**< Nonzero for big-endian file bytes. */
  size_t pointer_size;       /**< On-disk pointer width in bytes. */
  const char* compression;   /**< Static string, "", "gzip" or "zstd". */
  size_t block_count;        /**< Number of indexed blocks. */
  size_t struct_count;       /**< Number of SDNA structures. */
} datamunge_cad_BlendInfo;

/** @brief One block in file order. */
typedef struct datamunge_cad_BlendBlock {
  char code[5];    /**< Four-byte code with an extra terminator. */
  uint32_t sdna;   /**< Structure index declared in the block header. */
  uint64_t old;    /**< Saved address of the block. */
  size_t offset;   /**< Absolute offset of the block's contents. */
  size_t len;      /**< Size of the contents in bytes. */
  size_t nr;       /**< Count of stored structure instances. */
  size_t group;    /**< Index of the preceding owning ID block. */
} datamunge_cad_BlendBlock;

/** @brief One field in a parsed SDNA layout. */
typedef struct datamunge_cad_BlendField {
  datamunge_text type; /**< Declared field type name. */
  datamunge_text name; /**< Bare identifier. */
  datamunge_text decl; /**< Full field declarator. */
  size_t offset;      /**< Byte offset within its structure. */
  size_t size;        /**< Total field size in bytes. */
  size_t elem_size;   /**< Width of one element in bytes. */
  size_t count;       /**< Number of elements. */
  int pointer_depth;  /**< Number of pointer indirections. */
  int is_float;       /**< Nonzero for a non-pointer float or double. */
  int struct_index;   /**< Embedded structure number, or -1 for other fields. */
} datamunge_cad_BlendField;

/** @brief One SDNA structure with fields in declaration order. */
typedef struct datamunge_cad_BlendStruct {
  datamunge_text name;                       /**< Type name. */
  size_t size;                               /**< Size reported by SDNA. */
  const datamunge_cad_BlendField* fields;     /**< Borrowed field metadata. */
  size_t field_count;                        /**< Number of fields in the layout. */
  int is_id;                                 /**< Nonzero for structures beginning with an embedded ID. */
} datamunge_cad_BlendStruct;

/** @brief Borrowed typed location in a successfully parsed Blender file. */
typedef struct datamunge_cad_BlendView {
  const datamunge_cad_BlendFile* file; /**< Borrowed owner or NULL for an empty result. */
  size_t type;                         /**< Structure index. */
  size_t offset;                       /**< Absolute byte offset. */
  size_t group;                        /**< Block group used to resolve pointers. */
} datamunge_cad_BlendView;

/** @brief Reads uncompressed, gzip, or Zstandard Blender bytes.
 *  @param source Borrowed input, copied or decompressed before returning.
 *  @param out Receives the owned file on success. Free it with datamunge_cad_blend_free().
 *  @return DATAMUNGE_OK or a parse, allocation, or size error. Failure leaves @p out untouched.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_parse(datamunge_text source, datamunge_cad_BlendFile** out);

/** @brief Reads and parses a native narrow pathname.
 *  @param path NUL-terminated path.
 *  @param out Receives the owned file on success.
 *  @return The read or parse status.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_blend_load(const char* path, datamunge_cad_BlendFile** out);

/** @brief Releases a file and all its owned data. NULL is allowed. */
DATAMUNGE_C_API void datamunge_cad_blend_free(datamunge_cad_BlendFile* file);

/** @brief Returns header properties with the legacy defaults for a NULL file. */
DATAMUNGE_C_API datamunge_cad_BlendInfo datamunge_cad_blend_info(const datamunge_cad_BlendFile* file);

/** @brief Borrows the original decompressed file bytes. */
DATAMUNGE_C_API datamunge_text datamunge_cad_blend_bytes(const datamunge_cad_BlendFile* file);

/** @brief Borrows the block array, with the length returned by blend_info(). */
DATAMUNGE_C_API const datamunge_cad_BlendBlock* datamunge_cad_blend_blocks(const datamunge_cad_BlendFile* file);

/** @brief Borrows the structure array, with the length returned by blend_info(). */
DATAMUNGE_C_API const datamunge_cad_BlendStruct* datamunge_cad_blend_structs(const datamunge_cad_BlendFile* file);

/** @brief Finds the first structure with the given name, or returns SIZE_MAX. */
DATAMUNGE_C_API size_t datamunge_cad_blend_find_struct(const datamunge_cad_BlendFile* file, datamunge_text name);

/** @brief Resolves a saved address to a block index, or returns SIZE_MAX.
 *  Prefers the current group, then ID blocks, then all blocks. When @p want_id
 *  is nonzero, ID blocks get the first lookup.
 *  @param file Parsed file.
 *  @param address Saved address, zero for no block.
 *  @param group Current block group.
 *  @param inner Optional output for the offset into the found block.
 *  @param want_id Nonzero to search ID blocks first.
 *  @return Block index in file order, or SIZE_MAX.
 */
DATAMUNGE_C_API size_t datamunge_cad_blend_block_for(const datamunge_cad_BlendFile* file,
    uint64_t address, size_t group, size_t* inner, int want_id);

/** @brief Reads one to eight endian-aware bytes, or zero outside the file. */
DATAMUNGE_C_API uint64_t datamunge_cad_blend_unsigned(const datamunge_cad_BlendFile* file, size_t offset, size_t bytes);

/** @brief Reads and sign-extends one to eight bytes, or returns zero outside the file. */
DATAMUNGE_C_API int64_t datamunge_cad_blend_signed(const datamunge_cad_BlendFile* file, size_t offset, size_t bytes);

/** @brief Reads an IEEE binary32 value, or zero outside the file. */
DATAMUNGE_C_API float datamunge_cad_blend_float(const datamunge_cad_BlendFile* file, size_t offset);

/** @brief Reads an IEEE binary64 value, or zero outside the file. */
DATAMUNGE_C_API double datamunge_cad_blend_double(const datamunge_cad_BlendFile* file, size_t offset);

/** @brief Borrows a string limited by its first NUL, the file size, and the requested byte count. */
DATAMUNGE_C_API datamunge_text datamunge_cad_blend_string(const datamunge_cad_BlendFile* file, size_t offset, size_t max);

/** @brief Resolves an address and optional type into a view, or returns an empty view. */
DATAMUNGE_C_API datamunge_cad_BlendView datamunge_cad_blend_view_at(
    const datamunge_cad_BlendFile* file, uint64_t address, size_t group, datamunge_text type);

/** @brief Views the first structure in a block, or returns an empty view. */
DATAMUNGE_C_API datamunge_cad_BlendView datamunge_cad_blend_view_block(const datamunge_cad_BlendFile* file, size_t index);

/** @brief Checks whether the view's type declares the given field name. */
DATAMUNGE_C_API int datamunge_cad_blend_view_has(datamunge_cad_BlendView view, datamunge_text name);

/** @brief Reads a numeric field as an integer, using the supplied fallback if absent. */
DATAMUNGE_C_API int64_t datamunge_cad_blend_view_int(
    datamunge_cad_BlendView view, datamunge_text name, int64_t fallback, size_t index);

/** @brief Reads a numeric field as a double, using the supplied fallback if absent. */
DATAMUNGE_C_API double datamunge_cad_blend_view_real(
    datamunge_cad_BlendView view, datamunge_text name, double fallback, size_t index);

/** @brief Reads one pointer field element as a saved address, or returns zero. */
DATAMUNGE_C_API uint64_t datamunge_cad_blend_view_pointer(
    datamunge_cad_BlendView view, datamunge_text name, size_t index);

/** @brief Borrows the string in a non-pointer field, or returns an empty view. */
DATAMUNGE_C_API datamunge_text datamunge_cad_blend_view_string(datamunge_cad_BlendView view, datamunge_text name);

/** @brief Views an embedded structure field, or returns an empty view. */
DATAMUNGE_C_API datamunge_cad_BlendView datamunge_cad_blend_view_sub(datamunge_cad_BlendView view, datamunge_text name);

/** @brief Follows a pointer field element with SDNA type resolution. */
DATAMUNGE_C_API datamunge_cad_BlendView datamunge_cad_blend_view_deref(
    datamunge_cad_BlendView view, datamunge_text name, size_t index);

/** @brief Views the requested consecutive array element of the same type. */
DATAMUNGE_C_API datamunge_cad_BlendView datamunge_cad_blend_view_array(datamunge_cad_BlendView view, size_t index);

DATAMUNGE_C_END

#endif
