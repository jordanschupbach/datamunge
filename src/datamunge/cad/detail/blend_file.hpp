// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
/// @file blend_file.hpp
/// @brief C++ adapters for the native CAD Blender file reader.
#pragma once

#include "blend_file.h"

// Low-level reader for Blender's .blend file format: file header, file
// blocks ("BHead"s), and the SDNA catalogue every .blend carries
// describing its own struct layouts. Reading fields *by name* through
// SDNA is what makes one reader work across Blender versions: field
// offsets, struct sizes and even which fields exist change from release
// to release, but the names of the parts we need mostly do not.
//
// Supported containers: uncompressed, gzip (Blender < 3.0 "Compress"),
// and zstd (Blender >= 3.0 "Compress", via zstd_decode.h). Supported
// headers: the classic 12-byte "BLENDER_v248" / "BLENDER-V279" form
// (4- or 8-byte pointers, little or big endian) and the 17-byte
// "BLENDER17-01v0500" form Blender 5.0 introduced (always little-endian,
// 8-byte pointers, 64-bit block lengths).
//
// The scene-level interpretation (objects, meshes, materials) lives in
// blend_scene.h; nothing here knows what a mesh is.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/// @brief Blender container and typed SDNA compatibility adapters.
namespace datamunge::cad::detail::blend {

/// @brief Compatibility copy of one field in an SDNA layout.
struct Field {
    std::string type;       ///< SDNA type name.
    std::string name;       ///< Bare field identifier.
    std::string decl;       ///< Full SDNA declarator including array sizes and pointer markers.
    size_t offset = 0;      ///< Byte offset in the structure.
    size_t size = 0;        ///< Total field size in bytes.
    size_t elem_size = 0;   ///< Size of one element in bytes.
    size_t count = 1;       ///< Product of the field's array dimensions.
    int pointer_depth = 0;  ///< Number of pointer indirections.
    bool is_float = false;  ///< Whether the field is a floating-point scalar or array.
    int struct_index = -1;  ///< Index of the embedded type, or -1 for other fields.
};

/// @brief Compatibility metadata for one SDNA structure.
struct Struct {
    std::string name;                              ///< SDNA structure name.
    size_t size = 0;                               ///< Size reported by SDNA.
    std::vector<Field> fields;                     ///< Fields in declaration order.
    std::unordered_map<std::string, size_t> index;  ///< First field position for each name.
    bool is_id = false;                            ///< Whether the first field is an embedded ID.
    size_t native_index = SIZE_MAX;                 ///< Corresponding layout in the native file.

    /// @brief Finds the first field with the requested name.
    /// @param field Exact bare field name.
    /// @return Borrowed field or null.
    const Field *Find(std::string_view field) const;
};

/// @brief Compatibility copy of a file block.
struct Block {
    char code[5] = {0, 0, 0, 0, 0};  ///< Four-byte code followed by NUL.
    uint32_t sdna = 0;                ///< Declared SDNA type index.
    uint64_t old = 0;                 ///< Saved in-file address.
    size_t offset = 0;                ///< Data offset in the uncompressed file.
    size_t len = 0;                   ///< Data size in bytes.
    size_t nr = 0;                    ///< Number of structure instances.
    size_t group = 0;                 ///< Owning non-DATA block index.

    /// @brief Compares the four-byte on-disk code with a padded C string.
    /// @param c Code such as "OB" or "DATA".
    /// @return True if the codes match.
    bool Is(const char *c) const;
};

class View;

/// @brief An owned Blender file and its compatibility metadata.
class File {
public:
    /// @brief Loads uncompressed, gzip, or Zstandard Blender data from a path.
    /// @param path Path to the file.
    /// @param error Optional destination for the failure message.
    /// @return True on success. Failure leaves the previous file intact.
    bool Load(const std::string &path, std::string *error);
    /// @brief Parses bytes and publishes the new file after validation.
    /// @param bytes Blender file bytes.
    /// @param error Optional destination for the failure message.
    /// @return True on success. Failure leaves the previous file intact.
    bool Parse(std::string bytes, std::string *error);

    /// @brief Returns the Blender version recorded in the header.
    int version() const { return version_; }
    /// @brief Returns zero for classic file headers or one for extended headers.
    int format_version() const { return format_; }
    /// @brief Returns the on-disk pointer width in bytes.
    size_t pointer_size() const { return ptr_size_; }
    /// @brief Returns whether file numbers are stored in big-endian order.
    bool big_endian() const { return big_endian_; }
    /// @brief Returns the container name, empty for plain bytes.
    const std::string &compression() const { return compression_; }

    /// @brief Borrows blocks in file order.
    const std::vector<Block> &blocks() const { return blocks_; }
    /// @brief Borrows the SDNA catalogue in its original declaration order.
    const std::vector<Struct> &structs() const { return structs_; }
    /// @brief Finds the first structure with a matching name.
    /// @param name Exact SDNA type name.
    /// @return Borrowed layout or null.
    const Struct *FindStruct(std::string_view name) const;
    /// @brief Finds the layout declared by a block.
    /// @param b Block whose SDNA index supplies the type.
    /// @return Borrowed layout or null.
    const Struct *StructOf(const Block &b) const;

    /// @brief Looks up an address by group, then among IDs, then among all blocks.
    /// @param ptr Saved address.
    /// @param group Owner group for the pointer.
    /// @param inner Optional destination for the offset within the block.
    /// @param want_id If true, check ID addresses before the group.
    /// @return Borrowed block or null.
    const Block *BlockFor(uint64_t ptr, size_t group, size_t *inner = nullptr, bool want_id = false) const;

    /// @brief Borrows the decompressed file data.
    const unsigned char *data() const;
    /// @brief Returns the number of decompressed file bytes.
    size_t size() const;

    /// @brief Reads an endian-aware unsigned integer.
    /// @param offset Absolute byte position.
    /// @param bytes Width in bytes, between one and eight.
    /// @return The value or zero outside the file.
    uint64_t ReadUnsigned(size_t offset, size_t bytes) const;
    /// @brief Reads an endian-aware signed integer.
    /// @param offset Absolute byte position.
    /// @param bytes Width in bytes, between one and eight.
    /// @return The sign-extended value or zero outside the file.
    int64_t ReadSigned(size_t offset, size_t bytes) const;
    /// @brief Reads an IEEE binary32 value.
    /// @param offset Absolute byte position.
    /// @return The value or zero outside the file.
    float ReadFloat(size_t offset) const;
    /// @brief Reads an IEEE binary64 value.
    /// @param offset Absolute byte position.
    /// @return The value or zero outside the file.
    double ReadDouble(size_t offset) const;
    /// @brief Reads an on-disk pointer as a saved address.
    /// @param offset Absolute byte position.
    /// @return The address or zero outside the file.
    uint64_t ReadPointer(size_t offset) const { return ReadUnsigned(offset, ptr_size_); }
    /// @brief Reads a string through its first NUL or the requested limit.
    /// @param offset Absolute byte position.
    /// @param max Maximum byte count to read.
    /// @return Owned string, empty outside the file.
    std::string ReadString(size_t offset, size_t max) const;

private:
    /// @brief Grants typed views access to this wrapper's native file.
    friend class View;
    friend View ViewAt(const File &, uint64_t, size_t, std::string_view);
    friend View ViewOfBlock(const File &, size_t);

    /// @brief Adopts a parsed native file and publishes its compatibility metadata.
    /// @param native Owned, successfully parsed file.
    void Adopt(datamunge_cad_BlendFile *native);

    std::shared_ptr<const datamunge_cad_BlendFile> native_; ///< Shared immutable parse.
    int version_ = 0;              ///< Blender version.
    int format_ = 0;               ///< Header format version.
    size_t ptr_size_ = 8;          ///< Pointer width.
    bool big_endian_ = false;      ///< Whether numeric fields are stored big-endian.
    std::string compression_;     ///< Container name.
    std::vector<Block> blocks_;    ///< Compatibility block directory.
    std::vector<Struct> structs_;  ///< Compatibility SDNA layouts.
};

/// @brief A borrowed typed location that supports named field reads.
class View {
public:
    /// @brief Constructs an empty view.
    View() = default;
    /// @brief Borrows a typed location in a parsed file.
    /// @param f Owning file.
    /// @param s Borrowed SDNA layout from that file.
    /// @param offset Absolute byte position.
    /// @param group Current owning block group.
    View(const File *f, const Struct *s, size_t offset, size_t group)
        : file_(f), struct_(s), offset_(offset), group_(group) {}

    /// @brief Returns whether the view has an owning file and layout.
    bool valid() const { return file_ != nullptr && struct_ != nullptr; }
    /// @brief Borrows the SDNA layout.
    const Struct *type() const { return struct_; }
    /// @brief Borrows the file.
    const File *file() const { return file_; }
    /// @brief Returns the absolute byte position.
    size_t offset() const { return offset_; }
    /// @brief Returns the group used for saved addresses in this view.
    size_t group() const { return group_; }
    /// @brief Tests whether the view declares an exact field.
    /// @param field Bare field name.
    /// @return True for an existing field.
    bool Has(std::string_view field) const;

    /// @brief Reads a numeric field as an integer.
    /// @param field Bare field name.
    /// @param def Fallback when the field or element cannot be read.
    /// @param index Array element index, zero by default.
    /// @return The number or the fallback.
    int64_t Int(std::string_view field, int64_t def = 0, size_t index = 0) const;
    /// @brief Reads a numeric field as a double.
    /// @param field Bare field name.
    /// @param def Fallback when the field or element cannot be read.
    /// @param index Array element index, zero by default.
    /// @return The number or the fallback.
    double Float(std::string_view field, double def = 0.0, size_t index = 0) const;
    /// @brief Reads a pointer element as a saved address.
    /// @param field Bare field name.
    /// @param index Array element index, zero by default.
    /// @return Saved address or zero.
    uint64_t Ptr(std::string_view field, size_t index = 0) const;
    /// @brief Reads a character array as a NUL-terminated string.
    /// @param field Bare field name.
    /// @return Owned string or an empty result.
    std::string Str(std::string_view field) const;
    /// @brief Views an embedded structure.
    /// @param field Bare field name.
    /// @return Borrowed typed location or an empty view.
    View Sub(std::string_view field) const;
    /// @brief Follows a pointer with SDNA type resolution.
    /// @param field Bare field name.
    /// @param index Array element index, zero by default.
    /// @return Borrowed typed location or an empty view.
    View Deref(std::string_view field, size_t index = 0) const;
    /// @brief Visits an array element of this same layout.
    /// @param n Number of elements past the current location.
    /// @return Borrowed typed location or an empty view.
    View At(size_t n) const;

private:
    /// @brief Converts to a borrowed native field-read view.
    /// @return Native view of the same offset and block group.
    datamunge_cad_BlendView Native() const;

    const File *file_ = nullptr;      ///< Borrowed C++ file wrapper.
    const Struct *struct_ = nullptr;  ///< Borrowed compatibility type metadata.
    size_t offset_ = 0;              ///< Absolute byte offset.
    size_t group_ = 0;               ///< Group for saved-address lookup.
};

/// @brief Resolves a saved address and returns a typed view.
/// @param f Owning file.
/// @param ptr Saved address.
/// @param group Block group used for lookup.
/// @param type Optional type name. Empty selects the block's SDNA type.
/// @return Borrowed typed location or an empty view.
View ViewAt(const File &f, uint64_t ptr, size_t group, std::string_view type = {});

/// @brief Views the first element in a block using its SDNA type.
/// @param f Owning file.
/// @param index Block index in file order.
/// @return Borrowed typed location or an empty view.
View ViewOfBlock(const File &f, size_t index);

} // namespace datamunge::cad::detail::blend
