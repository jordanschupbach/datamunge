// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file blend_file.cpp
/// @brief C++ metadata and view adapters for the native Blender reader.
#include "detail/blend_file.hpp"

#include <datamunge/base/bridge.hpp>
#include <cstring>
#include <utility>

namespace datamunge::cad::detail::blend {

/// @brief Copies a borrowed native text view into a C++ string.
/// @param text Borrowed bytes, optionally empty.
/// @return An owned copy.
static std::string copy_text(datamunge_text text) {
    return text.size ? std::string(text.data, text.size) : std::string();
}

/// @brief Borrows the bytes of a C++ string view.
/// @param text View that stays alive during the C call.
/// @return Native borrowed span.
static datamunge_text borrow(std::string_view text) { return datamunge_text_n(text.data(), text.size()); }

/// @brief Converts a native result to its C++ view without copying file data.
/// @param file Compatibility wrapper for the native file.
/// @param view Borrowed typed location.
/// @return C++ location or an empty view.
static View wrap_view(const File &file, datamunge_cad_BlendView view) {
    if (!view.file || view.type >= file.structs().size()) return {};
    return View(&file, &file.structs()[view.type], view.offset, view.group);
}

/// @brief Reports a legacy parse failure, propagating allocation failures as exceptions.
/// @param status Status from the native parser.
/// @param error Optional destination for its diagnostic.
/// @return True on success.
static bool parsed(datamunge_status status, std::string *error) {
    if (status == DATAMUNGE_OK) return true;
    if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR) base::check(status);
    if (error) *error = datamunge_last_error();
    return false;
}

const Field *Struct::Find(std::string_view field) const {
    auto it = index.find(std::string(field));
    return it == index.end() ? nullptr : &fields[it->second];
}

bool Block::Is(const char *c) const {
    const size_t n = std::strlen(c);
    for (size_t i = 0; i < 4; ++i) {
        if (code[i] != (i < n ? c[i] : '\0')) return false;
    }
    return true;
}

void File::Adopt(datamunge_cad_BlendFile *native) {
    File replacement;
    replacement.native_ = std::shared_ptr<datamunge_cad_BlendFile>(native, datamunge_cad_blend_free);
    const auto info = datamunge_cad_blend_info(native);
    replacement.version_ = info.version;
    replacement.format_ = info.format_version;
    replacement.ptr_size_ = info.pointer_size;
    replacement.big_endian_ = info.big_endian != 0;
    replacement.compression_ = info.compression;

    const auto *blocks = datamunge_cad_blend_blocks(native);
    replacement.blocks_.resize(info.block_count);
    for (size_t i = 0; i < info.block_count; ++i) {
        auto &to = replacement.blocks_[i];
        const auto &from = blocks[i];
        std::memcpy(to.code, from.code, sizeof(to.code));
        to.sdna = from.sdna;
        to.old = from.old;
        to.offset = from.offset;
        to.len = from.len;
        to.nr = from.nr;
        to.group = from.group;
    }

    const auto *structs = datamunge_cad_blend_structs(native);
    replacement.structs_.resize(info.struct_count);
    for (size_t i = 0; i < info.struct_count; ++i) {
        auto &to = replacement.structs_[i];
        const auto &from = structs[i];
        to.name = copy_text(from.name);
        to.size = from.size;
        to.is_id = from.is_id != 0;
        to.native_index = i;
        to.fields.reserve(from.field_count);
        to.index.reserve(from.field_count);
        for (size_t j = 0; j < from.field_count; ++j) {
            const auto &field = from.fields[j];
            to.fields.push_back({copy_text(field.type), copy_text(field.name), copy_text(field.decl),
                                 field.offset, field.size, field.elem_size, field.count,
                                 field.pointer_depth, field.is_float != 0, field.struct_index});
            to.index.emplace(to.fields.back().name, j);
        }
    }
    *this = std::move(replacement);
}

bool File::Load(const std::string &path, std::string *error) {
    datamunge_cad_BlendFile *native = nullptr;
    if (!parsed(datamunge_cad_blend_load(path.c_str(), &native), error)) return false;
    Adopt(native);
    return true;
}

bool File::Parse(std::string bytes, std::string *error) {
    datamunge_cad_BlendFile *native = nullptr;
    if (!parsed(datamunge_cad_blend_parse(borrow(bytes), &native), error)) return false;
    Adopt(native);
    return true;
}

const unsigned char *File::data() const {
    const auto bytes = datamunge_cad_blend_bytes(native_.get());
    return reinterpret_cast<const unsigned char *>(bytes.data ? bytes.data : "");
}

size_t File::size() const { return datamunge_cad_blend_bytes(native_.get()).size; }

const Struct *File::FindStruct(std::string_view name) const {
    const size_t index = datamunge_cad_blend_find_struct(native_.get(), borrow(name));
    return index < structs_.size() ? &structs_[index] : nullptr;
}

const Struct *File::StructOf(const Block &b) const { return b.sdna < structs_.size() ? &structs_[b.sdna] : nullptr; }

const Block *File::BlockFor(uint64_t ptr, size_t group, size_t *inner, bool want_id) const {
    const size_t index = datamunge_cad_blend_block_for(native_.get(), ptr, group, inner, want_id);
    return index < blocks_.size() ? &blocks_[index] : nullptr;
}

uint64_t File::ReadUnsigned(size_t offset, size_t bytes) const {
    return datamunge_cad_blend_unsigned(native_.get(), offset, bytes);
}

int64_t File::ReadSigned(size_t offset, size_t bytes) const {
    return datamunge_cad_blend_signed(native_.get(), offset, bytes);
}

float File::ReadFloat(size_t offset) const { return datamunge_cad_blend_float(native_.get(), offset); }
double File::ReadDouble(size_t offset) const { return datamunge_cad_blend_double(native_.get(), offset); }

std::string File::ReadString(size_t offset, size_t max) const {
    return copy_text(datamunge_cad_blend_string(native_.get(), offset, max));
}

datamunge_cad_BlendView View::Native() const {
    if (!valid()) return {};
    return {file_->native_.get(), struct_->native_index, offset_, group_};
}

bool View::Has(std::string_view field) const {
    return datamunge_cad_blend_view_has(Native(), borrow(field)) != 0;
}

int64_t View::Int(std::string_view field, int64_t def, size_t index) const {
    return datamunge_cad_blend_view_int(Native(), borrow(field), def, index);
}

double View::Float(std::string_view field, double def, size_t index) const {
    return datamunge_cad_blend_view_real(Native(), borrow(field), def, index);
}

uint64_t View::Ptr(std::string_view field, size_t index) const {
    return datamunge_cad_blend_view_pointer(Native(), borrow(field), index);
}

std::string View::Str(std::string_view field) const {
    return copy_text(datamunge_cad_blend_view_string(Native(), borrow(field)));
}

View View::Sub(std::string_view field) const {
    return file_ ? wrap_view(*file_, datamunge_cad_blend_view_sub(Native(), borrow(field))) : View();
}

View View::Deref(std::string_view field, size_t index) const {
    return file_ ? wrap_view(*file_, datamunge_cad_blend_view_deref(Native(), borrow(field), index)) : View();
}

View View::At(size_t n) const {
    return file_ ? wrap_view(*file_, datamunge_cad_blend_view_array(Native(), n)) : View();
}

View ViewAt(const File &f, uint64_t ptr, size_t group, std::string_view type) {
    return wrap_view(f, datamunge_cad_blend_view_at(f.native_.get(), ptr, group, borrow(type)));
}

View ViewOfBlock(const File &f, size_t index) {
    return wrap_view(f, datamunge_cad_blend_view_block(f.native_.get(), index));
}

} // namespace datamunge::cad::detail::blend
