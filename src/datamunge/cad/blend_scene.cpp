// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file blend_scene.cpp
/// @brief C++ scene value adapters for the native Blender extractor.
#include "detail/blend_scene.hpp"

#include <algorithm>
#include <climits>
#include <datamunge/base/bridge.hpp>

#include "detail/blend_scene.h"

namespace datamunge::cad::detail::blend {

/// @brief Copies a borrowed native string, which may have a null pointer when empty.
static std::string copy_text(datamunge_text text) {
    return text.size ? std::string(text.data, text.size) : std::string();
}

/// @brief Copies one native material, including any packed image, into the legacy scene.
static SceneMaterial copy_material(const datamunge_cad_BlendMaterial &material) {
    SceneMaterial out;
    out.name = copy_text(material.name);
    std::copy_n(material.color, 4, out.color);
    out.roughness = material.roughness;
    out.metallic = material.metallic;
    out.image_name = copy_text(material.image_name);
    if (material.image_path) out.image_path = material.image_path;
    if (material.image_packed.size) {
        const auto *bytes = reinterpret_cast<const unsigned char *>(material.image_packed.data);
        out.image_packed.assign(bytes, bytes + material.image_packed.size);
    }
    return out;
}

/// @brief Copies one native mesh and rebases its material when appending to a scene.
static ScenePart copy_part(const datamunge_cad_BlendPart &part, size_t material_base) {
    ScenePart out;
    out.name = part.name;
    out.positions.assign(part.positions, part.positions + 3 * part.vertex_count);
    out.normals.assign(part.normals, part.normals + 3 * part.vertex_count);
    if (part.texcoords) out.texcoords.assign(part.texcoords, part.texcoords + 2 * part.vertex_count);
    out.indices.assign(part.indices, part.indices + part.index_count);
    if (part.material >= 0) {
        const auto index = static_cast<size_t>(part.material);
        if (material_base > static_cast<size_t>(INT_MAX) - index) {
            throw std::length_error("too many Blender materials");
        }
        out.material = static_cast<int>(material_base + index);
    }
    return out;
}

/// @brief Releases the native result after appending its values and preserves legacy diagnostics.
static bool append_result(datamunge_status status, datamunge_cad_BlendScene *native, Scene *out, std::string *error) {
    base::Handle<datamunge_cad_BlendScene, datamunge_cad_blend_scene_free> owner(native);
    if (status != DATAMUNGE_OK) {
        if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR) base::check(status);
        if (error) *error = datamunge_last_error();
        return false;
    }
    const auto data = datamunge_cad_blend_scene_data(owner.get());
    out->version = data.version;
    out->compression = data.compression;
    if (data.missing_types) {
        if (error) *error = ".blend file has no Object/Mesh types in its SDNA";
        return false;
    }
    const auto material_base = out->materials.size();
    for (size_t i = 0; i < data.material_count; ++i) out->materials.push_back(copy_material(data.materials[i]));
    for (size_t i = 0; i < data.part_count; ++i) out->parts.push_back(copy_part(data.parts[i], material_base));
    for (size_t i = 0; i < data.warning_count; ++i) {
        const auto *warning = data.warnings[i];
        if (std::find(out->warnings.begin(), out->warnings.end(), warning) == out->warnings.end()) {
            out->warnings.emplace_back(warning);
        }
    }
    if (out->parts.empty()) {
        if (error) {
            *error = "no mesh geometry found in .blend file";
            if (!out->warnings.empty()) *error += " (" + out->warnings.front() + ")";
        }
        return false;
    }
    return true;
}

bool ReadSceneFromBytes(std::string bytes, const std::string &base_dir, Scene *out, std::string *error) {
    datamunge_cad_BlendScene *native = nullptr;
    const auto status = datamunge_cad_blend_scene_parse(base::text(bytes), base::text(base_dir), &native);
    return append_result(status, native, out, error);
}

bool ReadScene(const std::string &path, Scene *out, std::string *error) {
    datamunge_cad_BlendScene *native = nullptr;
    const auto status = datamunge_cad_blend_scene_load(path.c_str(), &native);
    return append_result(status, native, out, error);
}

}  // namespace datamunge::cad::detail::blend
