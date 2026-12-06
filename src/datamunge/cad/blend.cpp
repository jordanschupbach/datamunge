// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file blend.cpp
/// @brief C++ scene and process-argument adapters for the native Blender importer.
#include <datamunge/cad/blend.hpp>

#include <climits>
#include <cstdio>
#include <datamunge/base/bridge.hpp>
#include <datamunge/cad/blend.h>
#include <datamunge/cad/scene.hpp>

namespace datamunge::cad {

/// @brief Reports a native failure through the existing optional error destination.
static bool imported(datamunge_status status, std::string *error, datamunge_text diagnostic = {}) {
    if (status == DATAMUNGE_OK) return true;
    if (status == DATAMUNGE_NO_MEMORY || status == DATAMUNGE_LENGTH_ERROR) base::check(status);
    if (error) {
        if (diagnostic.size) error->assign(diagnostic.data, diagnostic.size);
        else *error = datamunge_last_error();
    }
    return false;
}

bool IsBlendPath(const std::string &path) { return datamunge_cad_is_blend_path(base::text(path)) != 0; }

void SetBlendImporter(BlendImporter mode) {
    datamunge_cad_set_blend_importer(static_cast<datamunge_cad_BlendImporter>(mode));
}

BlendImporter GetBlendImporter() {
    return static_cast<BlendImporter>(datamunge_cad_get_blend_importer());
}

bool ParseBlendImporter(const std::string &name, BlendImporter *out) {
    datamunge_cad_BlendImporter mode;
    if (!out || !datamunge_cad_parse_blend_importer(base::text(name), &mode)) return false;
    *out = static_cast<BlendImporter>(mode);
    return true;
}

const char *BlendImporterName(BlendImporter mode) {
    return datamunge_cad_blend_importer_name(static_cast<datamunge_cad_BlendImporter>(mode));
}

bool LoadBlendFile(const std::string &blend_path, Scene *out, std::string *error, std::vector<std::string> *warnings) {
    datamunge_cad_BlendImport *native = nullptr;
    const auto status = datamunge_cad_blend_import_load(blend_path.c_str(), &native);
    if (!imported(status, error)) return false;
    base::Handle<datamunge_cad_BlendImport, datamunge_cad_blend_import_free> owner(native);

    const auto texture_base = out->textures.size();
    const auto texture_count = datamunge_cad_blend_import_texture_count(native);
    const auto mesh_count = datamunge_cad_blend_import_mesh_count(native);
    const auto index_limit = static_cast<size_t>(INT_MAX) + 1;
    if (texture_base > index_limit || texture_count > index_limit - texture_base ||
        out->meshes.size() > index_limit || mesh_count > index_limit - out->meshes.size()) {
        throw std::length_error("too many Blender scene meshes or textures");
    }
    if (warnings) {
        warnings->clear();
        const auto warning_count = datamunge_cad_blend_import_warning_count(native);
        warnings->reserve(warning_count);
        for (size_t i = 0; i < warning_count; ++i) {
            warnings->emplace_back(datamunge_cad_blend_import_warning(native, i));
        }
    }
    for (size_t i = 0; i < texture_count; ++i) {
        const auto source = datamunge_cad_blend_import_texture(native, i);
        TextureData texture;
        texture.name = source.name;
        texture.width = source.width;
        texture.height = source.height;
        const auto size = static_cast<size_t>(source.width) * static_cast<size_t>(source.height) * 4;
        texture.pixels.assign(source.pixels, source.pixels + size);
        out->textures.push_back(std::move(texture));
    }
    for (size_t i = 0; i < mesh_count; ++i) {
        const auto source = datamunge_cad_blend_import_mesh(native, i);
        MeshData mesh;
        mesh.name = source.name;
        mesh.positions.assign(source.positions, source.positions + 3 * source.vertex_count);
        mesh.normals.assign(source.normals, source.normals + 3 * source.vertex_count);
        if (source.texcoords) mesh.texcoords.assign(source.texcoords, source.texcoords + 2 * source.vertex_count);
        mesh.indices.assign(source.indices, source.indices + source.index_count);

        Object3D object;
        object.name = source.name;
        object.mesh_index = static_cast<int>(out->meshes.size());
        object.kind = PrimitiveKind::Imported;
        object.color = RgbaColorF{source.color[0], source.color[1], source.color[2], source.color[3]};
        object.roughness = source.roughness;
        object.metallic = source.metallic;
        if (source.texture_index >= 0) {
            object.texture_index = static_cast<int>(texture_base + static_cast<size_t>(source.texture_index));
        }
        out->meshes.push_back(std::move(mesh));
        out->AddObject(std::move(object));
    }
    out->source_path = blend_path;
    return true;
}

bool BlenderAvailable() { return datamunge_cad_blender_available() != 0; }

bool PrepareBlendConversionJob(const std::string &blend_path, std::vector<std::string> *out_argv,
                                std::string *out_script_path, std::string *out_glb_path, std::string *error) {
    datamunge_cad_BlendConversion *native = nullptr;
    const auto status = datamunge_cad_blend_prepare_conversion(blend_path.c_str(), &native);
    if (!imported(status, error)) return false;
    base::Handle<datamunge_cad_BlendConversion, datamunge_cad_blend_conversion_free> owner(native);
    const auto *script = datamunge_cad_blend_conversion_script(native);
    const auto *glb = datamunge_cad_blend_conversion_glb(native);
    try {
        std::string script_path(script), glb_path(glb);
        std::vector<std::string> args;
        for (auto arg = datamunge_cad_blend_conversion_argv(native); *arg; ++arg) args.emplace_back(*arg);
        args[5] = blend_path;
        *out_argv = std::move(args);
        *out_script_path = std::move(script_path);
        *out_glb_path = std::move(glb_path);
    } catch (...) {
        std::remove(script);
        std::remove(glb);
        throw;
    }
    return true;
}

bool FinishBlendConversionJob(const std::string &script_path, const std::string &glb_path, int exit_code,
                               const std::string &child_output, std::string *error) {
    datamunge_text_buffer diagnostic{};
    const auto status = datamunge_cad_blend_finish_conversion(script_path.c_str(), glb_path.c_str(),
        exit_code, base::text(child_output), error ? &diagnostic : nullptr);
    base::CBuffer<char> owner(diagnostic.data);
    return imported(status, error, {diagnostic.data, diagnostic.size});
}

bool ConvertBlendToGltf(const std::string &blend_path, std::string *out_glb_path, std::string *error) {
    datamunge_text_buffer diagnostic{};
    char *path = nullptr;
    const auto status = datamunge_cad_blend_convert(blend_path.c_str(), &path, error ? &diagnostic : nullptr);
    base::CBuffer<char> owner(diagnostic.data), glb(path);
    if (!imported(status, error, {diagnostic.data, diagnostic.size})) return false;
    try {
        *out_glb_path = glb.get();
    } catch (...) {
        std::remove(glb.get());
        throw;
    }
    return true;
}

} // namespace datamunge::cad
