// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file blend_scene.hpp
/// @brief C++ value types for native Blender scene extraction.
#pragma once

// Extracts renderable geometry from a .blend file (see blend_file.h for
// the container/SDNA layer): every mesh object, with its world transform
// baked into the vertices, split into one part per material slot, plus a
// simple material (base colour, roughness, metallic, base-colour image).
//
// Output conventions match what Blender's own glTF exporter produced for
// the old `blender --background` import path: Y-up (Blender's Z-up is
// converted as (x, y, z) -> (x, z, -y)), triangles only, V flipped
// (v' = 1 - v), smooth or flat normals per face as Blender shades them.
//
// Mesh formats understood:
//   * Blender 5.x: Mesh.attribute_storage (AttributeStorage) attributes
//     "position", ".corner_vert", float2 corner UVs, "material_index",
//     "sharp_face", plus Mesh.poly_offset_indices (face offsets).
//   * Blender 3.x/4.x: the same attributes as CustomData layers
//     (vdata/pdata/ldata), and the transitional MVert/MPoly/MLoop/MLoopUV
//     layers of 2.63-3.4.
//   * Blender 2.4x-2.62: tessellated MFace/MTFace.
//
// Not evaluated: modifiers (subdivision, mirror, array, ...), shape
// keys, constraints, drivers and animation, armature deformation,
// collection instances, custom split normals, and node trees beyond
// reading the Principled/Diffuse BSDF input defaults and a directly linked
// Image Texture node.

#include <string>
#include <vector>

/// @brief Scene values and loaders used by the CAD Blender importer.
namespace datamunge::cad::detail::blend {

/// @brief Saved surface properties and an optional base-color image.
struct SceneMaterial {
    std::string name;                    ///< Material display name.
    float color[4] = {0.8f, 0.8f, 0.8f, 1.0f}; ///< Base color, in RGBA order.
    float roughness = 0.5f;              ///< Surface roughness.
    float metallic = 0.0f;               ///< Metallic factor.
    std::string image_name;              ///< Display name of the base-color image.
    std::string image_path;              ///< File path with Blender-relative paths resolved.
    std::vector<unsigned char> image_packed; ///< Packed image bytes, when present.
};

/// @brief Triangles sharing an object and material slot, with world transforms applied.
struct ScenePart {
    std::string name;                   ///< Object name with a suffix when split by material.
    std::vector<float> positions;       ///< Three world-space Y-up coordinates per vertex.
    std::vector<float> normals;         ///< Three world-space Y-up normal components per vertex.
    std::vector<float> texcoords;       ///< Two coordinates per vertex, or empty.
    std::vector<unsigned int> indices;  ///< Three indices per triangle.
    int material = -1;                 ///< Index in Scene::materials, or -1.
};

/// @brief Meshes, materials, and distinct warnings in file discovery order.
struct Scene {
    int version = 0;                    ///< Blender version recorded in the file header.
    std::string compression;            ///< Empty string, "gzip", or "zstd".
    std::vector<ScenePart> parts;       ///< Emitted mesh parts.
    std::vector<SceneMaterial> materials; ///< Referenced materials.
    std::vector<std::string> warnings;  ///< Geometry skipped or approximated during extraction.
};

/// @brief Reads a Blender file and appends its scene data.
/// @param path Input filename. Relative image paths resolve against its directory.
/// @param out Receives file metadata and any extracted parts, materials, and warnings.
/// @param error Optional destination for a diagnostic on failure.
/// @return True on success, or false for a parse error, missing Object/Mesh types, or an empty result.
/// @throws std::bad_alloc If allocation fails.
/// @throws std::length_error If an imported channel or material index is too large.
bool ReadScene(const std::string &path, Scene *out, std::string *error);

/// @brief Reads Blender bytes already in memory and appends their scene data.
/// @param bytes Blender container bytes, optionally compressed.
/// @param base_dir Directory to use for Blender-relative textures. Empty means ".".
/// @param out Receives file metadata and any extracted parts, materials, and warnings.
/// @param error Optional destination for a diagnostic on failure.
/// @return True on success, or false for a parse error, missing Object/Mesh types, or an empty result.
/// @throws std::bad_alloc If allocation fails.
/// @throws std::length_error If an imported channel or material index is too large.
bool ReadSceneFromBytes(std::string bytes, const std::string &base_dir, Scene *out, std::string *error);

}  // namespace datamunge::cad::detail::blend
