/// @file model_cpu.cpp
/// @brief C++ ownership adapters for the native CAD CPU operations.
#include "detail/model_cpu.hpp"

#include <cstdlib>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>

#include "detail/model_cpu.h"
#include "detail/vecmath.hpp"

namespace datamunge::cad::detail::gfx {

Model LoadModel(const char* path) {
  switch (datamunge_cad_cpu_model_format(datamunge_text_of(path))) {
    case DATAMUNGE_CAD_CPU_MODEL_OBJ: return LoadObjModel(path);
    case DATAMUNGE_CAD_CPU_MODEL_GLTF: return LoadGltfModel(path);
    case DATAMUNGE_CAD_CPU_MODEL_IQM: return LoadIqmModel(path);
    case DATAMUNGE_CAD_CPU_MODEL_VOX: return LoadVoxModel(path);
    case DATAMUNGE_CAD_CPU_MODEL_M3D: return LoadM3dModel(path);
    default: return {};
  }
}

void UnloadMesh(Mesh m) {
  delete[] m.vertices;
  delete[] m.normals;
  delete[] m.texcoords;
  delete[] m.colors;
  delete[] m.indices;
  delete[] m.animVertices;
  delete[] m.animNormals;
  delete[] m.boneIds;
  delete[] m.boneWeights;
  delete[] m.boneMatrices;
  delete[] m.vboId;
}
void UnloadModel(Model m) {
  for (int i = 0; i < m.meshCount; ++i)
    UnloadMesh(m.meshes[i]);
  for (int i = 0; i < m.materialCount; ++i)
    delete[] m.materials[i].maps;
  delete[] m.meshes;
  delete[] m.materials;
  delete[] m.meshMaterial;
}

Material LoadMaterialDefault() {
  const auto defaults = datamunge_cad_cpu_material_defaults();
  Material material;
  material.maps = new MaterialMap[kMaxMaterialMaps]();
  material.maps[kMaterialMapAlbedo].color = vecmath_bridge::from_c(defaults.albedo);
  material.maps[kMaterialMapRoughness].value = defaults.roughness;
  return material;
}

/// @brief Adapts legacy RGBA8 image fields to the native view.
static datamunge_cad_CpuImage native_image(Image image) {
  return {static_cast<unsigned char*>(image.data), image.width, image.height};
}

/// @brief Transfers a malloc-owned native image to the legacy image fields.
static Image wrap_image(datamunge_cad_CpuImage image) {
  return {image.pixels, image.width, image.height, 1, kPixelFormatR8G8B8A8};
}

Image LoadImage(const char* path) {
  datamunge_cad_CpuImage image{};
  const auto status = datamunge_cad_cpu_image_load(path, std::malloc, &image);
  if (status == DATAMUNGE_LENGTH_ERROR) base::check(status);
  return wrap_image(image);
}

Image GenImageColor(int width, int height, Color color) {
  datamunge_cad_CpuImage image{};
  const auto status =
      datamunge_cad_cpu_image_color(width, height, vecmath_bridge::to_c(color), std::malloc, &image);
  if (status == DATAMUNGE_INVALID_ARGUMENT) return {};
  base::check(status);
  return wrap_image(image);
}

void UnloadImage(Image image) { std::free(image.data); }

void ImageFormat(Image* image, int format) {
  if (!image || image->format != kPixelFormatR8G8B8A8 || format != kPixelFormatR8G8B8A8)
    throw std::invalid_argument("CAD CPU adapter requires RGBA8 images");
}

Texture2D LoadTextureFromImage(Image image) {
  if (!image.data) return {};
  size_t bytes = 0;
  const auto status = datamunge_cad_cpu_image_size(image.width, image.height, &bytes);
  if (status == DATAMUNGE_INVALID_ARGUMENT) return {};
  base::check(status);
  const auto* pixels = static_cast<const unsigned char*>(image.data);
  Texture2D texture;
  texture.pixels = std::make_shared<std::vector<unsigned char>>(pixels, pixels + bytes);
  texture.id = 1;
  texture.width = image.width;
  texture.height = image.height;
  texture.format = kPixelFormatR8G8B8A8;
  return texture;
}

Image LoadImageFromTexture(Texture2D texture) {
  if (!texture.pixels || texture.width <= 0 || texture.height <= 0) return {};
  const auto* pixels = reinterpret_cast<const char*>(texture.pixels->data());
  datamunge_cad_CpuImage image{};
  base::check(datamunge_cad_cpu_image_copy(texture.width, texture.height,
      datamunge_text_n(pixels, texture.pixels->size()), std::malloc, &image));
  return wrap_image(image);
}

std::vector<unsigned char> ExportImageToMemory(Image image, const char* extension) {
  datamunge_cad_CpuImageBytes encoded{};
  const auto status = datamunge_cad_cpu_image_encode(native_image(image), datamunge_text_of(extension), &encoded);
  const base::CBuffer<unsigned char> owner(encoded.data);
  if (status == DATAMUNGE_INVALID_ARGUMENT) return {};
  base::check(status);
  return {encoded.data, encoded.data + encoded.size};
}

bool ExportImage(Image image, const char* path) {
  const auto status = datamunge_cad_cpu_image_export(native_image(image), path);
  if (status == DATAMUNGE_INVALID_ARGUMENT || status == DATAMUNGE_IO_ERROR) return false;
  base::check(status);
  return true;
}

} // namespace datamunge::cad::detail::gfx
