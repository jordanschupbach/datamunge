/// @file model_cpu.hpp
/// @brief C++ ownership adapters for CAD CPU mesh and image operations.
#pragma once

// CPU ownership adapter for mep's importers and primitive builders. Texture
// pixels stay in shared values; no context, GPU upload, or global cache exists.
#include <vector>

#include "types.hpp"

namespace datamunge::cad::detail::gfx {
/// @brief Loads an OBJ model into owned CPU renderer arrays.
Model                      LoadObjModel(const char* path);
/// @brief Loads a glTF or GLB model into owned CPU renderer arrays.
Model                      LoadGltfModel(const char* path);
/// @brief Loads an IQM model into owned CPU renderer arrays.
Model                      LoadIqmModel(const char* path);
/// @brief Loads a VOX model into owned CPU renderer arrays.
Model                      LoadVoxModel(const char* path);
/// @brief Loads an M3D model into owned CPU renderer arrays.
Model                      LoadM3dModel(const char* path);
/// @brief Dispatches to a CPU importer by the final filename extension.
Model                      LoadModel(const char* path);
/// @brief Releases a CPU model and each mesh and material owned by it.
void                       UnloadModel(Model model);
/// @brief Releases the renderer arrays owned by a CPU mesh.
void                       UnloadMesh(Mesh mesh);
/// @brief Accepts a CPU mesh whose owned arrays already contain the complete mesh.
inline void                UploadMesh(Mesh*, bool) {} // CPU arrays already own the complete mesh.
/// @brief Creates an owned material map array with native defaults.
Material                   LoadMaterialDefault();
/// @brief Builds the CPU mesh for a box.
Mesh                       GenMeshCube(float width, float height, float length);
/// @brief Builds the CPU mesh for a sphere.
Mesh                       GenMeshSphere(float radius, int rings, int slices);
/// @brief Builds the CPU mesh for a cylinder.
Mesh                       GenMeshCylinder(float radius, float height, int slices);
/// @brief Builds the CPU mesh for a cone.
Mesh                       GenMeshCone(float radius, float height, int slices);
/// @brief Builds the CPU mesh for a plane.
Mesh                       GenMeshPlane(float width, float length, int res_x, int res_z);
/// @brief Builds the CPU mesh for a torus.
Mesh                       GenMeshTorus(float radius, float size, int rad_seg, int sides);
/// @brief Decodes a file into an owned RGBA8 CPU image.
Image                      LoadImage(const char* path);
/// @brief Creates an owned RGBA8 CPU image filled with a color.
Image                      GenImageColor(int width, int height, Color color);
/// @brief Releases the malloc-owned pixels in a CPU image.
void                       UnloadImage(Image image);
/// @brief Validates that both image formats are RGBA8.
void                       ImageFormat(Image* image, int format);
/// @brief Copies RGBA8 pixels into shared CPU texture storage.
Texture2D                  LoadTextureFromImage(Image image);
/// @brief Copies shared CPU texture pixels into an owned image.
/// @throws std::invalid_argument If the pixel array exceeds the image dimensions.
Image                      LoadImageFromTexture(Texture2D texture);
/// @brief Returns an encoded JPEG for ".jpg" or ".jpeg" and PNG otherwise.
std::vector<unsigned char> ExportImageToMemory(Image image, const char* extension);
/// @brief Writes an encoded JPEG for a ".jpg" filename and PNG otherwise.
bool                       ExportImage(Image image, const char* path);
} // namespace datamunge::cad::detail::gfx
