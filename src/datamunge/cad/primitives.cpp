// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file primitives.cpp
/// @brief Adapts native CAD primitive generation to renderer-owned mesh arrays.
#include "detail/primitives.h"

#include <datamunge/base/bridge.hpp>
#include <memory>

#include "detail/model_cpu.hpp"

namespace datamunge::cad::detail::gfx {
/// @brief Ownership adapter shared by the primitive builders.
namespace {

/// @brief Generates a C primitive directly into arrays owned by the CPU renderer.
/// @tparam Generator C generator type.
/// @tparam Args Generator's shape parameter types.
/// @param generate Native C generator with the shared sizing and fill contract.
/// @param args Shape parameters.
/// @return Mesh owning its arrays. Release using UnloadMesh().
template <class Generator, class... Args>
Mesh primitive(Generator generate, Args... args) {
  datamunge_cad_PrimitiveCounts counts{};
  base::check(generate(args..., nullptr, &counts));
  auto positions = std::make_unique_for_overwrite<float[]>(counts.vertices * 3);
  auto normals = std::make_unique_for_overwrite<float[]>(counts.vertices * 3);
  auto uv = std::make_unique_for_overwrite<float[]>(counts.vertices * 2);
  auto indices = std::make_unique_for_overwrite<unsigned int[]>(counts.triangles * 3);
  const datamunge_cad_PrimitiveBuffers buffers{positions.get(), normals.get(), uv.get(), indices.get(), counts};
  base::check(generate(args..., &buffers, &counts));

  Mesh mesh{};
  mesh.vertexCount = static_cast<int>(counts.vertices);
  mesh.triangleCount = static_cast<int>(counts.triangles);
  mesh.vertices = positions.release();
  mesh.normals = normals.release();
  mesh.texcoords = uv.release();
  mesh.indices = indices.release();
  return mesh;
}

} // namespace

/// @brief Generates an indexed box centered at the origin.
/// @param width X-axis extent.
/// @param height Y-axis extent.
/// @param length Z-axis extent.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshCube(float width, float height, float length) {
  return primitive(datamunge_cad_primitive_cube, width, height, length);
}

/// @brief Generates an indexed sphere centered at the origin.
/// @param radius Sphere radius.
/// @param rings Latitude segments, clamped to at least two.
/// @param slices Longitude segments, clamped to at least three.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshSphere(float radius, int rings, int slices) {
  return primitive(datamunge_cad_primitive_sphere, radius, rings, slices);
}

/// @brief Generates an indexed cylinder with separate side and cap vertices.
/// @param radius Cylinder radius.
/// @param height Distance from the base to the top cap.
/// @param slices Circular segments, clamped to at least three.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshCylinder(float radius, float height, int slices) {
  return primitive(datamunge_cad_primitive_cylinder, radius, height, slices);
}

/// @brief Generates an indexed cone with one flat normal per side triangle.
/// @param radius Base radius.
/// @param height Distance from base to apex.
/// @param slices Circular segments, clamped to at least three.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshCone(float radius, float height, int slices) {
  return primitive(datamunge_cad_primitive_cone, radius, height, slices);
}

/// @brief Generates an indexed XZ plane centered at the origin.
/// @param width X-axis extent.
/// @param length Z-axis extent.
/// @param res_x X-axis segments, clamped to at least one.
/// @param res_z Z-axis segments, clamped to at least one.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshPlane(float width, float length, int res_x, int res_z) {
  return primitive(datamunge_cad_primitive_plane, width, length, res_x, res_z);
}

/// @brief Generates an indexed XZ torus with seam-duplicated vertices.
/// @param radius Distance from the center to the tube axis.
/// @param size Tube radius.
/// @param rad_seg Outer-circle segment count, clamped to at least three.
/// @param sides Tube segment count, clamped to at least three.
/// @return Mesh owning its arrays. Release using UnloadMesh().
Mesh GenMeshTorus(float radius, float size, int rad_seg, int sides) {
  return primitive(datamunge_cad_primitive_torus, radius, size, rad_seg, sides);
}

} // namespace datamunge::cad::detail::gfx
