/** @file model_iqm.c
 *  @brief Validates and extracts static meshes from Inter-Quake Model files.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/model_iqm.h"

#include <datamunge/base/alloc.h>
#include <limits.h>

#include "../base/platform/file.h"
#include "detail/model_read_util.h"

/** @brief Static IQM v2 field sizes and the supported vertex storage type. */
enum iqm_constants {
  IQM_HEADER_SIZE = 124, /**< Size of the IQM v2 header. */
  IQM_MESH_SIZE   = 24,  /**< Size of a mesh table entry. */
  IQM_ARRAY_SIZE  = 20,  /**< Size of a vertex array descriptor. */
  IQM_TRI_SIZE    = 12,  /**< Size of an indexed triangle. */
  IQM_FLOAT       = 7,   /**< IQM storage tag for binary32 values. */
};

/** @brief One selected IQM vertex attribute. */
typedef struct iqm_array {
  size_t   offset;  /**< First stored vertex. */
  uint32_t width;   /**< Number of fields per vertex. */
  uint32_t format;  /**< IQM storage tag. */
  int      present; /**< Whether the input describes the attribute. */
} iqm_array;

/** @brief Borrowed or owned input and its validated table offsets. */
struct datamunge_cad_IqmModel {
  const unsigned char* bytes;     /**< Validated bytes used by mesh extraction. */
  unsigned char*       owned;     /**< File bytes when loaded through the file API. */
  size_t               meshes;    /**< Offset of the first mesh. */
  size_t               triangles; /**< Offset of the first triangle. */
  uint32_t             count;     /**< Number of meshes. */
  iqm_array            position;  /**< Vertex positions. */
  iqm_array            uv;        /**< Optional texture coordinates. */
  iqm_array            normal;    /**< Optional normals. */
};

/** @brief Validated bounds for a single IQM mesh. */
typedef struct iqm_slice {
  uint32_t vertex;    /**< First vertex in the shared arrays. */
  uint32_t vertices;  /**< Vertex count. */
  uint32_t triangle;  /**< First triangle in the shared index table. */
  uint32_t triangles; /**< Triangle count. */
} iqm_slice;

/** @brief Reads a mesh slice from the verified table. */
static iqm_slice mesh_slice(const datamunge_cad_IqmModel* model, size_t index) {
  const unsigned char* entry = model->bytes + model->meshes + index * IQM_MESH_SIZE;
  return (iqm_slice){datamunge_cad_model_u32(entry + 8),
                     datamunge_cad_model_u32(entry + 12),
                     datamunge_cad_model_u32(entry + 16),
                     datamunge_cad_model_u32(entry + 20)};
}

/** @brief Determines whether an IQM attribute has the output's required float fields. */
static int has_float(iqm_array array, unsigned width) {
  return array.present && array.format == IQM_FLOAT && array.width >= width;
}

/** @brief Checks the storage range of one float attribute. */
static int valid_array(iqm_array array, size_t size, uint32_t vertices) {
  if (!array.present || array.format != IQM_FLOAT)
    return 1;
  if (array.offset > size || !array.width)
    return 0;
  return !vertices || array.width <= (size - array.offset) / 4 / vertices;
}

/** @brief Checks all vertex slices and mesh-local triangle references before copying any output. */
static datamunge_status
validate_meshes(const datamunge_cad_IqmModel* model, uint32_t vertices, uint32_t triangles) {
  for (size_t m = 0; m < model->count; ++m) {
    const iqm_slice mesh = mesh_slice(model, m);
    if (mesh.vertex > vertices || mesh.vertices > vertices - mesh.vertex ||
        mesh.triangle > triangles || mesh.triangles > triangles - mesh.triangle ||
        mesh.triangles > INT_MAX)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "invalid mesh range");
    const unsigned char* indices =
        model->bytes + model->triangles + (size_t)mesh.triangle * IQM_TRI_SIZE;
    for (size_t k = 0; k < (size_t)mesh.triangles * 3; ++k) {
      const uint32_t index = datamunge_cad_model_u32(indices + k * 4);
      if (index < mesh.vertex || index - mesh.vertex >= mesh.vertices)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "triangle index is outside its mesh");
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Initializes the model from a valid IQM header and verifies its geometry tables. */
static datamunge_status
parse_model(const unsigned char* data, size_t size, datamunge_cad_IqmModel* model) {
  if (size < IQM_HEADER_SIZE || memcmp(data, "INTERQUAKEMODEL\0", 16) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a valid IQM file");
  const uint32_t version = datamunge_cad_model_u32(data + 16);
  if (version != 2)
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR, "unsupported IQM version %lu (need 2)", (unsigned long)version);

  const uint32_t mesh_count  = datamunge_cad_model_u32(data + 36);
  const uint32_t meshes      = datamunge_cad_model_u32(data + 40);
  const uint32_t array_count = datamunge_cad_model_u32(data + 44);
  const uint32_t vertices    = datamunge_cad_model_u32(data + 48);
  const uint32_t arrays      = datamunge_cad_model_u32(data + 52);
  const uint32_t tri_count   = datamunge_cad_model_u32(data + 56);
  const uint32_t triangles   = datamunge_cad_model_u32(data + 60);
  if (vertices > INT_MAX || mesh_count > INT_MAX ||
      !datamunge_cad_model_range(size, meshes, mesh_count, IQM_MESH_SIZE) ||
      !datamunge_cad_model_range(size, arrays, array_count, IQM_ARRAY_SIZE) ||
      !datamunge_cad_model_range(size, triangles, tri_count, IQM_TRI_SIZE))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated or excessive header tables");
  if (!mesh_count || !tri_count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no meshes/triangles");

  for (size_t i = 0; i < array_count; ++i) {
    const unsigned char* entry      = data + arrays + i * IQM_ARRAY_SIZE;
    const iqm_array      descriptor = {
        datamunge_cad_model_u32(entry + 16),
        datamunge_cad_model_u32(entry + 12),
        datamunge_cad_model_u32(entry + 8),
        1};
    switch (datamunge_cad_model_u32(entry)) {
      case 0:
        model->position = descriptor;
        break;
      case 1:
        model->uv = descriptor;
        break;
      case 2:
        model->normal = descriptor;
        break;
      default:
        break;
    }
  }
  if (!has_float(model->position, 3))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no float POSITION vertex array");
  if (!valid_array(model->position, size, vertices) || !valid_array(model->uv, size, vertices) ||
      !valid_array(model->normal, size, vertices))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated vertex array");
  model->bytes     = data;
  model->meshes    = meshes;
  model->triangles = triangles;
  model->count     = mesh_count;
  return validate_meshes(model, vertices, tri_count);
}

datamunge_status
datamunge_cad_iqm_parse(const unsigned char* data, size_t size, datamunge_cad_IqmModel** out) {
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing IQM input or output storage");
  datamunge_cad_IqmModel model = {0};
  DATAMUNGE_TRY(parse_model(data, size, &model));
  datamunge_cad_IqmModel* owned = datamunge_alloc(sizeof(*owned));
  if (!owned)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate IQM handle");
  *owned = model;
  *out   = owned;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_iqm_load(const char* path, datamunge_cad_IqmModel** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing IQM path or output");
  unsigned char* bytes;
  size_t         size;
  DATAMUNGE_TRY(datamunge_file_read_all(path, "IQM import", &bytes, &size));
  const datamunge_status status = datamunge_cad_iqm_parse(bytes, size, out);
  if (status == DATAMUNGE_OK)
    (*out)->owned = bytes;
  else
    datamunge_free(bytes);
  return status;
}

void datamunge_cad_iqm_free(datamunge_cad_IqmModel* model) {
  if (!model)
    return;
  datamunge_free(model->owned);
  datamunge_free(model);
}

size_t datamunge_cad_iqm_mesh_count(const datamunge_cad_IqmModel* model) {
  return model->count;
}

datamunge_status datamunge_cad_iqm_mesh_info(
    const datamunge_cad_IqmModel* model,
    size_t                        index,
    datamunge_cad_IqmMeshInfo*    info) {
  if (!model || !info)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing IQM mesh information storage");
  if (index >= model->count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "IQM mesh index is out of range");
  const iqm_slice mesh = mesh_slice(model, index);
  *info                = (datamunge_cad_IqmMeshInfo){
      mesh.vertices, mesh.triangles, has_float(model->uv, 2), has_float(model->normal, 3)};
  return DATAMUNGE_OK;
}

/** @brief Copies selected float fields without exposing unaligned file pointers. */
static void copy_fields(
    const unsigned char* bytes,
    iqm_array            array,
    iqm_slice            mesh,
    size_t               fields,
    float*               output) {
  const size_t         stride = (size_t)array.width * 4;
  const unsigned char* input  = bytes + array.offset + (size_t)mesh.vertex * stride;
  for (size_t i = 0; i < mesh.vertices; ++i) {
    for (size_t field = 0; field < fields; ++field)
      output[i * fields + field] = datamunge_cad_model_f32(input + i * stride + field * 4);
  }
}

datamunge_status datamunge_cad_iqm_mesh_fill(
    const datamunge_cad_IqmModel* model,
    size_t                        index,
    float*                        positions,
    float*                        uv,
    float*                        normals,
    uint32_t*                     indices) {
  if (!model)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing IQM model");
  if (index >= model->count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "IQM mesh index is out of range");
  const iqm_slice mesh = mesh_slice(model, index);
  if ((mesh.vertices && !positions) || (mesh.triangles && !indices))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing IQM mesh output storage");
  if (mesh.vertices) {
    copy_fields(model->bytes, model->position, mesh, 3, positions);
    if (uv && has_float(model->uv, 2))
      copy_fields(model->bytes, model->uv, mesh, 2, uv);
    if (normals && has_float(model->normal, 3))
      copy_fields(model->bytes, model->normal, mesh, 3, normals);
  }
  const unsigned char* triangle =
      model->bytes + model->triangles + (size_t)mesh.triangle * IQM_TRI_SIZE;
  for (size_t i = 0; i < (size_t)mesh.triangles * 3; ++i)
    indices[i] = datamunge_cad_model_u32(triangle + i * 4) - mesh.vertex;
  return DATAMUNGE_OK;
}
