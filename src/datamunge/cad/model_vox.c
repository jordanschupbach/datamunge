/** @file model_vox.c
 *  @brief MagicaVoxel loading and hidden-face removal for CAD meshes.
 */
/* Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE. */
#include "detail/model_vox.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>

#include "../base/platform/file.h"
#include "detail/model_read_util.h"

/** @brief Palette entry in RGBA byte order. */
typedef struct vox_color {
  uint8_t r; /**< Red. */
  uint8_t g; /**< Green. */
  uint8_t b; /**< Blue. */
  uint8_t a; /**< Alpha. */
} vox_color;

/** @brief MagicaVoxel fallback palette, indexed by the stored color byte minus one. */
static const vox_color default_palette[256] = {
    {0, 0, 0, 0},         {255, 255, 255, 255}, {255, 255, 204, 255}, {255, 255, 153, 255},
    {255, 255, 102, 255}, {255, 255, 51, 255},  {255, 255, 0, 255},   {255, 204, 255, 255},
    {255, 204, 204, 255}, {255, 204, 153, 255}, {255, 204, 102, 255}, {255, 204, 51, 255},
    {255, 204, 0, 255},   {255, 153, 255, 255}, {255, 153, 204, 255}, {255, 153, 153, 255},
    {255, 153, 102, 255}, {255, 153, 51, 255},  {255, 153, 0, 255},   {255, 102, 255, 255},
    {255, 102, 204, 255}, {255, 102, 153, 255}, {255, 102, 102, 255}, {255, 102, 51, 255},
    {255, 102, 0, 255},   {255, 51, 255, 255},  {255, 51, 204, 255},  {255, 51, 153, 255},
    {255, 51, 102, 255},  {255, 51, 51, 255},   {255, 51, 0, 255},    {255, 0, 255, 255},
    {255, 0, 204, 255},   {255, 0, 153, 255},   {255, 0, 102, 255},   {255, 0, 51, 255},
    {255, 0, 0, 255},     {204, 255, 255, 255}, {204, 255, 204, 255}, {204, 255, 153, 255},
    {204, 255, 102, 255}, {204, 255, 51, 255},  {204, 255, 0, 255},   {204, 204, 255, 255},
    {204, 204, 204, 255}, {204, 204, 153, 255}, {204, 204, 102, 255}, {204, 204, 51, 255},
    {204, 204, 0, 255},   {204, 153, 255, 255}, {204, 153, 204, 255}, {204, 153, 153, 255},
    {204, 153, 102, 255}, {204, 153, 51, 255},  {204, 153, 0, 255},   {204, 102, 255, 255},
    {204, 102, 204, 255}, {204, 102, 153, 255}, {204, 102, 102, 255}, {204, 102, 51, 255},
    {204, 102, 0, 255},   {204, 51, 255, 255},  {204, 51, 204, 255},  {204, 51, 153, 255},
    {204, 51, 102, 255},  {204, 51, 51, 255},   {204, 51, 0, 255},    {204, 0, 255, 255},
    {204, 0, 204, 255},   {204, 0, 153, 255},   {204, 0, 102, 255},   {204, 0, 51, 255},
    {204, 0, 0, 255},     {153, 255, 255, 255}, {153, 255, 204, 255}, {153, 255, 153, 255},
    {153, 255, 102, 255}, {153, 255, 51, 255},  {153, 255, 0, 255},   {153, 204, 255, 255},
    {153, 204, 204, 255}, {153, 204, 153, 255}, {153, 204, 102, 255}, {153, 204, 51, 255},
    {153, 204, 0, 255},   {153, 153, 255, 255}, {153, 153, 204, 255}, {153, 153, 153, 255},
    {153, 153, 102, 255}, {153, 153, 51, 255},  {153, 153, 0, 255},   {153, 102, 255, 255},
    {153, 102, 204, 255}, {153, 102, 153, 255}, {153, 102, 102, 255}, {153, 102, 51, 255},
    {153, 102, 0, 255},   {153, 51, 255, 255},  {153, 51, 204, 255},  {153, 51, 153, 255},
    {153, 51, 102, 255},  {153, 51, 51, 255},   {153, 51, 0, 255},    {153, 0, 255, 255},
    {153, 0, 204, 255},   {153, 0, 153, 255},   {153, 0, 102, 255},   {153, 0, 51, 255},
    {153, 0, 0, 255},     {102, 255, 255, 255}, {102, 255, 204, 255}, {102, 255, 153, 255},
    {102, 255, 102, 255}, {102, 255, 51, 255},  {102, 255, 0, 255},   {102, 204, 255, 255},
    {102, 204, 204, 255}, {102, 204, 153, 255}, {102, 204, 102, 255}, {102, 204, 51, 255},
    {102, 204, 0, 255},   {102, 153, 255, 255}, {102, 153, 204, 255}, {102, 153, 153, 255},
    {102, 153, 102, 255}, {102, 153, 51, 255},  {102, 153, 0, 255},   {102, 102, 255, 255},
    {102, 102, 204, 255}, {102, 102, 153, 255}, {102, 102, 102, 255}, {102, 102, 51, 255},
    {102, 102, 0, 255},   {102, 51, 255, 255},  {102, 51, 204, 255},  {102, 51, 153, 255},
    {102, 51, 102, 255},  {102, 51, 51, 255},   {102, 51, 0, 255},    {102, 0, 255, 255},
    {102, 0, 204, 255},   {102, 0, 153, 255},   {102, 0, 102, 255},   {102, 0, 51, 255},
    {102, 0, 0, 255},     {51, 255, 255, 255},  {51, 255, 204, 255},  {51, 255, 153, 255},
    {51, 255, 102, 255},  {51, 255, 51, 255},   {51, 255, 0, 255},    {51, 204, 255, 255},
    {51, 204, 204, 255},  {51, 204, 153, 255},  {51, 204, 102, 255},  {51, 204, 51, 255},
    {51, 204, 0, 255},    {51, 153, 255, 255},  {51, 153, 204, 255},  {51, 153, 153, 255},
    {51, 153, 102, 255},  {51, 153, 51, 255},   {51, 153, 0, 255},    {51, 102, 255, 255},
    {51, 102, 204, 255},  {51, 102, 153, 255},  {51, 102, 102, 255},  {51, 102, 51, 255},
    {51, 102, 0, 255},    {51, 51, 255, 255},   {51, 51, 204, 255},   {51, 51, 153, 255},
    {51, 51, 102, 255},   {51, 51, 51, 255},    {51, 51, 0, 255},     {51, 0, 255, 255},
    {51, 0, 204, 255},    {51, 0, 153, 255},    {51, 0, 102, 255},    {51, 0, 51, 255},
    {51, 0, 0, 255},      {0, 255, 255, 255},   {0, 255, 204, 255},   {0, 255, 153, 255},
    {0, 255, 102, 255},   {0, 255, 51, 255},    {0, 255, 0, 255},     {0, 204, 255, 255},
    {0, 204, 204, 255},   {0, 204, 153, 255},   {0, 204, 102, 255},   {0, 204, 51, 255},
    {0, 204, 0, 255},     {0, 153, 255, 255},   {0, 153, 204, 255},   {0, 153, 153, 255},
    {0, 153, 102, 255},   {0, 153, 51, 255},    {0, 153, 0, 255},     {0, 102, 255, 255},
    {0, 102, 204, 255},   {0, 102, 153, 255},   {0, 102, 102, 255},   {0, 102, 51, 255},
    {0, 102, 0, 255},     {0, 51, 255, 255},    {0, 51, 204, 255},    {0, 51, 153, 255},
    {0, 51, 102, 255},    {0, 51, 51, 255},     {0, 51, 0, 255},      {0, 0, 255, 255},
    {0, 0, 204, 255},     {0, 0, 153, 255},     {0, 0, 102, 255},     {0, 0, 51, 255},
    {224, 0, 0, 255},     {192, 0, 0, 255},     {160, 0, 0, 255},     {128, 0, 0, 255},
    {96, 0, 0, 255},      {64, 0, 0, 255},      {32, 0, 0, 255},      {0, 224, 0, 255},
    {0, 192, 0, 255},     {0, 160, 0, 255},     {0, 128, 0, 255},     {0, 96, 0, 255},
    {0, 64, 0, 255},      {0, 32, 0, 255},      {0, 0, 224, 255},     {0, 0, 192, 255},
    {0, 0, 160, 255},     {0, 0, 128, 255},     {0, 0, 96, 255},      {0, 0, 64, 255},
    {0, 0, 32, 255},      {224, 224, 224, 255}, {192, 192, 192, 255}, {160, 160, 160, 255},
    {128, 128, 128, 255}, {96, 96, 96, 255},    {64, 64, 64, 255},    {32, 32, 32, 255},
    {0, 0, 0, 255},
};

/** @brief A borrowed XYZI block and the geometry count computed from it. */
typedef struct vox_mesh {
  const unsigned char* voxels;   /**< First four-byte XYZI record. */
  size_t               count;    /**< Number of complete records to consider. */
  size_t               vertices; /**< Visible vertex count, or zero for an empty model. */
} vox_mesh;

/** @brief Input ownership, shared palette and ordered mesh descriptors. */
struct datamunge_cad_VoxModel {
  unsigned char* owned;        /**< File bytes owned by the file-loading variant. */
  vox_mesh*      meshes;       /**< Mesh descriptors after removing empty entries. */
  size_t         count;        /**< Number of meshes. */
  vox_color      palette[256]; /**< Palette shared by these meshes. */
};

/** @brief An occupancy bitset over the populated voxel bounding box. */
typedef struct vox_grid {
  unsigned char* bits;      /**< One bit per cell, or NULL for an empty grid. */
  int            origin[3]; /**< Lowest occupied coordinate along each axis. */
  int            extent[3]; /**< Number of cells along each axis. */
} vox_grid;

/** @brief Encodes a coordinate already known to be inside the compact grid. */
static size_t grid_index(const vox_grid* grid, int x, int y, int z) {
  return ((size_t)(x - grid->origin[0]) * (size_t)grid->extent[1] + (size_t)(y - grid->origin[1])) *
             (size_t)grid->extent[2] +
         (size_t)(z - grid->origin[2]);
}

/** @brief Marks all occupied voxels, ignoring color-zero records. */
static datamunge_status make_grid(const vox_mesh* mesh, vox_grid* grid) {
  int lo[3] = {256, 256, 256}, hi[3] = {-1, -1, -1};
  for (size_t i = 0; i < mesh->count; ++i) {
    const unsigned char* v = mesh->voxels + i * 4;
    if (!v[3])
      continue;
    for (int axis = 0; axis < 3; ++axis) {
      if (v[axis] < lo[axis])
        lo[axis] = v[axis];
      if (v[axis] > hi[axis])
        hi[axis] = v[axis];
    }
  }
  if (hi[0] < 0)
    return DATAMUNGE_OK;

  size_t cells = 1;
  for (int axis = 0; axis < 3; ++axis) {
    grid->origin[axis] = lo[axis];
    grid->extent[axis] = hi[axis] - lo[axis] + 1;
    cells *= (size_t)grid->extent[axis];
  }
  grid->bits = datamunge_calloc((cells + 7) / 8, 1);
  if (!grid->bits)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate VOX occupancy");
  for (size_t i = 0; i < mesh->count; ++i) {
    const unsigned char* v = mesh->voxels + i * 4;
    if (v[3]) {
      const size_t j = grid_index(grid, v[0], v[1], v[2]);
      grid->bits[j / 8] |= (unsigned char)(1u << (j % 8));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Tests a cell, treating every position outside the bounding box as empty. */
static int occupied(const vox_grid* grid, int x, int y, int z) {
  if (x < grid->origin[0] || x >= grid->origin[0] + grid->extent[0] || y < grid->origin[1] ||
      y >= grid->origin[1] + grid->extent[1] || z < grid->origin[2] ||
      z >= grid->origin[2] + grid->extent[2])
    return 0;
  const size_t j = grid_index(grid, x, y, z);
  return grid->bits[j / 8] & (1u << (j % 8));
}

/** @brief A unit-cube face in original VOX coordinates. */
typedef struct vox_face {
  int dx;            /**< Neighbor X offset and normal component. */
  int dy;            /**< Neighbor Y offset and normal component. */
  int dz;            /**< Neighbor Z offset and normal component. */
  int corners[4][3]; /**< Four ordered corners relative to the voxel origin. */
} vox_face;

/** @brief Faces in the historical +X, -X, +Y, -Y, +Z, -Z emission order. */
static const vox_face faces[] = {
    {1, 0, 0, {{1, 0, 0}, {1, 1, 0}, {1, 1, 1}, {1, 0, 1}}},
    {-1, 0, 0, {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}}},
    {0, 1, 0, {{0, 1, 0}, {0, 1, 1}, {1, 1, 1}, {1, 1, 0}}},
    {0, -1, 0, {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}}},
    {0, 0, 1, {{0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}},
    {0, 0, -1, {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}}},
};

/** @brief Corner order for the two triangles making up one face. */
static const unsigned triangles[] = {0, 1, 2, 0, 2, 3};

/** @brief Counts exposed faces and checks that the output arrays are representable. */
static datamunge_status count_vertices(vox_mesh* mesh) {
  vox_grid grid = {0};
  DATAMUNGE_TRY(make_grid(mesh, &grid));
  if (!grid.bits)
    return DATAMUNGE_OK;
  uint64_t visible = 0;
  for (size_t i = 0; i < mesh->count; ++i) {
    const unsigned char* v = mesh->voxels + i * 4;
    if (!v[3])
      continue;
    for (size_t j = 0; j < sizeof(faces) / sizeof(*faces); ++j) {
      const vox_face* face = &faces[j];
      if (!occupied(&grid, v[0] + face->dx, v[1] + face->dy, v[2] + face->dz))
        ++visible;
    }
  }
  datamunge_free(grid.bits);
  if (visible > INT_MAX / 6 || visible > SIZE_MAX / 6 / 3 / sizeof(float))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "VOX mesh is too large");
  mesh->vertices = (size_t)visible * 6;
  return DATAMUNGE_OK;
}

/** @brief Appends one SIZE entry, initially with no corresponding XYZI block. */
static datamunge_status add_mesh(datamunge_cad_VoxModel* model, size_t* capacity) {
  if (model->count == *capacity) {
    const size_t limit = SIZE_MAX / sizeof(*model->meshes);
    const size_t next  = *capacity ? (*capacity <= limit / 2 ? *capacity * 2 : limit) : 4;
    if (next <= *capacity || next > limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many VOX models");
    vox_mesh* grown = datamunge_realloc(model->meshes, next * sizeof(*grown));
    if (!grown)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate VOX models");
    model->meshes = grown;
    *capacity     = next;
  }
  model->meshes[model->count++] = (vox_mesh){0};
  return DATAMUNGE_OK;
}

/** @brief Borrows XYZI blocks in file order and reads the last complete RGBA palette. */
static datamunge_status
parse_chunks(const unsigned char* data, size_t size, datamunge_cad_VoxModel* model) {
  if (size < 8 || memcmp(data, "VOX ", 4) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "not a valid VOX file");
  if (size < 20 || memcmp(data + 8, "MAIN", 4) != 0)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no MAIN chunk");
  const size_t content  = datamunge_cad_model_u32(data + 12);
  const size_t children = datamunge_cad_model_u32(data + 16);
  if (content > size - 20)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no SIZE/XYZI model data");
  size_t       pos             = 20 + content;
  const size_t end             = children < size - pos ? pos + children : size;
  size_t       capacity        = 0;
  int          awaiting_voxels = 0;
  memcpy(model->palette, default_palette, sizeof(model->palette));

  while (pos <= end && end - pos >= 12) {
    const unsigned char* type   = data + pos;
    const size_t         count  = datamunge_cad_model_u32(type + 4);
    const size_t         nested = datamunge_cad_model_u32(type + 8);
    pos += 12;
    if (count > size - pos)
      break;
    const unsigned char* payload = data + pos;
    if (count >= 12 && memcmp(type, "SIZE", 4) == 0) {
      DATAMUNGE_TRY(add_mesh(model, &capacity));
      awaiting_voxels = 1;
    } else if (count >= 4 && awaiting_voxels && memcmp(type, "XYZI", 4) == 0) {
      const size_t declared  = datamunge_cad_model_u32(payload);
      const size_t available = (count - 4) / 4;
      model->meshes[model->count - 1] =
          (vox_mesh){payload + 4, declared < available ? declared : available, 0};
      awaiting_voxels = 0;
    } else if (count >= 1024 && memcmp(type, "RGBA", 4) == 0) {
      for (size_t i = 0; i < 256; ++i) {
        const unsigned char* color = payload + i * 4;
        model->palette[i]          = (vox_color){color[0], color[1], color[2], color[3]};
      }
    }
    pos += count;
    if (nested > size - pos)
      break;
    pos += nested;
  }
  if (!model->count)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no SIZE/XYZI model data");
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_cad_vox_parse(const unsigned char* data, size_t size, datamunge_cad_VoxModel** out) {
  if (!out || (!data && size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing VOX input or output storage");
  datamunge_cad_VoxModel* model = datamunge_calloc(1, sizeof(*model));
  if (!model)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate VOX handle");
  datamunge_status status = parse_chunks(data, size, model);
  if (status == DATAMUNGE_OK) {
    size_t keep = 0;
    for (size_t i = 0; i < model->count; ++i) {
      status = count_vertices(&model->meshes[i]);
      if (status != DATAMUNGE_OK)
        break;
      if (model->meshes[i].vertices)
        model->meshes[keep++] = model->meshes[i];
    }
    model->count = keep;
    if (status == DATAMUNGE_OK && !keep)
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "no visible geometry");
    if (status == DATAMUNGE_OK && keep > INT_MAX)
      status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many VOX meshes");
  }
  if (status != DATAMUNGE_OK)
    datamunge_cad_vox_free(model);
  else
    *out = model;
  return status;
}

datamunge_status datamunge_cad_vox_load(const char* path, datamunge_cad_VoxModel** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing VOX path or output");
  unsigned char* bytes;
  size_t         size;
  DATAMUNGE_TRY(datamunge_file_read_all(path, "VOX import", &bytes, &size));
  const datamunge_status status = datamunge_cad_vox_parse(bytes, size, out);
  if (status == DATAMUNGE_OK)
    (*out)->owned = bytes;
  else
    datamunge_free(bytes);
  return status;
}

void datamunge_cad_vox_free(datamunge_cad_VoxModel* model) {
  if (!model)
    return;
  datamunge_free(model->meshes);
  datamunge_free(model->owned);
  datamunge_free(model);
}

size_t datamunge_cad_vox_mesh_count(const datamunge_cad_VoxModel* model) {
  return model->count;
}

datamunge_status
datamunge_cad_vox_mesh_vertices(const datamunge_cad_VoxModel* model, size_t index, size_t* count) {
  if (!model || !count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing VOX model or vertex count");
  if (index >= model->count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "VOX mesh index is out of range");
  *count = model->meshes[index].vertices;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_vox_mesh_fill(
    const datamunge_cad_VoxModel* model,
    size_t                        index,
    float*                        positions,
    float*                        normals,
    unsigned char*                colors) {
  if (!model || !positions || !normals || !colors)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing VOX mesh output storage");
  if (index >= model->count)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "VOX mesh index is out of range");
  const vox_mesh* mesh = &model->meshes[index];
  vox_grid        grid = {0};
  DATAMUNGE_TRY(make_grid(mesh, &grid));

  for (size_t i = 0; i < mesh->count; ++i) {
    const unsigned char* v = mesh->voxels + i * 4;
    if (!v[3])
      continue;
    const vox_color color = model->palette[v[3] - 1];
    for (size_t f = 0; f < sizeof(faces) / sizeof(*faces); ++f) {
      const vox_face* face = &faces[f];
      if (occupied(&grid, v[0] + face->dx, v[1] + face->dy, v[2] + face->dz))
        continue;
      for (size_t j = 0; j < sizeof(triangles) / sizeof(*triangles); ++j) {
        const int* corner = face->corners[triangles[j]];
        *positions++      = (float)(v[0] + corner[0]);
        *positions++      = (float)(v[2] + corner[2]);
        *positions++      = (float)(v[1] + corner[1]);
        *normals++        = (float)face->dx;
        *normals++        = (float)face->dz;
        *normals++        = (float)face->dy;
        *colors++         = color.r;
        *colors++         = color.g;
        *colors++         = color.b;
        *colors++         = color.a;
      }
    }
  }
  datamunge_free(grid.bits);
  return DATAMUNGE_OK;
}
