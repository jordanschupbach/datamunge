// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file blend_scene.c
 *  @brief Native Blender scene extraction operations.
 */
#include "detail/blend_scene.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>

/** @brief Four-dimensional column-major affine matrix. */
typedef struct Mat4 {
  double m[4][4]; /**< Elements indexed by column and row. */
} Mat4;

/** @brief Three-dimensional column-major linear matrix. */
typedef struct Mat3 {
  double m[3][3]; /**< Elements indexed by column and row. */
} Mat3;

/** @brief Composes column-major affine transforms. */
static Mat4 mul4(Mat4 a, Mat4 b) {
  Mat4 r;
  for (int c = 0; c < 4; c++) {
    for (int row = 0; row < 4; row++) {
      double s = 0.0;
      for (int k = 0; k < 4; k++)
        s += a.m[k][row] * b.m[c][k];
      r.m[c][row] = s;
    }
  }
  return r;
}

/** @brief Composes column-major rotations. */
static Mat3 mul3(Mat3 a, Mat3 b) {
  Mat3 r;
  for (int c = 0; c < 3; c++) {
    for (int row = 0; row < 3; row++) {
      double s = 0.0;
      for (int k = 0; k < 3; k++)
        s += a.m[k][row] * b.m[c][k];
      r.m[c][row] = s;
    }
  }
  return r;
}

/** @brief Returns the identity rotation. */
static Mat3 identity3(void) {
  return (Mat3){{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
}

/** @brief Rotates about one coordinate axis by an angle in radians. */
static Mat3 axis_rotation(int axis, double angle) {
  double c = cos(angle), s = sin(angle);
  Mat3   r = identity3();
  // Standard right-handed rotations, stored column-major.
  if (axis == 0) {
    r.m[1][1] = c;
    r.m[1][2] = s;
    r.m[2][1] = -s;
    r.m[2][2] = c;
  } else if (axis == 1) {
    r.m[0][0] = c;
    r.m[0][2] = -s;
    r.m[2][0] = s;
    r.m[2][2] = c;
  } else {
    r.m[0][0] = c;
    r.m[0][1] = s;
    r.m[1][0] = -s;
    r.m[1][1] = c;
  }
  return r;
}

// Blender rotation modes 1..6 are Euler orders XYZ, XZY, YXZ, YZX, ZXY,
// ZYX; the first axis named is applied first.
/** @brief Converts a saved Euler rotation in Blender axis order to a matrix. */
static Mat3 euler_to_mat3(const double e[3], int mode) {
  static const int kOrders[6][3] = {
      {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
  const int* o = kOrders[(mode >= 1 && mode <= 6) ? mode - 1 : 0];
  Mat3       r = axis_rotation(o[0], e[o[0]]);
  r            = mul3(axis_rotation(o[1], e[o[1]]), r);
  r            = mul3(axis_rotation(o[2], e[o[2]]), r);
  return r;
}

/** @brief Converts a saved quaternion to a rotation, with identity for zero length. */
static Mat3 quat_to_mat3(double w, double x, double y, double z) {
  double n = sqrt(w * w + x * x + y * y + z * z);
  if (n < 1e-12)
    return identity3();
  w /= n;
  x /= n;
  y /= n;
  z /= n;
  Mat3 r;
  r.m[0][0] = 1 - 2 * (y * y + z * z);
  r.m[0][1] = 2 * (x * y + w * z);
  r.m[0][2] = 2 * (x * z - w * y);
  r.m[1][0] = 2 * (x * y - w * z);
  r.m[1][1] = 1 - 2 * (x * x + z * z);
  r.m[1][2] = 2 * (y * z + w * x);
  r.m[2][0] = 2 * (x * z + w * y);
  r.m[2][1] = 2 * (y * z - w * x);
  r.m[2][2] = 1 - 2 * (x * x + y * y);
  return r;
}

/** @brief Converts a saved axis and angle in radians to a rotation. */
static Mat3 axis_angle_to_mat3(const double axis[3], double angle) {
  double n = sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
  if (n < 1e-12)
    return identity3();
  double h = angle * 0.5;
  double s = sin(h) / n;
  return quat_to_mat3(cos(h), axis[0] * s, axis[1] * s, axis[2] * s);
}

/** @brief Returns the determinant of the linear portion of the transform. */
static double determinant(Mat4 m) {
  return m.m[0][0] * (m.m[1][1] * m.m[2][2] - m.m[2][1] * m.m[1][2]) -
         m.m[1][0] * (m.m[0][1] * m.m[2][2] - m.m[2][1] * m.m[0][2]) +
         m.m[2][0] * (m.m[0][1] * m.m[1][2] - m.m[1][1] * m.m[0][2]);
}

// Inverse-transpose of the upper 3x3 (cofactor matrix; scale does not
// matter since normals are renormalised).
/** @brief Returns the cofactor matrix for transformed and renormalized normals. */
static Mat3 normal_matrix(Mat4 m) {
  Mat3 n;
  // cofactor(r, c) of the row-major matrix A[r][c] = m[c][r]; the
  // inverse-transpose equals cofactor / det, so map cofactors straight
  // into column-major storage: n.m[c][r] = cof(r, c).
  for (int r = 0; r < 3; r++) {
    for (int c = 0; c < 3; c++) {
      int r1 = (r + 1) % 3, r2 = (r + 2) % 3, c1 = (c + 1) % 3, c2 = (c + 2) % 3;
      n.m[c][r] = m.m[c1][r1] * m.m[c2][r2] - m.m[c2][r1] * m.m[c1][r2];
    }
  }
  return n;
}

/** @brief Reads a numeric Object property, or uses the historical default. */
static double
read_real(datamunge_cad_BlendView view, const char* field, double fallback, size_t index) {
  return datamunge_cad_blend_view_real(view, datamunge_text_of(field), fallback, index);
}

/** @brief Combines an object's saved location, scale, rotation, and delta channels. */
static Mat4 local_transform(datamunge_cad_BlendView ob) {
  double loc[3], scale[3], rot[3], drot[3];
  for (size_t i = 0; i < 3; i++) {
    loc[i]   = read_real(ob, "loc", 0.0, i) + read_real(ob, "dloc", 0.0, i);
    double s = read_real(ob, "size", 1.0, i);
    if (datamunge_cad_blend_view_has(ob, datamunge_text_of("dscale"))) {
      s *= read_real(ob, "dscale", 1.0, i);
    } else if (datamunge_cad_blend_view_has(ob, datamunge_text_of("dsize"))) {
      s += read_real(ob, "dsize", 0.0, i);
    }
    scale[i] = s;
    rot[i]   = read_real(ob, "rot", 0.0, i);
    drot[i]  = read_real(ob, "drot", 0.0, i);
  }
  int  mode = datamunge_cad_blend_view_has(ob, datamunge_text_of("rotmode"))
                  ? (int)datamunge_cad_blend_view_int(ob, datamunge_text_of("rotmode"), 1, 0)
                  : 1;
  Mat3 r, d;
  if (mode > 0) {
    r = euler_to_mat3(rot, mode);
    d = euler_to_mat3(drot, mode);
  } else if (mode == -1) {
    double axis[3], daxis[3];
    for (size_t i = 0; i < 3; i++) {
      axis[i]  = read_real(ob, "rotAxis", i == 1 ? 1.0 : 0.0, i);
      daxis[i] = read_real(ob, "drotAxis", i == 1 ? 1.0 : 0.0, i);
    }
    r = axis_angle_to_mat3(axis, read_real(ob, "rotAngle", 0.0, 0));
    d = axis_angle_to_mat3(daxis, read_real(ob, "drotAngle", 0.0, 0));
  } else {
    r = quat_to_mat3(
        read_real(ob, "quat", 1.0, 0),
        read_real(ob, "quat", 0.0, 1),
        read_real(ob, "quat", 0.0, 2),
        read_real(ob, "quat", 0.0, 3));
    d = quat_to_mat3(
        read_real(ob, "dquat", 1.0, 0),
        read_real(ob, "dquat", 0.0, 1),
        read_real(ob, "dquat", 0.0, 2),
        read_real(ob, "dquat", 0.0, 3));
  }
  Mat3 rs = mul3(d, r);
  Mat4 m;
  for (size_t c = 0; c < 3; c++) {
    for (size_t row = 0; row < 3; row++)
      m.m[c][row] = rs.m[c][row] * scale[c];
    m.m[c][3] = 0.0;
  }
  for (size_t row = 0; row < 3; row++)
    m.m[3][row] = loc[row];
  m.m[3][3] = 1.0;
  return m;
}

/** @brief One cached matrix keyed by the Object's absolute byte location. */
typedef struct TransformEntry {
  size_t offset; /**< Object offset, or zero for an unoccupied slot. */
  Mat4   matrix; /**< Cached world transform. */
} TransformEntry;

/** @brief Scene-local open-addressed transform cache. */
struct datamunge_cad_BlendTransforms {
  TransformEntry* entries;  /**< Owned hash table. */
  size_t          capacity; /**< Number of slots, zero or a power of two. */
  size_t          count;    /**< Number of occupied slots. */
};

datamunge_status datamunge_cad_blend_transforms_create(datamunge_cad_BlendTransforms** out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender transform cache output");
  datamunge_cad_BlendTransforms* cache = datamunge_calloc(1, sizeof(*cache));
  if (!cache)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender transform cache");
  *out = cache;
  return DATAMUNGE_OK;
}

void datamunge_cad_blend_transforms_free(datamunge_cad_BlendTransforms* cache) {
  if (!cache)
    return;
  datamunge_free(cache->entries);
  datamunge_free(cache);
}

/** @brief Finds a matching slot or the first empty slot for an object offset. */
static TransformEntry* transform_slot(TransformEntry* entries, size_t capacity, size_t offset) {
  const uint64_t hash = (uint64_t)offset * UINT64_C(0x9e3779b97f4a7c15);
  const size_t   mask = capacity - 1;
  size_t         slot = (size_t)(hash ^ (hash >> 32)) & mask;
  while (entries[slot].offset && entries[slot].offset != offset)
    slot = (slot + 1) & mask;
  return &entries[slot];
}

/** @brief Saves a resolved transform, growing the table above half occupancy. */
static datamunge_status
cache_transform(datamunge_cad_BlendTransforms* cache, size_t offset, Mat4 matrix) {
  if (cache->count >= cache->capacity / 2) {
    if (cache->capacity > SIZE_MAX / (2 * sizeof(TransformEntry))) {
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender transform cache too large");
    }
    size_t          capacity = cache->capacity ? 2 * cache->capacity : 32;
    TransformEntry* entries  = datamunge_calloc(capacity, sizeof(*entries));
    if (!entries)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "growing Blender transform cache");
    for (size_t i = 0; i < cache->capacity; ++i) {
      TransformEntry entry = cache->entries[i];
      if (entry.offset)
        *transform_slot(entries, capacity, entry.offset) = entry;
    }
    datamunge_free(cache->entries);
    cache->entries  = entries;
    cache->capacity = capacity;
  }
  TransformEntry* entry = transform_slot(cache->entries, cache->capacity, offset);
  if (!entry->offset)
    ++cache->count;
  *entry = (TransformEntry){offset, matrix};
  return DATAMUNGE_OK;
}

/** @brief Resolves the Object, including parent inverses, caching resolved ancestors. */
static datamunge_status world_transform(
    datamunge_cad_BlendTransforms* cache,
    datamunge_cad_BlendView        ob,
    unsigned                       depth,
    int*                           unsupported_parent,
    Mat4*                          out) {
  if (cache->capacity) {
    const TransformEntry* entry = transform_slot(cache->entries, cache->capacity, ob.offset);
    if (entry->offset) {
      *out = entry->matrix;
      return DATAMUNGE_OK;
    }
  }
  Mat4           world  = local_transform(ob);
  const uint64_t parent = datamunge_cad_blend_view_pointer(ob, datamunge_text_of("parent"), 0);
  if (parent && depth < 64) {
    const datamunge_cad_BlendView parent_view =
        datamunge_cad_blend_view_at(ob.file, parent, ob.group, datamunge_text_of("Object"));
    if (parent_view.file) {
      if (datamunge_cad_blend_view_int(ob, datamunge_text_of("partype"), 0, 0) & 0x0f) {
        *unsupported_parent = 1;
      }
      Mat4 inverse, parent_matrix;
      for (size_t c = 0; c < 4; ++c) {
        for (size_t row = 0; row < 4; ++row) {
          inverse.m[c][row] = read_real(ob, "parentinv", c == row ? 1.0 : 0.0, 4 * c + row);
        }
      }
      DATAMUNGE_TRY(
          world_transform(cache, parent_view, depth + 1, unsupported_parent, &parent_matrix));
      world = mul4(mul4(parent_matrix, inverse), world);
    }
  }
  DATAMUNGE_TRY(cache_transform(cache, ob.offset, world));
  *out = world;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_blend_transform(
    datamunge_cad_BlendTransforms* cache,
    datamunge_cad_BlendView        object,
    datamunge_cad_BlendTransform*  out) {
  if (!cache || !object.file || !object.offset || !out) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender transform input or output");
  }
  int  unsupported_parent = 0;
  Mat4 world;
  DATAMUNGE_TRY(world_transform(cache, object, 0, &unsupported_parent, &world));
  const Mat3 normal = normal_matrix(world);
  memcpy(out->world, world.m, sizeof(out->world));
  memcpy(out->normal, normal.m, sizeof(out->normal));
  out->reversed           = determinant(world) < 0.0;
  out->unsupported_parent = unsupported_parent;
  return DATAMUNGE_OK;
}
/** @brief Reads a saved pointer in a named field. */
static uint64_t read_pointer(datamunge_cad_BlendView view, const char* field) {
  return datamunge_cad_blend_view_pointer(view, datamunge_text_of(field), 0);
}

/** @brief Reads the text in a named field. */
static datamunge_text read_string(datamunge_cad_BlendView view, const char* field) {
  return datamunge_cad_blend_view_string(view, datamunge_text_of(field));
}

/** @brief Reads a named embedded structure. */
static datamunge_cad_BlendView subview(datamunge_cad_BlendView view, const char* field) {
  return datamunge_cad_blend_view_sub(view, datamunge_text_of(field));
}

/** @brief Resolves an address using the source view's own group and file. */
static datamunge_cad_BlendView
view_at(datamunge_cad_BlendView source, uint64_t address, const char* type) {
  return datamunge_cad_blend_view_at(source.file, address, source.group, datamunge_text_of(type));
}

/** @brief Checks a borrowed name against a NUL-terminated name. */
static int text_is(datamunge_text text, const char* name) {
  const size_t size = strlen(name);
  return text.size == size && (!size || memcmp(text.data, name, size) == 0);
}

/** @brief Reads an ID's display name, dropping its two-letter type marker. */
static datamunge_text id_name(datamunge_cad_BlendView view) {
  datamunge_text name = read_string(subview(view, "id"), "name");
  return name.size > 2 ? datamunge_text_n(name.data + 2, name.size - 2) : name;
}

/** @brief Resolves an image pathname and borrows its optional packed bytes. */
static datamunge_status read_image(
    datamunge_cad_BlendView      source,
    uint64_t                     address,
    datamunge_text               base_dir,
    datamunge_cad_BlendMaterial* out) {
  const datamunge_cad_BlendView image = view_at(source, address, "Image");
  if (!image.file)
    return DATAMUNGE_OK;
  out->image_name           = id_name(image);
  const datamunge_text path = read_string(
      image,
      datamunge_cad_blend_view_has(image, datamunge_text_of("filepath")) ? "filepath" : "name");
  // Blender treats a leading "//" or "\\\\" in the saved path as relative.
  const int relative = path.size >= 2 && (path.data[0] == '/' || path.data[0] == '\\') &&
                       (path.data[1] == '/' || path.data[1] == '\\');
  datamunge_text_buffer resolved = {0};
  if (relative) {
    datamunge_text_append(&resolved, base_dir.size ? base_dir : datamunge_text_of("."));
    datamunge_text_append(&resolved, datamunge_text_of("/"));
  }
  const size_t prefix = resolved.size;
  datamunge_text_append(
      &resolved, relative ? datamunge_text_n(path.data + 2, path.size - 2) : path);
  for (size_t i = prefix; i < resolved.size; ++i) {
    if (resolved.data[i] == '\\')
      resolved.data[i] = '/';
  }
  DATAMUNGE_TRY(datamunge_text_take(&resolved, &out->image_path));

  uint64_t address_packed = read_pointer(image, "packedfile");
  if (!address_packed) {
    const datamunge_cad_BlendView entry =
        view_at(image, read_pointer(subview(image, "packedfiles"), "first"), "ImagePackedFile");
    address_packed = read_pointer(entry, "packedfile");
  }
  const datamunge_cad_BlendView packed = view_at(image, address_packed, "PackedFile");
  const int64_t size = datamunge_cad_blend_view_int(packed, datamunge_text_of("size"), 0, 0);
  if (size > 0) {
    size_t       inner = 0;
    const size_t index = datamunge_cad_blend_block_for(
        packed.file, read_pointer(packed, "data"), packed.group, &inner, 0);
    if (index != SIZE_MAX) {
      const datamunge_cad_BlendBlock* block = datamunge_cad_blend_blocks(packed.file) + index;
      if ((uint64_t)size <= block->len - inner) {
        const datamunge_text bytes = datamunge_cad_blend_bytes(packed.file);
        out->image_packed = datamunge_text_n(bytes.data + block->offset + inner, (size_t)size);
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Finds a node input by identifier or, for legacy sockets, by name. */
static datamunge_cad_BlendView
find_socket(datamunge_cad_BlendView node, const char* name, uint64_t* address) {
  uint64_t pointer = read_pointer(subview(node, "inputs"), "first");
  for (unsigned i = 0; pointer && i < 1000; ++i) {
    const datamunge_cad_BlendView socket = view_at(node, pointer, "bNodeSocket");
    if (!socket.file)
      break;
    const datamunge_text id = read_string(socket, "identifier");
    if (text_is(id.size ? id : read_string(socket, "name"), name)) {
      *address = pointer;
      return socket;
    }
    pointer = read_pointer(socket, "next");
  }
  *address = 0;
  return (datamunge_cad_BlendView){0};
}

/** @brief Returns the first node linked to a saved input socket address. */
static datamunge_cad_BlendView linked_from(datamunge_cad_BlendView tree, uint64_t socket) {
  uint64_t pointer = read_pointer(subview(tree, "links"), "first");
  for (unsigned i = 0; pointer && i < 100000; ++i) {
    const datamunge_cad_BlendView link = view_at(tree, pointer, "bNodeLink");
    if (!link.file)
      break;
    if (read_pointer(link, "tosock") == socket)
      return view_at(link, read_pointer(link, "fromnode"), "bNode");
    pointer = read_pointer(link, "next");
  }
  return (datamunge_cad_BlendView){0};
}

/** @brief Reads a shader's scalar input default, preserving the fallback if absent. */
static void read_scalar(datamunge_cad_BlendView shader, const char* name, float* out) {
  uint64_t                      address;
  const datamunge_cad_BlendView socket = find_socket(shader, name, &address);
  const datamunge_cad_BlendView value =
      view_at(socket, read_pointer(socket, "default_value"), "bNodeSocketValueFloat");
  if (value.file)
    *out = (float)read_real(value, "value", *out, 0);
}

/** @brief Reads supported shader defaults and a direct base-color texture link. */
static datamunge_status read_node_material(
    datamunge_cad_BlendView      material,
    datamunge_text               base_dir,
    datamunge_cad_BlendMaterial* out,
    int*                         found) {
  const datamunge_cad_BlendView tree =
      datamunge_cad_blend_view_deref(material, datamunge_text_of("nodetree"), 0);
  datamunge_cad_BlendView shader = {0}, fallback = {0};
  uint64_t                pointer = read_pointer(subview(tree, "nodes"), "first");
  for (unsigned i = 0; pointer && i < 100000; ++i) {
    const datamunge_cad_BlendView node = view_at(tree, pointer, "bNode");
    if (!node.file)
      break;
    const datamunge_text id = read_string(node, "idname");
    if (!fallback.file && text_is(id, "ShaderNodeBsdfPrincipled"))
      fallback = node;
    if (!shader.file && text_is(id, "ShaderNodeOutputMaterial")) {
      uint64_t surface;
      find_socket(node, "Surface", &surface);
      if (surface)
        shader = linked_from(tree, surface);
    }
    if (shader.file && fallback.file)
      break;
    pointer = read_pointer(node, "next");
  }
  datamunge_text shader_id  = read_string(shader, "idname");
  int            principled = text_is(shader_id, "ShaderNodeBsdfPrincipled");
  if (!principled && !text_is(shader_id, "ShaderNodeBsdfDiffuse")) {
    shader     = fallback;
    principled = shader.file != NULL;
  }
  *found = shader.file != NULL;
  if (!*found)
    return DATAMUNGE_OK;

  uint64_t                      base_address;
  const datamunge_cad_BlendView base =
      find_socket(shader, principled ? "Base Color" : "Color", &base_address);
  if (base.file) {
    const datamunge_cad_BlendView value =
        view_at(base, read_pointer(base, "default_value"), "bNodeSocketValueRGBA");
    for (size_t i = 0; value.file && i < 4; ++i)
      out->color[i] = (float)read_real(value, "value", 1.0, i);
    const datamunge_cad_BlendView texture = linked_from(tree, base_address);
    if (text_is(read_string(texture, "idname"), "ShaderNodeTexImage")) {
      DATAMUNGE_TRY(read_image(texture, read_pointer(texture, "id"), base_dir, out));
    }
  }
  read_scalar(shader, "Roughness", &out->roughness);
  if (principled) {
    read_scalar(shader, "Metallic", &out->metallic);
    read_scalar(shader, "Alpha", &out->color[3]);
  }
  return DATAMUNGE_OK;
}

/** @brief Reads the first legacy image texture mapped to base color. */
static datamunge_status read_legacy_texture(
    datamunge_cad_BlendView      material,
    datamunge_text               base_dir,
    datamunge_cad_BlendMaterial* out) {
  const datamunge_cad_BlendStruct* type =
      datamunge_cad_blend_structs(material.file) + material.type;
  size_t count = 0;
  for (size_t i = 0; i < type->field_count; ++i) {
    if (text_is(type->fields[i].name, "mtex")) {
      count = type->fields[i].count;
      break;
    }
  }
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_BlendView slot =
        datamunge_cad_blend_view_deref(material, datamunge_text_of("mtex"), i);
    if (!(datamunge_cad_blend_view_int(slot, datamunge_text_of("mapto"), 0, 0) & 1))
      continue;
    const datamunge_cad_BlendView texture =
        datamunge_cad_blend_view_deref(slot, datamunge_text_of("tex"), 0);
    if (datamunge_cad_blend_view_int(texture, datamunge_text_of("type"), 0, 0) == 8) {
      return read_image(texture, read_pointer(texture, "ima"), base_dir, out);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_blend_material(
    datamunge_cad_BlendView      material,
    datamunge_text               base_dir,
    datamunge_cad_BlendMaterial* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender material output");
  datamunge_cad_BlendMaterial result = {
      .name      = datamunge_text_of("Material"),
      .color     = {0.8f, 0.8f, 0.8f, 1.0f},
      .roughness = 0.5f,
  };
  if (material.file) {
    result.name     = id_name(material);
    result.color[0] = (float)read_real(material, "r", 0.8, 0);
    result.color[1] = (float)read_real(material, "g", 0.8, 0);
    result.color[2] = (float)read_real(material, "b", 0.8, 0);
    result.color[3] = (float)read_real(
        material,
        datamunge_cad_blend_view_has(material, datamunge_text_of("a")) ? "a" : "alpha",
        1.0,
        0);
    result.roughness = (float)read_real(material, "roughness", 0.5, 0);
    result.metallic  = (float)read_real(material, "metallic", 0.0, 0);
    int found        = 0;
    if (datamunge_cad_blend_info(material.file).version >= 500 ||
        datamunge_cad_blend_view_int(material, datamunge_text_of("use_nodes"), 0, 0)) {
      DATAMUNGE_TRY(read_node_material(material, base_dir, &result, &found));
    }
    if (!found)
      DATAMUNGE_TRY(read_legacy_texture(material, base_dir, &result));
  }
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief A growable contiguous array owned by the extraction context. */
typedef struct SceneArray {
  void*  data;     /**< Owned storage. */
  size_t count;    /**< Initialized elements. */
  size_t capacity; /**< Allocated elements. */
} SceneArray;

/** @brief Ensures space for elements without changing the initialized count. */
static datamunge_status reserve_array(SceneArray* array, size_t count, size_t width) {
  if (count <= array->capacity)
    return DATAMUNGE_OK;
  const size_t limit = SIZE_MAX / width;
  if (count > limit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender scene array too large");
  size_t capacity = array->capacity ? array->capacity : 8;
  while (capacity < count && capacity <= limit / 2)
    capacity *= 2;
  if (capacity < count || capacity > limit)
    capacity = count;
  void* data = datamunge_realloc(array->data, capacity * width);
  if (!data)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender scene array");
  array->data     = data;
  array->capacity = capacity;
  return DATAMUNGE_OK;
}

/** @brief Appends one value from storage that is independent of the array. */
static datamunge_status append_array(SceneArray* array, const void* item, size_t width) {
  if (array->count == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender scene array too large");
  DATAMUNGE_TRY(reserve_array(array, array->count + 1, width));
  memcpy((char*)array->data + array->count++ * width, item, width);
  return DATAMUNGE_OK;
}

/** @brief Allocates a checked fixed-size array for a mesh channel. */
static datamunge_status mesh_array(size_t count, size_t width, void** out) {
  if (count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender mesh array too large");
  *out = count ? datamunge_alloc(count * width) : NULL;
  if (count && !*out)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender mesh array");
  return DATAMUNGE_OK;
}

/** @brief Reads an integer field at index zero. */
static int64_t field_int(datamunge_cad_BlendView view, const char* field, int64_t fallback) {
  return datamunge_cad_blend_view_int(view, datamunge_text_of(field), fallback, 0);
}

/** @brief Resolves bytes in a saved data block using the requesting view's group. */
static const datamunge_cad_BlendBlock*
data_block(datamunge_cad_BlendView view, uint64_t address, size_t* inner) {
  const size_t index = datamunge_cad_blend_block_for(view.file, address, view.group, inner, 0);
  return index == SIZE_MAX ? NULL : datamunge_cad_blend_blocks(view.file) + index;
}

/** @brief Resolves a saved SDNA string limited to 256 bytes. */
static datamunge_text pointer_string(datamunge_cad_BlendView view, uint64_t address) {
  size_t                          inner = 0;
  const datamunge_cad_BlendBlock* block = data_block(view, address, &inner);
  if (!block)
    return datamunge_text_n(NULL, 0);
  const size_t remaining = block->len - inner;
  return datamunge_cad_blend_string(
      view.file, block->offset + inner, remaining < 256 ? remaining : 256);
}

/** @brief Blender's saved attribute domains used by the supported mesh layouts. */
typedef enum AttributeDomain {
  POINT_DOMAIN  = 0,  /**< Vertex attribute. */
  EDGE_DOMAIN   = 1,  /**< Edge attribute. */
  FACE_DOMAIN   = 2,  /**< Polygon attribute. */
  CORNER_DOMAIN = 3,  /**< Face corner attribute. */
  TESS_DOMAIN   = 100 /**< Legacy tessellated face attribute. */
} AttributeDomain;

/** @brief Byte layouts of the supported built-in attribute types. */
typedef enum AttributeKind {
  ATTR_LEGACY, /**< SDNA structure rather than a built-in type. */
  ATTR_BOOL,   /**< One byte of Boolean data. */
  ATTR_I8,     /**< One signed byte. */
  ATTR_I32,    /**< One 32-bit signed word. */
  ATTR_I32X2,  /**< Two 32-bit signed words. */
  ATTR_F32,    /**< One binary32 float. */
  ATTR_F32X2,  /**< Two binary32 floats. */
  ATTR_F32X3   /**< Three binary32 floats. */
} AttributeKind;

/** @brief One readable mesh attribute, borrowed from the parsed file. */
typedef struct Attribute {
  datamunge_text name;          /**< Attribute name bytes. */
  size_t         layout;        /**< SDNA structure index for a legacy layer, otherwise SIZE_MAX. */
  size_t         offset;        /**< Absolute offset of its first value. */
  size_t         count;         /**< Number of stored values. */
  size_t         stride;        /**< Byte width of one value. */
  int            domain;        /**< Saved attribute domain. */
  AttributeKind  kind;          /**< Byte layout of each value. */
  int            cd_type;       /**< CustomData type number, or -1 for AttributeStorage. */
  int            active_render; /**< Render layer index among attributes of the same type. */
  int            single;        /**< One stored value is used for every element. */
} Attribute;

/** @brief Returns the width of an encoded built-in attribute. */
static size_t attribute_width(AttributeKind kind) {
  static const size_t widths[] = {0, 1, 1, 4, 8, 4, 8, 12};
  return widths[kind];
}

/** @brief Reads the Blender 5.x AttributeStorage layers in file order. */
static datamunge_status read_modern_attributes(datamunge_cad_BlendView mesh, SceneArray* attrs) {
  static const AttributeKind kinds[] = {
      ATTR_BOOL, ATTR_I8, ATTR_LEGACY, ATTR_I32, ATTR_I32X2, ATTR_F32, ATTR_F32X2, ATTR_F32X3};
  const datamunge_cad_BlendView storage = subview(mesh, "attribute_storage");
  const int64_t                 count   = field_int(storage, "dna_attributes_num", 0);
  const datamunge_cad_BlendView first =
      view_at(mesh, read_pointer(storage, "dna_attributes"), "Attribute");
  for (int64_t i = 0; first.file && i < count; ++i) {
    const datamunge_cad_BlendView a = datamunge_cad_blend_view_array(first, (size_t)i);
    if (!a.file)
      break;
    const int64_t type = field_int(a, "data_type", -1);
    if (type < 0 || type >= (int64_t)(sizeof(kinds) / sizeof(*kinds)) || kinds[type] == ATTR_LEGACY)
      continue;
    Attribute at = {
        .name    = pointer_string(mesh, read_pointer(a, "name")),
        .layout  = SIZE_MAX,
        .domain  = (int)field_int(a, "domain", 0),
        .kind    = kinds[type],
        .cd_type = -1,
        .single  = field_int(a, "storage_type", 0) != 0,
    };
    const datamunge_cad_BlendView storage_view =
        view_at(mesh, read_pointer(a, "data"), at.single ? "AttributeSingle" : "AttributeArray");
    const int64_t                   want  = at.single ? 1 : field_int(storage_view, "size", 0);
    size_t                          inner = 0;
    const datamunge_cad_BlendBlock* block =
        data_block(mesh, read_pointer(storage_view, "data"), &inner);
    if (!block)
      continue;
    at.stride              = attribute_width(at.kind);
    at.offset              = block->offset + inner;
    const size_t available = (block->len - inner) / at.stride;
    at.count               = want <= 0 ? 0 : (uint64_t)want < available ? (size_t)want : available;
    DATAMUNGE_TRY(append_array(attrs, &at, sizeof(at)));
  }
  return DATAMUNGE_OK;
}

/** @brief Maps older CustomData type numbers to their byte layouts. */
static AttributeKind custom_kind(int type) {
  switch (type) {
    case 10:
      return ATTR_F32;
    case 11:
      return ATTR_I32;
    case 45:
      return ATTR_I8;
    case 46:
      return ATTR_I32X2;
    case 48:
      return ATTR_F32X3;
    case 49:
      return ATTR_F32X2;
    case 50:
      return ATTR_BOOL;
    default:
      return ATTR_LEGACY;
  }
}

/** @brief Adds the CustomData layers of one legacy mesh domain. */
static datamunge_status read_custom_attributes(
    datamunge_cad_BlendView mesh,
    const char*             member,
    AttributeDomain         domain,
    SceneArray*             attrs) {
  const datamunge_cad_BlendView data  = subview(mesh, member);
  const int64_t                 count = field_int(data, "totlayer", 0);
  const datamunge_cad_BlendView first =
      view_at(mesh, read_pointer(data, "layers"), "CustomDataLayer");
  const datamunge_cad_BlendStruct* types      = datamunge_cad_blend_structs(mesh.file);
  const size_t                     type_count = datamunge_cad_blend_info(mesh.file).struct_count;
  for (int64_t i = 0; first.file && i < count; ++i) {
    const datamunge_cad_BlendView layer = datamunge_cad_blend_view_array(first, (size_t)i);
    if (!layer.file)
      break;
    size_t                          inner = 0;
    const datamunge_cad_BlendBlock* block = data_block(mesh, read_pointer(layer, "data"), &inner);
    if (!block)
      continue;
    Attribute at = {
        .name          = read_string(layer, "name"),
        .layout        = SIZE_MAX,
        .offset        = block->offset + inner,
        .domain        = domain,
        .cd_type       = (int)field_int(layer, "type", -1),
        .active_render = (int)field_int(layer, "active_rnd", 0),
    };
    at.kind = custom_kind(at.cd_type);
    if (at.kind == ATTR_LEGACY) {
      if (block->sdna >= type_count || !types[block->sdna].size)
        continue;
      at.layout = block->sdna;
      at.stride = types[at.layout].size;
    } else {
      at.stride = attribute_width(at.kind);
    }
    at.count = (block->len - inner) / at.stride;
    DATAMUNGE_TRY(append_array(attrs, &at, sizeof(at)));
  }
  return DATAMUNGE_OK;
}

/** @brief Finds the first attribute of the requested name, domain, and type. */
static const Attribute*
find_attribute(const SceneArray* attrs, const char* name, int domain, AttributeKind kind) {
  const Attribute* data = attrs->data;
  for (size_t i = 0; i < attrs->count; ++i) {
    if (data[i].domain == domain && data[i].kind == kind && text_is(data[i].name, name))
      return &data[i];
  }
  return NULL;
}

/** @brief Returns the absolute byte offset of an attribute value. */
static size_t attribute_element(const Attribute* attribute, size_t index) {
  return attribute->offset + (attribute->single ? 0 : index) * attribute->stride;
}

/** @brief Reads a legacy array from a pointer field or its first CustomData layer. */
static datamunge_cad_BlendView legacy_array(
    datamunge_cad_BlendView mesh,
    const char*             member,
    const char*             type,
    const SceneArray*       attrs,
    int                     domain,
    int                     cd_type,
    size_t                  need) {
  const size_t index = datamunge_cad_blend_find_struct(mesh.file, datamunge_text_of(type));
  if (index == SIZE_MAX)
    return (datamunge_cad_BlendView){0};
  const size_t stride = datamunge_cad_blend_structs(mesh.file)[index].size;
  if (!stride)
    return (datamunge_cad_BlendView){0};
  size_t                          inner = 0;
  const datamunge_cad_BlendBlock* block = data_block(mesh, read_pointer(mesh, member), &inner);
  if (block && (block->len - inner) / stride >= need) {
    return (datamunge_cad_BlendView){mesh.file, index, block->offset + inner, mesh.group};
  }
  const Attribute* data = attrs->data;
  for (size_t i = 0; i < attrs->count; ++i) {
    const Attribute* at = &data[i];
    if (at->domain != domain || at->cd_type != cd_type)
      continue;
    if (at->layout == index && at->count >= need) {
      return (datamunge_cad_BlendView){mesh.file, index, at->offset, mesh.group};
    }
    break;
  }
  return (datamunge_cad_BlendView){0};
}

/** @brief Decoded local-space mesh geometry shared by objects using the same Mesh. */
typedef struct Geometry {
  float*         positions;    /**< Three coordinates per vertex. */
  uint32_t*      face_start;   /**< Corner offsets, including the final end. */
  SceneArray     corners;      /**< One uint32_t vertex index per corner. */
  float*         uv;           /**< Two coordinates per corner, or NULL. */
  int*           material;     /**< Material slot index per face. */
  unsigned char* smooth;       /**< Nonzero for a smooth face. */
  size_t         vertex_count; /**< Number of local-space vertices. */
  size_t         face_count;   /**< Number of faces. */
} Geometry;

/** @brief Frees all channels of a decoded mesh, including a partial one. */
static void free_geometry(Geometry* g) {
  datamunge_free(g->positions);
  datamunge_free(g->face_start);
  datamunge_free(g->corners.data);
  datamunge_free(g->uv);
  datamunge_free(g->material);
  datamunge_free(g->smooth);
  *g = (Geometry){0};
}

/** @brief Allocates the channels required for the supplied number of faces. */
static datamunge_status allocate_faces(Geometry* g, size_t faces) {
  if (faces == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender face offsets too large");
  void* channel = NULL;
  DATAMUNGE_TRY(mesh_array(faces + 1, sizeof(*g->face_start), &channel));
  g->face_start = channel;
  DATAMUNGE_TRY(mesh_array(faces, sizeof(*g->material), &channel));
  g->material = channel;
  DATAMUNGE_TRY(mesh_array(faces, sizeof(*g->smooth), &channel));
  g->smooth     = channel;
  g->face_count = faces;
  return DATAMUNGE_OK;
}

/** @brief Appends reserved corner indices, enforcing the on-disk offset limit. */
static datamunge_status reserve_corners(Geometry* g, size_t extra) {
  if (extra > UINT32_MAX - g->corners.count) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender mesh has too many corners");
  }
  return reserve_array(&g->corners, g->corners.count + extra, sizeof(uint32_t));
}

/** @brief Reads face offsets and corner-to-vertex attributes in recent Blender files. */
static datamunge_status read_offset_faces(
    datamunge_cad_BlendView mesh,
    const SceneArray*       attrs,
    size_t                  faces,
    size_t                  corners,
    Geometry*               g) {
  if (!faces)
    return DATAMUNGE_OK;
  uint64_t pointer = read_pointer(mesh, "poly_offset_indices");
  if (!pointer)
    pointer = read_pointer(mesh, "face_offset_indices");
  const Attribute* vertices = find_attribute(attrs, ".corner_vert", CORNER_DOMAIN, ATTR_I32);
  if (!vertices || vertices->count < corners)
    return DATAMUNGE_OK;
  size_t                          inner = 0;
  const datamunge_cad_BlendBlock* block = data_block(mesh, pointer, &inner);
  if (!block || (block->len - inner) / 4 <= faces)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(allocate_faces(g, faces));
  DATAMUNGE_TRY(reserve_corners(g, corners));
  const size_t offset = block->offset + inner;
  for (size_t i = 0; i <= faces; ++i) {
    g->face_start[i] = (uint32_t)datamunge_cad_blend_unsigned(mesh.file, offset + 4 * i, 4);
  }
  uint32_t* indices = g->corners.data;
  for (size_t i = 0; i < corners; ++i) {
    indices[i] =
        (uint32_t)datamunge_cad_blend_unsigned(mesh.file, attribute_element(vertices, i), 4);
  }
  g->corners.count = corners;
  memset(g->material, 0, faces * sizeof(*g->material));
  memset(g->smooth, 1, faces);
  return DATAMUNGE_OK;
}

/** @brief Resolves the active legacy loop UV layer. */
static datamunge_cad_BlendView
legacy_uv(datamunge_cad_BlendView mesh, const SceneArray* attrs, size_t loops) {
  datamunge_cad_BlendView uv =
      legacy_array(mesh, "mloopuv", "MLoopUV", attrs, CORNER_DOMAIN, 16, loops);
  if (uv.file)
    return uv;
  const Attribute* data      = attrs->data;
  const Attribute* pick      = NULL;
  int              remaining = 0;
  for (size_t i = 0; i < attrs->count; ++i) {
    const Attribute* a = &data[i];
    if (a->domain != CORNER_DOMAIN || a->cd_type != 16 || a->count < loops)
      continue;
    if (!pick)
      remaining = a->active_render;
    pick = a;
    if (remaining <= 0)
      break;
    --remaining;
  }
  if (pick && pick->layout != SIZE_MAX) {
    uv = (datamunge_cad_BlendView){mesh.file, pick->layout, pick->offset, mesh.group};
  }
  return uv;
}

/** @brief Reads MPoly and MLoop arrays, remapping corner UVs in face order. */
static datamunge_status read_loop_faces(
    datamunge_cad_BlendView mesh,
    const SceneArray*       attrs,
    size_t                  faces,
    size_t                  loops,
    Geometry*               g) {
  if (!faces)
    return DATAMUNGE_OK;
  const datamunge_cad_BlendView polygons =
      legacy_array(mesh, "mpoly", "MPoly", attrs, FACE_DOMAIN, 25, faces);
  const datamunge_cad_BlendView vertices =
      legacy_array(mesh, "mloop", "MLoop", attrs, CORNER_DOMAIN, 26, loops);
  if (!polygons.file || !vertices.file)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(allocate_faces(g, faces));
  for (size_t i = 0; i < faces; ++i) {
    const datamunge_cad_BlendView p           = datamunge_cad_blend_view_array(polygons, i);
    const int64_t                 start       = field_int(p, "loopstart", 0);
    const int64_t                 saved_count = field_int(p, "totloop", 0);
    size_t                        count       = 0;
    if (start >= 0 && (uint64_t)start < loops && saved_count > 0) {
      const size_t available = loops - (size_t)start;
      count                  = (uint64_t)saved_count < available ? (size_t)saved_count : available;
    }
    g->face_start[i] = (uint32_t)g->corners.count;
    DATAMUNGE_TRY(reserve_corners(g, count));
    uint32_t* indices = g->corners.data;
    for (size_t j = 0; j < count; ++j) {
      const datamunge_cad_BlendView loop =
          datamunge_cad_blend_view_array(vertices, (size_t)start + j);
      indices[g->corners.count++] = (uint32_t)field_int(loop, "v", 0);
    }
    g->material[i] = (int)field_int(p, "mat_nr", 0);
    g->smooth[i]   = (unsigned char)(field_int(p, "flag", 0) & 1);
  }
  g->face_start[faces]             = (uint32_t)g->corners.count;
  const datamunge_cad_BlendView uv = legacy_uv(mesh, attrs, loops);
  if (g->corners.count && datamunge_cad_blend_view_has(uv, datamunge_text_of("uv"))) {
    void* channel = NULL;
    DATAMUNGE_TRY(mesh_array(g->corners.count, 2 * sizeof(*g->uv), &channel));
    g->uv = channel;
    for (size_t i = 0; i < faces; ++i) {
      const size_t                  begin = g->face_start[i], count = g->face_start[i + 1] - begin;
      const datamunge_cad_BlendView p     = datamunge_cad_blend_view_array(polygons, i);
      const size_t                  start = (size_t)field_int(p, "loopstart", 0);
      for (size_t j = 0; j < count; ++j) {
        const datamunge_cad_BlendView v = datamunge_cad_blend_view_array(uv, start + j);
        g->uv[2 * (begin + j)]          = (float)read_real(v, "uv", 0, 0);
        g->uv[2 * (begin + j) + 1]      = (float)read_real(v, "uv", 0, 1);
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Reads the pre-MPoly MFace and MTFace mesh channels. */
static datamunge_status read_tessellated_faces(
    datamunge_cad_BlendView mesh,
    const SceneArray*       attrs,
    size_t                  faces,
    Geometry*               g) {
  if (!faces)
    return DATAMUNGE_OK;
  const datamunge_cad_BlendView polygons =
      legacy_array(mesh, "mface", "MFace", attrs, TESS_DOMAIN, 4, faces);
  if (!polygons.file)
    return DATAMUNGE_OK;
  const datamunge_cad_BlendView uv =
      legacy_array(mesh, "mtface", "MTFace", attrs, TESS_DOMAIN, 5, faces);
  DATAMUNGE_TRY(allocate_faces(g, faces));
  for (size_t i = 0; i < faces; ++i) {
    const datamunge_cad_BlendView face       = datamunge_cad_blend_view_array(polygons, i);
    const uint32_t                vertices[] = {
        (uint32_t)field_int(face, "v1", 0),
        (uint32_t)field_int(face, "v2", 0),
        (uint32_t)field_int(face, "v3", 0),
        (uint32_t)field_int(face, "v4", 0)};
    const size_t count = vertices[3] ? 4 : 3;
    g->face_start[i]   = (uint32_t)g->corners.count;
    DATAMUNGE_TRY(reserve_corners(g, count));
    memcpy((uint32_t*)g->corners.data + g->corners.count, vertices, count * sizeof(uint32_t));
    g->corners.count += count;
    g->material[i] = (int)field_int(face, "mat_nr", 0);
    g->smooth[i]   = (unsigned char)(field_int(face, "flag", 0) & 1);
  }
  g->face_start[faces] = (uint32_t)g->corners.count;
  if (uv.file) {
    void* channel = NULL;
    DATAMUNGE_TRY(mesh_array(g->corners.count, 2 * sizeof(*g->uv), &channel));
    g->uv = channel;
    for (size_t i = 0; i < faces; ++i) {
      const datamunge_cad_BlendView t     = datamunge_cad_blend_view_array(uv, i);
      const size_t                  begin = g->face_start[i], count = g->face_start[i + 1] - begin;
      for (size_t j = 0; j < 2 * count; ++j)
        g->uv[2 * begin + j] = (float)read_real(t, "uv", 0, j);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Checks whether this modern layer can supply a complete public UV map. */
static int uv_candidate(const Attribute* a, size_t corners) {
  return a->domain == CORNER_DOMAIN && a->kind == ATTR_F32X2 &&
         (!a->name.size || a->name.data[0] != '.') && a->count >= corners;
}

/** @brief Picks Blender's named or legacy active-render UV map. */
static const Attribute*
choose_uv(datamunge_cad_BlendView mesh, const SceneArray* attrs, size_t corners) {
  datamunge_text wanted = pointer_string(mesh, read_pointer(mesh, "default_uv_map_attribute"));
  if (!wanted.size)
    wanted = pointer_string(mesh, read_pointer(mesh, "active_uv_map_attribute"));
  const Attribute* data     = attrs->data;
  const Attribute* named    = NULL;
  const Attribute* fallback = NULL;
  int              rank     = 0;
  for (size_t i = 0; i < attrs->count; ++i) {
    const Attribute* a = &data[i];
    if (!uv_candidate(a, corners))
      continue;
    if (!fallback) {
      rank     = a->cd_type < 0 ? 0 : a->active_render;
      fallback = a;
    } else if (rank > 0) {
      fallback = a;
      --rank;
    }
    if (wanted.size && a->name.size == wanted.size &&
        memcmp(a->name.data, wanted.data, wanted.size) == 0)
      named = a;
  }
  return named ? named : fallback;
}

/** @brief Overrides legacy per-face channels and fills missing UVs from modern layers. */
static datamunge_status
apply_attributes(datamunge_cad_BlendView mesh, const SceneArray* attrs, Geometry* g) {
  const Attribute* mat = find_attribute(attrs, "material_index", FACE_DOMAIN, ATTR_I32);
  if (mat && (mat->single || mat->count >= g->face_count)) {
    for (size_t i = 0; i < g->face_count; ++i) {
      g->material[i] = (int)datamunge_cad_blend_signed(mesh.file, attribute_element(mat, i), 4);
    }
  }
  const Attribute* sharp = find_attribute(attrs, "sharp_face", FACE_DOMAIN, ATTR_BOOL);
  if (sharp && (sharp->single || sharp->count >= g->face_count)) {
    for (size_t i = 0; i < g->face_count; ++i) {
      g->smooth[i] = !datamunge_cad_blend_unsigned(mesh.file, attribute_element(sharp, i), 1);
    }
  }
  if (!g->uv && g->corners.count) {
    const Attribute* uv = choose_uv(mesh, attrs, g->corners.count);
    if (uv) {
      void* channel = NULL;
      DATAMUNGE_TRY(mesh_array(g->corners.count, 2 * sizeof(*g->uv), &channel));
      g->uv = channel;
      for (size_t i = 0; i < g->corners.count; ++i) {
        const size_t offset = attribute_element(uv, i);
        g->uv[2 * i]        = datamunge_cad_blend_float(mesh.file, offset);
        g->uv[2 * i + 1]    = datamunge_cad_blend_float(mesh.file, offset + 4);
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Reads a nonnegative mesh count, rejecting unrepresentable channel sizes. */
static datamunge_status mesh_count(datamunge_cad_BlendView mesh, const char* field, size_t* count) {
  const int64_t saved = field_int(mesh, field, 0);
  if (saved > (int64_t)UINT32_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender mesh channel too large");
  *count = saved > 0 ? (size_t)saved : 0;
  return DATAMUNGE_OK;
}

/** @brief Reads the mesh channels and reports any geometry diagnostic to the caller. */
static datamunge_status decode_channels(
    datamunge_cad_BlendView mesh,
    const SceneArray*       attrs,
    Geometry*               g,
    const char**            warning) {
  size_t vertices = 0, faces = 0, loops = 0, tess = 0;
  DATAMUNGE_TRY(mesh_count(mesh, "totvert", &vertices));
  DATAMUNGE_TRY(mesh_count(mesh, "totpoly", &faces));
  DATAMUNGE_TRY(mesh_count(mesh, "totloop", &loops));
  DATAMUNGE_TRY(mesh_count(mesh, "totface", &tess));
  if (!vertices)
    return DATAMUNGE_OK;

  const Attribute* positions = find_attribute(attrs, "position", POINT_DOMAIN, ATTR_F32X3);
  if (positions && positions->count < vertices)
    positions = NULL;
  datamunge_cad_BlendView legacy = {0};
  if (!positions) {
    legacy = legacy_array(mesh, "mvert", "MVert", attrs, POINT_DOMAIN, 0, vertices);
    if (!legacy.file) {
      *warning = ": mesh has no readable vertex positions";
      return DATAMUNGE_OK;
    }
  }
  void* channel = NULL;
  DATAMUNGE_TRY(mesh_array(vertices, 3 * sizeof(*g->positions), &channel));
  g->positions    = channel;
  g->vertex_count = vertices;
  for (size_t i = 0; i < vertices; ++i) {
    if (positions) {
      const size_t offset = attribute_element(positions, i);
      for (size_t k = 0; k < 3; ++k)
        g->positions[3 * i + k] = datamunge_cad_blend_float(mesh.file, offset + 4 * k);
    } else {
      const datamunge_cad_BlendView v = datamunge_cad_blend_view_array(legacy, i);
      for (size_t k = 0; k < 3; ++k)
        g->positions[3 * i + k] = (float)read_real(v, "co", 0, k);
    }
  }
  DATAMUNGE_TRY(read_offset_faces(mesh, attrs, faces, loops, g));
  if (!g->face_count)
    DATAMUNGE_TRY(read_loop_faces(mesh, attrs, faces, loops, g));
  if (!g->face_count)
    DATAMUNGE_TRY(read_tessellated_faces(mesh, attrs, tess, g));
  if (!g->face_count) {
    if (faces || tess)
      *warning = ": mesh faces could not be read";
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(apply_attributes(mesh, attrs, g));

  const uint32_t* indices = g->corners.data;
  for (size_t i = 0; i < g->corners.count; ++i) {
    if (indices[i] >= vertices) {
      *warning = ": mesh has out-of-range vertex indices";
      return DATAMUNGE_OK;
    }
  }
  for (size_t i = 0; i < g->face_count; ++i) {
    if (g->face_start[i] > g->face_start[i + 1] || g->face_start[i + 1] > g->corners.count) {
      *warning = ": mesh has inconsistent face offsets";
      break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Decodes one shared mesh and releases its intermediate attribute directory. */
static datamunge_status
decode_geometry(datamunge_cad_BlendView mesh, Geometry* g, const char** warning) {
  SceneArray       attrs  = {0};
  datamunge_status status = read_modern_attributes(mesh, &attrs);
  if (status == DATAMUNGE_OK)
    status = read_custom_attributes(mesh, "vdata", POINT_DOMAIN, &attrs);
  if (status == DATAMUNGE_OK)
    status = read_custom_attributes(mesh, "edata", EDGE_DOMAIN, &attrs);
  if (status == DATAMUNGE_OK)
    status = read_custom_attributes(mesh, "pdata", FACE_DOMAIN, &attrs);
  if (status == DATAMUNGE_OK)
    status = read_custom_attributes(mesh, "ldata", CORNER_DOMAIN, &attrs);
  if (status == DATAMUNGE_OK)
    status = read_custom_attributes(mesh, "fdata", TESS_DOMAIN, &attrs);
  if (status == DATAMUNGE_OK)
    status = decode_channels(mesh, &attrs, g, warning);
  datamunge_free(attrs.data);
  if (status != DATAMUNGE_OK || *warning || !g->face_count)
    free_geometry(g);
  return status;
}

/** @brief One entry mapping a saved address or file offset to an array index. */
typedef struct SceneIndexEntry {
  uint64_t key;        /**< File offset or saved address. */
  size_t   index_next; /**< Stored index plus one. Zero denotes an empty slot. */
} SceneIndexEntry;

/** @brief Open-addressed index used for shared geometry and materials. */
typedef struct SceneIndex {
  SceneIndexEntry* data;     /**< Owned slots. */
  size_t           capacity; /**< Zero or a power of two. */
  size_t           count;    /**< Occupied slots. */
} SceneIndex;

/** @brief Locates an occupied slot for the key, or its first empty slot. */
static SceneIndexEntry* scene_index_slot(SceneIndexEntry* entries, size_t capacity, uint64_t key) {
  const uint64_t hash = key * UINT64_C(0x9e3779b97f4a7c15);
  const size_t   mask = capacity - 1;
  size_t         i    = (size_t)(hash ^ (hash >> 32)) & mask;
  while (entries[i].index_next && entries[i].key != key)
    i = (i + 1) & mask;
  return &entries[i];
}

/** @brief Looks up a key without allocating. */
static size_t find_index(const SceneIndex* map, uint64_t key) {
  if (!map->capacity)
    return SIZE_MAX;
  const SceneIndexEntry* entry = scene_index_slot(map->data, map->capacity, key);
  return entry->index_next ? entry->index_next - 1 : SIZE_MAX;
}

/** @brief Adds a previously unseen key and its array index. */
static datamunge_status append_index(SceneIndex* map, uint64_t key, size_t index) {
  if (map->count >= map->capacity / 2) {
    if (map->capacity > SIZE_MAX / (2 * sizeof(*map->data))) {
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender scene index too large");
    }
    const size_t     capacity = map->capacity ? 2 * map->capacity : 16;
    SceneIndexEntry* data     = datamunge_calloc(capacity, sizeof(*data));
    if (!data)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender scene index");
    for (size_t i = 0; i < map->capacity; ++i) {
      const SceneIndexEntry entry = map->data[i];
      if (entry.index_next)
        *scene_index_slot(data, capacity, entry.key) = entry;
    }
    datamunge_free(map->data);
    map->data     = data;
    map->capacity = capacity;
  }
  *scene_index_slot(map->data, map->capacity, key) = (SceneIndexEntry){key, index + 1};
  ++map->count;
  return DATAMUNGE_OK;
}

/** @brief Owned importer result, including the file behind borrowed materials. */
struct datamunge_cad_BlendScene {
  datamunge_cad_BlendFile* file;          /**< File backing all borrowed material spans. */
  SceneArray               parts;         /**< Array of datamunge_cad_BlendPart records. */
  SceneArray               materials;     /**< Array of datamunge_cad_BlendMaterial records. */
  SceneArray               warnings;      /**< Array of owned C strings. */
  int                      missing_types; /**< Missing required SDNA types. */
};

/** @brief Scene-level working state, freed when extraction finishes. */
typedef struct SceneExtractor {
  datamunge_cad_BlendScene* scene;     /**< Destination holding persistent results. */
  datamunge_text            base_dir;  /**< Directory for resolving relative paths. */
  SceneArray                geometry;  /**< Owned local-space geometry, indexed by mesh offset. */
  SceneIndex                meshes;    /**< Offset-to-geometry index. */
  SceneIndex                materials; /**< Material key-to-result index. */
  datamunge_cad_BlendTransforms* transforms; /**< World matrix cache. */
} SceneExtractor;

/** @brief Adds an owned warning, discarding an exact duplicate. */
static datamunge_status add_warning(datamunge_cad_BlendScene* scene, char* message) {
  const char* const* warnings = scene->warnings.data;
  for (size_t i = 0; i < scene->warnings.count; ++i) {
    if (strcmp(warnings[i], message) == 0) {
      datamunge_free(message);
      return DATAMUNGE_OK;
    }
  }
  const char*            stored = message;
  const datamunge_status status = append_array(&scene->warnings, &stored, sizeof(stored));
  if (status != DATAMUNGE_OK)
    datamunge_free(message);
  return status;
}

/** @brief Copies and adds a warning whose text has no dynamic components. */
static datamunge_status warn_literal(SceneExtractor* ex, const char* message) {
  char* copy = NULL;
  DATAMUNGE_TRY(datamunge_text_dup(datamunge_text_of(message), &copy));
  return add_warning(ex->scene, copy);
}

/** @brief Formats a warning containing an object's name and optional detail. */
static datamunge_status
warn_object(SceneExtractor* ex, datamunge_text name, const char* message, datamunge_text detail) {
  datamunge_text_buffer buffer = {0};
  datamunge_text_append(&buffer, datamunge_text_of("object "));
  datamunge_text_append(&buffer, name);
  datamunge_text_append(&buffer, datamunge_text_of(message));
  datamunge_text_append(&buffer, detail);
  char* copy = NULL;
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &copy));
  return add_warning(ex->scene, copy);
}

/** @brief Reports the object's saved modifiers, without evaluating them. */
static datamunge_status
warn_modifiers(SceneExtractor* ex, datamunge_cad_BlendView object, datamunge_text name) {
  uint64_t              pointer = read_pointer(subview(object, "modifiers"), "first");
  datamunge_text_buffer detail  = {0};
  int                   seen    = 0;
  for (unsigned i = 0; pointer && i < 100000; ++i) {
    const datamunge_cad_BlendView modifier = view_at(object, pointer, "ModifierData");
    if (!modifier.file)
      break;
    if (detail.size)
      datamunge_text_append(&detail, datamunge_text_of(", "));
    datamunge_text_append(&detail, read_string(modifier, "name"));
    seen    = 1;
    pointer = read_pointer(modifier, "next");
  }
  datamunge_status status = DATAMUNGE_OK;
  if (seen) {
    datamunge_text_append(&detail, datamunge_text_of(")"));
    status = detail.failed
                 ? datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender modifier warning")
                 : warn_object(
                       ex,
                       name,
                       ": modifiers not applied (",
                       datamunge_text_n(detail.data, detail.size));
  }
  datamunge_text_buffer_free(&detail);
  return status;
}

/** @brief Finds a shared mesh or decodes it once and records its initial diagnostic. */
static datamunge_status scene_geometry(
    SceneExtractor*         ex,
    datamunge_cad_BlendView mesh,
    datamunge_text          name,
    const Geometry**        out) {
  size_t index = find_index(&ex->meshes, (uint64_t)mesh.offset);
  if (index == SIZE_MAX) {
    index                = ex->geometry.count;
    Geometry    geometry = {0};
    const char* warning  = NULL;
    DATAMUNGE_TRY(decode_geometry(mesh, &geometry, &warning));
    const datamunge_status status = append_array(&ex->geometry, &geometry, sizeof(geometry));
    if (status != DATAMUNGE_OK) {
      free_geometry(&geometry);
      return status;
    }
    DATAMUNGE_TRY(append_index(&ex->meshes, (uint64_t)mesh.offset, index));
    if (warning)
      DATAMUNGE_TRY(warn_object(ex, name, warning, datamunge_text_n(NULL, 0)));
  }
  *out = (const Geometry*)ex->geometry.data + index;
  return DATAMUNGE_OK;
}

/** @brief Resolves one material, assigning indices in discovery order. */
static datamunge_status
scene_material(SceneExtractor* ex, datamunge_cad_BlendView owner, uint64_t pointer, int* out) {
  const datamunge_cad_BlendView material = view_at(owner, pointer, "Material");
  const uint64_t key   = material.file ? material.offset : (UINT64_C(1) << 63) | pointer;
  size_t         index = find_index(&ex->materials, key);
  if (index == SIZE_MAX) {
    index = ex->scene->materials.count;
    if (index >= INT_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many Blender materials");
    datamunge_cad_BlendMaterial value;
    DATAMUNGE_TRY(datamunge_cad_blend_material(material, ex->base_dir, &value));
    const datamunge_status status = append_array(&ex->scene->materials, &value, sizeof(value));
    if (status != DATAMUNGE_OK) {
      datamunge_free(value.image_path);
      return status;
    }
    DATAMUNGE_TRY(append_index(&ex->materials, key, index));
    if (!material.file) {
      DATAMUNGE_TRY(warn_literal(
          ex, "some materials are linked from other .blend libraries; using a default colour"));
    }
  }
  *out = (int)index;
  return DATAMUNGE_OK;
}

/** @brief A borrowed array of saved pointers bounded by its containing block. */
typedef struct PointerArray {
  size_t offset; /**< Absolute offset of its first pointer. */
  size_t count;  /**< Number of pointers in the block. */
} PointerArray;

/** @brief Bounds a saved pointer array once for the material-slot loop. */
static PointerArray material_array(datamunge_cad_BlendView owner, size_t width) {
  size_t                          inner = 0;
  const datamunge_cad_BlendBlock* block = data_block(owner, read_pointer(owner, "mat"), &inner);
  return block ? (PointerArray){block->offset + inner, (block->len - inner) / width}
               : (PointerArray){0};
}

/** @brief Resolves the precedence and scene index of every material slot. */
static datamunge_status read_slots(
    SceneExtractor*         ex,
    datamunge_cad_BlendView object,
    datamunge_cad_BlendView mesh,
    size_t                  slots,
    int*                    materials) {
  const size_t                    width       = datamunge_cad_blend_info(object.file).pointer_size;
  const PointerArray              object_mats = material_array(object, width);
  const PointerArray              mesh_mats   = material_array(mesh, width);
  size_t                          inner       = 0;
  const datamunge_cad_BlendBlock* bits =
      data_block(object, read_pointer(object, "matbits"), &inner);
  const char*    data     = datamunge_cad_blend_bytes(object.file).data;
  const uint64_t colbits  = (uint64_t)field_int(object, "colbits", 0);
  const int      old_bits = !datamunge_cad_blend_view_has(object, datamunge_text_of("matbits"));
  for (size_t i = 0; i < slots; ++i) {
    const int      linked = bits ? i < bits->len - inner && data[bits->offset + inner + i] != 0
                                 : old_bits && i < 32 && ((colbits >> i) & 1);
    const uint64_t ob =
        i < object_mats.count
            ? datamunge_cad_blend_unsigned(object.file, object_mats.offset + i * width, width)
            : 0;
    const uint64_t me = i < mesh_mats.count ? datamunge_cad_blend_unsigned(
                                                  mesh.file, mesh_mats.offset + i * width, width)
                                            : 0;
    materials[i]      = -1;
    if (ob && (linked || !me)) {
      DATAMUNGE_TRY(scene_material(ex, object, ob, &materials[i]));
    } else if (me) {
      DATAMUNGE_TRY(scene_material(ex, mesh, me, &materials[i]));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Vertex identity for smoothing and UV seam splitting within a material slot. */
typedef struct CornerKey {
  uint32_t vertex; /**< Index in the source mesh. */
  uint32_t face;   /**< Face index for flat shading, or UINT32_MAX for smooth shading. */
  uint32_t u;      /**< Raw bits of the saved U coordinate. */
  uint32_t v;      /**< Raw bits of the saved V coordinate. */
} CornerKey;

/** @brief A previously emitted vertex in a material slot. */
typedef struct CornerEntry {
  CornerKey key;        /**< Identity of the corner vertex. */
  uint32_t  index_next; /**< Output index plus one, zero for empty. */
} CornerEntry;

/** @brief Independent vertex and triangle buffers for one material slot. */
typedef struct PartBuilder {
  SceneArray   positions; /**< Array of position triples. */
  SceneArray   normals;   /**< Array of normal triples. */
  SceneArray   uv;        /**< Optional array of UV pairs. */
  SceneArray   indices;   /**< Array of triangle indices. */
  CornerEntry* corners;   /**< Open-addressed vertex identity table. */
  size_t       capacity;  /**< Number of corner table entries. */
} PartBuilder;

/** @brief Hashes the source vertex, flat face, and exact texture coordinate bits. */
static size_t corner_hash(CornerKey key) {
  uint64_t h = key.vertex * UINT64_C(0x9E3779B97F4A7C15);
  h ^= ((uint64_t)key.face + UINT64_C(0x632BE59BD9B4E019)) * UINT64_C(0xBF58476D1CE4E5B9);
  h ^= ((uint64_t)key.u << 32 | key.v) * UINT64_C(0x94D049BB133111EB);
  return (size_t)(h ^ (h >> 31));
}

/** @brief Finds a matching corner or the first empty lookup slot. */
static CornerEntry* corner_slot(CornerEntry* data, size_t capacity, CornerKey key) {
  const size_t mask = capacity - 1;
  size_t       slot = corner_hash(key) & mask;
  for (;;) {
    CornerEntry* e = &data[slot];
    if (!e->index_next || (e->key.vertex == key.vertex && e->key.face == key.face &&
                           e->key.u == key.u && e->key.v == key.v))
      return e;
    slot = (slot + 1) & mask;
  }
}

/** @brief Makes room for another corner while keeping the table at most half full. */
static datamunge_status grow_corners(PartBuilder* part) {
  if (part->capacity > SIZE_MAX / (2 * sizeof(*part->corners))) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender vertex index too large");
  }
  const size_t capacity = part->capacity ? 2 * part->capacity : 16;
  CornerEntry* data     = datamunge_calloc(capacity, sizeof(*data));
  if (!data)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender vertex index");
  for (size_t i = 0; i < part->capacity; ++i) {
    const CornerEntry entry = part->corners[i];
    if (entry.index_next)
      *corner_slot(data, capacity, entry.key) = entry;
  }
  datamunge_free(part->corners);
  part->corners  = data;
  part->capacity = capacity;
  return DATAMUNGE_OK;
}

/** @brief Shared channel data used by the object triangulator. */
typedef struct MeshEmission {
  const Geometry*                     geometry;     /**< Local-space geometry. */
  const datamunge_cad_BlendTransform* transform;    /**< Position and normal transforms. */
  double*                             face_normals; /**< Three Newell normal components per face. */
  double* vertex_normals;                           /**< Three accumulated components per vertex. */
} MeshEmission;

/** @brief Computes Newell face normals and area-weighted vertex normals in file order. */
static void accumulate_normals(MeshEmission* emission) {
  const Geometry* g       = emission->geometry;
  const uint32_t* indices = g->corners.data;
  for (size_t i = 0; i < g->face_count; ++i) {
    double         n[3] = {0, 0, 0};
    const uint32_t s = g->face_start[i], e = g->face_start[i + 1];
    for (uint32_t c = s; c < e; ++c) {
      const float* a = g->positions + 3 * (size_t)indices[c];
      const float* b = g->positions + 3 * (size_t)indices[c + 1 < e ? c + 1 : s];
      n[0] += (double)((a[1] - b[1]) * (a[2] + b[2]));
      n[1] += (double)((a[2] - b[2]) * (a[0] + b[0]));
      n[2] += (double)((a[0] - b[0]) * (a[1] + b[1]));
    }
    memcpy(emission->face_normals + 3 * i, n, sizeof(n));
    for (uint32_t c = s; c < e; ++c) {
      double* vertex = emission->vertex_normals + 3 * (size_t)indices[c];
      for (size_t k = 0; k < 3; ++k)
        vertex[k] += n[k];
    }
  }
}

/** @brief Emits or reuses one vertex, converting coordinates to Y-up and flipping V. */
static datamunge_status emit_vertex(
    const MeshEmission* emission,
    PartBuilder*        part,
    uint32_t            corner,
    uint32_t            face,
    uint32_t*           out) {
  const Geometry* g       = emission->geometry;
  const uint32_t* indices = g->corners.data;
  const size_t    vertex  = indices[corner];
  const int       smooth  = g->smooth[face];
  CornerKey       key     = {(uint32_t)vertex, smooth ? UINT32_MAX : face, 0, 0};
  float           uv[2];
  if (g->uv) {
    const float* saved = g->uv + 2 * (size_t)corner;
    memcpy(&key.u, &saved[0], sizeof(key.u));
    memcpy(&key.v, &saved[1], sizeof(key.v));
    uv[0] = saved[0];
    uv[1] = 1.0f - saved[1];
  }
  if (part->capacity) {
    const CornerEntry* existing = corner_slot(part->corners, part->capacity, key);
    if (existing->index_next) {
      *out = existing->index_next - 1;
      return DATAMUNGE_OK;
    }
  }
  const size_t index = part->positions.count;
  if (index >= UINT32_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many Blender vertices");
  if (index >= part->capacity / 2)
    DATAMUNGE_TRY(grow_corners(part));

  const double (*world)[4]  = emission->transform->world;
  const double (*normal)[3] = emission->transform->normal;
  const float*  src         = g->positions + 3 * vertex;
  const double* n =
      smooth ? emission->vertex_normals + 3 * vertex : emission->face_normals + 3 * (size_t)face;
  double w[3], wn[3];
  for (size_t r = 0; r < 3; ++r) {
    w[r] = world[0][r] * (double)src[0] + world[1][r] * (double)src[1] +
           world[2][r] * (double)src[2] + world[3][r];
    wn[r] = normal[0][r] * n[0] + normal[1][r] * n[1] + normal[2][r] * n[2];
  }
  const double len = sqrt(wn[0] * wn[0] + wn[1] * wn[1] + wn[2] * wn[2]);
  if (len > 1e-20) {
    for (size_t r = 0; r < 3; ++r)
      wn[r] /= len;
  } else {
    wn[0] = 0;
    wn[1] = 0;
    wn[2] = 1;
  }
  const float position[]  = {(float)w[0], (float)w[2], (float)-w[1]};
  const float direction[] = {(float)wn[0], (float)wn[2], (float)-wn[1]};
  DATAMUNGE_TRY(append_array(&part->positions, position, sizeof(position)));
  DATAMUNGE_TRY(append_array(&part->normals, direction, sizeof(direction)));
  if (g->uv)
    DATAMUNGE_TRY(append_array(&part->uv, uv, sizeof(uv)));
  *corner_slot(part->corners, part->capacity, key) = (CornerEntry){key, (uint32_t)index + 1};
  *out                                             = (uint32_t)index;
  return DATAMUNGE_OK;
}

/** @brief Fans polygon corners into triangles grouped by material slot. */
static datamunge_status
triangulate(const MeshEmission* emission, PartBuilder* parts, size_t slots) {
  const Geometry* g = emission->geometry;
  for (size_t i = 0; i < g->face_count; ++i) {
    const uint32_t start = g->face_start[i], end = g->face_start[i + 1];
    if (end - start < 3)
      continue;
    const int      material = g->material[i];
    const size_t   clamped  = material < 0 ? 0 : (size_t)material;
    PartBuilder*   part     = &parts[clamped < slots ? clamped : slots - 1];
    const uint32_t face     = (uint32_t)i;
    uint32_t       a;
    DATAMUNGE_TRY(emit_vertex(emission, part, start, face, &a));
    for (uint32_t corner = start + 1; corner + 1 < end; ++corner) {
      uint32_t b, c;
      DATAMUNGE_TRY(emit_vertex(emission, part, corner, face, &b));
      DATAMUNGE_TRY(emit_vertex(emission, part, corner + 1, face, &c));
      if (part->indices.count > SIZE_MAX - 3) {
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many Blender triangle indices");
      }
      DATAMUNGE_TRY(reserve_array(&part->indices, part->indices.count + 3, sizeof(uint32_t)));
      uint32_t* data              = part->indices.data;
      data[part->indices.count++] = a;
      data[part->indices.count++] = emission->transform->reversed ? c : b;
      data[part->indices.count++] = emission->transform->reversed ? b : c;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Releases storage still owned by a triangulation builder. */
static void free_builder(PartBuilder* builder) {
  datamunge_free(builder->positions.data);
  datamunge_free(builder->normals.data);
  datamunge_free(builder->uv.data);
  datamunge_free(builder->indices.data);
  datamunge_free(builder->corners);
}

/** @brief Builds the object name and optional material-name or numeric suffix. */
static datamunge_status part_name(
    const datamunge_cad_BlendScene* scene,
    datamunge_text                  name,
    size_t                          slot,
    int                             material,
    int                             split,
    char**                          out) {
  if (!split)
    return datamunge_text_dup(name, out);
  datamunge_text_buffer buffer = {0};
  datamunge_text_append(&buffer, name);
  datamunge_text_append(&buffer, datamunge_text_of("."));
  if (material >= 0) {
    const datamunge_cad_BlendMaterial* materials = scene->materials.data;
    datamunge_text_append(&buffer, materials[material].name);
  } else {
    datamunge_text_appendf(&buffer, "%zu", slot);
  }
  return datamunge_text_take(&buffer, out);
}

/** @brief Transfers the completed parts to the scene in ascending slot order. */
static datamunge_status publish_parts(
    datamunge_cad_BlendScene* scene,
    datamunge_text            name,
    PartBuilder*              builders,
    const int*                materials,
    size_t                    slots) {
  size_t count = 0;
  for (size_t i = 0; i < slots; ++i)
    count += builders[i].indices.count != 0;
  for (size_t i = 0; i < slots; ++i) {
    PartBuilder* builder = &builders[i];
    if (!builder->indices.count)
      continue;
    char* full_name = NULL;
    DATAMUNGE_TRY(part_name(scene, name, i, materials[i], count > 1, &full_name));
    const datamunge_cad_BlendPart part = {
        .name         = full_name,
        .positions    = builder->positions.data,
        .normals      = builder->normals.data,
        .texcoords    = builder->uv.data,
        .indices      = builder->indices.data,
        .vertex_count = builder->positions.count,
        .index_count  = builder->indices.count,
        .material     = materials[i],
    };
    const datamunge_status status = append_array(&scene->parts, &part, sizeof(part));
    if (status != DATAMUNGE_OK) {
      datamunge_free(full_name);
      return status;
    }
    builder->positions.data = NULL;
    builder->normals.data   = NULL;
    builder->uv.data        = NULL;
    builder->indices.data   = NULL;
  }
  return DATAMUNGE_OK;
}

/** @brief Builds world-space vertex and index channels from one object's mesh. */
static datamunge_status emit_parts(
    datamunge_cad_BlendScene*           scene,
    datamunge_text                      name,
    const Geometry*                     geometry,
    const datamunge_cad_BlendTransform* transform,
    const int*                          materials,
    size_t                              slots) {
  if (slots > SIZE_MAX / sizeof(PartBuilder) ||
      geometry->face_count > SIZE_MAX - geometry->vertex_count ||
      geometry->face_count + geometry->vertex_count > SIZE_MAX / (3 * sizeof(double))) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Blender mesh output too large");
  }
  PartBuilder*     builders = datamunge_calloc(slots, sizeof(*builders));
  const size_t     normals  = geometry->face_count + geometry->vertex_count;
  double*          channels = datamunge_calloc(normals, 3 * sizeof(*channels));
  datamunge_status status;
  if (!builders || !channels) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender mesh output");
  } else {
    MeshEmission emission = {geometry, transform, channels, channels + geometry->face_count * 3};
    accumulate_normals(&emission);
    status = triangulate(&emission, builders, slots);
    if (status == DATAMUNGE_OK)
      status = publish_parts(scene, name, builders, materials, slots);
    for (size_t i = 0; i < slots; ++i)
      free_builder(&builders[i]);
  }
  datamunge_free(builders);
  datamunge_free(channels);
  return status;
}

/** @brief Resolves material slots and world transforms before triangulating a mesh instance. */
static datamunge_status emit_object(
    SceneExtractor*         ex,
    datamunge_cad_BlendView object,
    datamunge_cad_BlendView mesh,
    datamunge_text          name,
    const Geometry*         geometry) {
  int64_t       count        = field_int(mesh, "totcol", 0);
  const int64_t object_count = field_int(object, "totcol", 0);
  if (count < object_count)
    count = object_count;
  if (count < 1)
    count = 1;
  if (count > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many Blender material slots");
  const size_t slots   = (size_t)count;
  void*        storage = NULL;
  DATAMUNGE_TRY(mesh_array(slots, sizeof(int), &storage));
  int*             materials = storage;
  datamunge_status status    = read_slots(ex, object, mesh, slots, materials);
  if (status == DATAMUNGE_OK && !ex->transforms)
    status = datamunge_cad_blend_transforms_create(&ex->transforms);
  datamunge_cad_BlendTransform transform = {0};
  if (status == DATAMUNGE_OK)
    status = datamunge_cad_blend_transform(ex->transforms, object, &transform);
  if (status == DATAMUNGE_OK && transform.unsupported_parent) {
    status = warn_literal(
        ex, "objects parented to bones/vertices are placed relative to the parent object");
  }
  if (status == DATAMUNGE_OK)
    status = emit_parts(ex->scene, name, geometry, &transform, materials, slots);
  datamunge_free(materials);
  return status;
}

/** @brief Validates an object and dispatches supported mesh instances for extraction. */
static datamunge_status extract_object(SceneExtractor* ex, datamunge_cad_BlendView object) {
  const datamunge_text name = id_name(object);
  if (read_pointer(subview(object, "id"), "lib")) {
    return warn_object(
        ex, name, " is linked from another .blend library and was skipped", (datamunge_text){0});
  }
  if (field_int(object, "type", 0) != 1)
    return DATAMUNGE_OK;
  const datamunge_cad_BlendView mesh = view_at(object, read_pointer(object, "data"), "Mesh");
  if (!mesh.file)
    return DATAMUNGE_OK;
  if (read_pointer(subview(mesh, "id"), "lib")) {
    return warn_object(
        ex,
        name,
        " uses a mesh linked from another .blend library and was skipped",
        (datamunge_text){0});
  }
  DATAMUNGE_TRY(warn_modifiers(ex, object, name));
  const Geometry* geometry = NULL;
  DATAMUNGE_TRY(scene_geometry(ex, mesh, name, &geometry));
  if (!geometry->face_count)
    return DATAMUNGE_OK;
  return emit_object(ex, object, mesh, name, geometry);
}

datamunge_cad_BlendSceneData datamunge_cad_blend_scene_data(const datamunge_cad_BlendScene* scene) {
  if (!scene)
    return (datamunge_cad_BlendSceneData){.compression = ""};
  const datamunge_cad_BlendInfo info = datamunge_cad_blend_info(scene->file);
  return (datamunge_cad_BlendSceneData){
      .version        = info.version,
      .compression    = info.compression,
      .missing_types  = scene->missing_types,
      .parts          = scene->parts.data,
      .part_count     = scene->parts.count,
      .materials      = scene->materials.data,
      .material_count = scene->materials.count,
      .warnings       = scene->warnings.data,
      .warning_count  = scene->warnings.count,
  };
}

void datamunge_cad_blend_scene_free(datamunge_cad_BlendScene* scene) {
  if (!scene)
    return;
  const datamunge_cad_BlendPart* parts = scene->parts.data;
  for (size_t i = 0; i < scene->parts.count; ++i) {
    const datamunge_cad_BlendPart* part = &parts[i];
    datamunge_free((void*)part->name);
    datamunge_free((void*)part->positions);
    datamunge_free((void*)part->normals);
    datamunge_free((void*)part->texcoords);
    datamunge_free((void*)part->indices);
  }
  const datamunge_cad_BlendMaterial* materials = scene->materials.data;
  for (size_t i = 0; i < scene->materials.count; ++i)
    datamunge_free(materials[i].image_path);
  const char* const* warnings = scene->warnings.data;
  for (size_t i = 0; i < scene->warnings.count; ++i)
    datamunge_free((void*)warnings[i]);
  datamunge_free(scene->parts.data);
  datamunge_free(scene->materials.data);
  datamunge_free(scene->warnings.data);
  datamunge_cad_blend_free(scene->file);
  datamunge_free(scene);
}

/** @brief Extracts all saved Objects in block order and clears temporary caches. */
static datamunge_status extract_scene(datamunge_cad_BlendScene* scene, datamunge_text base_dir) {
  const datamunge_cad_BlendFile* file = scene->file;
  const size_t object_type = datamunge_cad_blend_find_struct(file, datamunge_text_of("Object"));
  if (object_type == SIZE_MAX ||
      datamunge_cad_blend_find_struct(file, datamunge_text_of("Mesh")) == SIZE_MAX) {
    scene->missing_types = 1;
    return DATAMUNGE_OK;
  }
  const size_t                    object_size = datamunge_cad_blend_structs(file)[object_type].size;
  const datamunge_cad_BlendBlock* blocks      = datamunge_cad_blend_blocks(file);
  const size_t                    count       = datamunge_cad_blend_info(file).block_count;
  SceneExtractor                  ex          = {.scene = scene, .base_dir = base_dir};
  datamunge_status                status      = DATAMUNGE_OK;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_BlendBlock* block = &blocks[i];
    if (memcmp(block->code, "OB\0", 4) != 0 || block->len < object_size)
      continue;
    const datamunge_cad_BlendView object = {file, object_type, block->offset, block->group};
    status                               = extract_object(&ex, object);
    if (status != DATAMUNGE_OK)
      break;
  }
  Geometry* geometry = ex.geometry.data;
  for (size_t i = 0; i < ex.geometry.count; ++i)
    free_geometry(&geometry[i]);
  datamunge_free(ex.geometry.data);
  datamunge_free(ex.meshes.data);
  datamunge_free(ex.materials.data);
  datamunge_cad_blend_transforms_free(ex.transforms);
  return status;
}

/** @brief Transfers the parsed file into its scene and cleans up on failure. */
static datamunge_status assemble_scene(
    datamunge_cad_BlendFile*   file,
    datamunge_text             base_dir,
    datamunge_cad_BlendScene** out) {
  datamunge_cad_BlendScene* scene = datamunge_calloc(1, sizeof(*scene));
  if (!scene) {
    datamunge_cad_blend_free(file);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating Blender scene");
  }
  scene->file                   = file;
  const datamunge_status status = extract_scene(scene, base_dir);
  if (status == DATAMUNGE_OK)
    *out = scene;
  else
    datamunge_cad_blend_scene_free(scene);
  return status;
}

datamunge_status datamunge_cad_blend_scene_parse(
    datamunge_text             source,
    datamunge_text             base_dir,
    datamunge_cad_BlendScene** out) {
  if (!out || (base_dir.size && !base_dir.data)) {
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing Blender scene base directory or output");
  }
  datamunge_cad_BlendFile* file = NULL;
  DATAMUNGE_TRY(datamunge_cad_blend_parse(source, &file));
  return assemble_scene(file, base_dir, out);
}

datamunge_status datamunge_cad_blend_scene_load(const char* path, datamunge_cad_BlendScene** out) {
  if (!out || !path)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing Blender scene path or output");
  datamunge_cad_BlendFile* file = NULL;
  DATAMUNGE_TRY(datamunge_cad_blend_load(path, &file));
  const char*          slash = strrchr(path, '/');
  const datamunge_text directory =
      slash ? datamunge_text_n(path, (size_t)(slash - path)) : datamunge_text_of(".");
  return assemble_scene(file, directory, out);
}
