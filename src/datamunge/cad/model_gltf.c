/** @file model_gltf.c
 *  @brief glTF and GLB containers, accessors, scene traversal, and texture/material decoding.
 */
// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
#include "detail/model_gltf.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include "../base/platform/file.h"
#include "detail/image_codec.h"
#include "detail/json.h"
#include "detail/model_read_util.h"

/* Match the CAD C++ kernel's individually rounded transform operations. */
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__) && !defined(__TINYC__)
#pragma GCC optimize ("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#include "detail/vecmath.h"

/** @brief Byte range backed by an optional owned allocation. */
typedef struct GltfBuffer {
  datamunge_text bytes; /**< Borrowed or owned file view. */
  unsigned char* owned; /**< Allocation to release, or NULL for a borrowed chunk. */
} GltfBuffer;

/** @brief Parsed JSON and its resolved buffer table. */
typedef struct GltfDoc {
  datamunge_cad_Json root; /**< JSON root. */
  GltfBuffer* buffers;     /**< Resolved bytes, in buffer index order. */
  size_t count;            /**< Number of buffers. */
  datamunge_text directory; /**< Borrowed parent directory with trailing separator. */
} GltfDoc;

/** @brief A contiguous or strided vertex accessor with a validated byte range. */
typedef struct GltfAccessor {
  const unsigned char* first; /**< Beginning of element zero. */
  size_t count;               /**< Number of elements. */
  size_t stride;              /**< Byte step between elements. */
  size_t component_size;      /**< Bytes per component. */
  int type;                   /**< glTF component type identifier. */
  int normalized;             /**< Whether signed or unsigned components are scaled into unit range. */
} GltfAccessor;

/** @brief A material slot and its original key used for stable deduplication. */
typedef struct GltfMaterialSlot {
  int key;                         /**< Raw glTF material index. */
  datamunge_cad_GltfMaterial value; /**< Imported material. */
} GltfMaterialSlot;

/** @brief Owned output storage for mesh views and their resolved materials. */
struct datamunge_cad_GltfModel {
  datamunge_cad_GltfMesh* meshes;    /**< Imported triangle lists, in scene traversal order. */
  size_t mesh_count;                 /**< Number of triangle lists owned. */
  size_t mesh_capacity;              /**< Allocated mesh slots. */
  GltfMaterialSlot* materials;       /**< Imported materials in first-use order. */
  size_t material_count;            /**< Number of dependency-resolved materials. */
  size_t material_capacity;         /**< Allocated material slots. */
};

/** @brief Matches an exact decoded JSON key or token. */
static int text_equals(datamunge_text value, const char* literal) {
  const size_t length = strlen(literal);
  return value.size == length && (length == 0 || memcmp(value.data, literal, length) == 0);
}

/** @brief Borrows the first field with the given key. */
static const datamunge_cad_Json* field(const datamunge_cad_Json* node, const char* key) {
  if (!node || node->value.kind != DATAMUNGE_CAD_JSON_OBJECT) return NULL;
  for (size_t i = 0; i < node->value.count; ++i) {
    if (text_equals(node->items[i].key, key)) return &node->items[i].node;
  }
  return NULL;
}

/** @brief Counts elements of a JSON array, treating other values as empty. */
static size_t array_size(const datamunge_cad_Json* array) {
  return array && array->value.kind == DATAMUNGE_CAD_JSON_ARRAY ? array->value.count : 0;
}

/** @brief Borrows an indexed JSON array element. */
static const datamunge_cad_Json* element(const datamunge_cad_Json* array, int index) {
  return index >= 0 && (size_t)index < array_size(array) ? &array->items[index].node : NULL;
}

/** @brief Reads a numeric value or supplies a fallback. */
static double number(const datamunge_cad_Json* node, double fallback) {
  return node && node->value.kind == DATAMUNGE_CAD_JSON_NUMBER ? node->value.number : fallback;
}

/** @brief Truncates a glTF integer field, rejecting unrepresentable values. */
static int integer(const datamunge_cad_Json* node, int fallback) {
  const double value = number(node, fallback);
  return value > (double)INT_MIN - 1 && value < (double)INT_MAX + 1 ? (int)value : INT_MIN;
}

/** @brief Reads a named integer property or supplies a fallback. */
static int int_field(const datamunge_cad_Json* node, const char* key, int fallback) {
  return integer(field(node, key), fallback);
}

/** @brief Borrows a string, treating other JSON values as empty. */
static datamunge_text string_value(const datamunge_cad_Json* node) {
  return node && node->value.kind == DATAMUNGE_CAD_JSON_STRING ? node->value.text : datamunge_text_n(NULL, 0);
}

/** @brief Grows one of the importer's append-only tables. */
static void* grow_table(void* current, size_t* capacity, size_t width) {
  if (*capacity > SIZE_MAX / width / 2) return NULL;
  const size_t next = *capacity ? *capacity * 2 : 4;
  void* grown = datamunge_realloc(current, next * width);
  if (grown) *capacity = next;
  return grown;
}

/** @brief Maps a standard base64 digit, or returns -1 for ignored characters. */
static int base64_digit(unsigned char byte) {
  if (byte >= 'A' && byte <= 'Z') return byte - 'A';
  if (byte >= 'a' && byte <= 'z') return byte - 'a' + 26;
  if (byte >= '0' && byte <= '9') return byte - '0' + 52;
  if (byte == '+') return 62;
  if (byte == '/') return 63;
  return -1;
}

/** @brief Decodes a data URI payload, skipping padding, line breaks, and other legacy separators. */
static datamunge_status decode_base64(datamunge_text source, GltfBuffer* result) {
  if (!source.size) return DATAMUNGE_OK;
  const size_t capacity = source.size - source.size / 4;
  unsigned char* out = datamunge_alloc(capacity);
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "decoding glTF base64");
  unsigned bits = 0;
  uint32_t value = 0;
  size_t size = 0;
  for (size_t i = 0; i < source.size; ++i) {
    int digit = base64_digit((unsigned char)source.data[i]);
    if (digit < 0) continue;
    value = (value << 6) | (uint32_t)digit;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out[size++] = (unsigned char)(value >> bits);
    }
  }
  result->owned = out;
  result->bytes = datamunge_text_n((const char*)out, size);
  return DATAMUNGE_OK;
}

/** @brief Reads one hexadecimal digit for percent decoding. */
static int hex_digit(unsigned char byte) {
  if (byte >= '0' && byte <= '9') return byte - '0';
  if (byte >= 'A' && byte <= 'F') return byte - 'A' + 10;
  if (byte >= 'a' && byte <= 'f') return byte - 'a' + 10;
  return -1;
}

/** @brief Resolves a data URI or a path relative to the source document. */
static datamunge_status resolve_uri(datamunge_text directory, datamunge_text uri, GltfBuffer* result) {
  if (!uri.size) return DATAMUNGE_OK;
  if (uri.size >= 5 && memcmp(uri.data, "data:", 5) == 0) {
    const char* comma = memchr(uri.data + 5, ',', uri.size - 5);
    if (!comma) return DATAMUNGE_OK;
    return decode_base64(datamunge_text_n(comma + 1, (size_t)(uri.data + uri.size - comma - 1)), result);
  }
  if (uri.size > SIZE_MAX - directory.size - 1) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "glTF buffer path too long");
  }

  char* path = datamunge_alloc(directory.size + uri.size + 1);
  if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF buffer path");
  if (directory.size) memcpy(path, directory.data, directory.size);
  size_t length = directory.size;
  for (size_t i = 0; i < uri.size; ++i) {
    if (uri.data[i] == '%' && uri.size - i >= 3) {
      int high = hex_digit((unsigned char)uri.data[i + 1]);
      int low = hex_digit((unsigned char)uri.data[i + 2]);
      if (high >= 0 && low >= 0) {
        path[length++] = (char)(high * 16 + low);
        i += 2;
        continue;
      }
    }
    path[length++] = uri.data[i];
  }
  path[length] = '\0';
  size_t size = 0;
  const datamunge_status status = datamunge_file_read_all(path, "glTF URI", &result->owned, &size);
  datamunge_free(path);
  if (status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_IO_ERROR) return DATAMUNGE_OK;
  if (status == DATAMUNGE_OK) result->bytes = datamunge_text_n((const char*)result->owned, size);
  return status;
}

/** @brief Borrows the JSON and optional BIN chunks or uses the input as plain JSON. */
static datamunge_text container_json(datamunge_text source, datamunge_text* bin) {
  if (source.size < 12 || memcmp(source.data, "glTF", 4) != 0) return source;
  datamunge_text json = {0};
  const size_t declared = datamunge_cad_model_u32((const unsigned char*)source.data + 8);
  const size_t headers = declared < source.size ? declared : source.size;
  for (size_t i = 12; i <= headers && headers - i >= 8;) {
    const char* header = source.data + i;
    const size_t size = datamunge_cad_model_u32((const unsigned char*)header);
    i += 8;
    if (size > source.size - i) break;
    if (memcmp(header + 4, "JSON", 4) == 0) json = datamunge_text_n(source.data + i, size);
    else if (memcmp(header + 4, "BIN\0", 4) == 0) *bin = datamunge_text_n(source.data + i, size);
    i += size;
  }
  return json;
}

/** @brief Releases the JSON document and bytes loaded through URIs. */
static void free_document(GltfDoc* document) {
  for (size_t i = 0; i < document->count; ++i) datamunge_free(document->buffers[i].owned);
  datamunge_free(document->buffers);
  datamunge_cad_json_free(&document->root);
}

/** @brief Parses the JSON root and resolves all declared buffers in order. */
static datamunge_status parse_document(datamunge_text source, const char* path, GltfDoc* document) {
  datamunge_text bin = {0};
  const datamunge_text json = container_json(source, &bin);
  if (!json.size) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gfx native: glTF import: '%s' is a GLB file with no JSON chunk", path);
  }
  datamunge_status status = datamunge_cad_json_parse(json, &document->root);
  if (status == DATAMUNGE_INVALID_ARGUMENT ||
      (status == DATAMUNGE_OK && document->root.value.kind != DATAMUNGE_CAD_JSON_OBJECT)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gfx native: glTF import: '%s' isn't valid JSON", path);
  }
  DATAMUNGE_TRY(status);
  document->directory = datamunge_cad_model_directory(datamunge_text_of(path));
  const datamunge_cad_Json* buffers = field(&document->root, "buffers");
  const size_t count = array_size(buffers);
  if (!count) return DATAMUNGE_OK;
  document->buffers = datamunge_calloc(count, sizeof(*document->buffers));
  if (!document->buffers) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF buffer table");
  document->count = count;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cad_Json* uri = field(&buffers->items[i].node, "uri");
    if (uri) {
      DATAMUNGE_TRY(resolve_uri(document->directory, string_value(uri), &document->buffers[i]));
    } else {
      document->buffers[i].bytes = bin;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Returns the binary width of a supported glTF component. */
static size_t component_width(int type) {
  switch (type) {
    case 5120: case 5121: return 1;
    case 5122: case 5123: return 2;
    case 5125: case 5126: return 4;
    default: return 0;
  }
}

/** @brief Resolves an expected accessor shape and validates its entire strided range. */
static GltfAccessor accessor(const GltfDoc* document, int index, const char* shape, size_t components) {
  const GltfAccessor missing = {0};
  const datamunge_cad_Json* node = element(field(&document->root, "accessors"), index);
  const int count = int_field(node, "count", 0);
  const int type = int_field(node, "componentType", 0);
  const size_t width = component_width(type);
  if (count <= 0 || !width || !text_equals(string_value(field(node, "type")), shape)) return missing;

  const int view = int_field(node, "bufferView", -1);
  const datamunge_cad_Json* bv = element(field(&document->root, "bufferViews"), view);
  const int buffer = int_field(bv, "buffer", -1);
  if (buffer < 0 || (size_t)buffer >= document->count) return missing;
  const datamunge_text bytes = document->buffers[buffer].bytes;
  const int base = int_field(bv, "byteOffset", 0);
  const int relative = int_field(node, "byteOffset", 0);
  const int step = int_field(bv, "byteStride", 0);
  const size_t size = width * components;
  if (base < 0 || relative < 0 || step < 0 || (size_t)base > bytes.size ||
      (size_t)relative > bytes.size - (size_t)base) return missing;
  const size_t offset = (size_t)base + (size_t)relative;
  const size_t stride = step ? (size_t)step : size;
  if (size > bytes.size - offset || (size_t)(count - 1) > (bytes.size - offset - size) / stride) return missing;
  const datamunge_cad_Json* normalized = field(node, "normalized");
  const int scale = normalized && normalized->value.kind == DATAMUNGE_CAD_JSON_BOOL && normalized->value.boolean;
  const GltfAccessor result = {(const unsigned char*)bytes.data + offset, (size_t)count, stride, width, type, scale};
  return result;
}

/** @brief Decodes the selected little-endian component with legacy normalization. */
static float component(const unsigned char* bytes, int type, int normalized) {
  switch (type) {
    case 5120: {
      const int value = bytes[0] < 128 ? bytes[0] : (int)bytes[0] - 256;
      const float scaled = (float)value / 127.0f;
      return normalized ? (scaled < -1.0f ? -1.0f : scaled) : (float)value;
    }
    case 5121: return normalized ? (float)bytes[0] / 255.0f : (float)bytes[0];
    case 5122: {
      const uint16_t bits = datamunge_cad_model_u16(bytes);
      const int value = bits < 32768 ? bits : (int)bits - 65536;
      const float scaled = (float)value / 32767.0f;
      return normalized ? (scaled < -1.0f ? -1.0f : scaled) : (float)value;
    }
    case 5123: {
      const uint16_t value = datamunge_cad_model_u16(bytes);
      return normalized ? (float)value / 65535.0f : (float)value;
    }
    case 5125: return (float)datamunge_cad_model_u32(bytes);
    case 5126: return datamunge_cad_model_f32(bytes);
    default: return 0;
  }
}

/** @brief Reads consecutive components from a validated accessor element. */
static void read_components(GltfAccessor input, size_t index, size_t count, float* out) {
  const unsigned char* bytes = input.first + index * input.stride;
  for (size_t i = 0; i < count; ++i) out[i] = component(bytes + i * input.component_size, input.type, input.normalized);
}

/** @brief Returns the vertex index or an out-of-range sentinel for a malformed numeric value. */
static size_t vertex_index(GltfAccessor input, size_t index, size_t vertices) {
  if (!input.count) return index;
  const float value = component(input.first + index * input.stride, input.type, 0);
  /* The legacy importer decodes even integer accessors through float. */
  return value > -1 && (double)value < (double)vertices ? (size_t)value : vertices;
}

/** @brief Converts the node's explicit column-major matrix or its scale, rotation, and translation. */
static datamunge_cad_Matrix local_transform(const datamunge_cad_Json* node) {
  const datamunge_cad_Json* matrix = field(node, "matrix");
  if (array_size(matrix) == 16) {
    float entries[16];
    for (size_t i = 0; i < 16; ++i) entries[i] = (float)number(&matrix->items[i].node, 0);
    const datamunge_cad_Matrix result = {
        entries[0], entries[4], entries[8], entries[12],
        entries[1], entries[5], entries[9], entries[13],
        entries[2], entries[6], entries[10], entries[14],
        entries[3], entries[7], entries[11], entries[15],
    };
    return result;
  }
  datamunge_cad_Matrix scale = datamunge_cad_MatrixIdentity();
  const datamunge_cad_Json* values = field(node, "scale");
  if (array_size(values) == 3) {
    scale = datamunge_cad_MatrixScale((float)number(&values->items[0].node, 1),
        (float)number(&values->items[1].node, 1), (float)number(&values->items[2].node, 1));
  }
  datamunge_cad_Matrix translation = datamunge_cad_MatrixIdentity();
  values = field(node, "translation");
  if (array_size(values) == 3) {
    translation = datamunge_cad_MatrixTranslate((float)number(&values->items[0].node, 0),
        (float)number(&values->items[1].node, 0), (float)number(&values->items[2].node, 0));
  }
  datamunge_cad_Matrix rotation = datamunge_cad_MatrixIdentity();
  values = field(node, "rotation");
  if (array_size(values) == 4) {
    const float x = (float)number(&values->items[0].node, 0);
    const float y = (float)number(&values->items[1].node, 0);
    const float z = (float)number(&values->items[2].node, 0);
    const float w = (float)number(&values->items[3].node, 1);
    rotation.m0  = 1 - 2 * (y*y + z*z);
    rotation.m4  = 2 * (x*y - w*z);
    rotation.m8  = 2 * (x*z + w*y);
    rotation.m1  = 2 * (x*y + w*z);
    rotation.m5  = 1 - 2 * (x*x + z*z);
    rotation.m9  = 2 * (y*z - w*x);
    rotation.m2  = 2 * (x*z - w*y);
    rotation.m6  = 2 * (y*z + w*x);
    rotation.m10 = 1 - 2 * (x*x + y*y);
  }
  return datamunge_cad_MatrixMultiply(datamunge_cad_MatrixMultiply(scale, rotation), translation);
}

/** @brief Transforms a position or a normal using the shared CAD math. */
static void transform_vector(const datamunge_cad_Matrix* world, const float value[3], int position, float out[3]) {
  const datamunge_cad_Vector3 v = {value[0], value[1], value[2]};
  const datamunge_cad_Vector3 transformed = position ? datamunge_cad_Vector3Transform(v, *world) :
      datamunge_cad_Vector3Normalize(datamunge_cad_Vector3TransformDirection(v, *world));
  out[0] = transformed.x;
  out[1] = transformed.y;
  out[2] = transformed.z;
}

/** @brief Borrows the encoded image bytes from a declared buffer view. */
static datamunge_text image_buffer(const GltfDoc* doc, int view) {
  const datamunge_cad_Json* bvs = field(&doc->root, "bufferViews");
  const datamunge_cad_Json* node = element(bvs, view);
  const int index = int_field(node, "buffer", -1);
  const int offset = int_field(node, "byteOffset", 0);
  const int length = int_field(node, "byteLength", 0);
  if (index < 0 || (size_t)index >= doc->count || offset < 0 || length <= 0) return datamunge_text_n(NULL, 0);
  const datamunge_text bytes = doc->buffers[index].bytes;
  if ((size_t)offset > bytes.size || (size_t)length > bytes.size - (size_t)offset) return datamunge_text_n(NULL, 0);
  return datamunge_text_n(bytes.data + offset, (size_t)length);
}

/** @brief Loads referenced image pixels, treating unreadable or unsupported images as absent. */
static datamunge_status texture(const GltfDoc* doc, const datamunge_cad_Json* reference, datamunge_cad_GltfTexture* out) {
  const datamunge_cad_Json* textures = field(&doc->root, "textures");
  const datamunge_cad_Json* tex = element(textures, int_field(reference, "index", -1));
  const datamunge_cad_Json* images = field(&doc->root, "images");
  const datamunge_cad_Json* image = element(images, int_field(tex, "source", -1));
  const datamunge_cad_Json* uri = field(image, "uri");
  GltfBuffer data = {0};
  if (uri) {
    DATAMUNGE_TRY(resolve_uri(doc->directory, string_value(uri), &data));
  } else {
    data.bytes = image_buffer(doc, int_field(image, "bufferView", -1));
  }
  if (data.bytes.size) {
    unsigned char* pixels = NULL;
    const datamunge_status status = datamunge_cad_image_decode(
        (const unsigned char*)data.bytes.data, data.bytes.size, &out->width, &out->height, &pixels, NULL);
    if (status == DATAMUNGE_OK) out->pixels = pixels;
  }
  datamunge_free(data.owned);
  return DATAMUNGE_OK;
}

/** @brief Clamps a scalar material factor to the unit range. */
static double clamped_factor(const datamunge_cad_Json* value) {
  const double factor = number(value, 1);
  return factor < 0 ? 0 : (factor > 1 ? 1 : factor);
}

/** @brief Resolves one material key, reusing the slot assigned on its first occurrence. */
static datamunge_status material_slot(const GltfDoc* doc, int key, datamunge_cad_GltfModel* model, size_t* index) {
  for (size_t i = 0; i < model->material_count; ++i) {
    if (model->materials[i].key == key) {
      *index = i;
      return DATAMUNGE_OK;
    }
  }
  if (model->material_count == model->material_capacity) {
    void* grown = grow_table(model->materials, &model->material_capacity, sizeof(*model->materials));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF materials");
    model->materials = grown;
  }
  *index = model->material_count++;
  GltfMaterialSlot* slot = &model->materials[*index];
  *slot = (GltfMaterialSlot){0};
  slot->key = key;
  datamunge_cad_GltfMaterial* value = &slot->value;
  const datamunge_cad_Json* material = element(field(&doc->root, "materials"), key);
  const datamunge_cad_Json* pbr = field(material, "pbrMetallicRoughness");
  const datamunge_cad_Json* rgba = field(pbr, "baseColorFactor");
  for (size_t i = 0; i < 4; ++i) {
    const double factor = array_size(rgba) == 4 ? clamped_factor(&rgba->items[i].node) : 1;
    value->color[i] = (unsigned char)(factor * 255.0);
  }
  value->roughness = (float)clamped_factor(field(pbr, "roughnessFactor"));
  value->metalness = (float)clamped_factor(field(pbr, "metallicFactor"));
  const datamunge_cad_Json* albedo = field(pbr, "baseColorTexture");
  const datamunge_cad_Json* normal = field(material, "normalTexture");
  if (albedo) DATAMUNGE_TRY(texture(doc, albedo, &value->albedo));
  if (normal) DATAMUNGE_TRY(texture(doc, normal, &value->normal));
  return DATAMUNGE_OK;
}

/** @brief Flattens a supported triangle primitive into final-space position, normal, and UV arrays. */
static datamunge_status append_primitive(const GltfDoc* doc, const datamunge_cad_Json* primitive,
                                         const datamunge_cad_Matrix* world, datamunge_cad_GltfModel* model) {
  if (int_field(primitive, "mode", 4) != 4) return DATAMUNGE_OK;
  const datamunge_cad_Json* attrs = field(primitive, "attributes");
  const GltfAccessor pos = accessor(doc, int_field(attrs, "POSITION", -1), "VEC3", 3);
  if (!pos.count) return DATAMUNGE_OK;
  const GltfAccessor norm = accessor(doc, int_field(attrs, "NORMAL", -1), "VEC3", 3);
  const GltfAccessor uv = accessor(doc, int_field(attrs, "TEXCOORD_0", -1), "VEC2", 2);
  const datamunge_cad_Json* index_field = field(primitive, "indices");
  const GltfAccessor indices = accessor(doc, integer(index_field, -1), "SCALAR", 1);
  const size_t count = index_field ? indices.count : pos.count;
  if (!count || count % 3 != 0) return DATAMUNGE_OK;

  if (count > SIZE_MAX / sizeof(float) / 8 || model->mesh_count >= INT_MAX) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "glTF mesh too large");
  }
  float* data = datamunge_alloc(count * 8 * sizeof(*data));
  if (!data) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF geometry");
  float* normals = data + count * 3;
  float* texcoords = normals + count * 3;
  for (size_t i = 0; i < count; ++i) {
    const size_t index = vertex_index(indices, i, pos.count);
    if (index >= pos.count) {
      datamunge_free(data);
      return DATAMUNGE_OK;
    }
    float v[3];
    read_components(pos, index, 3, v);
    transform_vector(world, v, 1, data + i * 3);
    float* n = normals + i * 3;
    if (norm.count == pos.count) {
      read_components(norm, index, 3, v);
      transform_vector(world, v, 0, n);
    } else {
      n[0] = 0.0f;
      n[1] = 1.0f;
      n[2] = 0.0f;
    }
    float* t = texcoords + i * 2;
    if (uv.count == pos.count) {
      read_components(uv, index, 2, t);
    } else {
      t[0] = 0.0f;
      t[1] = 0.0f;
    }
  }
  if (model->mesh_count == model->mesh_capacity) {
    void* grown = grow_table(model->meshes, &model->mesh_capacity, sizeof(*model->meshes));
    if (!grown) {
      datamunge_free(data);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF mesh list");
    }
    model->meshes = grown;
  }
  datamunge_cad_GltfMesh* mesh = &model->meshes[model->mesh_count++];
  *mesh = (datamunge_cad_GltfMesh){count, data, normals, texcoords, 0};
  return material_slot(doc, int_field(primitive, "material", -1), model, &mesh->material);
}

/** @brief Imports every supported primitive of one mesh occurrence. */
static datamunge_status append_mesh(const GltfDoc* doc, const datamunge_cad_Json* mesh,
                                    const datamunge_cad_Matrix* world, datamunge_cad_GltfModel* model) {
  const datamunge_cad_Json* primitives = field(mesh, "primitives");
  const size_t count = array_size(primitives);
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(append_primitive(doc, &primitives->items[i].node, world, model));
  return DATAMUNGE_OK;
}

/** @brief A node occurrence still waiting for its children to be visited. */
typedef struct NodeFrame {
  int index;                         /**< Source node index. */
  size_t next;                       /**< Next child index. */
  const datamunge_cad_Json* children; /**< Borrowed child list. */
  datamunge_cad_Matrix world;                  /**< World transform for this occurrence. */
} NodeFrame;

/** @brief The active path and work stack shared across scene roots. */
typedef struct NodeWalk {
  const GltfDoc* doc;               /**< Import document. */
  const datamunge_cad_Json* nodes;   /**< Source node array. */
  const datamunge_cad_Json* meshes;  /**< Source mesh array. */
  datamunge_cad_GltfModel* model;    /**< Accumulated mesh occurrences. */
  unsigned char* active;             /**< Flags for nodes on the current path, indexed by node ID. */
  NodeFrame* stack;                  /**< Frames in order from root to current node. */
  size_t depth;                      /**< Number of active frames. */
  size_t capacity;                   /**< Allocated stack frames. */
} NodeWalk;

/** @brief Visits an occurrence once and pushes the node's children for later traversal. */
static datamunge_status enter_node(NodeWalk* walk, int index, datamunge_cad_Matrix parent) {
  const datamunge_cad_Json* node = element(walk->nodes, index);
  if (!node || walk->active[index]) return DATAMUNGE_OK;
  const datamunge_cad_Matrix world = datamunge_cad_MatrixMultiply(local_transform(node), parent);
  const datamunge_cad_Json* mesh = element(walk->meshes, int_field(node, "mesh", -1));
  if (mesh) DATAMUNGE_TRY(append_mesh(walk->doc, mesh, &world, walk->model));
  const datamunge_cad_Json* children = field(node, "children");
  if (!array_size(children)) return DATAMUNGE_OK;
  if (walk->depth == walk->capacity) {
    void* grown = grow_table(walk->stack, &walk->capacity, sizeof(*walk->stack));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF scene traversal");
    walk->stack = grown;
  }
  walk->active[index] = 1;
  walk->stack[walk->depth++] = (NodeFrame){index, 0, children, world};
  return DATAMUNGE_OK;
}

/** @brief Traverses an occurrence in depth-first order, ignoring edges to active ancestors. */
static datamunge_status walk_root(NodeWalk* walk, int root) {
  DATAMUNGE_TRY(enter_node(walk, root, datamunge_cad_MatrixIdentity()));
  while (walk->depth) {
    NodeFrame* frame = &walk->stack[walk->depth - 1];
    if (frame->next == array_size(frame->children)) {
      walk->active[frame->index] = 0;
      --walk->depth;
    } else {
      const int child = integer(&frame->children->items[frame->next++].node, -1);
      DATAMUNGE_TRY(enter_node(walk, child, frame->world));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Imports the selected scene or all mesh definitions when the scene graph is absent. */
static datamunge_status build_model(const GltfDoc* doc, datamunge_cad_GltfModel* model) {
  const datamunge_cad_Json* scenes = field(&doc->root, "scenes");
  const datamunge_cad_Json* nodes = field(&doc->root, "nodes");
  const datamunge_cad_Json* meshes = field(&doc->root, "meshes");
  if (scenes && nodes) {
    const datamunge_cad_Json* scene = element(scenes, int_field(&doc->root, "scene", 0));
    const datamunge_cad_Json* roots = field(scene, "nodes");
    if (!array_size(roots) || !array_size(nodes)) return DATAMUNGE_OK;
    NodeWalk walk = {0};
    walk.doc = doc;
    walk.model = model;
    walk.nodes = nodes;
    walk.meshes = meshes;
    walk.active = datamunge_calloc(array_size(nodes), 1);
    if (!walk.active) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF node flags");
    datamunge_status status = DATAMUNGE_OK;
    for (size_t i = 0; i < array_size(roots) && status == DATAMUNGE_OK; ++i) {
      status = walk_root(&walk, integer(&roots->items[i].node, -1));
    }
    datamunge_free(walk.active);
    datamunge_free(walk.stack);
    return status;
  }
  const datamunge_cad_Matrix world = datamunge_cad_MatrixIdentity();
  for (size_t i = 0; i < array_size(meshes); ++i) {
    DATAMUNGE_TRY(append_mesh(doc, &meshes->items[i].node, &world, model));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_gltf_parse(datamunge_text source, const char* path, datamunge_cad_GltfModel** out) {
  if (!out || !source.data || !source.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing glTF input");
  if (!path) path = "";
  /* Missing companion files and undecodable textures are successful fallbacks. */
  char previous[4096];
  strcpy(previous, datamunge_last_error());
  GltfDoc doc = {0};
  datamunge_status status = parse_document(source, path, &doc);
  if (status != DATAMUNGE_OK) {
    free_document(&doc);
    return status;
  }
  datamunge_cad_GltfModel* model = datamunge_calloc(1, sizeof(*model));
  if (!model) {
    free_document(&doc);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating glTF model");
  }
  status = build_model(&doc, model);
  free_document(&doc);
  if (status == DATAMUNGE_OK && !model->mesh_count) {
    status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "gfx native: glTF import: '%s' has no triangle mesh data", path);
  }
  if (status == DATAMUNGE_OK) {
    *out = model;
    if (strcmp(previous, datamunge_last_error()) != 0) {
      if (previous[0]) datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s", previous);
      else datamunge_clear_error();
    }
  } else {
    datamunge_cad_gltf_free(model);
  }
  return status;
}

datamunge_status datamunge_cad_gltf_load(const char* path, datamunge_cad_GltfModel** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing glTF output");
  unsigned char* bytes = NULL;
  size_t size = 0;
  datamunge_status status = path ? datamunge_file_read_all(path, "glTF import", &bytes, &size) : DATAMUNGE_IO_ERROR;
  if (status == DATAMUNGE_RUNTIME_ERROR || status == DATAMUNGE_IO_ERROR || (status == DATAMUNGE_OK && !size)) {
    status = datamunge_error(DATAMUNGE_IO_ERROR, "gfx native: glTF import: couldn't open '%s'", path ? path : "");
  } else if (status == DATAMUNGE_OK) {
    status = datamunge_cad_gltf_parse(datamunge_text_n((const char*)bytes, size), path, out);
  }
  datamunge_free(bytes);
  return status;
}

void datamunge_cad_gltf_free(datamunge_cad_GltfModel* model) {
  if (!model) return;
  for (size_t i = 0; i < model->mesh_count; ++i) datamunge_free((void*)model->meshes[i].positions);
  for (size_t i = 0; i < model->material_count; ++i) {
    datamunge_free((void*)model->materials[i].value.albedo.pixels);
    datamunge_free((void*)model->materials[i].value.normal.pixels);
  }
  datamunge_free(model->meshes);
  datamunge_free(model->materials);
  datamunge_free(model);
}

size_t datamunge_cad_gltf_mesh_count(const datamunge_cad_GltfModel* model) {
  return model->mesh_count;
}

const datamunge_cad_GltfMesh* datamunge_cad_gltf_mesh(const datamunge_cad_GltfModel* model, size_t index) {
  return index < model->mesh_count ? &model->meshes[index] : NULL;
}

size_t datamunge_cad_gltf_material_count(const datamunge_cad_GltfModel* model) {
  return model->material_count;
}

const datamunge_cad_GltfMaterial* datamunge_cad_gltf_material(const datamunge_cad_GltfModel* model, size_t index) {
  return index < model->material_count ? &model->materials[index].value : NULL;
}
