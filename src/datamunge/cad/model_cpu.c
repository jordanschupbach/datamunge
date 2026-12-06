/** @file model_cpu.c
 *  @brief Native CPU model format selection and RGBA image operations.
 */
#include "detail/model_cpu.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>

#include "detail/image_codec.h"
#include "detail/jpeg_codec.h"
#include "detail/png_codec.h"

/** @brief Compares a suffix with lowercase ASCII extension bytes. */
static int suffix_is(datamunge_text name, const char* extension) {
  const size_t length = strlen(extension);
  if (!name.data || name.size < length)
    return 0;
  const char* actual = name.data + name.size - length;
  for (size_t i = 0; i < length; ++i) {
    char byte = actual[i];
    if (byte >= 'A' && byte <= 'Z')
      byte = (char)(byte + ('a' - 'A'));
    if (byte != extension[i])
      return 0;
  }
  return 1;
}

datamunge_cad_CpuModelFormat datamunge_cad_cpu_model_format(datamunge_text path) {
  if (suffix_is(path, ".obj"))
    return DATAMUNGE_CAD_CPU_MODEL_OBJ;
  if (suffix_is(path, ".gltf") || suffix_is(path, ".glb"))
    return DATAMUNGE_CAD_CPU_MODEL_GLTF;
  if (suffix_is(path, ".iqm"))
    return DATAMUNGE_CAD_CPU_MODEL_IQM;
  if (suffix_is(path, ".vox"))
    return DATAMUNGE_CAD_CPU_MODEL_VOX;
  if (suffix_is(path, ".m3d"))
    return DATAMUNGE_CAD_CPU_MODEL_M3D;
  return DATAMUNGE_CAD_CPU_MODEL_UNKNOWN;
}

datamunge_cad_CpuMaterialDefaults datamunge_cad_cpu_material_defaults(void) {
  return (datamunge_cad_CpuMaterialDefaults){{255, 255, 255, 255}, 0.5f};
}

datamunge_status datamunge_cad_cpu_image_size(int width, int height, size_t* out) {
  if (!out || width <= 0 || height <= 0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD image dimensions");
  }
  if ((size_t)width > SIZE_MAX / 4 / (size_t)height) {
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD image is too large");
  }
  *out = (size_t)width * (size_t)height * 4;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_cpu_image_load(
    const char* path,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD image output");
  datamunge_cad_CpuImage image = {0};
  DATAMUNGE_TRY(
      datamunge_cad_image_decode_file(path, &image.width, &image.height, &image.pixels, allocate));
  *out = image;
  return DATAMUNGE_OK;
}

/** @brief Allocates pixel storage using the caller's allocator when supplied. */
static datamunge_status
allocate_pixels(size_t count, void* (*allocate)(size_t), unsigned char** pixels) {
  *pixels = allocate ? allocate(count) : datamunge_alloc(count);
  return *pixels ? DATAMUNGE_OK
                 : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD image pixels");
}

datamunge_status datamunge_cad_cpu_image_color(
    int                 width,
    int                 height,
    datamunge_cad_Color color,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD image output");
  size_t count = 0;
  DATAMUNGE_TRY(datamunge_cad_cpu_image_size(width, height, &count));
  unsigned char* pixels = NULL;
  DATAMUNGE_TRY(allocate_pixels(count, allocate, &pixels));
  const unsigned char rgba[] = {color.r, color.g, color.b, color.a};
#if defined(__TINYC__)
  // TinyCC calls memcpy for each fixed-size copy. Reuse one block for bulk copies.
  unsigned char tile[2048];
  size_t        used      = sizeof(rgba);
  const size_t  tile_size = count < sizeof(tile) ? count : sizeof(tile);
  memcpy(tile, rgba, used);
  while (used < tile_size) {
    const size_t chunk = tile_size - used < used ? tile_size - used : used;
    memcpy(tile + used, tile, chunk);
    used += chunk;
  }
  for (size_t offset = 0; offset < count;) {
    const size_t chunk = count - offset < tile_size ? count - offset : tile_size;
    memcpy(pixels + offset, tile, chunk);
    offset += chunk;
  }
#else
  const size_t length = count / sizeof(rgba);
  for (size_t i = 0; i < length; ++i)
    memcpy(pixels + i * sizeof(rgba), rgba, sizeof(rgba));
#endif
  *out = (datamunge_cad_CpuImage){pixels, width, height};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_cpu_image_copy(
    int            width,
    int            height,
    datamunge_text bytes,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out) {
  if (!out || (bytes.size && !bytes.data)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD image pixels or output");
  }
  size_t count = 0;
  DATAMUNGE_TRY(datamunge_cad_cpu_image_size(width, height, &count));
  if (bytes.size > count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "too many CAD image pixels");
  unsigned char* pixels = NULL;
  DATAMUNGE_TRY(allocate_pixels(count, allocate, &pixels));
  if (bytes.size)
    memcpy(pixels, bytes.data, bytes.size);
  if (bytes.size < count)
    memset(pixels + bytes.size, 0, count - bytes.size);
  *out = (datamunge_cad_CpuImage){pixels, width, height};
  return DATAMUNGE_OK;
}

/** @brief Compares a borrowed extension with a case-sensitive literal. */
static int extension_is(datamunge_text value, const char* expected) {
  const size_t length = strlen(expected);
  return value.data && value.size == length && memcmp(value.data, expected, length) == 0;
}

datamunge_status datamunge_cad_cpu_image_encode(
    datamunge_cad_CpuImage       image,
    datamunge_text               extension,
    datamunge_cad_CpuImageBytes* out) {
  if (!out || !image.pixels || image.width <= 0 || image.height <= 0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD image pixels or output");
  }
  const int jpeg = extension_is(extension, ".jpg") || extension_is(extension, ".jpeg");
  if (image.width > INT_MAX / 4) {
    return datamunge_error(
        jpeg ? DATAMUNGE_INVALID_ARGUMENT : DATAMUNGE_LENGTH_ERROR, "CAD image row is too large");
  }
  if (jpeg) {
    char*                  data   = NULL;
    size_t                 size   = 0;
    const datamunge_status status = datamunge_cad_jpeg_encode(
        image.width, image.height, 4, image.pixels, image.width * 4, 90, &data, &size);
    if (status == DATAMUNGE_LENGTH_ERROR)
      return DATAMUNGE_INVALID_ARGUMENT;
    DATAMUNGE_TRY(status);
    *out = (datamunge_cad_CpuImageBytes){(unsigned char*)data, size};
  } else {
    datamunge_cad_PngBuffer buffer = {0};
    DATAMUNGE_TRY(datamunge_cad_png_encode(
        image.width, image.height, 4, image.pixels, image.width * 4, &buffer));
    *out = (datamunge_cad_CpuImageBytes){buffer.data, buffer.size};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_cpu_image_export(datamunge_cad_CpuImage image, const char* path) {
  if (!path)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD image output path");
  const size_t                length = strlen(path);
  const int                   jpeg   = length >= 4 && memcmp(path + length - 4, ".jpg", 4) == 0;
  datamunge_cad_CpuImageBytes result = {0};
  const datamunge_status      status =
      datamunge_cad_cpu_image_encode(image, datamunge_text_of(jpeg ? ".jpg" : ".png"), &result);
  if (status != DATAMUNGE_OK && status != DATAMUNGE_INVALID_ARGUMENT)
    return status;
  FILE* file = fopen(path, "wb");
  if (!file) {
    datamunge_free(result.data);
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not open CAD image file");
  }
  const size_t written = result.size ? fwrite(result.data, 1, result.size, file) : 0;
  const int    closed  = fclose(file);
  datamunge_free(result.data);
  if (written != result.size || closed != 0)
    return datamunge_error(DATAMUNGE_IO_ERROR, "could not write CAD image file");
  return status;
}
