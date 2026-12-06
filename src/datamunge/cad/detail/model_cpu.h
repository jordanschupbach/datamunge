/** @file model_cpu.h
 *  @brief Native CAD CPU model format and RGBA image operations.
 */
#ifndef DATAMUNGE_CAD_DETAIL_MODEL_CPU_H
#define DATAMUNGE_CAD_DETAIL_MODEL_CPU_H

#include <datamunge/base/text.h>

#include "vecmath.h"

DATAMUNGE_C_BEGIN

/** @brief Model format inferred from the filename extension. */
typedef enum datamunge_cad_CpuModelFormat {
  DATAMUNGE_CAD_CPU_MODEL_UNKNOWN, /**< Extension is absent or unsupported. */
  DATAMUNGE_CAD_CPU_MODEL_OBJ,     /**< Wavefront OBJ. */
  DATAMUNGE_CAD_CPU_MODEL_GLTF,    /**< JSON glTF or binary GLB. */
  DATAMUNGE_CAD_CPU_MODEL_IQM,     /**< Inter-Quake Model. */
  DATAMUNGE_CAD_CPU_MODEL_VOX,     /**< MagicaVoxel VOX. */
  DATAMUNGE_CAD_CPU_MODEL_M3D      /**< Model 3D. */
} datamunge_cad_CpuModelFormat;

/** @brief Classifies a model filename by its final extension, ignoring ASCII case. */
DATAMUNGE_C_API datamunge_cad_CpuModelFormat datamunge_cad_cpu_model_format(datamunge_text path);

/** @brief Default base color and roughness for a CPU material. */
typedef struct datamunge_cad_CpuMaterialDefaults {
  datamunge_cad_Color albedo;    /**< Default RGBA base color. */
  float               roughness; /**< Default scalar roughness. */
} datamunge_cad_CpuMaterialDefaults;

/** @brief Returns the renderer's default white, semi-matte material properties. */
DATAMUNGE_C_API datamunge_cad_CpuMaterialDefaults datamunge_cad_cpu_material_defaults(void);

/** @brief An owned tightly packed RGBA8 image. */
typedef struct datamunge_cad_CpuImage {
  unsigned char* pixels; /**< Row-major RGBA bytes. Release with the matching allocator. */
  int            width;  /**< Width in pixels. */
  int            height; /**< Height in pixels. */
} datamunge_cad_CpuImage;

/** @brief A library-allocated encoded image, released with datamunge_free(). */
typedef struct datamunge_cad_CpuImageBytes {
  unsigned char* data; /**< Encoded image bytes. */
  size_t         size; /**< Byte count. */
} datamunge_cad_CpuImageBytes;

/** @brief Computes the packed RGBA8 byte count, rejecting nonpositive dimensions and overflow. */
DATAMUNGE_C_API datamunge_status datamunge_cad_cpu_image_size(int width, int height, size_t* out);

/** @brief Loads a CPU image from a narrow filename, using the optional pixel allocator. */
DATAMUNGE_C_API datamunge_status datamunge_cad_cpu_image_load(
    const char* path,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out);

/** @brief Creates a solid RGBA image. Failure leaves @p out untouched.
 *  @param width Image width in pixels.
 *  @param height Image height in pixels.
 *  @param color Color of every pixel.
 *  @param allocate Pixel allocator, or NULL to use datamunge_alloc().
 *  @param out Receives the owned image on success. Release pixels with the matching allocator.
 *  @return DATAMUNGE_OK or an argument, size, or allocation error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_cpu_image_color(
    int                 width,
    int                 height,
    datamunge_cad_Color color,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out);

/** @brief Copies a packed RGBA pixel span, zero-padding any missing bytes.
 *  @param width Image width in pixels.
 *  @param height Image height in pixels.
 *  @param bytes Borrowed RGBA byte span. A span longer than the destination is invalid.
 *  @param allocate Pixel allocator, or NULL to use datamunge_alloc().
 *  @param out Receives the owned image on success. Release pixels with the matching allocator.
 *  @return DATAMUNGE_OK or an argument, size, or allocation error.
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_cpu_image_copy(
    int            width,
    int            height,
    datamunge_text bytes,
    void* (*allocate)(size_t),
    datamunge_cad_CpuImage* out);

/** @brief Encodes a packed RGBA image as JPEG for ".jpg" or ".jpeg" and PNG otherwise. */
DATAMUNGE_C_API datamunge_status datamunge_cad_cpu_image_encode(
    datamunge_cad_CpuImage       image,
    datamunge_text               extension,
    datamunge_cad_CpuImageBytes* out);

/** @brief Writes JPEG for filenames ending in ".jpg" and PNG otherwise.
 *  @param image Borrowed RGBA8 pixels and dimensions.
 *  @param path NUL-terminated narrow filename. An empty image truncates the file if it can be
 * opened.
 *  @return DATAMUNGE_OK or an argument, encoding, size, allocation, or I/O error.
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_cpu_image_export(datamunge_cad_CpuImage image, const char* path);

DATAMUNGE_C_END

#endif
