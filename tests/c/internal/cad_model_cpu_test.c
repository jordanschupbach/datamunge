#include <datamunge/base/alloc.h>
#include <limits.h>

#include "../../../src/datamunge/cad/detail/model_cpu.h"
#include "../check.h"

static void check_model_formats(void) {
  const struct {
    const char*                  path;
    datamunge_cad_CpuModelFormat format;
  } cases[] = {
      {"Dir.With.Dots/triangle.ObJ", DATAMUNGE_CAD_CPU_MODEL_OBJ},
      {"mesh.GLTF", DATAMUNGE_CAD_CPU_MODEL_GLTF},
      {"mesh.gLB", DATAMUNGE_CAD_CPU_MODEL_GLTF},
      {"mesh.iqm", DATAMUNGE_CAD_CPU_MODEL_IQM},
      {"mesh.VOX", DATAMUNGE_CAD_CPU_MODEL_VOX},
      {"mesh.M3D", DATAMUNGE_CAD_CPU_MODEL_M3D},
      {"mesh.blend", DATAMUNGE_CAD_CPU_MODEL_UNKNOWN},
      {"mesh.obj.backup", DATAMUNGE_CAD_CPU_MODEL_UNKNOWN},
      {"mesh", DATAMUNGE_CAD_CPU_MODEL_UNKNOWN},
      {NULL, DATAMUNGE_CAD_CPU_MODEL_UNKNOWN},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); ++i) {
    CHECK(datamunge_cad_cpu_model_format(datamunge_text_of(cases[i].path)) == cases[i].format);
  }
  const datamunge_cad_CpuMaterialDefaults material = datamunge_cad_cpu_material_defaults();
  CHECK(
      material.albedo.r == 255 && material.albedo.g == 255 && material.albedo.b == 255 &&
      material.albedo.a == 255);
  CHECK_NEAR(material.roughness, 0.5, 0);
}

static void* refuse(size_t size) {
  (void)size;
  return NULL;
}

static void check_pixels(void) {
  size_t size = 0;
  CHECK_OK(datamunge_cad_cpu_image_size(2, 4, &size));
  CHECK(size == 32);
  CHECK_STATUS(datamunge_cad_cpu_image_size(-1, 4, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(size == 32);

  const datamunge_cad_Color expected = {39, 127, 180, 222};
  datamunge_cad_CpuImage    image    = {0};
  CHECK_OK(datamunge_cad_cpu_image_color(2, 4, expected, NULL, &image));
  CHECK(image.width == 2 && image.height == 4 && image.pixels);
  if (image.pixels) {
    for (size_t i = 0; i < size; i += 4) {
      const unsigned char* p = image.pixels + i;
      CHECK(p[0] == expected.r && p[1] == expected.g && p[2] == expected.b && p[3] == expected.a);
    }
  }
  const datamunge_cad_CpuImage kept = image;
  CHECK_STATUS(datamunge_cad_cpu_image_color(1, 1, expected, refuse, &image), DATAMUNGE_NO_MEMORY);
  CHECK(image.pixels == kept.pixels && image.width == 2 && image.height == 4);
  datamunge_free(image.pixels);

  image = (datamunge_cad_CpuImage){0};
  CHECK_OK(datamunge_cad_cpu_image_color(513, 1, expected, NULL, &image));
  if (image.pixels) {
    const unsigned char rgba[] = {expected.r, expected.g, expected.b, expected.a};
    CHECK(memcmp(image.pixels + 511 * 4, rgba, sizeof(rgba)) == 0);
    CHECK(memcmp(image.pixels + 512 * 4, rgba, sizeof(rgba)) == 0);
  }
  datamunge_free(image.pixels);

  const char bytes[] = {1, 2, 3, 4, 5};
  image              = (datamunge_cad_CpuImage){0};
  CHECK_OK(
      datamunge_cad_cpu_image_copy(2, 1, datamunge_text_n(bytes, sizeof(bytes)), NULL, &image));
  if (image.pixels) {
    CHECK(memcmp(image.pixels, bytes, sizeof(bytes)) == 0);
    CHECK(image.pixels[5] == 0 && image.pixels[6] == 0 && image.pixels[7] == 0);
  }
  CHECK_STATUS(
      datamunge_cad_cpu_image_copy(1, 1, datamunge_text_n(bytes, sizeof(bytes)), NULL, &image),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(image.width == 2 && image.height == 1);
  datamunge_free(image.pixels);

  unsigned char               pixel[4] = {0};
  datamunge_cad_CpuImage      huge     = {pixel, INT_MAX, 1};
  datamunge_cad_CpuImageBytes encoded  = {0};
  CHECK_STATUS(
      datamunge_cad_cpu_image_encode(huge, datamunge_text_of(".png"), &encoded),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_cad_cpu_image_encode(huge, datamunge_text_of(".jpg"), &encoded),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!encoded.data && !encoded.size);
}

static void check_encoding(void) {
  datamunge_cad_CpuImage image = {0};
  CHECK_OK(
      datamunge_cad_cpu_image_color(4, 4, (datamunge_cad_Color){39, 127, 180, 222}, NULL, &image));
  if (!image.pixels)
    return;
  datamunge_cad_CpuImageBytes png = {0}, jpeg = {0};
  CHECK_OK(datamunge_cad_cpu_image_encode(image, datamunge_text_of(".PNG"), &png));
  CHECK_OK(datamunge_cad_cpu_image_encode(image, datamunge_text_of(".jpeg"), &jpeg));
  CHECK(png.size >= 8 && memcmp(png.data, "\x89PNG\r\n\x1a\n", 8) == 0);
  CHECK(jpeg.size >= 2 && jpeg.data[0] == 0xff && jpeg.data[1] == 0xd8);

  // The file exporter has always selected JPEG only for a lowercase ".jpg" suffix.
  const char* path = "cad_model_cpu_roundtrip.jpeg";
  CHECK_OK(datamunge_cad_cpu_image_export(image, path));
  FILE* file = fopen(path, "rb");
  CHECK(file != NULL);
  if (file) {
    unsigned char magic[8] = {0};
    CHECK(fread(magic, 1, sizeof(magic), file) == sizeof(magic));
    CHECK(memcmp(magic, "\x89PNG\r\n\x1a\n", 8) == 0);
    fclose(file);
  }
  datamunge_cad_CpuImage loaded = {0};
  CHECK_OK(datamunge_cad_cpu_image_load(path, NULL, &loaded));
  CHECK(loaded.width == image.width && loaded.height == image.height);
  if (loaded.pixels)
    CHECK(memcmp(loaded.pixels, image.pixels, 4 * 4 * 4) == 0);

  CHECK_STATUS(
      datamunge_cad_cpu_image_export((datamunge_cad_CpuImage){0}, path),
      DATAMUNGE_INVALID_ARGUMENT);
  file = fopen(path, "rb");
  CHECK(file != NULL);
  if (file) {
    CHECK(fgetc(file) == EOF);
    fclose(file);
  }
  CHECK(remove(path) == 0);
  datamunge_free(loaded.pixels);
  datamunge_free(image.pixels);
  datamunge_free(png.data);
  datamunge_free(jpeg.data);
}

int main(void) {
  check_model_formats();
  check_pixels();
  check_encoding();
  return check_finish();
}
