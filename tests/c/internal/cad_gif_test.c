/** @file cad_gif_test.c
 *  @brief Tests first-frame GIF decoding, compositing, LZW and allocation errors.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/gif_codec.h"

#include <datamunge/base/alloc.h>

static const unsigned char transparent_gif[] = {
    'G', 'I', 'F', '8', '9', 'a', 2, 0, 2, 0, 0x80, 0, 0,
    255, 0, 0, 0, 0, 255,
    0x21, 0xfe, 1, 'x', 0,
    0x21, 0xf9, 4, 1, 0, 0, 1, 0,
    0x2c, 1, 0, 0, 0, 1, 0, 2, 0, 0,
    2, 1, 0x0c, 1, 0x0a, 0, 0x3b};

static const unsigned char interlaced_gif[] = {
    'G', 'I', 'F', '8', '7', 'a', 1, 0, 5, 0, 0, 0, 0,
    0x2c, 0, 0, 0, 0, 1, 0, 5, 0, 0xc0,
    10, 0, 0, 0, 20, 0,
    2, 5, 0x04, 0xc3, 0x10, 0x4c, 0x01, 0, 0x3b};

/* Clear, literal 0, code 6 (the next entry, meaning 00), end. */
static const unsigned char repeat_gif[] = {
    'G', 'I', 'F', '8', '9', 'a', 3, 0, 1, 0, 0x80, 0, 0,
    0, 0, 40, 0, 50, 0,
    0x2c, 0, 0, 0, 0, 3, 0, 1, 0, 0,
    2, 2, 0x84, 0x0b, 0, 0x3b};

/* Clear, literals 0 and 1, then code 6 (01), code 7 (10) and end.
 * The last two codes use four bits after code 6 fills the three-bit table. */
static const unsigned char growing_gif[] = {
    'G', 'I', 'F', '8', '9', 'a', 6, 0, 1, 0, 0x80, 0, 0,
    0, 0, 40, 0, 50, 0,
    0x2c, 0, 0, 0, 0, 6, 0, 1, 0, 0,
    2, 3, 0x44, 0x7c, 0x05, 0, 0x3b};

static void check_pixels(const unsigned char* data, size_t size, int width, int height,
                         const unsigned char* expected) {
  unsigned char* out = NULL;
  int w = 0, h = 0;
  CHECK_OK(datamunge_cad_gif_decode(data, size, &w, &h, &out, NULL));
  CHECK(w == width);
  CHECK(h == height);
  CHECK(out != NULL);
  if (out && w == width && h == height)
    CHECK(memcmp(out, expected, (size_t)width * (size_t)height * 4) == 0);
  datamunge_free(out);
}

static void* fail_alloc(size_t bytes) {
  CHECK(bytes == 16);
  return NULL;
}

int main(void) {
  const unsigned char transparent[] = {
      255, 0, 0, 0, 255, 0, 0, 0,
      255, 0, 0, 0, 255, 0, 0, 255};
  check_pixels(transparent_gif, sizeof(transparent_gif), 2, 2, transparent);
  const unsigned char interlaced[] = {
      10, 0, 0, 255, 10, 0, 0, 255, 0, 20, 0, 255, 0, 20, 0, 255, 0, 20, 0, 255};
  check_pixels(interlaced_gif, sizeof(interlaced_gif), 1, 5, interlaced);
  const unsigned char repeat[] = {0, 0, 40, 255, 0, 0, 40, 255, 0, 0, 40, 255};
  check_pixels(repeat_gif, sizeof(repeat_gif), 3, 1, repeat);
  const unsigned char growing[] = {
      0, 0, 40, 255, 0, 50, 0, 255, 0, 0, 40, 255,
      0, 50, 0, 255, 0, 50, 0, 255, 0, 0, 40, 255};
  check_pixels(growing_gif, sizeof(growing_gif), 6, 1, growing);

  /* The decoder validates the whole LZW stream, but draws only the frame prefix. */
  unsigned char changed[sizeof(repeat_gif)];
  memcpy(changed, repeat_gif, sizeof(changed));
  changed[24] = 1;
  check_pixels(changed, sizeof(changed), 3, 1, repeat);
  changed[31] = 0xc4;
  unsigned char* out = NULL;
  int w = 21, h = 22;
  CHECK_STATUS(datamunge_cad_gif_decode(changed, sizeof(changed), &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GIF: corrupt LZW data");
  memcpy(changed, repeat_gif, sizeof(changed));
  changed[24] = 4;
  CHECK_STATUS(datamunge_cad_gif_decode(changed, sizeof(changed), &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GIF: LZW stream shorter than image dimensions");
  CHECK_STATUS(datamunge_cad_gif_decode(repeat_gif, sizeof(repeat_gif) - 2, &w, &h, &out, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GIF: truncated image sub-blocks");
  CHECK_STATUS(datamunge_cad_gif_decode(transparent_gif, sizeof(transparent_gif), &w, &h, &out, fail_alloc),
               DATAMUNGE_NO_MEMORY);
  CHECK_STR(datamunge_last_error(), "GIF: out of memory");
  CHECK(w == 21);
  CHECK(h == 22);
  CHECK(out == NULL);
  return check_finish();
}
