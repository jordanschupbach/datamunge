/** @file plot_raster_text_test.c
 *  @brief Tests native glyph layout, compositing, clipping, and allocation failure.
 */
#include "../../../src/datamunge/plot/detail/raster_text.h"

#include "../check.h"

#include <datamunge/base/alloc.h>

#include <stdlib.h>

/** @brief Counters for one invocation of the glyph renderer. */
typedef struct Allocations {
  size_t calls; /**< Number of calls to allocate and reallocate. */
  size_t fail;  /**< One-based index of the call to fail. */
  size_t live;  /**< Outstanding allocations. */
} Allocations;

/** @brief Allocates and tracks a block unless this call is chosen to fail. */
static void* count_alloc(size_t size, void* userdata) {
  Allocations* trace = userdata;
  if (++trace->calls == trace->fail) return NULL;
  void* block = malloc(size);
  if (block) ++trace->live;
  return block;
}

/** @brief Resizes a tracked block unless this call is chosen to fail. */
static void* count_realloc(void* block, size_t size, void* userdata) {
  Allocations* trace = userdata;
  if (++trace->calls == trace->fail) return NULL;
  return realloc(block, size);
}

/** @brief Frees a tracked block. */
static void count_free(void* block, void* userdata) {
  Allocations* trace = userdata;
  --trace->live;
  free(block);
}

/** @brief True if a black-background pixel has received text. */
static bool painted(datamunge_plot_Raster raster, size_t x, size_t y) {
  return raster.pixels[3 * (y * raster.width + x)] != 0;
}

/** @brief Counts the pixels affected by text. */
static size_t count_painted(datamunge_plot_Raster raster) {
  size_t count = 0;
  for (size_t y = 0; y < raster.height; ++y)
    for (size_t x = 0; x < raster.width; ++x)
      count += painted(raster, x, y);
  return count;
}

int main(void) {
  uint8_t bytes[80 * 60 * 3] = {0};
  const datamunge_plot_Raster raster = {bytes, 80, 60, 1.0};
  const datamunge_plot_RGB white = {255, 255, 255, 1};
  const datamunge_plot_RGB black = {0, 0, 0, 1};

  CHECK_OK(datamunge_plot_raster_text(raster, 30, 40, "AV", 2, white, 24,
                                      DATAMUNGE_PLOT_TEXT_START, false));
  const size_t horizontal_count = count_painted(raster);
  CHECK(horizontal_count > 75);
  for (size_t y = 0; y < raster.height; ++y) {
    for (size_t x = 0; x < raster.width; ++x) {
      if (painted(raster, x, y)) CHECK(x >= 29 && y <= 40);
    }
  }
  datamunge_plot_raster_fill(raster, black);
  CHECK_OK(datamunge_plot_raster_text(raster, 30, 40, "AV", 2, white, 24,
                                      DATAMUNGE_PLOT_TEXT_START, true));
  const size_t rotated_count = count_painted(raster);
  CHECK(rotated_count > horizontal_count / 2 && rotated_count < horizontal_count * 2);
  for (size_t y = 0; y < raster.height; ++y) {
    for (size_t x = 0; x < raster.width; ++x) {
      if (painted(raster, x, y)) CHECK(x <= 30 && y <= 41);
    }
  }

  datamunge_plot_raster_fill(raster, black);
  CHECK_OK(datamunge_plot_raster_text(raster, 9000, -9000, "W", 1, white, 20,
                                      DATAMUNGE_PLOT_TEXT_MIDDLE, false));
  CHECK_OK(datamunge_plot_raster_text(raster, 30, 40, "   ", 3, white, 24,
                                      DATAMUNGE_PLOT_TEXT_END, false));
  CHECK_OK(datamunge_plot_raster_text(raster, 30, 40, NULL, 0, white, 24,
                                      DATAMUNGE_PLOT_TEXT_END, false));
  CHECK(count_painted(raster) == 0);
  CHECK_STATUS(datamunge_plot_raster_text(raster, NAN, 40, "W", 1, white, 24,
                                          DATAMUNGE_PLOT_TEXT_START, false), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_plot_raster_text(raster, 30, 40, "W", 1, white, 1e60,
                                          DATAMUNGE_PLOT_TEXT_START, false), DATAMUNGE_LENGTH_ERROR);

  const char glyphs[] = "Wide kerning and curves: AVATAR fizzle! WiWa Ø æ μ & what a long run.";
  Allocations trace = {0};
  const datamunge_allocator allocator = {count_alloc, count_realloc, count_free, &trace};
  datamunge_set_allocator(&allocator);
  datamunge_status status = datamunge_plot_raster_text(raster, 20, 45,
      glyphs, sizeof(glyphs) - 1, white, 38, DATAMUNGE_PLOT_TEXT_START, false);
  datamunge_set_allocator(NULL);
  CHECK(status == DATAMUNGE_OK && trace.live == 0);
  CHECK(count_painted(raster) > 0 && trace.calls >= 4);

  const size_t attempts = trace.calls;
  for (size_t fail = 1; fail <= attempts; ++fail) {
    datamunge_plot_raster_fill(raster, black);
    trace = (Allocations){.fail = fail};
    datamunge_set_allocator(&allocator);
    status = datamunge_plot_raster_text(raster, 20, 45,
        glyphs, sizeof(glyphs) - 1, white, 38, DATAMUNGE_PLOT_TEXT_START, false);
    datamunge_set_allocator(NULL);
    CHECK(status == DATAMUNGE_NO_MEMORY);
    CHECK(trace.live == 0);
    CHECK(count_painted(raster) == 0);
  }
  return check_finish();
}
