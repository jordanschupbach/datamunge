#include <datamunge/base/alloc.h>
#include <datamunge/nn/profiler_plots.h>

#include "../check.h"

/** @brief Check borrowed text without assuming a NUL terminator. */
static void check_text(datamunge_text text, const char* expected) {
  CHECK(text.size == strlen(expected) && !memcmp(text.data, expected, text.size));
}

/** @brief Verify independent rankings, stable ties, units and folded remainder shares. */
static void check_bars(void) {
  const datamunge_nn_ProfileRow rows[] = {
      {.name = {"a", 1}, .self_us = 1000, .self_allocated_bytes = -100},
      {.name = {"b", 1}, .self_us = 5000, .self_allocated_bytes = 500000},
      {.name = {"c", 1}, .self_us = 5000, .self_allocated_bytes = 400000},
      {.name = {"d", 1}, .self_us = 3000, .self_allocated_bytes = 1200000}};
  datamunge_nn_ProfileBars bars = {0};
  CHECK_STATUS(datamunge_nn_profile_bars(rows, 4, 0, &bars), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_profile_bars: max_rows must be at least 1");
  CHECK_STATUS(datamunge_nn_profile_bars(NULL, 0, 1, &bars), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_profile_bars: the profiler has no events");
  CHECK_OK(datamunge_nn_profile_bars(rows, 4, 1, &bars));
  CHECK(bars.size == 2 && bars.total_ms == 14 && bars.max_ms == 9);
  CHECK_NEAR(bars.total_mb, 2.1, 1e-14);
  CHECK_NEAR(bars.max_mb, 1.2, 1e-14);
  check_text(bars.time[0].name, "b");
  check_text(bars.time[1].name, "(other)");
  check_text(bars.memory[0].name, "d");
  check_text(bars.memory[1].name, "(other)");
  CHECK_NEAR(bars.time[1].share, 900.0 / 14, 1e-14);
  CHECK_NEAR(bars.memory[1].value, .9, 1e-14);
  datamunge_nn_ProfileBars_free(&bars);
  CHECK(!bars.time && !bars.memory && !bars.size);
  CHECK_OK(datamunge_nn_profile_bars(rows, 4, SIZE_MAX, &bars));
  CHECK(bars.size == 4);
  check_text(bars.time[1].name, "c");
  check_text(bars.memory[3].name, "a");
  CHECK(bars.memory[3].value == 0 && bars.memory[3].share == 0);
  datamunge_nn_ProfileBars_free(&bars);
}

/** @brief Verify repeated stack paths, duration ties, non-consecutive source depths and empty
 * names. */
static void check_frames(void) {
  const datamunge_nn_ProfileEvent events[] = {
      {.name = {"b", 1}, .depth = 3, .start_us = 2, .duration_us = 4},
      {.name = {"a", 1}, .depth = 3, .start_us = 6, .duration_us = 4},
      {.name = {"r", 1}, .start_us = 0, .duration_us = 10},
      {.name = {"b", 1}, .category = {"second", 6}, .depth = 1, .start_us = 15, .duration_us = 4},
      {.name = {"a", 1}, .depth = 1, .start_us = 20, .duration_us = 4},
      {.name = {"r", 1}, .start_us = 14, .duration_us = 10},
      {.name = {"b", 1}, .depth = 4, .start_us = 27, .duration_us = 3},
      {.name = {"", 0}, .start_us = 25, .duration_us = 4},
      {.name = {"ignored", 7}, .thread = 1, .duration_us = 50}};
  const datamunge_nn_ProfileSnapshot snapshot = {events, sizeof(events) / sizeof(events[0]), 60};
  datamunge_nn_FlameFrames           frames   = {0};
  CHECK_OK(datamunge_nn_flame_frames(&snapshot, 0, &frames));
  CHECK(frames.size == 5 && frames.max_depth == 1 && frames.root_us == 24);
  check_text(frames.frames[0].path, "r");
  check_text(frames.frames[1].path, "r;a");
  check_text(frames.frames[2].path, "r;b");
  CHECK(frames.frames[0].calls == 2 && frames.frames[0].total_us == 20);
  CHECK(frames.frames[1].calls == 2 && frames.frames[1].start_us == 0);
  CHECK(frames.frames[2].calls == 2 && frames.frames[2].start_us == 8);
  check_text(frames.frames[3].path, "");
  check_text(frames.frames[4].path, "b");
  CHECK(frames.frames[4].depth == 1 && frames.frames[4].start_us == 20);
  datamunge_nn_FlameFrames_free(&frames);
  CHECK_OK(datamunge_nn_flame_frames(&snapshot, 1, &frames));
  CHECK(frames.size == 1 && frames.root_us == 50);
  check_text(frames.frames[0].path, "ignored");
  datamunge_nn_FlameFrames_free(&frames);
  CHECK_OK(datamunge_nn_flame_frames(&snapshot, 2, &frames));
  CHECK(frames.size == 0 && frames.frames == NULL);
}

/** @brief Exercise a long stack without recursion in the native layout. */
static void check_deep_stack(void) {
  const size_t               count  = 2048;
  datamunge_nn_ProfileEvent* events = datamunge_calloc(count, sizeof(*events));
  CHECK(events != NULL);
  if (!events)
    return;
  for (size_t i = 0; i < count; ++i) {
    events[i].name        = datamunge_text_of("x");
    events[i].depth       = (int)i;
    events[i].start_us    = (double)i;
    events[i].duration_us = (double)(count - i);
  }
  const datamunge_nn_ProfileSnapshot snapshot = {events, count, (double)count};
  datamunge_nn_FlameFrames           frames   = {0};
  CHECK_OK(datamunge_nn_flame_frames(&snapshot, 0, &frames));
  CHECK(frames.size == count && frames.max_depth == (int)count - 1);
  CHECK(
      frames.frames[count - 1].path.size == 2 * count - 1 &&
      frames.frames[count - 1].start_us == 0);
  datamunge_nn_FlameFrames_free(&frames);
  datamunge_free(events);
}

int main(void) {
  check_bars();
  check_frames();
  check_deep_stack();
  return check_finish();
}
