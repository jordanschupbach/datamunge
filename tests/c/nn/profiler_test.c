#include <datamunge/base/alloc.h>
#include <datamunge/nn/memory.h>
#include <datamunge/nn/profiler.h>

#include "../check.h"

/** @brief Supply known times for scopes, explicit intervals and wall measurements. */
static int64_t clock_value(void* user) {
  return *(int64_t*)user;
}

/** @brief Observe borrowed event data and exercise propagation of a visitor failure. */
static datamunge_status visitor(void* user, const datamunge_nn_ProfileEvent* events, size_t count) {
  *(size_t*)user = count;
  CHECK(events && events[0].depth == 1);
  return DATAMUNGE_RUNTIME_ERROR;
}

int main(void) {
  int64_t                   now    = 1000000;
  datamunge_nn_Profiler*    first  = NULL;
  datamunge_nn_Profiler*    second = NULL;
  datamunge_nn_ProfileScope outer = {0}, inner = {0}, stale = {0};
  CHECK_OK(datamunge_nn_ProfileScope_begin(
      &outer, datamunge_text_of("inactive"), datamunge_text_of("region")));
  CHECK(!outer.generation);
  CHECK_OK(datamunge_nn_ProfileScope_end(&outer));
  CHECK_OK(datamunge_nn_Profiler_create(clock_value, &now, &first));
  CHECK_OK(datamunge_nn_Profiler_create(clock_value, &now, &second));
  const uint64_t generation = datamunge_nn_Profiler_start(first);
  CHECK(generation && datamunge_nn_profiling() && datamunge_nn_Profiler_active(first));

  CHECK_OK(datamunge_nn_ProfileScope_begin(
      &outer, datamunge_text_n("out\0er", 6), datamunge_text_of("region")));
  now += 10000;
  datamunge_nn_note_storage_alloc(128);
  CHECK_OK(datamunge_nn_ProfileScope_begin(
      &inner, datamunge_text_of("inner\"\\\n\t"), datamunge_text_of("stage")));
  datamunge_nn_note_storage_alloc(64);
  now += 20000;
  CHECK_OK(datamunge_nn_ProfileScope_end(&inner));
  now += 30000;
  CHECK_OK(datamunge_nn_ProfileScope_end(&outer));
  datamunge_nn_note_storage_free(64);
  datamunge_nn_note_storage_free(128);
  CHECK_OK(datamunge_nn_Profiler_record(
      first,
      datamunge_text_of("manual"),
      datamunge_text_of("stage"),
      0,
      now,
      now + 10000,
      generation,
      0,
      0));
  CHECK_OK(datamunge_nn_Profiler_record(
      first,
      datamunge_text_of("stale"),
      datamunge_text_of("stage"),
      0,
      now,
      now,
      generation + 1,
      0,
      0));

  now += 100000;
  CHECK_OK(datamunge_nn_ProfileScope_begin(
      &stale, datamunge_text_of("stale"), datamunge_text_of("region")));
  datamunge_nn_Profiler_stop(first);
  CHECK(!datamunge_nn_Profiler_active(first) && !datamunge_nn_profiling());
  CHECK(datamunge_nn_Profiler_wall_us(first) == 160);
  CHECK(datamunge_nn_Profiler_start(second) != generation);
  CHECK_OK(datamunge_nn_ProfileScope_end(&stale));
  datamunge_nn_Profiler_free(second);
  CHECK(!datamunge_nn_profiling());

  datamunge_nn_ProfileSnapshot snapshot = {0};
  size_t                       visited  = 0;
  CHECK_STATUS(datamunge_nn_Profiler_visit(first, visitor, &visited), DATAMUNGE_RUNTIME_ERROR);
  CHECK(visited == 3);
  CHECK_OK(datamunge_nn_Profiler_snapshot(first, &snapshot));
  CHECK(snapshot.size == 3 && snapshot.wall_us == 160);
  CHECK(snapshot.events[0].depth == 1 && snapshot.events[0].duration_us == 20);
  CHECK(snapshot.events[1].depth == 0 && snapshot.events[1].duration_us == 60);
  CHECK(snapshot.events[0].allocated_bytes == 64 && snapshot.events[1].allocated_bytes == 192);
  CHECK(snapshot.events[1].live_delta_bytes == 192);
  datamunge_nn_ProfileRow* rows  = NULL;
  size_t                   count = 0;
  CHECK_OK(datamunge_nn_profile_summarize(&snapshot, &rows, &count));
  CHECK(count == 3 && rows[0].name.size == 6 && !memcmp(rows[0].name.data, "out\0er", 6));
  CHECK(rows[0].self_us == 40 && rows[0].total_us == 60 && rows[0].self_allocated_bytes == 128);
  CHECK(rows[1].self_us == 20 && rows[2].self_us == 10);
  datamunge_free(rows);

  datamunge_nn_ProfileTimeline timeline = {0};
  CHECK_OK(datamunge_nn_profile_timeline(&snapshot, 15, 65, &timeline));
  CHECK(timeline.bar_count == 3 && timeline.lane_count == 2 && timeline.name_count == 3);
  CHECK(timeline.bars[0].x0 == 15 && timeline.bars[0].x1 == 30 && timeline.bars[0].lane == 1);
  CHECK(timeline.bars[1].rank == 0 && timeline.bars[1].x1 == 60);
  CHECK(timeline.bars[2].lane == 0 && timeline.bars[2].x1 == 65);
  datamunge_nn_ProfileTimeline_free(&timeline);
  CHECK_STATUS(
      datamunge_nn_profile_timeline(&snapshot, 400, 500, &timeline), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_text json = {0}, markdown = {0};
  CHECK_OK(datamunge_nn_Profiler_chrome_trace(first, &json));
  CHECK(strstr(json.data, "\"name\":\"out\\u0000er\"") != NULL);
  CHECK(strstr(json.data, "inner\\\"\\\\\\n\\t") != NULL);
  CHECK(json.size == strlen(json.data));
  CHECK_OK(datamunge_nn_Profiler_markdown(first, 1, &markdown));
  CHECK(markdown.size > strlen(markdown.data)); // Embedded NUL remains in the Markdown name.
  CHECK(strstr(markdown.data + strlen(markdown.data) + 1, "(other)") != NULL);
  datamunge_free((void*)json.data);
  datamunge_free((void*)markdown.data);
  datamunge_nn_Profiler_clear(first);
  datamunge_nn_ProfileSnapshot empty = {0};
  CHECK_OK(datamunge_nn_Profiler_snapshot(first, &empty));
  CHECK(empty.size == 0 && empty.wall_us == 160);
  datamunge_nn_ProfileSnapshot_free(&empty);
  datamunge_nn_Profiler_free(first);
  CHECK(snapshot.events[1].name.size == 6);
  datamunge_nn_ProfileSnapshot_free(&snapshot);
  return check_finish();
}
