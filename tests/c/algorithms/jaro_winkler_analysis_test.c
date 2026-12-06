#include <datamunge/algorithms/jaro_winkler_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

typedef struct {
  const datamunge_algorithms_JaroWinklerEvent* events;
  size_t                                       calls;
  bool                                         corrupt;
} Capture;

static datamunge_algorithms_JaroWinklerEvent read_event(const void* user, size_t index) {
  Capture* capture = (Capture*)user;
  ++capture->calls;
  datamunge_algorithms_JaroWinklerEvent e = capture->events[index];
  if (capture->corrupt && e.phase == DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE && e.compared &&
      e.equal)
    e.first_index = SIZE_MAX;
  return e;
}

int main(void) {
  size_t                                          count = 0;
  const datamunge_algorithms_JaroWinklerNamePair* pairs =
      datamunge_algorithms_jaro_winkler_name_pairs(&count);
  CHECK(count == 5 && pairs[0].first.size == 6);
  CHECK_STR(pairs[0].first.data, "MARTHA");
  CHECK_STR(pairs[4].second.data, "fghij");

  const datamunge_text query = datamunge_text_n(
      "\xFF\0"
      "B",
      3);
  const datamunge_text names[] = {
      datamunge_text_of("a"),
      query,
      datamunge_text_n(
          "\xFF\0"
          "C",
          3),
      query};
  datamunge_algorithms_JaroWinklerRankedName* rank   = NULL;
  datamunge_algorithms_JaroWinklerRankLimits  limits = {4, 13};
  CHECK_OK(datamunge_algorithms_jaro_winkler_rank(names, 4, query, 2, .1, limits, &rank, &count));
  CHECK(count == 2 && rank[0].index == 1 && rank[1].index == 3);
  CHECK(rank[0].score.winkler == 1 && rank[0].score.matches == 3);
  datamunge_free(rank);
  rank                   = NULL;
  limits.max_total_bytes = 12;
  CHECK_STATUS(
      datamunge_algorithms_jaro_winkler_rank(names, 4, query, 0, .1, limits, &rank, &count),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!rank);
  CHECK_STATUS(
      datamunge_algorithms_jaro_winkler_rank(names, 4, query, 0, NAN, limits, &rank, &count),
      DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_JaroWinklerTrace trace = {0};
  CHECK_OK(datamunge_algorithms_jaro_winkler_trace(
      query, names[2], .1, (datamunge_algorithms_JaroWinklerOptions){0}, &trace));
  Capture                 capture = {trace.events, 0, false};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_jaro_winkler_match_diagram(
          query, names[2], trace.run.matches, trace.event_count, read_event, &capture, 5, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(capture.calls == 0 && !diagram);
  CHECK_OK(datamunge_algorithms_jaro_winkler_match_diagram(
      query, names[2], trace.run.matches, trace.event_count, read_event, &capture, 6, &diagram));
  CHECK(capture.calls == trace.event_count);
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "FF");
  CHECK_CONTAINS(svg, "00");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram         = NULL;
  capture.corrupt = true;
  CHECK_STATUS(
      datamunge_algorithms_jaro_winkler_match_diagram(
          query, names[2], trace.run.matches, trace.event_count, read_event, &capture, 6, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Jaro diagram accepted match metadata");
  CHECK(!diagram);
  datamunge_algorithms_JaroWinklerTrace_free(&trace);
  return check_finish();
}
