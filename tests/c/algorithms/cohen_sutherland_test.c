/* C tests for datamunge/algorithms/cohen_sutherland.h. */
#include "../check.h"

#include <datamunge/algorithms/cohen_sutherland.h>
#include <math.h>

int main(void) {
  uint8_t code = 0;
  CHECK_OK(datamunge_algorithms_cohen_sutherland_outcode(-1, 5, 0, 0, 4, 4, &code));
  CHECK(code == (1 | 8));
  CHECK_OK(datamunge_algorithms_cohen_sutherland_outcode(2, 2, 0, 0, 4, 4, &code));
  CHECK(code == 0);
  CHECK_STATUS(datamunge_algorithms_cohen_sutherland_outcode(NAN, 0, 0, 0, 4, 4, &code), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cohen-Sutherland requires finite coordinates");
  CHECK_STATUS(datamunge_algorithms_cohen_sutherland_outcode(0, 0, 4, 0, 0, 4, &code), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cohen-Sutherland requires ordered rectangle bounds");

  datamunge_algorithms_ClippedSegment s;
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip(-2, 2, 6, 2, 0, 0, 4, 4, &s));
  CHECK(s.visible && s.x0 == 0 && s.y0 == 2 && s.x1 == 4 && s.y1 == 2);
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip(-2, -2, 6, 6, 0, 0, 4, 4, &s));
  CHECK(s.visible && s.x0 == 0 && s.y0 == 0 && s.x1 == 4 && s.y1 == 4);
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip(-2, 5, 6, 5, 0, 0, 4, 4, &s));
  CHECK(!s.visible && s.x0 == 0 && s.y1 == 0);

  datamunge_algorithms_CohenSutherlandTrace t;
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip_trace(-2, 2, 6, 2, 0, 0, 4, 4, &t));
  CHECK(t.step_count == 3 && t.intersections == 2 && t.outcode_evaluations == 4 && t.or_tests == 3 && t.and_tests == 2);
  CHECK(t.steps[0].action == DATAMUNGE_ALGORITHMS_CLIP_LEFT && t.steps[0].replaced_endpoint == 0);
  CHECK(t.steps[1].action == DATAMUNGE_ALGORITHMS_CLIP_RIGHT && t.steps[1].replaced_endpoint == 1);
  CHECK(t.steps[2].action == DATAMUNGE_ALGORITHMS_CLIP_ACCEPT && t.steps[2].replaced_endpoint == 2);
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip_trace(-2, 5, 6, 5, 0, 0, 4, 4, &t));
  CHECK(t.step_count == 1 && t.steps[0].action == DATAMUNGE_ALGORITHMS_CLIP_REJECT && !t.result.visible);
  /* A diagonal that misses the corner region: rejected after a cut. */
  CHECK_OK(datamunge_algorithms_cohen_sutherland_clip_trace(-3, 1, 1, 6, 0, 0, 4, 4, &t));
  CHECK(!t.result.visible && t.steps[t.step_count - 1].action == DATAMUNGE_ALGORITHMS_CLIP_REJECT);
  return check_finish();
}
