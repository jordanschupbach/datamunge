/* C tests for algorithms/circle_packing.h. */
#include <datamunge/algorithms/circle_packing.h>
#include <datamunge/base/alloc.h>

#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_CirclePackingOptions def = {1000, 0.08, 0, 100, 0};
  const datamunge_algorithms_CirclePackingEdge e[] = {{0, 1}, {1, 2}, {2, 0}, {1, 0}, {3, 3}};
  datamunge_algorithms_Circle2D* c = NULL;
  CHECK_OK(datamunge_algorithms_circle_packing_layout(4, e, 5, def, &c));
  CHECK(c[0].radius == 0.45 && c[3].radius == 0.45);
  {
    double mx = 0, my = 0, extent = 0;
    for (int i = 0; i < 4; ++i) {
      mx += c[i].center.x;
      my += c[i].center.y;
      const double r = hypot(c[i].center.x, c[i].center.y);
      if (r > extent) extent = r;
    }
    CHECK(fabs(mx) < 1e-12 && fabs(my) < 1e-12 && fabs(extent - 1) < 1e-12);
  }
  datamunge_free(c);
  CHECK_OK(datamunge_algorithms_circle_packing_layout(0, NULL, 0, def, &c));
  CHECK(c == NULL);

  datamunge_algorithms_CirclePackingTrace t;
  datamunge_algorithms_CirclePackingOptions o = def;
  o.iterations = 25;
  o.snapshot_stride = 10;
  CHECK_OK(datamunge_algorithms_circle_packing_trace(4, e, 5, o, &t));
  CHECK(t.frame_count == 4 && t.frames[0].iteration == 0 && t.frames[3].iteration == 25);
  CHECK(t.frames[0].max_displacement == 0 && t.frames[1].circle_count == 4 && t.frames[1].circles[0].radius == 1);
  CHECK(t.work.unique_edges == 3 && t.work.ignored_self_loops == 1 && t.work.collapsed_duplicates == 1);
  CHECK(t.work.pair_visits == 150 && t.work.position_updates == 100 && t.work.completed_iterations == 25);
  CHECK(t.work.frame_pair_visits == 24 && t.work.output_pair_visits == 6 && t.output_metrics.circle_count == 4);
  CHECK(t.frames[3].energy < t.frames[0].energy);
  datamunge_algorithms_CirclePackingTrace_free(&t);

  o.max_snapshots = 3;
  CHECK_STATUS(datamunge_algorithms_circle_packing_trace(4, e, 5, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "circle layout: complete snapshot cap exceeded");
  o.max_snapshots = 0;
  o.max_pair_visits = 149;
  CHECK_STATUS(datamunge_algorithms_circle_packing_layout(4, e, 5, o, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "circle layout: complete pair-work cap exceeded");
  o.max_pair_visits = 0;
  o.step_size = -1;
  CHECK_STATUS(datamunge_algorithms_circle_packing_layout(4, e, 5, o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_circle_packing_layout(3, e, 5, def, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circle layout: endpoint out of range");

  const datamunge_algorithms_Circle2D d[] = {{{0, 0}, 1}, {{2, 0}, 1}, {{0, 1.5}, 0}};
  datamunge_algorithms_CirclePackingMetrics m;
  CHECK_OK(datamunge_algorithms_circle_packing_metrics(d, 3, e, 2, 1e-9, &m));
  CHECK(m.pair_visits == 3 && m.edge_contacts == 1 && m.zero_radii == 1 && m.overlapping_pairs == 0);
  CHECK(m.unique_edges == 2 && m.min_gap == 0 && m.nonedge_contacts == 0);
  CHECK_STATUS(datamunge_algorithms_circle_packing_metrics(d, 3, e, 2, -1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circle metrics: invalid tolerance");
  const datamunge_algorithms_Circle2D bad[] = {{{0, 0}, -1}};
  CHECK_STATUS(datamunge_algorithms_circle_packing_metrics(bad, 1, NULL, 0, 0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circle metrics: invalid disk");
  datamunge_algorithms_CirclePackingTrace_free(NULL);
  return check_finish();
}
