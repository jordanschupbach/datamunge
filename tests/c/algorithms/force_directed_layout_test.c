/* C tests for algorithms/force_directed_layout.h. */
#include <datamunge/algorithms/force_directed_layout.h>
#include <datamunge/base/alloc.h>

#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ForceDirectedEdge* e = NULL;
  size_t m = 0;
  CHECK_OK(datamunge_algorithms_force_directed_layout_example_edges(&e, &m));
  CHECK(m == 3 && e[0].u == 0 && e[2].v == 3);

  datamunge_algorithms_ForceDirectedTrace t;
  CHECK_OK(datamunge_algorithms_force_directed_layout_run(4, NULL, e, m, 50, 42, 0, 0, &t));
  CHECK(t.vertex_count == 4 && t.frames == NULL && t.initial == NULL && t.work.seeded && t.work.seed == 42);
  CHECK(t.work.uniform_values == 8 && t.work.completed_iterations == 50 && t.work.pair_visits == 300);
  CHECK(t.work.edge_visits == 150 && t.work.attraction_visits == 150 && t.work.vertex_moves == 200);
  CHECK(t.work.normalized && t.work.k == 0.5);
  {
    double mx = 0, my = 0, extent = 0;
    for (int i = 0; i < 4; ++i) {
      mx += t.positions[i].x;
      my += t.positions[i].y;
      const double r = hypot(t.positions[i].x, t.positions[i].y);
      if (r > extent) extent = r;
    }
    CHECK(fabs(mx) < 1e-12 && fabs(my) < 1e-12 && fabs(extent - 1) < 1e-12);
  }
  datamunge_algorithms_ForceDirectedMetrics metrics;
  CHECK_OK(datamunge_algorithms_force_directed_layout_metrics(t.positions, 4, e, m, &metrics));
  CHECK(metrics.pair_visits == 6 && metrics.active_edges == 3 && fabsl(metrics.max_radius - 1) < 1e-12L);
  CHECK(metrics.min_pair_distance > 0 && metrics.potential == metrics.repulsion_potential + metrics.attraction_potential);
  datamunge_algorithms_ForceDirectedTrace_free(&t);

  const datamunge_algorithms_Point2D start[] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
  CHECK_OK(datamunge_algorithms_force_directed_layout_run(4, start, e, m, 5, 7, 1, 0, &t));
  CHECK(!t.work.seeded && t.work.seed == 0 && t.work.uniform_values == 0 && t.frame_count == 5);
  CHECK(t.initial[3].x == 1 && t.edge_count == 3 && t.frames[0].temperature == 0.1 && t.frames[4].iteration == 4);
  CHECK(t.raw_final[0].x == t.frames[4].positions[0].x);
  datamunge_algorithms_ForceDirectedTrace_free(&t);

  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_force_directed_layout_trace_entries(4, 3, 5, &entries));
  CHECK(entries == 3 + 12 + 5 * 13);
  CHECK_OK(datamunge_algorithms_force_directed_layout_trace_entries(1, 3, 5, &entries));
  CHECK(entries == 6);
  CHECK_STATUS(datamunge_algorithms_force_directed_layout_run(4, start, e, m, 5, 7, 1, 79, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "force layout whole trace cap");
  CHECK_STATUS(datamunge_algorithms_force_directed_layout_run(3, NULL, e, m, 5, 7, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "force layout endpoint out of range");
  const datamunge_algorithms_Point2D bad[] = {{0, 0}, {NAN, 0}, {0, 1}, {1, 1}};
  CHECK_STATUS(datamunge_algorithms_force_directed_layout_run(4, bad, e, m, 5, 7, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "force layout coordinate must be finite");
  CHECK_STATUS(datamunge_algorithms_force_directed_layout_trace_entries((size_t)-1, 0, 0, &entries),
               DATAMUNGE_LENGTH_ERROR);
  /* n < 2: no sweeps, no normalization */
  CHECK_OK(datamunge_algorithms_force_directed_layout_run(1, NULL, NULL, 0, 50, 42, 0, 0, &t));
  CHECK(!t.work.normalized && t.work.completed_iterations == 0 && t.work.uniform_values == 2);
  CHECK(fabs(t.positions[0].x) <= 0.5 && fabs(t.positions[0].y) <= 0.5);
  datamunge_algorithms_ForceDirectedTrace_free(&t);
  datamunge_free(e);
  datamunge_algorithms_ForceDirectedTrace_free(NULL);
  return check_finish();
}
