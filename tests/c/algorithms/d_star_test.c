/** @file d_star_test.c
 *  @brief C tests for algorithms/d_star.h. */
#include "../check.h"

#include <datamunge/algorithms/d_star.h>
#include <datamunge/base/status.h>
#include <stdint.h>
#include <string.h>

enum { R = 3, C = 4, N = R * C };
static unsigned char grid[N];

static int read_cell(void* ctx, int row, int column) {
  (void)ctx;
  return grid[row * C + column];
}
static int pushed[2 * N], npushed;
static void push_cell(void* ctx, int row, int column) {
  (void)ctx;
  pushed[2 * npushed] = row;
  pushed[2 * npushed + 1] = column;
  ++npushed;
}
static void write_cell(void* ctx, int row, int column, int blocked) {
  (void)ctx;
  grid[row * C + column] = (unsigned char)blocked;
}

int main(void) {
  uint64_t g[N], rhs[N];
  size_t heap[N], position[N];
  datamunge_algorithms_DStarKey keys[N];
  datamunge_algorithms_DStarLite s;
  memset(&s, 0, sizeof s);
  s.rows = R;
  s.columns = C;
  s.count = N;
  s.blocked = read_cell;
  s.set_blocked = write_cell;
  s.goal_row = 2;
  s.goal_column = 3;
  s.g = g;
  s.rhs = rhs;
  s.heap = heap;
  s.position = position;
  s.keys = keys;
  CHECK_OK(datamunge_algorithms_DStarLite_init(&s));
  CHECK(s.heap_size == 1 && rhs[2 * C + 3] == 0 && s.pending.queue_inserts == 1);

  datamunge_algorithms_DStarRoute r;
  datamunge_algorithms_DStarWork w;
  CHECK_OK(datamunge_algorithms_DStarLite_repair(&s, NULL, 0, &r, &w));
  CHECK(r.found && r.length == 6 && r.cost == 5 && r.cells[0] == 0 && r.cells[10] == 2 && r.cells[11] == 3);
  CHECK(w.pops > 0 && s.pending.pops == 0);
  datamunge_algorithms_DStarRoute_free(&r);

  /* Wall off column 1 except the bottom row; the route detours. */
  const int cells[4] = {0, 1, 1, 1};
  const unsigned char flags[2] = {1, 1};
  CHECK_OK(datamunge_algorithms_DStarLite_update_cells(&s, cells, flags, 2));
  CHECK(grid[1] == 1 && grid[C + 1] == 1 && s.pending.changed_cells == 2);
  datamunge_algorithms_DStarTrace t;
  CHECK_OK(datamunge_algorithms_DStarLite_repair(&s, &t, 0, &r, &w));
  CHECK(r.found && r.cost == 5);
  CHECK(t.nsteps > 0 && t.captured_entries == 5 * N + t.nopen + t.nsteps);
  CHECK(t.final_g[0] == 5 && t.final_top.first >= 5);
  datamunge_algorithms_DStarTrace_free(&t);
  datamunge_algorithms_DStarRoute_free(&r);

  CHECK_OK(datamunge_algorithms_DStarLite_move_start(&s, 2, 0));
  CHECK(s.modifier == 2 && s.pending.start_moves == 1);
  CHECK_OK(datamunge_algorithms_DStarLite_repair(&s, NULL, 0, &r, &w));
  CHECK(r.found && r.cost == 3);
  datamunge_algorithms_DStarRoute_free(&r);
  /* Route cells can stream to a callback instead of the library buffer. */
  CHECK_OK(datamunge_algorithms_DStarLite_move_start(&s, 0, 0));
  s.route_push = push_cell;
  CHECK_OK(datamunge_algorithms_DStarLite_repair(&s, NULL, 0, &r, &w));
  CHECK(r.found && r.cells == NULL && r.length == (size_t)npushed && npushed == 6 && pushed[10] == 2 && pushed[11] == 3);
  s.route_push = NULL;
  CHECK_STATUS(datamunge_algorithms_DStarLite_move_start(&s, 3, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "D* Lite coordinate outside grid");
  CHECK_STATUS(datamunge_algorithms_DStarLite_repair(&s, &t, 10, &r, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "D* Lite trace base cap exceeded");

  size_t count = 0;
  CHECK_STATUS(datamunge_algorithms_d_star_dimensions(0, 3, 0, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_d_star_dimensions(70000, 70000, 0, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_d_star_dimensions(3, 4, 12, &count));
  CHECK(count == 12);
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    const int path[8] = {2, 0, 2, 1, 2, 2, 2, 3};
    CHECK_OK(datamunge_algorithms_plot_grid_route(&b, grid, R, C, 4096, path, 4, 3, 1, 2, 0, 2, 3));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == N + 2 + 4);
    CHECK_STATUS(datamunge_algorithms_plot_grid_route(&b, grid, R, C, 4096, path, 4, 2, 1, 2, 0, 2, 3),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "grid route endpoints/cost malformed");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
