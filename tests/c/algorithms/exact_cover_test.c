#include <datamunge/algorithms/exact_cover.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>

#include "../check.h"

typedef struct {
  size_t                              meshes, events;
  bool                                fail;
  datamunge_algorithms_ExactCoverNode original[3];
} Trace;

static datamunge_status
observe_mesh(void* user, const datamunge_algorithms_ExactCoverNode* nodes, size_t n, bool final) {
  Trace* trace = user;
  CHECK(n == 3 && final == (trace->meshes++ != 0));
  if (!final)
    memcpy(trace->original, nodes, sizeof trace->original);
  else {
    for (size_t i = 0; i < n; ++i) {
      const datamunge_algorithms_ExactCoverNode a = trace->original[i], b = nodes[i];
      CHECK(
          a.left == b.left && a.right == b.right && a.up == b.up && a.down == b.down &&
          a.column == b.column && a.row == b.row && a.size == b.size);
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status step(void* user, const datamunge_algorithms_ExactCoverStep* event) {
  Trace*                                     trace      = user;
  const datamunge_algorithms_ExactCoverEvent expected[] = {
      DATAMUNGE_EXACT_COVER_CHOOSE_COLUMN,
      DATAMUNGE_EXACT_COVER_SELECT_ROW,
      DATAMUNGE_EXACT_COVER_SOLUTION,
      DATAMUNGE_EXACT_COVER_UNSELECT_ROW,
      DATAMUNGE_EXACT_COVER_FINISHED};
  const size_t i = trace->events++;
  CHECK(event->kind == expected[i] && event->columns == 1);
  CHECK(event->column_sizes[0] == ((i == 0 || i == 4) ? 1 : -1));
  CHECK(event->depth == (size_t)(i == 1 || i == 2));
  if (event->depth)
    CHECK(event->partial_rows[0] == 0);
  return trace->fail ? DATAMUNGE_RUNTIME_ERROR : DATAMUNGE_OK;
}

static void search(void) {
  size_t nodes = 0;
  CHECK_OK(datamunge_algorithms_exact_cover_node_count(3, 4, 9, &nodes));
  CHECK(nodes == 13);
  CHECK_STATUS(
      datamunge_algorithms_exact_cover_node_count(INT_MAX, 0, 0, &nodes), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_algorithms_exact_cover_node_count(0, 0, SIZE_MAX, &nodes), DATAMUNGE_LENGTH_ERROR);
  const int                                cell[]   = {0};
  const datamunge_algorithms_ExactCoverRow row      = {cell, 1};
  Trace                                    trace    = {0};
  datamunge_algorithms_ExactCoverObserver  observer = {&trace, observe_mesh, step, 20};
  datamunge_algorithms_ExactCoverOutcome   out      = {0};
  CHECK_OK(datamunge_algorithms_exact_cover(1, &row, 1, &observer, &out));
  CHECK(out.solved && out.row_count == 1 && out.rows[0] == 0);
  CHECK(out.captured_entries == 20 && trace.meshes == 2 && trace.events == 5);
  CHECK(out.work.covers == 1 && out.work.uncovers == 1 && out.work.header_link_writes == 4);
  CHECK(
      out.work.row_attempts == 1 && out.work.row_restorations == 1 && out.work.maximum_depth == 1);
  datamunge_algorithms_ExactCoverOutcome_free(&out);
  trace                = (Trace){0};
  observer.max_entries = 7;
  CHECK_STATUS(
      datamunge_algorithms_exact_cover(1, &row, 1, &observer, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK(!trace.meshes && !trace.events && !out.rows);
  observer.max_entries = 19;
  CHECK_STATUS(
      datamunge_algorithms_exact_cover(1, &row, 1, &observer, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK(trace.meshes == 1 && trace.events == 4 && !out.rows);
  trace = (Trace){.fail = true};
  CHECK_STATUS(
      datamunge_algorithms_exact_cover(1, &row, 1, &observer, &out), DATAMUNGE_RUNTIME_ERROR);
  CHECK(trace.meshes == 1 && trace.events == 1 && !out.rows);
  CHECK_OK(datamunge_algorithms_exact_cover(0, NULL, 0, NULL, &out));
  CHECK(out.solved && !out.row_count && out.work.search_entries == 1);
  datamunge_algorithms_ExactCoverOutcome_free(&out);
  CHECK_OK(datamunge_algorithms_exact_cover(2, &row, 1, NULL, &out));
  CHECK(!out.solved && out.work.dead_ends == 1 && out.work.column_scans == 2);
  datamunge_algorithms_ExactCoverOutcome_free(&out);
  const int                                repeated[] = {0, 0};
  const datamunge_algorithms_ExactCoverRow invalid    = {repeated, 2};
  CHECK_STATUS(
      datamunge_algorithms_exact_cover(2, &invalid, 1, NULL, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "exact-cover repeated column within row");
}

static void domino(void) {
  datamunge_algorithms_DominoCoverProblem board = {0};
  CHECK_OK(datamunge_algorithms_domino_exact_cover(2, 2, &board));
  CHECK(board.count == 4 && board.num_columns == 4);
  CHECK(board.placements[0].data[0] == 0 && board.placements[0].data[1] == 1);
  CHECK(board.placements[1].data[0] == 0 && board.placements[1].data[1] == 2);
  datamunge_algorithms_ExactCoverOutcome out = {0};
  CHECK_OK(datamunge_algorithms_exact_cover(
      board.num_columns, board.placements, board.count, NULL, &out));
  CHECK(out.solved && out.row_count == 2 && out.rows[0] == 0 && out.rows[1] == 3);

  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_domino_tiling_diagram(
      2,
      2,
      4,
      board.placements,
      board.count,
      true,
      out.rows,
      out.row_count,
      64,
      1100,
      4,
      &diagram));
  size_t length = 0;
  char*  svg    = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &length));
  CHECK(length > 0);
  CHECK_CONTAINS(svg, "Selected domino placement row IDs");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_domino_tiling_diagram(
          2, 2, 4, board.placements, board.count, true, out.rows, 1, 64, 1100, 4, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!diagram);
  datamunge_algorithms_ExactCoverOutcome_free(&out);
  datamunge_algorithms_DominoCoverProblem_free(&board);
}

int main(void) {
  search();
  domino();
  return check_finish();
}
