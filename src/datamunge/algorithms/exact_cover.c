/** @file exact_cover.c
 *  @brief Checked iterative Algorithm X and native domino problem geometry. */
#include <datamunge/algorithms/exact_cover.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_ExactCoverRow      Row;
typedef datamunge_algorithms_ExactCoverNode     Node;
typedef datamunge_algorithms_ExactCoverOutcome  Outcome;
typedef datamunge_algorithms_ExactCoverWork     Work;
typedef datamunge_algorithms_ExactCoverObserver Observer;
typedef datamunge_algorithms_DominoCoverProblem Domino;

/** @brief Increment a logical count without wrapping. */
static datamunge_status add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact-cover count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief Multiply logical incidence geometry without wrapping. */
static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact-cover geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief Allocate a bounded contiguous array, returning NULL for empty storage. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "exact-cover node/row/container geometry exceeded");
  if (!count)
    return DATAMUNGE_OK;
  *out = datamunge_alloc(count * unit);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

datamunge_status datamunge_algorithms_exact_cover_node_count(
    int     columns,
    size_t  rows,
    size_t  nonzeros,
    size_t* out) {
  if (columns < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact-cover columns must be nonnegative");
  size_t nodes = 1;
  DATAMUNGE_TRY(add(&nodes, (size_t)columns));
  DATAMUNGE_TRY(add(&nodes, nonzeros));
  if (nodes > INT_MAX || rows > INT_MAX || nodes > (size_t)PTRDIFF_MAX / sizeof(Node) ||
      rows > (size_t)PTRDIFF_MAX / sizeof(Row) ||
      (size_t)columns > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "exact-cover node/row/container geometry exceeded");
  *out = nodes;
  return DATAMUNGE_OK;
}

/** @brief Admit actual retained records before calling an observer. */
static datamunge_status admit(size_t* captured, size_t entries, size_t cap) {
  DATAMUNGE_TRY(add(captured, entries));
  if (cap && *captured > cap)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact-cover capture limit exceeded");
  return DATAMUNGE_OK;
}

/** @brief Compute incidence size and pre-admit both meshes for observed runs. */
static datamunge_status shape(
    int             columns,
    const Row*      rows,
    size_t          count,
    const Observer* observer,
    size_t*         nodes,
    size_t*         captured) {
  if (columns < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact-cover columns must be nonnegative");
  size_t incidences = 0;
  for (size_t r = 0; r < count; ++r)
    DATAMUNGE_TRY(add(&incidences, rows[r].count));
  DATAMUNGE_TRY(datamunge_algorithms_exact_cover_node_count(columns, count, incidences, nodes));
  if (!observer)
    return DATAMUNGE_OK;
  size_t base = 0;
  DATAMUNGE_TRY(multiply(2, *nodes, &base));
  DATAMUNGE_TRY(add(&base, count));
  DATAMUNGE_TRY(add(&base, incidences));
  return admit(captured, base, observer->max_entries);
}

/** @brief Validate column memberships with reusable per-column row stamps. */
static datamunge_status validate(int columns, const Row* rows, size_t count) {
  void* storage = NULL;
  DATAMUNGE_TRY(array((size_t)columns, sizeof(int), &storage));
  int* seen = storage;
  for (int c = 0; c < columns; ++c)
    seen[c] = -1;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t r = 0; r < count && status == DATAMUNGE_OK; ++r)
    for (size_t i = 0; i < rows[r].count; ++i) {
      const int col = rows[r].data[i];
      if (col < 0 || col >= columns) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact-cover column out of range");
        break;
      }
      if (seen[col] == (int)r) {
        status =
            datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "exact-cover repeated column within row");
        break;
      }
      seen[col] = (int)r;
    }
  datamunge_free(seen);
  return status;
}

/** @brief One suspended Algorithm X level, with a covered pivot and next candidate. */
typedef struct {
  int column, next_row, active_row;
} Frame;

/** @brief Mutable mesh and actual search state shared by observed and ordinary calls. */
typedef struct {
  int             columns;
  Node*           nodes;
  int             node_count;
  int*            selected;
  size_t          depth;
  Frame*          frames;
  size_t          frame_count, frame_capacity;
  int*            sizes;
  const Observer* observer;
  Outcome         outcome;
} Mesh;

/** @brief Construct one stable-ID self-linked node. */
static int node(Mesh* mesh, int column, int row) {
  const int id    = mesh->node_count++;
  mesh->nodes[id] = (Node){id, id, id, id, column, row, 0};
  return id;
}

/** @brief Build the header, row, and column rings in original incidence order. */
static void build(Mesh* mesh, const Row* rows, size_t count) {
  node(mesh, -1, -1);
  Node* nodes    = mesh->nodes;
  int   previous = 0;
  for (int c = 0; c < mesh->columns; ++c) {
    const int id          = node(mesh, c + 1, -1);
    nodes[previous].right = id;
    nodes[id].left        = previous;
    previous              = id;
  }
  nodes[previous].right = 0;
  nodes[0].left         = previous;
  for (size_t r = 0; r < count; ++r) {
    int first = -1, last = -1;
    for (size_t j = 0; j < rows[r].count; ++j) {
      const int c             = rows[r].data[j] + 1;
      const int id            = node(mesh, c, (int)r);
      nodes[id].up            = nodes[c].up;
      nodes[id].down          = c;
      nodes[nodes[c].up].down = id;
      nodes[c].up             = id;
      ++nodes[c].size;
      if (first == -1)
        first = id;
      else {
        nodes[last].right = id;
        nodes[id].left    = last;
      }
      last = id;
    }
    if (first != -1) {
      nodes[last].right = first;
      nodes[first].left = last;
    }
  }
}

/** @brief Record actual active headers and selected rows after quota admission. */
static datamunge_status
event(Mesh* mesh, datamunge_algorithms_ExactCoverEvent kind, int column, int row) {
  if (!mesh->observer)
    return DATAMUNGE_OK;
  size_t entries = 1;
  DATAMUNGE_TRY(add(&entries, (size_t)mesh->columns));
  DATAMUNGE_TRY(add(&entries, mesh->depth));
  DATAMUNGE_TRY(admit(&mesh->outcome.captured_entries, entries, mesh->observer->max_entries));
  if (!mesh->observer->step)
    return DATAMUNGE_OK;
  for (int c = 0; c < mesh->columns; ++c)
    mesh->sizes[c] = -1;
  for (int c = mesh->nodes[0].right; c; c = mesh->nodes[c].right)
    mesh->sizes[c - 1] = mesh->nodes[c].size;
  const datamunge_algorithms_ExactCoverStep step = {
      kind, mesh->depth, column, row, mesh->sizes, (size_t)mesh->columns, mesh->selected};
  return mesh->observer->step(mesh->observer->user, &step);
}

/** @brief Select the earliest active header with minimum actual size. */
static datamunge_status choose(Mesh* mesh, int* pivot) {
  const Node* nodes = mesh->nodes;
  *pivot            = nodes[0].right;
  for (int c = *pivot; c; c = nodes[c].right) {
    DATAMUNGE_TRY(add(&mesh->outcome.work.column_scans, 1));
    if (nodes[c].size < nodes[*pivot].size)
      *pivot = c;
  }
  return DATAMUNGE_OK;
}

/** @brief Unlink a header and the conflicting incidences of its live rows. */
static datamunge_status cover(Mesh* mesh, int c) {
  Work* work  = &mesh->outcome.work;
  Node* nodes = mesh->nodes;
  DATAMUNGE_TRY(add(&work->covers, 1));
  DATAMUNGE_TRY(add(&work->header_link_writes, 2));
  nodes[nodes[c].right].left = nodes[c].left;
  nodes[nodes[c].left].right = nodes[c].right;
  for (int i = nodes[c].down; i != c; i = nodes[i].down)
    for (int j = nodes[i].right; j != i; j = nodes[j].right) {
      DATAMUNGE_TRY(add(&work->data_link_writes, 2));
      DATAMUNGE_TRY(add(&work->column_size_updates, 1));
      nodes[nodes[j].down].up = nodes[j].up;
      nodes[nodes[j].up].down = nodes[j].down;
      --nodes[nodes[j].column].size;
    }
  return DATAMUNGE_OK;
}

/** @brief Restore a column in exact reverse traversal order. */
static datamunge_status uncover(Mesh* mesh, int c) {
  Work* work  = &mesh->outcome.work;
  Node* nodes = mesh->nodes;
  DATAMUNGE_TRY(add(&work->uncovers, 1));
  for (int i = nodes[c].up; i != c; i = nodes[i].up)
    for (int j = nodes[i].left; j != i; j = nodes[j].left) {
      DATAMUNGE_TRY(add(&work->data_link_writes, 2));
      DATAMUNGE_TRY(add(&work->column_size_updates, 1));
      ++nodes[nodes[j].column].size;
      nodes[nodes[j].down].up = j;
      nodes[nodes[j].up].down = j;
    }
  DATAMUNGE_TRY(add(&work->header_link_writes, 2));
  nodes[nodes[c].right].left = c;
  nodes[nodes[c].left].right = c;
  return DATAMUNGE_OK;
}

/** @brief Undo one selected row but retain its frame's covered pivot. */
static datamunge_status restore_row(Mesh* mesh, Frame* frame) {
  const int   r     = frame->active_row;
  const Node* nodes = mesh->nodes;
  for (int j = nodes[r].left; j != r; j = nodes[j].left)
    DATAMUNGE_TRY(uncover(mesh, nodes[j].column));
  --mesh->depth;
  DATAMUNGE_TRY(add(&mesh->outcome.work.row_restorations, 1));
  DATAMUNGE_TRY(event(mesh, DATAMUNGE_EXACT_COVER_UNSELECT_ROW, frame->column - 1, nodes[r].row));
  frame->active_row = -1;
  return DATAMUNGE_OK;
}

/** @brief Grow and push a frame whose pivot is already covered. */
static datamunge_status push_frame(Mesh* mesh, int c) {
  if (mesh->frame_count == mesh->frame_capacity) {
    const size_t max   = (size_t)PTRDIFF_MAX / sizeof *mesh->frames;
    const size_t count = mesh->frame_count;
    if (count == max)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "exact-cover frame container exceeded");
    const size_t next  = !count ? 1 : count > max / 2 ? max : count * 2;
    Frame*       grown = datamunge_realloc(mesh->frames, next * sizeof *grown);
    if (!grown)
      return DATAMUNGE_NO_MEMORY;
    mesh->frames         = grown;
    mesh->frame_capacity = next;
  }
  mesh->frames[mesh->frame_count++] = (Frame){c, mesh->nodes[c].down, -1};
  return DATAMUNGE_OK;
}

/** @brief Try the frame's next candidate and retain the next live link before covering. */
static datamunge_status select_row(Mesh* mesh, Frame* frame, int r) {
  const Node* nodes             = mesh->nodes;
  Work*       work              = &mesh->outcome.work;
  frame->next_row               = nodes[r].down;
  frame->active_row             = r;
  mesh->selected[mesh->depth++] = nodes[r].row;
  DATAMUNGE_TRY(add(&work->row_attempts, 1));
  if (mesh->depth > work->maximum_depth)
    work->maximum_depth = mesh->depth;
  for (int j = nodes[r].right; j != r; j = nodes[j].right)
    DATAMUNGE_TRY(cover(mesh, nodes[j].column));
  return event(mesh, DATAMUNGE_EXACT_COVER_SELECT_ROW, frame->column - 1, nodes[r].row);
}

/** @brief Keep the winning row sequence before unwinding live selections. */
static datamunge_status solution(Mesh* mesh) {
  void* rows = NULL;
  DATAMUNGE_TRY(array(mesh->depth, sizeof *mesh->selected, &rows));
  if (mesh->depth)
    memcpy(rows, mesh->selected, mesh->depth * sizeof *mesh->selected);
  mesh->outcome.solved    = true;
  mesh->outcome.rows      = rows;
  mesh->outcome.row_count = mesh->depth;
  return event(mesh, DATAMUNGE_EXACT_COVER_SOLUTION, -1, -1);
}

/** @brief Execute first-cover search with an explicit stack and restore all active frames. */
static datamunge_status search(Mesh* mesh) {
  Work* work     = &mesh->outcome.work;
  bool  entering = true;
  for (;;) {
    if (entering) {
      DATAMUNGE_TRY(add(&work->search_entries, 1));
      if (!mesh->nodes[0].right) {
        DATAMUNGE_TRY(solution(mesh));
        break;
      }
      int c = 0;
      DATAMUNGE_TRY(choose(mesh, &c));
      DATAMUNGE_TRY(event(mesh, DATAMUNGE_EXACT_COVER_CHOOSE_COLUMN, c - 1, -1));
      if (!mesh->nodes[c].size) {
        DATAMUNGE_TRY(add(&work->dead_ends, 1));
        DATAMUNGE_TRY(event(mesh, DATAMUNGE_EXACT_COVER_DEAD_END, c - 1, -1));
      } else {
        DATAMUNGE_TRY(cover(mesh, c));
        DATAMUNGE_TRY(push_frame(mesh, c));
      }
      entering = false;
    }
    if (!mesh->frame_count)
      break;
    Frame* frame = mesh->frames + mesh->frame_count - 1;
    if (frame->active_row != -1)
      DATAMUNGE_TRY(restore_row(mesh, frame));
    const int r = frame->next_row;
    if (r == frame->column) {
      DATAMUNGE_TRY(uncover(mesh, frame->column));
      --mesh->frame_count;
    } else {
      DATAMUNGE_TRY(select_row(mesh, frame, r));
      entering = true;
    }
  }
  while (mesh->frame_count) {
    Frame* frame = mesh->frames + mesh->frame_count - 1;
    if (frame->active_row != -1)
      DATAMUNGE_TRY(restore_row(mesh, frame));
    DATAMUNGE_TRY(uncover(mesh, frame->column));
    --mesh->frame_count;
  }
  return event(mesh, DATAMUNGE_EXACT_COVER_FINISHED, -1, -1);
}

/** @brief Set up owned scratch and deliver initial and terminal meshes around one actual search. */
static datamunge_status run(Mesh* mesh, const Row* rows, size_t count, size_t node_count) {
  void* storage = NULL;
  DATAMUNGE_TRY(array(node_count, sizeof *mesh->nodes, &storage));
  mesh->nodes          = storage;
  const size_t columns = (size_t)mesh->columns;
  DATAMUNGE_TRY(array(columns < count ? columns : count, sizeof *mesh->selected, &storage));
  mesh->selected = storage;
  build(mesh, rows, count);
  const Observer* observer = mesh->observer;
  if (observer && observer->mesh)
    DATAMUNGE_TRY(observer->mesh(observer->user, mesh->nodes, node_count, false));
  if (observer && observer->step) {
    DATAMUNGE_TRY(array(columns, sizeof *mesh->sizes, &storage));
    mesh->sizes = storage;
  }
  DATAMUNGE_TRY(search(mesh));
  if (observer && observer->mesh)
    DATAMUNGE_TRY(observer->mesh(observer->user, mesh->nodes, node_count, true));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_exact_cover(
    int             columns,
    const Row*      rows,
    size_t          count,
    const Observer* observer,
    Outcome*        out) {
  Mesh   mesh  = {.columns = columns, .observer = observer};
  size_t nodes = 0;
  DATAMUNGE_TRY(shape(columns, rows, count, observer, &nodes, &mesh.outcome.captured_entries));
  DATAMUNGE_TRY(validate(columns, rows, count));
  const datamunge_status status = run(&mesh, rows, count, nodes);
  datamunge_free(mesh.sizes);
  datamunge_free(mesh.frames);
  datamunge_free(mesh.selected);
  datamunge_free(mesh.nodes);
  if (status == DATAMUNGE_OK)
    *out = mesh.outcome;
  else
    datamunge_algorithms_ExactCoverOutcome_free(&mesh.outcome);
  return status;
}

void datamunge_algorithms_ExactCoverOutcome_free(Outcome* outcome) {
  if (outcome) {
    datamunge_free(outcome->rows);
    *outcome = (Outcome){0};
  }
}

/** @brief Checked rectangular board geometry used for encoding and rendering. */
typedef struct {
  size_t cells, placements;
} Board;

/** @brief Count every potential domino and validate the corresponding mesh geometry. */
static datamunge_status board_shape(int height, int width, Board* out) {
  if (height < 0 || width < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "domino board dimensions must be nonnegative");
  const size_t h = (size_t)height, w = (size_t)width;
  Board        board = {0};
  DATAMUNGE_TRY(multiply(h, w, &board.cells));
  if (board.cells > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "domino cell IDs exceed int");
  if (board.cells) {
    size_t vertical = 0;
    DATAMUNGE_TRY(multiply(h, w - 1, &board.placements));
    DATAMUNGE_TRY(multiply(h - 1, w, &vertical));
    DATAMUNGE_TRY(add(&board.placements, vertical));
  }
  size_t nonzeros = 0, nodes = 0;
  DATAMUNGE_TRY(multiply(2, board.placements, &nonzeros));
  DATAMUNGE_TRY(datamunge_algorithms_exact_cover_node_count(
      (int)board.cells, board.placements, nonzeros, &nodes));
  *out = board;
  return DATAMUNGE_OK;
}

/** @brief Append one adjacent pair into the prechecked, contiguous incidence storage. */
static void placement(Domino* problem, int a, int b) {
  int* row                              = problem->cells + 2 * problem->count;
  row[0]                                = a;
  row[1]                                = b;
  problem->placements[problem->count++] = (Row){row, 2};
}

datamunge_status datamunge_algorithms_domino_exact_cover(int height, int width, Domino* out) {
  Board board = {0};
  DATAMUNGE_TRY(board_shape(height, width, &board));
  void* storage = NULL;
  DATAMUNGE_TRY(array(board.placements, sizeof(Row), &storage));
  Domino                 problem = {.num_columns = (int)board.cells, .placements = storage};
  const datamunge_status status  = array(board.placements, 2 * sizeof(int), &storage);
  problem.cells                  = storage;
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_DominoCoverProblem_free(&problem);
    return status;
  }
  if (board.cells)
    for (int r = 0; r < height; ++r)
      for (int c = 0; c < width; ++c) {
        const int cell = r * width + c;
        if (c + 1 < width)
          placement(&problem, cell, cell + 1);
        if (r + 1 < height)
          placement(&problem, cell, cell + width);
      }
  *out = problem;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DominoCoverProblem_free(Domino* problem) {
  if (problem) {
    datamunge_free(problem->placements);
    datamunge_free(problem->cells);
    *problem = (Domino){0};
  }
}

/** @brief Check every supplied two-cell row for actual board adjacency. */
static datamunge_status
validate_placements(const Row* placements, size_t count, int width, int cells) {
  for (size_t i = 0; i < count; ++i) {
    const Row row = placements[i];
    if (row.count != 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino placement needs two cells");
    const int a = row.data[0], b = row.data[1];
    if (a < 0 || a >= cells || b < 0 || b >= cells)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino cell out of range");
    if (abs(a / width - b / width) + abs(a % width - b % width) != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino placement cells must be adjacent");
  }
  return DATAMUNGE_OK;
}

/** @brief Verify selected IDs, overlap, and complete coverage for a reported solution. */
static datamunge_status check_selection(
    const Row*     placements,
    size_t         count,
    int            cells,
    bool           solved,
    const int*     selected,
    size_t         length,
    unsigned char* covered) {
  for (size_t i = 0; i < length; ++i) {
    const int id = selected[i];
    if (id < 0 || (size_t)id >= count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino selected row out of range");
    const Row row = placements[id];
    for (size_t j = 0; j < row.count; ++j)
      if (covered[row.data[j]]++)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino selected placements overlap");
  }
  if (solved)
    for (int c = 0; c < cells; ++c)
      if (covered[c] != 1)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "domino solved result must cover every cell");
  return DATAMUNGE_OK;
}

/** @brief Add a closed cell or tile rectangle to the owned diagram. */
static datamunge_status rectangle(
    datamunge_plot_Diagram*             diagram,
    double                              x0,
    double                              y0,
    double                              x1,
    double                              y1,
    datamunge_plot_RGB                  fill,
    const datamunge_plot_DiagramStroke* stroke) {
  const datamunge_plot_DiagramPoint points[] = {{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}};
  return datamunge_plot_Diagram_polygon(diagram, points, 4, fill, stroke);
}

/** @brief Add one validated placement, using diagram coordinates with the top row at the top. */
static datamunge_status draw_tile(
    datamunge_plot_Diagram* diagram,
    int                     height,
    int                     width,
    Row                     row,
    int                     id,
    datamunge_plot_RGB      fill) {
  const int    ra = row.data[0] / width, rb = row.data[1] / width;
  const int    ca = row.data[0] % width, cb = row.data[1] % width;
  const double x0 = ca < cb ? ca : cb, x1 = (ca > cb ? ca : cb) + 1.;
  const double y0 = height - 1 - (ra > rb ? ra : rb), y1 = height - (ra < rb ? ra : rb);
  const datamunge_plot_DiagramStroke outline = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  DATAMUNGE_TRY(rectangle(diagram, x0, y0, x1, y1, fill, &outline));
  char text[sizeof(int) * CHAR_BIT + 1];
  datamunge_text_snprintf(text, sizeof text, "%d", id);
  return datamunge_plot_Diagram_text(
      diagram,
      (datamunge_plot_DiagramPoint){(x0 + x1) / 2, (y0 + y1) / 2},
      datamunge_text_of(text),
      20,
      (datamunge_plot_RGB){15, 23, 42, 1});
}

/** @brief Draw the complete board, selected placements, and verdict label. */
static datamunge_status draw_domino(
    datamunge_plot_Diagram* diagram,
    int                     height,
    int                     width,
    const Row*              placements,
    bool                    solved,
    const int*              selected,
    size_t                  count) {
  const datamunge_plot_RGB ink = {15, 23, 42, 1};
  if (!height || !width)
    return datamunge_plot_Diagram_text(
        diagram,
        (datamunge_plot_DiagramPoint){0, 0},
        datamunge_text_of("Empty board: no required cells"),
        24,
        ink);
  const datamunge_plot_DiagramStroke grid = {{148, 163, 184, 1}, 1, false, false};
  const datamunge_plot_RGB           fill = {248, 250, 252, 1};
  for (int r = 0; r < height; ++r)
    for (int c = 0; c < width; ++c)
      DATAMUNGE_TRY(rectangle(diagram, c, r, c + 1., r + 1., fill, &grid));
  const datamunge_plot_RGB palette[] = {
      {191, 219, 254, 1}, {187, 247, 208, 1}, {254, 240, 138, 1}, {254, 205, 211, 1}};
  for (size_t i = 0; i < count; ++i)
    DATAMUNGE_TRY(draw_tile(
        diagram,
        height,
        width,
        placements[selected[i]],
        selected[i],
        palette[i % (sizeof palette / sizeof *palette)]));
  const char* label =
      solved ? "Selected domino placement row IDs" : "Reported unsolved: no placements selected";
  return datamunge_plot_Diagram_text(
      diagram,
      (datamunge_plot_DiagramPoint){width / 2., height + .7},
      datamunge_text_of(label),
      24,
      ink);
}

/** @brief Enforce the diagram's complete input policy before drawing any placements. */
static datamunge_status validate_domino(
    int        height,
    int        width,
    int        cells,
    const Row* placements,
    size_t     count,
    bool       solved,
    const int* selected,
    size_t     selected_count,
    size_t     max_cells) {
  Board board = {0};
  DATAMUNGE_TRY(board_shape(height, width, &board));
  if (cells != (int)board.cells)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "domino problem cell count mismatch");
  if (max_cells && board.cells > max_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "domino render cell limit exceeded");
  DATAMUNGE_TRY(validate_placements(placements, count, width, cells));
  if (!solved && selected_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unsolved domino result must have no rows");
  void* storage = NULL;
  DATAMUNGE_TRY(array(board.cells, sizeof(unsigned char), &storage));
  if (board.cells)
    memset(storage, 0, board.cells);
  const datamunge_status status =
      check_selection(placements, count, cells, solved, selected, selected_count, storage);
  datamunge_free(storage);
  return status;
}

datamunge_status datamunge_algorithms_domino_tiling_diagram(
    int                      height,
    int                      width,
    int                      cells,
    const Row*               placements,
    size_t                   count,
    bool                     solved,
    const int*               selected,
    size_t                   selected_count,
    double                   unit_pixels,
    double                   max_width,
    size_t                   max_cells,
    datamunge_plot_Diagram** out) {
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(unit_pixels, max_width, &diagram));
  datamunge_status status = validate_domino(
      height, width, cells, placements, count, solved, selected, selected_count, max_cells);
  if (status == DATAMUNGE_OK)
    status = draw_domino(diagram, height, width, placements, solved, selected, selected_count);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
