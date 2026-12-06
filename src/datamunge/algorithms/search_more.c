/** @file search_more.c
 *  @brief Four-neighbor corridor-jump A* retaining every possible turn. */
#include <datamunge/algorithms/search_more.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

/** @brief Small row-major grid with a valid search goal. */
typedef struct SearchGrid {
  const uint8_t* blocked;
  size_t         rows, cols;
  int            goal_row, goal_col;
} SearchGrid;

/** @brief Frontier entry ordered by priority, then by row-major vertex. */
typedef struct Entry {
  uint64_t priority;
  size_t   vertex;
} Entry;

/** @brief Min-heap of lazy frontier entries. */
typedef struct Frontier {
  Entry* entries;
  size_t size, capacity;
} Frontier;

datamunge_status
datamunge_algorithms_jump_point_dimensions(size_t rows, size_t cols, size_t* count) {
  if (!rows || !cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jump search: empty grid");
  if (cols > INT_MAX || rows > (size_t)INT_MAX / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search: cell ids exceed int");
  *count = rows * cols;
  return DATAMUNGE_OK;
}

/** @brief Compare entries lexicographically, without narrowing the integer priority. */
static bool before(Entry a, Entry b) {
  return a.priority < b.priority || (a.priority == b.priority && a.vertex < b.vertex);
}

/** @brief Grow the heap as needed and insert one lazy entry. */
static datamunge_status push(Frontier* heap, Entry entry) {
  if (heap->size == heap->capacity) {
    const size_t limit = (size_t)PTRDIFF_MAX / sizeof(Entry);
    if (heap->capacity == limit)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search: frontier size");
    size_t capacity = heap->capacity ? 2 * heap->capacity : 16;
    if (capacity > limit)
      capacity = limit;
    Entry* entries = datamunge_realloc(heap->entries, capacity * sizeof *entries);
    if (!entries)
      return DATAMUNGE_NO_MEMORY;
    heap->entries  = entries;
    heap->capacity = capacity;
  }
  size_t i = heap->size++;
  while (i && before(entry, heap->entries[(i - 1) / 2])) {
    heap->entries[i] = heap->entries[(i - 1) / 2];
    i                = (i - 1) / 2;
  }
  heap->entries[i] = entry;
  return DATAMUNGE_OK;
}

/** @brief Remove the minimum entry from a nonempty heap. */
static Entry pop(Frontier* heap) {
  const Entry result = heap->entries[0];
  const Entry tail   = heap->entries[--heap->size];
  size_t      i      = 0;
  while (i < heap->size / 2) {
    size_t child = 2 * i + 1;
    if (child + 1 < heap->size && before(heap->entries[child + 1], heap->entries[child]))
      ++child;
    if (!before(heap->entries[child], tail))
      break;
    heap->entries[i] = heap->entries[child];
    i                = child;
  }
  heap->entries[i] = tail;
  return result;
}

/** @brief Flatten a valid row/column pair. */
static size_t cell(SearchGrid grid, int row, int col) {
  return (size_t)row * grid.cols + (size_t)col;
}

/** @brief Test occupancy only after checking that both coordinates lie inside the grid. */
static bool open_cell(SearchGrid grid, int row, int col) {
  return row >= 0 && col >= 0 && (size_t)row < grid.rows && (size_t)col < grid.cols &&
         !grid.blocked[cell(grid, row, col)];
}

/** @brief Compute the exact Manhattan lower bound between valid coordinates. */
static uint64_t manhattan(int row, int col, int to_row, int to_col) {
  return (uint64_t)(row > to_row ? row - to_row : to_row - row) +
         (uint64_t)(col > to_col ? col - to_col : to_col - col);
}

/** @brief Search down, up, right and left, stopping each ray at every possible turn. */
static datamunge_status search(
    SearchGrid grid,
    size_t     src,
    size_t     dst,
    Frontier*  heap,
    uint64_t*  distance,
    size_t*    parent) {
  const int dr[] = {1, -1, 0, 0}, dc[] = {0, 0, 1, -1};
  distance[src] = 0;
  DATAMUNGE_TRY(push(
      heap,
      (Entry){
          manhattan((int)(src / grid.cols), (int)(src % grid.cols), grid.goal_row, grid.goal_col),
          src}));
  while (heap->size) {
    const Entry  entry = pop(heap);
    const size_t u     = entry.vertex;
    const int    row = (int)(u / grid.cols), col = (int)(u % grid.cols);
    if (entry.priority != distance[u] + manhattan(row, col, grid.goal_row, grid.goal_col))
      continue;
    if (u == dst)
      break;
    for (size_t direction = 0; direction < 4; ++direction) {
      const int dy = dr[direction], dx = dc[direction];
      int       r = row, c = col;
      uint64_t  steps = 0;
      while (open_cell(grid, r + dy, c + dx)) {
        r += dy;
        c += dx;
        ++steps;
        if (r == grid.goal_row && c == grid.goal_col)
          break;
        if (dy ? (open_cell(grid, r, c - 1) || open_cell(grid, r, c + 1))
               : (open_cell(grid, r - 1, c) || open_cell(grid, r + 1, c)))
          break;
      }
      if (!steps)
        continue;
      const size_t   v         = cell(grid, r, c);
      const uint64_t candidate = distance[u] + steps;
      if (candidate < distance[v]) {
        distance[v] = candidate;
        parent[v]   = u;
        DATAMUNGE_TRY(
            push(heap, (Entry){candidate + manhattan(r, c, grid.goal_row, grid.goal_col), v}));
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Walk macro-edge parents backwards, writing each unit cell into its final slot. */
static datamunge_status route(
    size_t                           cols,
    size_t                           src,
    size_t                           dst,
    uint64_t                         distance,
    const size_t*                    parent,
    datamunge_algorithms_DStarRoute* out) {
  if (distance == UINT64_MAX)
    return DATAMUNGE_OK;
  if (distance >= (size_t)PTRDIFF_MAX / (2 * sizeof(int)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search: route size");
  const size_t length = (size_t)distance + 1;
  int*         cells  = datamunge_alloc(length * 2 * sizeof *cells);
  if (!cells)
    return DATAMUNGE_NO_MEMORY;
  size_t slot = length;
  int    row = (int)(dst / cols), col = (int)(dst % cols);
  for (size_t v = dst; v != src;) {
    v                = parent[v];
    const int row_to = (int)(v / cols), col_to = (int)(v % cols);
    while (row != row_to || col != col_to) {
      --slot;
      cells[2 * slot]     = row;
      cells[2 * slot + 1] = col;
      row += (row_to > row) - (row_to < row);
      col += (col_to > col) - (col_to < col);
    }
  }
  cells[0] = row;
  cells[1] = col;
  *out     = (datamunge_algorithms_DStarRoute){cells, length, (double)distance, 1};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jump_point_search(
    const uint8_t*                   blocked,
    size_t                           rows,
    size_t                           cols,
    int                              start_row,
    int                              start_col,
    int                              goal_row,
    int                              goal_col,
    datamunge_algorithms_DStarRoute* out) {
  size_t count = 0;
  *out         = (datamunge_algorithms_DStarRoute){0};
  DATAMUNGE_TRY(datamunge_algorithms_jump_point_dimensions(rows, cols, &count));
  if (!blocked)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jump search: missing grid");
  const SearchGrid grid = {blocked, rows, cols, goal_row, goal_col};
  if (!open_cell(grid, start_row, start_col) || !open_cell(grid, goal_row, goal_col))
    return DATAMUNGE_OK;
  const size_t src = cell(grid, start_row, start_col), dst = cell(grid, goal_row, goal_col);
  if (src == dst)
    return route(cols, src, dst, 0, NULL, out);
  if (count > (size_t)PTRDIFF_MAX / sizeof(uint64_t) ||
      count > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search: label size");
  uint64_t*        distance = datamunge_alloc(count * sizeof *distance);
  size_t*          parent   = datamunge_alloc(count * sizeof *parent);
  Frontier         heap     = {0};
  datamunge_status status   = DATAMUNGE_NO_MEMORY;
  if (distance && parent) {
    for (size_t i = 0; i < count; ++i)
      distance[i] = UINT64_MAX;
    status = search(grid, src, dst, &heap, distance, parent);
    if (status == DATAMUNGE_OK)
      status = route(cols, src, dst, distance[dst], parent, out);
  }
  datamunge_free(heap.entries);
  datamunge_free(parent);
  datamunge_free(distance);
  return status;
}
