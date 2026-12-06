/** @file schensted.c
 *  @brief Checked row insertion, actual bump histories, and paired-tableau diagrams. */
#include <datamunge/algorithms/schensted.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>

typedef datamunge_algorithms_SchenstedOptions Options;
typedef datamunge_algorithms_SchenstedRun     Run;
typedef datamunge_algorithms_SchenstedStep    Step;

/** @brief One P value and matching Q label sharing the same cell. */
typedef struct {
  int p, q;
} Entry;

/** @brief One mutable tableau row. */
typedef struct {
  Entry* cells;
  size_t size, capacity;
} Row;

/** @brief Invocation-local work and growing optional history buffers. */
typedef struct {
  Row*    rows;
  size_t  row_count, row_capacity;
  size_t  history_capacity, step_capacity, retained;
  Run     result;
  Options options;
  bool    capture;
} Insertion;

/** @brief Grow a bounded storage region to hold the requested number of records. */
static datamunge_status
reserve(void* old, size_t count, size_t unit, size_t* capacity, void** out) {
  *out = old;
  if (count <= *capacity)
    return DATAMUNGE_OK;
  const size_t max = (size_t)PTRDIFF_MAX / unit;
  if (count > max)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted: storage capacity");
  const size_t doubled = *capacity <= max / 2 ? 2 * *capacity : max;
  const size_t next    = doubled > count ? doubled : count;
  void*        storage = datamunge_realloc(old, next * unit);
  if (!storage)
    return DATAMUNGE_NO_MEMORY;
  *capacity = next;
  *out      = storage;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SchenstedRun_free(Run* run) {
  if (run) {
    datamunge_free(run->p);
    datamunge_free(run->q);
    datamunge_free(run->row_offsets);
    datamunge_free(run->steps);
    datamunge_free(run->history);
    *run = (Run){0};
  }
}

/** @brief Scan for the first strictly greater value, counting each actual comparison. */
static datamunge_status find_column(Insertion* state, const Row* row, int value, Step* event) {
  while (event->column < row->size) {
    const size_t cap = state->options.max_comparisons;
    if (state->result.comparisons == SIZE_MAX || (cap && state->result.comparisons >= cap))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted: comparison policy");
    ++event->comparisons;
    ++state->result.comparisons;
    if (row->cells[event->column].p > value)
      break;
    ++event->column;
  }
  event->bumped = event->column < row->size;
  return DATAMUNGE_OK;
}

/** @brief Admit before/after scalars and the event before mutating the row. */
static datamunge_status prepare_event(Insertion* state, size_t length, bool bumped) {
  if (length > (SIZE_MAX - 2) / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted: row geometry");
  const size_t cost = 2 * length + 1 + !bumped, cap = state->options.max_trace_entries;
  if (cost > SIZE_MAX - state->retained ||
      (cap && (state->retained > cap || cost > cap - state->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted: history policy");
  state->retained += cost;
  Run*  result  = &state->result;
  void* storage = NULL;
  DATAMUNGE_TRY(reserve(
      result->steps,
      result->step_count + 1,
      sizeof *result->steps,
      &state->step_capacity,
      &storage));
  result->steps = storage;
  DATAMUNGE_TRY(reserve(
      result->history,
      result->history_size + cost - 1,
      sizeof *result->history,
      &state->history_capacity,
      &storage));
  result->history = storage;
  return DATAMUNGE_OK;
}

/** @brief Append one snapshot to a pre-admitted history. */
static size_t snapshot(Run* result, const Row* row) {
  const size_t offset = result->history_size;
  for (size_t i = 0; i < row->size; ++i)
    result->history[result->history_size++] = row->cells[i].p;
  return offset;
}

/** @brief Carry one value through the actual successive rows, ending with one new P/Q cell. */
static datamunge_status insert(Insertion* state, size_t index, int carried) {
  Run* result = &state->result;
  for (size_t r = 0;; ++r) {
    const bool fresh  = r == state->row_count;
    const Row  empty  = {0};
    const Row* before = fresh ? &empty : &state->rows[r];
    Step       event  = {.input_index = index, .row = r, .carried = carried};
    DATAMUNGE_TRY(find_column(state, before, carried, &event));
    if (state->capture) {
      DATAMUNGE_TRY(prepare_event(state, before->size, event.bumped));
      event.before_size = before->size;
      event.before      = snapshot(result, before);
    }
    void* storage = NULL;
    if (fresh) {
      DATAMUNGE_TRY(reserve(
          state->rows, state->row_count + 1, sizeof *state->rows, &state->row_capacity, &storage));
      state->rows                     = storage;
      state->rows[state->row_count++] = empty;
    }
    Row* row = &state->rows[r];
    if (event.bumped) {
      event.outgoing             = row->cells[event.column].p;
      row->cells[event.column].p = carried;
      carried                    = event.outgoing;
      ++result->bumps;
    } else {
      DATAMUNGE_TRY(
          reserve(row->cells, row->size + 1, sizeof *row->cells, &row->capacity, &storage));
      row->cells              = storage;
      row->cells[row->size++] = (Entry){carried, (int)(index + 1)};
      ++result->appends;
    }
    if (state->capture) {
      event.after_size                    = row->size;
      event.after                         = snapshot(result, row);
      result->steps[result->step_count++] = event;
    }
    if (!event.bumped)
      return DATAMUNGE_OK;
  }
}

/** @brief Materialize the completed tableaux in equally shaped compressed row storage. */
static datamunge_status flatten(Insertion* state) {
  if (!state->row_count)
    return DATAMUNGE_OK;
  Run*   result   = &state->result;
  void*  storage  = NULL;
  size_t capacity = 0;
  DATAMUNGE_TRY(reserve(NULL, result->appends, sizeof *result->p, &capacity, &storage));
  result->p = storage;
  capacity  = 0;
  DATAMUNGE_TRY(reserve(NULL, result->appends, sizeof *result->q, &capacity, &storage));
  result->q = storage;
  capacity  = 0;
  DATAMUNGE_TRY(
      reserve(NULL, state->row_count + 1, sizeof *result->row_offsets, &capacity, &storage));
  result->row_offsets    = storage;
  result->row_count      = state->row_count;
  size_t pos             = 0;
  result->row_offsets[0] = 0;
  for (size_t r = 0; r < state->row_count; ++r) {
    const Row row = state->rows[r];
    for (size_t c = 0; c < row.size; ++c) {
      result->p[pos]   = row.cells[c].p;
      result->q[pos++] = row.cells[c].q;
    }
    result->row_offsets[r + 1] = pos;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_schensted(
    const int*     values,
    size_t         n,
    const Options* options,
    bool           capture,
    Run*           out) {
  *out                   = (Run){0};
  const Options defaults = DATAMUNGE_ALGORITHMS_SCHENSTED_OPTIONS_INIT;
  Insertion     state    = {.options = options ? *options : defaults, .capture = capture};
  if (n > INT_MAX || (state.options.max_values && n > state.options.max_values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted: source/label policy");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i)
    status = insert(&state, i, values[i]);
  if (status == DATAMUNGE_OK)
    status = flatten(&state);
  for (size_t r = 0; r < state.row_count; ++r)
    datamunge_free(state.rows[r].cells);
  datamunge_free(state.rows);
  if (status == DATAMUNGE_OK)
    *out = state.result;
  else
    datamunge_algorithms_SchenstedRun_free(&state.result);
  return status;
}

/** @brief Check both partition shapes and the full P+Q display budget before drawing. */
static datamunge_status
partition(const size_t* p, size_t n, const size_t* q, size_t m, size_t cap) {
  if (n != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Schensted diagram: row count");
  size_t count = 0, previous = SIZE_MAX;
  for (size_t i = 0; i < n; ++i) {
    const size_t size = p[i];
    if (!size || size != q[i] || size > previous)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Schensted diagram: partition shape");
    if (size > SIZE_MAX / 2 || 2 * size > SIZE_MAX - count)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted diagram: cell capacity");
    count += 2 * size;
    if (cap && count > cap)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Schensted diagram: cell policy");
    previous = size;
  }
  return DATAMUNGE_OK;
}

/** @brief Draw one numbered P or Q cell with a stable ID. */
static datamunge_status box(
    datamunge_plot_Diagram*                diagram,
    char                                   prefix,
    size_t                                 row,
    size_t                                 column,
    int                                    value,
    datamunge_plot_DiagramPoint            at,
    const datamunge_plot_DiagramNodeStyle* style) {
  char id[2 * sizeof(size_t) * CHAR_BIT + 3], text[sizeof(int) * CHAR_BIT + 2];
  if (datamunge_text_snprintf(id, sizeof id, "%c%zu_%zu", prefix, row, column) < 0 ||
      datamunge_text_snprintf(text, sizeof text, "%d", value) < 0)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Schensted diagram: cell text");
  return datamunge_plot_Diagram_node(
      diagram, datamunge_text_of(id), at, datamunge_text_of(text), style);
}

/** @brief Draw actual P and Q in matching row order. */
static datamunge_status draw(
    datamunge_plot_Diagram* diagram,
    const int* const*       p,
    const int* const*       q,
    const size_t*           lengths,
    size_t                  count) {
  const datamunge_plot_RGB ink = {15, 23, 42, 1};
  if (!count)
    return datamunge_plot_Diagram_text(
        diagram,
        (datamunge_plot_DiagramPoint){0, 0},
        datamunge_text_of("Actual empty P and Q"),
        24,
        ink);
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 1.2;
  style.height                          = 1.2;
  style.font_size                       = 20;
  const double offset                   = lengths[0] * 1.35 + 3;
  DATAMUNGE_TRY(datamunge_plot_Diagram_text(
      diagram, (datamunge_plot_DiagramPoint){0, 1.8}, datamunge_text_of("Actual P"), 24, ink));
  DATAMUNGE_TRY(datamunge_plot_Diagram_text(
      diagram, (datamunge_plot_DiagramPoint){offset, 1.8}, datamunge_text_of("Actual Q"), 24, ink));
  for (size_t r = 0; r < count; ++r)
    for (size_t c = 0; c < lengths[r]; ++c) {
      const double x = c * 1.35, y = -(double)r * 1.35;
      DATAMUNGE_TRY(box(diagram, 'p', r, c, p[r][c], (datamunge_plot_DiagramPoint){x, y}, &style));
      DATAMUNGE_TRY(
          box(diagram, 'q', r, c, q[r][c], (datamunge_plot_DiagramPoint){x + offset, y}, &style));
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_schensted_diagram(
    const int* const*        p,
    const size_t*            p_sizes,
    size_t                   p_count,
    const int* const*        q,
    const size_t*            q_sizes,
    size_t                   q_count,
    size_t                   max_cells,
    datamunge_plot_Diagram** out) {
  DATAMUNGE_TRY(partition(p_sizes, p_count, q_sizes, q_count, max_cells));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(48, 1100, &diagram));
  const datamunge_status status = draw(diagram, p, q, p_sizes, p_count);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
