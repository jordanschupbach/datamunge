/** @file go_explore.c
 *  @brief Native archive exploration and stable reverse breadth-first search. */
#include <datamunge/rl/go_explore.h>
#include <string.h>

/** @brief Allocate a checked array of rows with a fixed row size. */
static void* allocate(size_t rows, size_t columns, size_t element_size) {
  const size_t max = PTRDIFF_MAX / element_size;
  if (rows == 0 || columns == 0 || rows > max / columns)
    return NULL;
  return datamunge_alloc(rows * columns * element_size);
}

void datamunge_rl_GoExploreResult_free(datamunge_rl_GoExploreResult* result) {
  if (!result)
    return;
  if (result->paths)
    for (size_t i = 0; i < result->states; ++i)
      datamunge_free(result->paths[i].actions);
  datamunge_free(result->paths);
  *result = (datamunge_rl_GoExploreResult){0};
}

/** @brief Prepare owned trajectory output and initialize unknown edges and unused actions. */
static datamunge_status initialize(
    datamunge_rl_GoExploreOptions o,
    datamunge_rl_GoExploreResult* result) {
  const size_t states = (size_t)o.states, rounds = (size_t)o.rounds;
  const size_t actions = (size_t)o.actions, columns = (size_t)o.burst + 1;
  const size_t max_cells = PTRDIFF_MAX / sizeof(int32_t);
  if (states > PTRDIFF_MAX / sizeof *result->paths || states > max_cells / actions ||
      rounds > max_cells / columns)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "go_explore: archive capacity");
  const size_t path_bytes  = states * sizeof *result->paths;
  const size_t edge_cells  = states * actions;
  const size_t trace_cells = rounds * columns;
  if (rounds > max_cells - trace_cells || edge_cells > max_cells - trace_cells - rounds)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "go_explore: archive capacity");
  const size_t bytes = (edge_cells + trace_cells + rounds) * sizeof(int32_t);
  if (path_bytes > PTRDIFF_MAX - bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "go_explore: archive capacity");

  // The path table owns the allocation; the packed outputs follow it.
  _Static_assert(
      _Alignof(datamunge_rl_GoExplorePath) >= _Alignof(int32_t),
      "Go-Explore path records must align the packed outputs");
  result->paths = datamunge_alloc(path_bytes + bytes);
  if (!result->paths)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "go_explore: cannot allocate archive");
  result->states           = states;
  result->first_goal_round = -1;
  for (size_t i = 0; i < states; ++i)
    result->paths[i] = (datamunge_rl_GoExplorePath){0};
  result->edges    = (int32_t*)(void*)(result->paths + states);
  result->trace    = result->edges + edge_cells;
  result->coverage = result->trace + trace_cells;
  for (size_t i = 0; i < states * actions; ++i)
    result->edges[i] = -1;
  for (size_t i = 0; i < rounds * columns; ++i)
    result->trace[i] = -1;
  result->paths[o.start].occupied = true;
  return DATAMUNGE_OK;
}

/** @brief Borrow a callback and check the reported successor. */
static datamunge_status transition(
    const datamunge_rl_GoExploreCallbacks* callbacks,
    int32_t                                states,
    int32_t                                cell,
    int32_t                                action,
    int32_t*                               next) {
  DATAMUNGE_TRY(callbacks->move(callbacks->user, cell, action, next));
  if (*next < 0 || *next >= states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "go_explore: invalid successor");
  return DATAMUNGE_OK;
}

/** @brief Current replay prefix, reused between bursts. */
typedef struct PathScratch {
  int32_t* actions;   /**< Active workspace, initially local. */
  int32_t  local[64]; /**< Storage for short exploration paths. */
  size_t   length;    /**< Current number of actions. */
  size_t   capacity;  /**< Allocated capacity. */
} PathScratch;

/** @brief Grow the scratch path when copying or appending would exceed capacity. */
static datamunge_status reserve(PathScratch* path, size_t length) {
  if (length <= path->capacity)
    return DATAMUNGE_OK;
  if (length > PTRDIFF_MAX / sizeof *path->actions)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "go_explore: path capacity");
  const size_t max      = PTRDIFF_MAX / sizeof *path->actions;
  size_t       capacity = path->capacity <= max / 2 ? 2 * path->capacity : max;
  if (capacity < length)
    capacity = length;
  const bool local   = path->actions == path->local;
  int32_t*   actions = datamunge_realloc(local ? NULL : path->actions, capacity * sizeof *actions);
  if (!actions)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "go_explore: cannot allocate replay path");
  if (local)
    memcpy(actions, path->local, path->length * sizeof *actions);
  path->actions  = actions;
  path->capacity = capacity;
  return DATAMUNGE_OK;
}

/** @brief Replay a selected archive path without adding its transitions to the edge table. */
static datamunge_status replay(
    datamunge_rl_GoExploreOptions          o,
    const datamunge_rl_GoExploreCallbacks* callbacks,
    int32_t                                selected,
    const datamunge_rl_GoExplorePath*      source,
    PathScratch*                           path) {
  DATAMUNGE_TRY(reserve(path, source->length));
  if (source->length)
    memcpy(path->actions, source->actions, source->length * sizeof *path->actions);
  path->length = source->length;
  int32_t cell = o.start;
  for (size_t i = 0; i < path->length; ++i)
    DATAMUNGE_TRY(transition(callbacks, o.states, cell, path->actions[i], &cell));
  if (cell != selected)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "go_explore: replay returned to a different cell");
  return DATAMUNGE_OK;
}

/** @brief Update the best path after recording an exploration transition. */
static datamunge_status remember(datamunge_rl_GoExplorePath* incumbent, const PathScratch* path) {
  if (incumbent->occupied && path->length >= incumbent->length)
    return DATAMUNGE_OK;
  if (!incumbent->occupied) {
    incumbent->actions = allocate(path->length, 1, sizeof *incumbent->actions);
    if (!incumbent->actions)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "go_explore: cannot allocate archive path");
    incumbent->occupied = true;
  }
  incumbent->length = path->length;
  memcpy(incumbent->actions, path->actions, path->length * sizeof *incumbent->actions);
  return DATAMUNGE_OK;
}

/** @brief Execute seeded archive selection, replay, exploration and coverage updates. */
static datamunge_status explore(
    datamunge_rl_GoExploreOptions          o,
    const datamunge_rl_GoExploreCallbacks* cb,
    datamunge_rl_GoExploreResult*          result,
    double*                                weights,
    int32_t*                               selections,
    PathScratch*                           path) {
  const uint32_t actions  = (uint32_t)o.actions;
  const uint32_t mask     = actions - 1;
  const bool     maskable = (actions & mask) == 0;
  int32_t        known    = 1;
  for (int32_t round = 0; round < o.rounds; ++round) {
    for (int32_t cell = 0; cell < o.states; ++cell)
      weights[cell] =
          cell != o.goal && result->paths[cell].occupied ? 1. / (1. + selections[cell]) : 0;
    int32_t selected = -1;
    DATAMUNGE_TRY(
        cb->select(cb->user, datamunge_cvec_f64_of(weights, (size_t)o.states), &selected));
    if (selected < 0 || selected >= o.states || weights[selected] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "go_explore: invalid selected state");
    ++selections[selected];
    DATAMUNGE_TRY(replay(o, cb, selected, &result->paths[selected], path));

    int32_t* row = result->trace + (size_t)round * ((size_t)o.burst + 1);
    row[0]       = selected;
    int32_t cell = selected;
    for (int32_t step = 0; step < o.burst && cell != o.goal; ++step) {
      const uint32_t draw   = cb->draw(cb->user);
      const int32_t  action = (int32_t)(maskable ? (draw & mask) : draw % actions);
      row[step + 1]         = action;
      int32_t next          = -1;
      DATAMUNGE_TRY(transition(cb, o.states, cell, action, &next));
      result->edges[(size_t)cell * (size_t)o.actions + (size_t)action] = next;
      cell                                                             = next;
      DATAMUNGE_TRY(reserve(path, path->length + 1));
      path->actions[path->length++]         = action;
      datamunge_rl_GoExplorePath* incumbent = &result->paths[cell];
      if (!incumbent->occupied) {
        ++known;
        if (cell == o.goal)
          result->first_goal_round = round;
      }
      DATAMUNGE_TRY(remember(incumbent, path));
    }
    result->coverage[round] = known;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_go_explore(
    datamunge_rl_GoExploreOptions          o,
    const datamunge_rl_GoExploreCallbacks* cb,
    datamunge_rl_GoExploreResult*          out) {
  if (o.states < 2 || o.actions < 1 || o.start < 0 || o.start >= o.states || o.goal < 0 ||
      o.goal >= o.states || o.start == o.goal || o.rounds < 1 || o.burst < 1 || !cb ||
      !cb->select || !cb->draw || !cb->move || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "go_explore: invalid options");
  datamunge_rl_GoExploreResult result = {0};
  PathScratch                  path   = {0};
  path.actions                        = path.local;
  path.capacity                       = sizeof path.local / sizeof *path.local;
  double           local_weights[64];
  int32_t          local_selections[64] = {0};
  double*          weights              = local_weights;
  int32_t*         selections           = local_selections;
  datamunge_status status               = initialize(o, &result);
  if (status == DATAMUNGE_OK) {
    if ((size_t)o.states > sizeof local_weights / sizeof *local_weights) {
      weights    = allocate((size_t)o.states, 1, sizeof *weights);
      selections = datamunge_calloc((size_t)o.states, sizeof *selections);
    }
    if (!weights || !selections)
      status =
          datamunge_error(DATAMUNGE_NO_MEMORY, "go_explore: cannot allocate selection weights");
    else
      status = explore(o, cb, &result, weights, selections, &path);
  }
  if (path.actions != path.local)
    datamunge_free(path.actions);
  if (weights != local_weights)
    datamunge_free(weights);
  if (selections != local_selections)
    datamunge_free(selections);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_rl_GoExploreResult_free(&result);
  return status;
}

/** @brief One observed predecessor and its action. */
typedef struct Predecessor {
  size_t  state;  /**< Source state. */
  int32_t action; /**< Action producing the successor. */
} Predecessor;

/** @brief Validate rows and count incoming edges to size a stable predecessor table. */
static datamunge_status
incoming_counts(const datamunge_cvec_i32* edges, size_t states, size_t* offsets) {
  size_t total = 0;
  for (size_t state = 0; state < states; ++state) {
    const datamunge_cvec_i32 row = edges[state];
    if ((row.size && !row.data) || row.size > INT32_MAX)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "observed_recovery_actions: invalid successor");
    for (size_t action = 0; action < row.size; ++action) {
      const int32_t next = datamunge_cvec_i32_get(row, action);
      if (next == -1)
        continue;
      if (next < 0 || (size_t)next >= states)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "observed_recovery_actions: invalid successor");
      if (total == PTRDIFF_MAX / sizeof(Predecessor))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "observed_recovery_actions: edge capacity");
      ++total;
      ++offsets[(size_t)next + 1];
    }
  }
  for (size_t state = 1; state <= states; ++state)
    offsets[state] += offsets[state - 1];
  return DATAMUNGE_OK;
}

/** @brief Fill contiguous predecessor segments in source state and action order. */
static void fill_predecessors(
    const datamunge_cvec_i32* edges,
    size_t                    states,
    size_t*                   cursor,
    Predecessor*              predecessors) {
  for (size_t state = 0; state < states; ++state)
    for (size_t action = 0; action < edges[state].size; ++action) {
      const int32_t next = datamunge_cvec_i32_get(edges[state], action);
      if (next != -1)
        predecessors[cursor[next]++] = (Predecessor){state, (int32_t)action};
    }
}

/** @brief Assign one shortest-path action per reachable predecessor. */
static void recover(
    const size_t*      offsets,
    const Predecessor* predecessors,
    size_t*            queue,
    size_t             goal,
    datamunge_vec_i32  labels) {
  for (size_t i = 0; i < labels.size; ++i)
    *datamunge_vec_i32_at(labels, i) = -1;
  queue[0]       = goal;
  size_t pending = 1;
  for (size_t head = 0; head < pending; ++head) {
    const size_t next = queue[head];
    for (size_t i = offsets[next]; i < offsets[next + 1]; ++i) {
      const Predecessor p     = predecessors[i];
      int32_t*          label = datamunge_vec_i32_at(labels, p.state);
      if (p.state != goal && *label == -1) {
        *label           = p.action;
        queue[pending++] = p.state;
      }
    }
  }
}

datamunge_status datamunge_rl_observed_recovery_actions(
    const datamunge_cvec_i32* edges,
    size_t                    states,
    int32_t                   goal,
    datamunge_vec_i32         labels) {
  if (!edges || goal < 0 || (size_t)goal >= states)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "observed_recovery_actions: invalid goal");
  if (!labels.data || labels.size != states || (states > 1 && labels.stride == 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "observed_recovery_actions: invalid output");
  if (states >= PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "observed_recovery_actions: state capacity");
  size_t* offsets = datamunge_calloc(states + 1, sizeof *offsets);
  if (!offsets)
    return datamunge_error(
        DATAMUNGE_NO_MEMORY, "observed_recovery_actions: cannot allocate offsets");
  datamunge_status status = incoming_counts(edges, states, offsets);
  if (status == DATAMUNGE_OK) {
    if (offsets[states] == 0) {
      for (size_t i = 0; i < states; ++i)
        *datamunge_vec_i32_at(labels, i) = -1;
    } else {
      size_t*      queue        = allocate(states, 1, sizeof *queue);
      Predecessor* predecessors = allocate(offsets[states], 1, sizeof *predecessors);
      if (!queue || !predecessors) {
        status = datamunge_error(
            DATAMUNGE_NO_MEMORY, "observed_recovery_actions: cannot allocate traversal");
      } else {
        memcpy(queue, offsets, states * sizeof *queue);
        fill_predecessors(edges, states, queue, predecessors);
        recover(offsets, predecessors, queue, (size_t)goal, labels);
      }
      datamunge_free(queue);
      datamunge_free(predecessors);
    }
  }
  datamunge_free(offsets);
  return status;
}
