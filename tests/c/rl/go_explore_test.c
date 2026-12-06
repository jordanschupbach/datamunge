/** @file go_explore_test.c
 *  @brief Check archive replay, callback ordering and stable reverse traversal. */
#include <datamunge/rl/go_explore.h>
#include <math.h>

#include "../check.h"

typedef struct Stream {
  int32_t round;
  size_t  draws;
  size_t  moves;
  bool    bad_replay;
} Stream;

static datamunge_status select_cell(void* user, datamunge_cvec_f64 weights, int32_t* state) {
  Stream*       stream = user;
  const int32_t round  = stream->round++;
  *state               = round < 3 ? round : 2;
  if (weights.size != 4 || weights.data[3] != 0 || weights.data[*state] != (round == 3 ? .5 : 1))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "unexpected archive weights");
  return DATAMUNGE_OK;
}

static uint32_t draw(void* user) {
  ++((Stream*)user)->draws;
  return 0;
}

static datamunge_status move(void* user, int32_t state, int32_t action, int32_t* out) {
  Stream* stream = user;
  ++stream->moves;
  if (action != 0 || state >= 3)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "unexpected transition");
  *out = stream->bad_replay && stream->moves == 2 ? 0 : state + 1;
  return DATAMUNGE_OK;
}

static datamunge_status select_start(void* user, datamunge_cvec_f64 weights, int32_t* state) {
  (void)user;
  (void)weights;
  *state = 0;
  return DATAMUNGE_OK;
}

static datamunge_status move_forward(void* user, int32_t state, int32_t action, int32_t* out) {
  (void)user;
  (void)action;
  *out = state + 1;
  return DATAMUNGE_OK;
}

int main(void) {
  const double             weights[]    = {0, .25, .75};
  const datamunge_cvec_f64 distribution = datamunge_cvec_f64_of(weights, 3);
  CHECK(datamunge_rl_go_explore_select_unit(distribution, .25) == 1);
  CHECK(datamunge_rl_go_explore_select_unit(distribution, nextafter(.25, 1)) == 2);

  const datamunge_rl_GoExploreOptions   options   = {4, 1, 0, 3, 4, 1};
  Stream                                stream    = {0};
  const datamunge_rl_GoExploreCallbacks callbacks = {&stream, select_cell, draw, move};
  datamunge_rl_GoExploreResult          result    = {0};
  CHECK_OK(datamunge_rl_go_explore(options, &callbacks, &result));
  CHECK(result.first_goal_round == 2 && result.states == 4);
  CHECK(stream.round == 4 && stream.draws == 4 && stream.moves == 9);
  for (size_t cell = 0; cell < 4; ++cell) {
    CHECK(result.paths[cell].occupied && result.paths[cell].length == cell);
    for (size_t action = 0; action < cell; ++action)
      CHECK(result.paths[cell].actions[action] == 0);
  }
  CHECK(
      result.coverage[0] == 2 && result.coverage[1] == 3 && result.coverage[2] == 4 &&
      result.coverage[3] == 4);
  CHECK(
      result.edges[0] == 1 && result.edges[1] == 2 && result.edges[2] == 3 &&
      result.edges[3] == -1);
  CHECK(
      result.trace[0] == 0 && result.trace[2] == 1 && result.trace[4] == 2 && result.trace[6] == 2);
  datamunge_rl_GoExploreResult_free(&result);

  stream = (Stream){.bad_replay = true};
  CHECK_STATUS(datamunge_rl_go_explore(options, &callbacks, &result), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "go_explore: replay returned to a different cell");
  CHECK(!result.paths && !result.trace && stream.draws == 1);

  const datamunge_rl_GoExploreOptions   long_path = {68, 1, 0, 67, 1, 67};
  const datamunge_rl_GoExploreCallbacks forward   = {&stream, select_start, draw, move_forward};
  CHECK_OK(datamunge_rl_go_explore(long_path, &forward, &result));
  CHECK(result.first_goal_round == 0 && result.coverage[0] == 68);
  CHECK(result.paths[67].length == 67 && result.paths[67].actions[66] == 0);
  datamunge_rl_GoExploreResult_free(&result);

  const int32_t      first[] = {2, 1}, second[] = {3, -1}, third[] = {3}, invalid[] = {4};
  datamunge_cvec_i32 edges[] = {
      datamunge_cvec_i32_of(first, 2),
      datamunge_cvec_i32_of(second, 2),
      datamunge_cvec_i32_of(third, 1),
      datamunge_cvec_i32_of(NULL, 0)};
  int32_t                 labels[4] = {-9, -9, -9, -9};
  const datamunge_vec_i32 reverse   = {labels + 3, 4, -1};
  CHECK_OK(datamunge_rl_observed_recovery_actions(edges, 4, 3, reverse));
  CHECK(labels[3] == 1 && labels[2] == 0 && labels[1] == 0 && labels[0] == -1);
  edges[2] = datamunge_cvec_i32_of(invalid, 1);
  CHECK_STATUS(
      datamunge_rl_observed_recovery_actions(edges, 4, 3, reverse), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "observed_recovery_actions: invalid successor");
  CHECK(labels[3] == 1 && labels[2] == 0 && labels[1] == 0 && labels[0] == -1);
  return check_finish();
}
