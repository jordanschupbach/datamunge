/** @file dagger_test.c
 *  @brief Verify the order of native rollout callbacks and failure propagation. */
#include <datamunge/rl/dagger.h>

#include "../check.h"

typedef struct Trace {
  char                     events[32];
  size_t                   calls;
  uint32_t                 draws;
  size_t                   count;
  bool                     reject_move;
  datamunge_rl_DaggerVisit visits[3];
} Trace;

static void event(Trace* trace, char c) {
  trace->events[trace->calls++] = c;
}

static datamunge_status learner(void* user, int32_t state, int32_t* out) {
  event(user, 'L');
  *out = state + 1;
  return DATAMUNGE_OK;
}

static datamunge_status expert(void* user, int32_t state, int32_t* out) {
  event(user, 'E');
  *out = state + 2;
  return DATAMUNGE_OK;
}

static datamunge_status move(void* user, int32_t state, int32_t action, int32_t* out) {
  Trace* trace = user;
  event(trace, 'M');
  if (trace->reject_move)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "cannot move");
  *out = state + action;
  return DATAMUNGE_OK;
}

static uint32_t draw(void* user) {
  Trace* trace = user;
  event(trace, 'D');
  return trace->draws++;
}

static datamunge_status visit(void* user, const datamunge_rl_DaggerVisit* row) {
  Trace* trace = user;
  event(trace, 'V');
  trace->visits[trace->count++] = *row;
  return DATAMUNGE_OK;
}

int main(void) {
  const int32_t                starts[]  = {2, 0};
  const datamunge_cvec_i32     episodes  = datamunge_cvec_i32_of(starts, 2);
  Trace                        trace     = {0};
  datamunge_rl_DaggerCallbacks callbacks = {&trace, learner, expert, move, draw, visit};
  CHECK_OK(datamunge_rl_dagger_collect(episodes, 2, 2, 2, &callbacks));
  CHECK_STR(trace.events, "EDMV");
  const datamunge_rl_DaggerVisit first = trace.visits[0];
  CHECK(
      first.episode == 1 && first.state == 0 && first.action == 2 && first.next == 2 &&
      first.label == 2 && first.used_expert);
  trace          = (Trace){0};
  callbacks.draw = NULL;
  CHECK_OK(datamunge_rl_dagger_collect(episodes, 2, 2, 0, &callbacks));
  CHECK_STR(trace.events, "ELMVELMV");
  CHECK(
      trace.count == 2 && trace.visits[1].state == 1 && trace.visits[1].next == 3 &&
      trace.visits[1].label == 3 && !trace.visits[1].used_expert);
  trace = (Trace){.reject_move = true};
  CHECK_STATUS(datamunge_rl_dagger_collect(episodes, 2, 2, 0, &callbacks), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "cannot move");
  CHECK_STR(trace.events, "ELM");
  CHECK(trace.count == 0);
  CHECK_STATUS(
      datamunge_rl_dagger_collect(episodes, 2, 2, 1, &callbacks), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(trace.events, "ELM");
  return check_finish();
}
