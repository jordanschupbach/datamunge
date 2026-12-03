/* Tests for optim/variable_neighborhood_search.h. */
#include <datamunge/optim/variable_neighborhood_search.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>

static long live = 0;
static long open_cursors = 0;

static datamunge_status track_copy(void* ctx, void* dst, const void* src) {
  (void)ctx;
  *(int*)dst = *(const int*)src;
  ++live;
  return DATAMUNGE_OK;
}

static void track_destroy(void* ctx, void* object) {
  (void)ctx;
  (void)object;
  --live;
}

/* Loss |x - 10| below zero, |x - 10| / 2 from 3 on, a local minimum at 0 (loss 5) and a bump at 1..2. */
static datamunge_status bumpy(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  if (x == 99) {
    *loss = NAN;
  } else if (x == 0) {
    *loss = 5;
  } else if (x > 0 && x < 3) {
    *loss = 7;
  } else if (x < 0) {
    *loss = fabs((double)x - 10);
  } else {
    *loss = fabs((double)x - 10) / 2;
  }
  return DATAMUNGE_OK;
}

/* Neighborhood k moves by +-(k + 1). */
typedef struct Cursor {
  int moves[2];
  int at;
} Cursor;

static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)user;
  (void)state;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
  c->moves[0] = -(int)(index + 1);
  c->moves[1] = (int)(index + 1);
  c->at = -1;
  ++open_cursors;
  *cursor = c;
  return DATAMUNGE_OK;
}

static datamunge_status next_move(void* user, void* cursor, const void** move) {
  Cursor* c = (Cursor*)cursor;
  (void)user;
  ++c->at;
  *move = c->at < 2 ? (const void*)&c->moves[c->at] : NULL;
  return DATAMUNGE_OK;
}

static void close_moves(void* user, void* cursor) {
  (void)user;
  --open_cursors;
  datamunge_free(cursor);
}

static datamunge_status add(void* user, void* state, const void* move) {
  (void)user;
  *(int*)state += *(const int*)move;
  return DATAMUNGE_OK;
}

/* Shake / perturb: jump by +3 (none when *user is zero). */
static datamunge_status jump(void* user, const void* state, size_t index, datamunge_random_Source* rng, void* move,
                             int* has_move) {
  (void)state;
  (void)index;
  (void)rng;
  *has_move = *(const int*)user != 0;
  if (*has_move) *(int*)move = 3;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), 0, track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {bumpy, NULL};
  const datamunge_optim_NeighborhoodScan scan = {open_moves, next_move, close_moves, add, NULL};
  int on = 1, off = 0;
  const datamunge_optim_NeighborhoodProposal kick = {{sizeof(int), 0, NULL, NULL, NULL}, jump, add, &on};
  const datamunge_optim_NeighborhoodProposal no_kick = {{sizeof(int), 0, NULL, NULL, NULL}, jump, add, &off};
  datamunge_optim_VariableNeighborhoodOptions o = datamunge_optim_VariableNeighborhoodOptions_default();
  datamunge_optim_NeighborhoodResult r;
  const int minus_two = -2, nan_start = 99;
  int method;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.neighborhoods == 1 && o.shuffle_order == 0);

  /* Descent with one neighborhood: -2 -> -1 -> 0 (local minimum, loss 5). */
  CHECK_OK(datamunge_optim_variable_neighborhood_search(&type, &minus_two, &objective, &scan, NULL,
                                                        DATAMUNGE_OPTIM_VNS_DESCENT, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.value == 5 && r.accepted == 2 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  CHECK(r.evaluations == 7);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Three neighborhoods (steps 1, 2, 3) jump the bump and descend to 10. */
  o.neighborhoods = 3;
  o.shuffle_order = 1;
  CHECK_OK(datamunge_optim_variable_neighborhood_search(&type, &minus_two, &objective, &scan, NULL,
                                                        DATAMUNGE_OPTIM_VNS_DESCENT, &o, NULL, &r));
  CHECK(*(int*)r.best == 10 && r.value == 0 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK(live == 0 && open_cursors == 0);

  /* Basic and reduced VNS and ILS escape the local minimum by +3 kicks; budgets are exact. */
  o = datamunge_optim_VariableNeighborhoodOptions_default();
  o.evaluations = 60;
  for (method = 1; method <= 2; ++method) {
    CHECK_OK(datamunge_optim_variable_neighborhood_search(&type, &minus_two, &objective, &scan, &kick,
                                                          (datamunge_optim_VariableNeighborhoodMethod)method, &o,
                                                          NULL, &r));
    CHECK(r.value < 5 && r.evaluations <= 60);
    datamunge_optim_NeighborhoodResult_free(&r);
  }
  CHECK_OK(datamunge_optim_iterated_local_search(&type, &minus_two, &objective, &scan, &kick, &o, NULL, &r));
  CHECK(*(int*)r.best == 10 && r.value == 0 && r.evaluations == 60 &&
        r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
  datamunge_optim_NeighborhoodResult_free(&r);
  /* No perturbation: ILS stops after the first descent; reduced VNS after one empty pass. */
  CHECK_OK(datamunge_optim_iterated_local_search(&type, &minus_two, &objective, &scan, &no_kick, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK_OK(datamunge_optim_variable_neighborhood_search(&type, &minus_two, &objective, &scan, &no_kick,
                                                        DATAMUNGE_OPTIM_VNS_REDUCED, &o, NULL, &r));
  CHECK(r.evaluations == 1 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK(live == 0 && open_cursors == 0);

  /* Errors. */
  CHECK_STATUS(datamunge_optim_variable_neighborhood_search(&type, &minus_two, &objective, &scan, &kick,
                                                            (datamunge_optim_VariableNeighborhoodMethod)3, &o, NULL,
                                                            &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid variable-neighborhood search controls");
  o.neighborhoods = 0;
  CHECK_STATUS(datamunge_optim_iterated_local_search(&type, &minus_two, &objective, &scan, &kick, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Local search budget and neighborhood count must be positive");
  o.neighborhoods = 1;
  CHECK_STATUS(datamunge_optim_iterated_local_search(&type, &nan_start, &objective, &scan, &kick, &o, NULL, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  CHECK(r.best == NULL && live == 0 && open_cursors == 0);
  return check_finish();
}
