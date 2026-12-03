/* Tests for optim/neighborhood_search.h (and the shared object storage of optim/object_type.h). */
#include <datamunge/optim/neighborhood_search.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>

/* Live tracked objects: copies minus destructions. */
static long live = 0;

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

static datamunge_status square(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  *loss = (double)x * x;
  return DATAMUNGE_OK;
}

static datamunge_status nan_at_two(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  *loss = x == 2 ? NAN : (double)x * x;
  return DATAMUNGE_OK;
}

/* Proposes -1 while the state is positive. */
static datamunge_status step_down(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                  void* move, int* has_move) {
  (void)user;
  (void)index;
  (void)rng;
  *has_move = *(const int*)state > 0;
  if (*has_move) *(int*)move = -1;
  return DATAMUNGE_OK;
}

/* Proposes a random step of +-1. */
static datamunge_status random_step(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                    void* move, int* has_move) {
  uint64_t w = 0;
  (void)user;
  (void)state;
  (void)index;
  DATAMUNGE_TRY(datamunge_random_next_u64(rng, &w));
  *(int*)move = (w & 1) ? 1 : -1;
  *has_move = 1;
  return DATAMUNGE_OK;
}

static datamunge_status add(void* user, void* state, const void* move) {
  (void)user;
  *(int*)state += *(const int*)move;
  return DATAMUNGE_OK;
}

static datamunge_status failing_apply(void* user, void* state, const void* move) {
  (void)user;
  (void)state;
  (void)move;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "apply failed");
}

static void object_storage(void) {
  const datamunge_optim_ObjectType big = {sizeof(double), 64, track_copy, track_destroy, NULL};
  const datamunge_optim_ObjectType plain = {sizeof(int), 0, NULL, NULL, NULL};
  const int seven = 7;
  void* p = datamunge_optim_object_alloc(&big);
  void* q = NULL;
  CHECK(p != NULL);
  CHECK(((uintptr_t)p & 63U) == 0);
  datamunge_optim_object_release(p);
  CHECK_OK(datamunge_optim_object_clone(&plain, &seven, &q));
  CHECK(q && *(int*)q == 7);
  datamunge_optim_object_delete(&plain, q);
  datamunge_optim_object_delete(&plain, NULL);
  datamunge_optim_object_release(NULL);
  CHECK_STATUS(datamunge_optim_object_no_memory(), DATAMUNGE_NO_MEMORY);
  CHECK_STR(datamunge_last_error(), "optim object: out of memory");
}

int main(void) {
  const datamunge_optim_ObjectType state = {sizeof(int), _Alignof(int), track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {square, NULL};
  const datamunge_optim_NeighborhoodObjective nan_objective = {nan_at_two, NULL};
  const datamunge_optim_NeighborhoodProposal down = {{sizeof(int), 0, NULL, NULL, NULL}, step_down, add, NULL};
  const datamunge_optim_NeighborhoodProposal walk = {{sizeof(int), 0, NULL, NULL, NULL}, random_step, add, NULL};
  const datamunge_optim_NeighborhoodProposal broken = {{sizeof(int), 0, NULL, NULL, NULL}, step_down, failing_apply, NULL};
  datamunge_optim_NeighborhoodSearchOptions o = datamunge_optim_NeighborhoodSearchOptions_default();
  datamunge_optim_NeighborhoodResult r;
  const int four = 4;
  int acc;

  object_storage();

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.acceptance == DATAMUNGE_OPTIM_NEIGHBORHOOD_IMPROVING);
  CHECK(o.cooling == 0.99 && o.rain_speed == 0.01 && o.history_length == 16 && o.initial_temperature == 1);

  /* Closed form: 4 -> 0 in four accepted moves, then no move. */
  CHECK_OK(datamunge_optim_neighborhood_search(&state, &four, &objective, &down, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.value == 0 && r.evaluations == 5 && r.accepted == 4);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK(r.best == NULL);
  CHECK(live == 0);

  /* Budget: 3 calls including the start. */
  o.evaluations = 3;
  CHECK_OK(datamunge_optim_neighborhood_search(&state, &four, &objective, &down, &o, NULL, &r));
  CHECK(*(int*)r.best == 2 && r.evaluations == 3 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Budget one: no proposal. */
  o.evaluations = 1;
  CHECK_OK(datamunge_optim_neighborhood_search(&state, &four, &objective, &broken, &o, NULL, &r));
  CHECK(*(int*)r.best == 4 && r.evaluations == 1 && r.accepted == 0);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Every rule keeps the earliest best, counts calls exactly and leaks nothing. */
  for (acc = 0; acc <= 6; ++acc) {
    o = datamunge_optim_NeighborhoodSearchOptions_default();
    o.evaluations = 200;
    o.acceptance = (datamunge_optim_NeighborhoodAcceptance)acc;
    o.tolerance = 1;
    o.initial_level = 30;
    o.target_level = 0;
    o.history_length = 4;
    CHECK_OK(datamunge_optim_neighborhood_search(&state, &four, &objective, &walk, &o, NULL, &r));
    CHECK(r.evaluations == 200 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
    CHECK(r.value == (double)*(int*)r.best * *(int*)r.best && r.value <= 16);
    CHECK(r.accepted <= 199);
    datamunge_optim_NeighborhoodResult_free(&r);
    CHECK(live == 0);
  }
  /* Improving search on a 1-D walk reaches the optimum. */
  o = datamunge_optim_NeighborhoodSearchOptions_default();
  o.evaluations = 100;
  CHECK_OK(datamunge_optim_neighborhood_search(&state, &four, &objective, &walk, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.accepted == 4);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Errors. */
  o = datamunge_optim_NeighborhoodSearchOptions_default();
  o.evaluations = 0;
  CHECK_STATUS(datamunge_optim_neighborhood_search(&state, &four, &objective, &down, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Neighborhood budget must be positive");
  o.evaluations = 10;
  o.acceptance = DATAMUNGE_OPTIM_NEIGHBORHOOD_ANNEALING;
  o.initial_temperature = 0;
  CHECK_STATUS(datamunge_optim_neighborhood_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid neighborhood acceptance controls");
  o.acceptance = (datamunge_optim_NeighborhoodAcceptance)9;
  CHECK_STATUS(datamunge_optim_neighborhood_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_optim_NeighborhoodSearchOptions_default();
  o.acceptance = DATAMUNGE_OPTIM_NEIGHBORHOOD_EXTENDED_DELUGE;
  o.target_level = 17;
  CHECK_STATUS(datamunge_optim_neighborhood_search(&state, &four, &objective, &down, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Extended deluge target must not exceed the initial loss");
  o = datamunge_optim_NeighborhoodSearchOptions_default();
  CHECK_STATUS(datamunge_optim_neighborhood_search(&state, &four, &nan_objective, &down, &o, NULL, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  CHECK(r.best == NULL);
  CHECK_STATUS(datamunge_optim_neighborhood_search(&state, &four, &objective, &broken, &o, NULL, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "apply failed");
  CHECK(live == 0);
  return check_finish();
}
