/* Tests for optim/large_neighborhood_search.h. */
#include <datamunge/optim/large_neighborhood_search.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>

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

static datamunge_status identity(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  *loss = x == -5 ? NAN : (double)x;
  return DATAMUNGE_OK;
}

/* Partial = state - 1. */
static datamunge_status minus_one(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                  void* partial, int* has) {
  (void)user;
  (void)index;
  (void)rng;
  *(int*)partial = *(const int*)state - 1;
  *has = 1;
  return DATAMUNGE_OK;
}

/* Repair = max(partial, floor) where *user is the floor; no repair when user is NULL. */
static datamunge_status clamp_floor(void* user, void* partial, size_t index, datamunge_random_Source* rng,
                                    void* state, int* has) {
  const int* floor_value = (const int*)user;
  (void)index;
  (void)rng;
  *has = floor_value != NULL;
  if (*has) {
    const int x = *(int*)partial;
    *(int*)state = x < *floor_value ? *floor_value : x;
    ++live;
  }
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), 0, track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {identity, NULL};
  int zero = 0, low = -10;
  const datamunge_optim_LargeNeighborhoodOperators ops = {{sizeof(int), 0, NULL, NULL, NULL}, minus_one, clamp_floor, &zero};
  const datamunge_optim_LargeNeighborhoodOperators no_repair = {{sizeof(int), 0, NULL, NULL, NULL}, minus_one, clamp_floor, NULL};
  const datamunge_optim_LargeNeighborhoodOperators to_nan = {{sizeof(int), 0, NULL, NULL, NULL}, minus_one, clamp_floor, &low};
  datamunge_optim_LargeNeighborhoodOptions o = datamunge_optim_LargeNeighborhoodOptions_default();
  datamunge_optim_LargeNeighborhoodResult r;
  const int one = 1, five = 5, minus_three = -3;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.destroy_operators == 1 && o.repair_operators == 1);
  CHECK(o.temperature == 0 && o.cooling == 1 && o.reaction == 0 && o.reaction_interval == 32 &&
        o.empty_attempt_limit == 32);

  /* Weights: rewards 8 (new best) then 1 (rejected duplicate): lerp(1, 8, .5) = 4.5, lerp(4.5, 1, .5) = 2.75. */
  o.evaluations = 3;
  o.reaction = 0.5;
  o.reaction_interval = 1;
  CHECK_OK(datamunge_optim_large_neighborhood_search(&type, &one, &objective, &ops, &o, NULL, &r));
  CHECK(r.search.evaluations == 3 && r.search.accepted == 1 && *(int*)r.search.best == 0 && r.attempts == 2);
  CHECK(r.destroy_count == 1 && r.repair_count == 1);
  CHECK(r.destroy_weights[0] == 2.75 && r.repair_weights[0] == 2.75);
  datamunge_optim_LargeNeighborhoodResult_free(&r);
  CHECK(r.destroy_weights == NULL && live == 0);

  /* Empty repairs end the search. */
  o = datamunge_optim_LargeNeighborhoodOptions_default();
  o.evaluations = 20;
  o.empty_attempt_limit = 3;
  CHECK_OK(datamunge_optim_large_neighborhood_search(&type, &five, &objective, &no_repair, &o, NULL, &r));
  CHECK(r.attempts == 3 && r.search.evaluations == 1 && r.search.accepted == 0);
  CHECK(r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_LargeNeighborhoodResult_free(&r);

  /* Several operators with annealing: weights stay positive, calls are exact. */
  o = datamunge_optim_LargeNeighborhoodOptions_default();
  o.evaluations = 50;
  o.destroy_operators = 3;
  o.repair_operators = 2;
  o.temperature = 2;
  o.cooling = 0.9;
  o.reaction = 0.3;
  o.reaction_interval = 4;
  CHECK_OK(datamunge_optim_large_neighborhood_search(&type, &five, &objective, &ops, &o, NULL, &r));
  CHECK(r.search.evaluations == 50 && r.attempts == 49 && *(int*)r.search.best == 0);
  CHECK(r.destroy_count == 3 && r.repair_count == 2);
  CHECK(r.destroy_weights[0] > 0 && r.destroy_weights[1] > 0 && r.destroy_weights[2] > 0);
  datamunge_optim_LargeNeighborhoodResult_free(&r);
  CHECK(live == 0);

  /* Errors. */
  o.cooling = 0;
  CHECK_STATUS(datamunge_optim_large_neighborhood_search(&type, &five, &objective, &ops, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid large neighborhood search controls");
  o.cooling = 1;
  o.reaction = 1.5;
  CHECK_STATUS(datamunge_optim_large_neighborhood_search(&type, &five, &objective, &ops, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  o.reaction = 0;
  CHECK_STATUS(datamunge_optim_large_neighborhood_search(&type, &minus_three, &objective, &to_nan, &o, NULL, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Large neighborhood loss must be finite");
  CHECK(r.search.best == NULL && live == 0);
  return check_finish();
}
