/* Tests for optim/discrete_replica_exchange.h. */
#include <datamunge/optim/discrete_replica_exchange.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>

static long live = 0;
static int proposals = 0;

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
  *loss = x == 77 ? INFINITY : (double)x * x;
  return DATAMUNGE_OK;
}

static datamunge_status minus_one(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                  void* move, int* has_move) {
  (void)user;
  (void)state;
  (void)index;
  (void)rng;
  ++proposals;
  *(int*)move = -1;
  *has_move = 1;
  return DATAMUNGE_OK;
}

static datamunge_status none(void* user, const void* state, size_t index, datamunge_random_Source* rng, void* move,
                             int* has_move) {
  (void)user;
  (void)state;
  (void)index;
  (void)rng;
  (void)move;
  *has_move = 0;
  return DATAMUNGE_OK;
}

static datamunge_status add(void* user, void* state, const void* move) {
  (void)user;
  *(int*)state += *(const int*)move;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), 0, track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {square, NULL};
  const datamunge_optim_NeighborhoodProposal down = {{sizeof(int), 0, NULL, NULL, NULL}, minus_one, add, NULL};
  const datamunge_optim_NeighborhoodProposal stuck = {{sizeof(int), 0, NULL, NULL, NULL}, none, add, NULL};
  const int a = 1, b = 0, c = 2, inf = 77;
  const void* states[3] = {&a, &b, &c};
  const void* bad[3] = {&a, &inf, &c};
  const double ladder[3] = {0.25, 1, 4};
  const double unordered[3] = {1, 1, 4};
  datamunge_optim_DiscreteReplicaOptions o = datamunge_optim_DiscreteReplicaOptions_default();
  datamunge_optim_DiscreteReplicaResult r;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.temperature_count == 3);
  CHECK(o.temperatures[0] == 0.25 && o.temperatures[1] == 1 && o.temperatures[2] == 4);

  /* Budget ends during initialization: two of three replicas scored, best is 0 (second). */
  o.evaluations = 2;
  CHECK_OK(datamunge_optim_discrete_replica_exchange(&type, states, 3, &objective, &down, &o, NULL, &r));
  CHECK(*(int*)r.search.best == 0 && r.search.value == 0 && r.search.evaluations == 2);
  CHECK(r.exchanges == 0 && r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET && proposals == 0);
  datamunge_optim_NeighborhoodResult_free(&r.search);

  /* One sweep of three proposals, then a budget end before any exchange. */
  o.evaluations = 6;
  CHECK_OK(datamunge_optim_discrete_replica_exchange(&type, states, 3, &objective, &down, &o, NULL, &r));
  CHECK(r.search.evaluations == 6 && proposals == 3 && r.exchanges == 0);
  CHECK(*(int*)r.search.best == 0 && r.search.value == 0);
  datamunge_optim_NeighborhoodResult_free(&r.search);

  /* Longer run: exchanges alternate pairs (one per sweep for three replicas). */
  o.evaluations = 3 + 3 * 5;
  CHECK_OK(datamunge_optim_discrete_replica_exchange(&type, states, 3, &objective, &down, &o, NULL, &r));
  CHECK(r.search.evaluations == 18 && r.exchanges == 4);
  CHECK(r.accepted_exchanges <= r.exchanges && r.search.accepted <= 15);
  datamunge_optim_NeighborhoodResult_free(&r.search);

  /* No proposals: stop after the first empty sweep. */
  o.evaluations = 100;
  CHECK_OK(datamunge_optim_discrete_replica_exchange(&type, states, 3, &objective, &stuck, &o, NULL, &r));
  CHECK(r.search.evaluations == 3 && r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r.search);
  CHECK(live == 0);

  /* Errors. */
  CHECK_STATUS(datamunge_optim_discrete_replica_exchange(&type, states, 2, &objective, &down, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Replica exchange requires a matching ladder and positive budget");
  o.temperatures = unordered;
  CHECK_STATUS(datamunge_optim_discrete_replica_exchange(&type, states, 3, &objective, &down, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Replica temperatures must be positive and strictly increasing");
  o.temperatures = ladder;
  CHECK_STATUS(datamunge_optim_discrete_replica_exchange(&type, bad, 3, &objective, &down, &o, NULL, &r),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Replica loss must be finite");
  CHECK(r.search.best == NULL && live == 0);
  return check_finish();
}
