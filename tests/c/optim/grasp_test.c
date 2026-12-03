/* Tests for optim/grasp.h. */
#include <datamunge/optim/grasp.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static long live = 0;
static long open_cursors = 0;
static long guides_set = 0;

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

/* Loss x (user NULL), (x - 1)^2 (user non-NULL), NaN at 7. */
static datamunge_status loss(void* user, const void* state, double* out) {
  const int x = *(const int*)state;
  *out = x == 7 ? NAN : (user ? (double)((x - 1) * (x - 1)) : (double)x);
  return DATAMUNGE_OK;
}

/* Constructs 0 for alpha 0, else the int at user (or nothing when that int is negative). */
static datamunge_status build(void* user, double alpha, datamunge_random_Source* rng, void* state, int* has_state) {
  const int value = *(const int*)user;
  (void)rng;
  *has_state = 0;
  if (value < 0) return DATAMUNGE_OK;
  *(int*)state = alpha == 0 ? 0 : value;
  ++live;
  *has_state = 1;
  return DATAMUNGE_OK;
}

typedef struct Cursor {
  int count; /* number of -1 moves to lend */
  int at;
  int move;
} Cursor;

/* user: pointer to the number of -1 moves offered (0: none). */
static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)state;
  (void)index;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
  c->count = *(const int*)user;
  c->at = -1;
  c->move = -1;
  ++open_cursors;
  *cursor = c;
  return DATAMUNGE_OK;
}

static datamunge_status next_move(void* user, void* cursor, const void** move) {
  Cursor* c = (Cursor*)cursor;
  (void)user;
  ++c->at;
  *move = c->at < c->count ? (const void*)&c->move : NULL;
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

static datamunge_status gap(void* user, const void* from, const void* to, uint64_t* magnitude, int* negative) {
  (void)user;
  *magnitude = (uint64_t)abs(*(const int*)from - *(const int*)to);
  *negative = 0;
  return DATAMUNGE_OK;
}

static void set_guide(void* user, const void* guide) {
  (void)user;
  (void)guide;
  ++guides_set;
}

int main(void) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source rng;
  const datamunge_optim_ObjectType type = {sizeof(int), sizeof(int), track_copy, track_destroy, NULL};
  const int no_moves = 0, one_move = 1, ten = 10, two = 2, none = -1;
  const datamunge_optim_NeighborhoodScan empty_scan = {open_moves, next_move, close_moves, add, (void*)&no_moves};
  const datamunge_optim_NeighborhoodObjective identity = {loss, NULL};
  const datamunge_optim_NeighborhoodObjective parabola = {loss, (void*)&ten};
  datamunge_optim_GraspResult r;
  size_t index = 99;
  int has = -1;
  datamunge_random_MersenneTwister64_seed(&engine, 42);
  rng = datamunge_random_MersenneTwister64_source(&engine);

  /* grasp_choose: greedy alpha picks the unique best; ties choose among the best only. */
  {
    const double costs[] = {4.0, 8.0, -2.0, 3.0};
    const double tied[] = {1.0, 5.0, 1.0};
    int seen[3] = {0, 0, 0}, k;
    CHECK_OK(datamunge_optim_grasp_choose(costs, 4, 0, &rng, &index, &has));
    CHECK(has == 1 && index == 2);
    for (k = 0; k < 64; ++k) {
      CHECK_OK(datamunge_optim_grasp_choose(tied, 3, 0, &rng, &index, &has));
      ++seen[index];
    }
    CHECK(seen[0] > 0 && seen[2] > 0 && seen[1] == 0);
    for (k = 0; k < 64; ++k) {
      CHECK_OK(datamunge_optim_grasp_choose(costs, 4, 1, &rng, &index, &has));
      CHECK(index < 4);
    }
    CHECK_OK(datamunge_optim_grasp_choose(costs, 0, 0.5, &rng, &index, &has));
    CHECK(has == 0);
    CHECK_STATUS(datamunge_optim_grasp_choose(costs, 0, 1.5, &rng, &index, &has), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "GRASP alpha must be in [0, 1]");
    CHECK_STATUS(datamunge_optim_grasp_choose(costs, 4, NAN, &rng, &index, &has), DATAMUNGE_INVALID_ARGUMENT);
    {
      const double bad[] = {1.0, INFINITY};
      CHECK_STATUS(datamunge_optim_grasp_choose(bad, 2, 0.5, &rng, &index, &has), DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "GRASP heuristic must be finite");
    }
  }

  /* Reactive GRASP (the GTest): alpha 0 builds 0, alpha 1 builds 10; alpha 0 gains probability. */
  {
    const double alphas[] = {0, 1};
    const datamunge_optim_GraspConstruct construct = {build, (void*)&ten};
    datamunge_optim_GraspOptions o = datamunge_optim_GraspOptions_default();
    datamunge_optim_GraspResult replay;
    const int start = 20;
    o.local.evaluations = 100;
    o.local.seed = 7;
    o.alphas = alphas;
    o.alpha_count = 2;
    o.adaptation_interval = 4;
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &identity, &construct, &empty_scan, NULL, &o, NULL, &r));
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &identity, &construct, &empty_scan, NULL, &o, NULL, &replay));
    CHECK(*(const int*)r.search.best == 0 && r.search.value == 0);
    CHECK(r.search.evaluations == 100 && r.constructions == 99);
    CHECK(r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
    CHECK(r.alpha_count == 2);
    CHECK(r.alpha_probabilities[0] > r.alpha_probabilities[1]);
    CHECK_NEAR(r.alpha_probabilities[0] + r.alpha_probabilities[1], 1, 1e-15);
    CHECK(replay.alpha_probabilities[0] == r.alpha_probabilities[0]);
    CHECK(replay.alpha_probabilities[1] == r.alpha_probabilities[1]);
    datamunge_optim_GraspResult_free(&replay);
    datamunge_optim_GraspResult_free(&r);
    CHECK(r.alpha_probabilities == NULL && r.search.best == NULL);
    datamunge_optim_GraspResult_free(NULL);

    /* Adaptation disabled: uniform probabilities. */
    o.adaptation_interval = 0;
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &identity, &construct, &empty_scan, NULL, &o, NULL, &r));
    CHECK(r.alpha_probabilities[0] == 0.5 && r.alpha_probabilities[1] == 0.5);
    datamunge_optim_GraspResult_free(&r);
  }

  /* Local descent from the start: 3 -> 2 -> 1 -> 0 -> -1 ... until the budget ends. */
  {
    const datamunge_optim_NeighborhoodScan down = {open_moves, next_move, close_moves, add, (void*)&one_move};
    const datamunge_optim_GraspConstruct construct = {build, (void*)&none};
    datamunge_optim_GraspOptions o = datamunge_optim_GraspOptions_default();
    const int start = 3;
    o.local.evaluations = 4;
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &identity, &construct, &down, NULL, &o, NULL, &r));
    CHECK(*(const int*)r.search.best == 0 && r.search.evaluations == 4 && r.search.accepted == 3);
    CHECK(r.constructions == 0 && r.alpha_count == 1 && r.alpha_probabilities[0] == 1);
    CHECK(r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
    datamunge_optim_GraspResult_free(&r);

    /* An empty construction stops with NO_MOVE. */
    o.local.evaluations = 50;
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &parabola, &construct, &down, NULL, &o, NULL, &r));
    CHECK(*(const int*)r.search.best == 1 && r.search.value == 0 && r.constructions == 0);
    CHECK(r.search.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
    datamunge_optim_GraspResult_free(&r);
  }

  /* GRASP with path relinking (the GTest): 0 scored, construction 2 scored, relink to 1 scored. */
  {
    const datamunge_optim_NeighborhoodScan forward = {open_moves, next_move, close_moves, add, (void*)&one_move};
    const datamunge_optim_GraspRelink relink = {{gap, NULL}, forward, set_guide};
    const datamunge_optim_GraspConstruct construct = {build, (void*)&two};
    const double alphas[] = {0.5};
    datamunge_optim_GraspOptions o = datamunge_optim_GraspOptions_default();
    const int start = 0;
    o.local.evaluations = 3;
    o.alphas = alphas;
    CHECK_OK(datamunge_optim_grasp_search(&type, &start, &parabola, &construct, &empty_scan, &relink, &o, NULL, &r));
    CHECK(*(const int*)r.search.best == 1 && r.search.value == 0);
    CHECK(r.search.evaluations == 3 && r.constructions == 1 && guides_set == 1);
    datamunge_optim_GraspResult_free(&r);
  }

  /* Errors. */
  {
    const datamunge_optim_GraspConstruct construct = {build, (void*)&ten};
    datamunge_optim_GraspOptions o = datamunge_optim_GraspOptions_default();
    const double bad[] = {0.2, 1.5};
    const int start = 7, fine = 1;
    o.local.evaluations = 0;
    CHECK_STATUS(datamunge_optim_grasp_search(&type, &fine, &identity, &construct, &empty_scan, NULL, &o, NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid GRASP evaluation cap or construction controls");
    o = datamunge_optim_GraspOptions_default();
    o.local.neighborhoods = 0;
    CHECK_STATUS(datamunge_optim_grasp_search(&type, &fine, &identity, &construct, &empty_scan, NULL, &o, NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    o = datamunge_optim_GraspOptions_default();
    o.alpha_count = 0;
    CHECK_STATUS(datamunge_optim_grasp_search(&type, &fine, &identity, &construct, &empty_scan, NULL, &o, NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    o.alphas = bad;
    o.alpha_count = 2;
    CHECK_STATUS(datamunge_optim_grasp_search(&type, &fine, &identity, &construct, &empty_scan, NULL, &o, NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK(r.search.best == NULL && r.alpha_probabilities == NULL);
    o = datamunge_optim_GraspOptions_default();
    CHECK_STATUS(datamunge_optim_grasp_search(&type, &start, &identity, &construct, &empty_scan, NULL, &o, NULL, &r),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  }
  CHECK(live == 0);
  CHECK(open_cursors == 0);
  return check_finish();
}
