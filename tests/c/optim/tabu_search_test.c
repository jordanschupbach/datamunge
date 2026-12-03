/* Tests for optim/tabu_search.h. */
#include <datamunge/optim/tabu_search.h>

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

static datamunge_status square(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  *loss = x == -2 ? NAN : (double)x * x;
  return DATAMUNGE_OK;
}

/* A cursor over the moves {-1, +1} of a positive state (none otherwise). */
typedef struct Cursor {
  int moves[2];
  int count;
  int at;
} Cursor;

static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)user;
  (void)index;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
  c->moves[0] = -1;
  c->moves[1] = 1;
  c->count = *(const int*)state > 0 ? 2 : 0;
  c->at = -1;
  ++open_cursors;
  *cursor = c;
  return DATAMUNGE_OK;
}

static datamunge_status next_move(void* user, void* cursor, const void** move) {
  Cursor* c = (Cursor*)cursor;
  (void)user;
  ++c->at;
  *move = c->at < c->count ? (const void*)&c->moves[c->at] : NULL;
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

static datamunge_status keys_of(void* user, const void* state, const void* move, void* forward, void* inverse) {
  (void)user;
  (void)state;
  *(int*)forward = *(const int*)move;
  *(int*)inverse = -*(const int*)move;
  return DATAMUNGE_OK;
}

static datamunge_status keys_equal(void* user, const void* remembered, const void* forward, int* out) {
  (void)user;
  *out = *(const int*)remembered == *(const int*)forward;
  return DATAMUNGE_OK;
}

static datamunge_status id_of(void* user, const void* state, void* id) {
  (void)user;
  *(int*)id = *(const int*)state;
  return DATAMUNGE_OK;
}

static datamunge_status id_hash(void* user, const void* id, uint64_t* out) {
  (void)user;
  *out = (uint64_t)(*(const int*)id % 3); /* collisions on purpose */
  return DATAMUNGE_OK;
}

static datamunge_status id_equal(void* user, const void* a, const void* b, int* out) {
  (void)user;
  *out = *(const int*)a == *(const int*)b;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), 0, track_copy, track_destroy, NULL};
  const datamunge_optim_ObjectType plain = {sizeof(int), 0, NULL, NULL, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {square, NULL};
  const datamunge_optim_NeighborhoodScan scan = {open_moves, next_move, close_moves, add, NULL};
  const datamunge_optim_TabuKeys keys = {plain, plain, keys_of, keys_equal, NULL};
  const datamunge_optim_TabuStateKey ids = {plain, id_of, id_hash, id_equal, NULL};
  datamunge_optim_TabuOptions o = datamunge_optim_TabuOptions_default();
  datamunge_optim_ReactiveTabuOptions ro = datamunge_optim_ReactiveTabuOptions_default();
  datamunge_optim_NeighborhoodResult r;
  const int three = 3, minus_one = -1;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.tenure == 5);
  CHECK(ro.tabu.tenure == 5 && ro.minimum_tenure == 1 && ro.maximum_tenure == 20 && ro.quiet_period == 10 &&
        ro.repeats_before_escape == 3);

  /* 3 -> 2 -> 1 -> 0 (two scores per scan), then no neighbors at 0. */
  CHECK_OK(datamunge_optim_tabu_search(&type, &three, &objective, &scan, &keys, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.value == 0 && r.evaluations == 7 && r.accepted == 3);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK(live == 0 && open_cursors == 0);

  /* Budget inside a scan: the scanned prefix still selects a move. */
  o.evaluations = 2;
  CHECK_OK(datamunge_optim_tabu_search(&type, &three, &objective, &scan, &keys, &o, NULL, &r));
  CHECK(*(int*)r.best == 2 && r.evaluations == 2 && r.accepted == 1 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Zero tenure: no memory. */
  o.evaluations = 7;
  o.tenure = 0;
  CHECK_OK(datamunge_optim_tabu_search(&type, &three, &objective, &scan, &keys, &o, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.accepted == 3);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Reactive search reaches the optimum too. */
  CHECK_OK(datamunge_optim_reactive_tabu_search(&type, &three, &objective, &scan, &keys, &ids, &ro, NULL, &r));
  CHECK(*(int*)r.best == 0 && r.evaluations == 7 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);
  /* A long reactive run with revisits (escapes and tabu keys) stays exact and leak-free. */
  {
    const int big = 9;
    ro.tabu.evaluations = 300;
    ro.tabu.tenure = 1;
    ro.minimum_tenure = 0;
    ro.maximum_tenure = 3;
    ro.quiet_period = 2;
    ro.repeats_before_escape = 1;
    CHECK_OK(datamunge_optim_reactive_tabu_search(&type, &big, &objective, &scan, &keys, &ids, &ro, NULL, &r));
    CHECK(*(int*)r.best == 0 && r.value == 0 && r.evaluations <= 300);
    datamunge_optim_NeighborhoodResult_free(&r);
  }
  CHECK(live == 0 && open_cursors == 0);

  /* Errors. */
  o.evaluations = 0;
  CHECK_STATUS(datamunge_optim_tabu_search(&type, &three, &objective, &scan, &keys, &o, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Tabu search budget must be positive");
  ro = datamunge_optim_ReactiveTabuOptions_default();
  ro.minimum_tenure = 6;
  CHECK_STATUS(datamunge_optim_reactive_tabu_search(&type, &three, &objective, &scan, &keys, &ids, &ro, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid reactive tabu controls");
  o.evaluations = 10;
  CHECK_STATUS(datamunge_optim_tabu_search(&type, &minus_one, &objective, &scan, &keys, &o, NULL, &r),
               DATAMUNGE_OK);
  datamunge_optim_NeighborhoodResult_free(&r);
  {
    const int one = 1;
    /* 1 -> neighbors 0 and 2; then from 0 nothing. -2 is unreachable: use a direct NaN start instead. */
    const int minus_two = -2;
    CHECK_OK(datamunge_optim_tabu_search(&type, &one, &objective, &scan, &keys, &o, NULL, &r));
    datamunge_optim_NeighborhoodResult_free(&r);
    CHECK_STATUS(datamunge_optim_tabu_search(&type, &minus_two, &objective, &scan, &keys, &o, NULL, &r),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Tabu search loss must be finite");
  }
  CHECK(r.best == NULL && live == 0 && open_cursors == 0);
  return check_finish();
}
