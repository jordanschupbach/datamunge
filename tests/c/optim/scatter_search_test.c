/* Tests for optim/scatter_search.h. */
#include <datamunge/optim/scatter_search.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

static long live = 0;
static long open_cursors = 0;
static long guides_set = 0;
static long distance_calls = 0;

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

/* The GTest loss: 0 at 1, else 5 + x; NaN at 9. */
static datamunge_status loss(void* user, const void* state, double* out) {
  const int x = *(const int*)state;
  (void)user;
  *out = x == 9 ? NAN : (x == 1 ? 0 : 5 + x);
  return DATAMUNGE_OK;
}

/* Generates the int at user, or nothing when it is negative. */
static datamunge_status generate(void* user, datamunge_random_Source* rng, void* state, int* has_state) {
  const int value = *(const int*)user;
  (void)rng;
  *has_state = 0;
  if (value < 0) return DATAMUNGE_OK;
  *(int*)state = value;
  ++live;
  *has_state = 1;
  return DATAMUNGE_OK;
}

typedef struct Cursor {
  int at;
  int move;
} Cursor;

/* The single move -1. */
static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)user;
  (void)state;
  (void)index;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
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
  *move = c->at < 1 ? (const void*)&c->move : NULL;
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
  ++distance_calls;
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
  const datamunge_optim_ObjectType type = {sizeof(int), sizeof(int), track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {loss, NULL};
  const datamunge_optim_PathRelinkDistance distance = {gap, NULL};
  const datamunge_optim_NeighborhoodScan forward = {open_moves, next_move, close_moves, add, NULL};
  const int two = 2, zero = 0, none = -1, nan_point = 9, start = 0;
  datamunge_optim_ScatterSearchOptions o = datamunge_optim_ScatterSearchOptions_default();
  datamunge_optim_NeighborhoodResult r;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.reference_size == 8 && o.quality_size == 4 &&
        o.diversification_batch == 12);

  /* The GTest: start 0 (loss 5), diversify 2 (loss 7); relink 2 -> 1 (loss 0) -> 0 under a cap of 4. */
  {
    const datamunge_optim_ScatterDiversify diversify = {generate, (void*)&two};
    o.evaluations = 4;
    o.seed = 7;
    o.reference_size = 2;
    o.quality_size = 1;
    o.diversification_batch = 1;
    CHECK_OK(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, set_guide, &o,
                                            NULL, &r));
    CHECK(*(const int*)r.best == 1 && r.value == 0);
    CHECK(r.evaluations == 4 && r.accepted == 2);
    CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
    CHECK(guides_set == 1);
    datamunge_optim_NeighborhoodResult_free(&r);
  }

  /* Duplicates have separation zero and never join the reference set; a round without scores stops. */
  {
    const datamunge_optim_ScatterDiversify diversify = {generate, (void*)&zero};
    o = datamunge_optim_ScatterSearchOptions_default();
    o.evaluations = 30;
    o.diversification_batch = 3;
    distance_calls = 0;
    guides_set = 0;
    CHECK_OK(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, NULL, &o, NULL,
                                            &r));
    /* Each round: 3 duplicates scored, one reference, no pairs; the budget ends after 10 rounds. */
    CHECK(r.evaluations == 30 && r.accepted == 0 && *(const int*)r.best == 0 && r.value == 5);
    CHECK(distance_calls > 0 && guides_set == 0);
    datamunge_optim_NeighborhoodResult_free(&r);
  }
  {
    const datamunge_optim_ScatterDiversify diversify = {generate, (void*)&none};
    o = datamunge_optim_ScatterSearchOptions_default();
    CHECK_OK(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, NULL, &o, NULL,
                                            &r));
    CHECK(r.evaluations == 1 && r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
    datamunge_optim_NeighborhoodResult_free(&r);
  }

  /* Errors. */
  {
    const datamunge_optim_ScatterDiversify diversify = {generate, (void*)&two};
    const datamunge_optim_ScatterDiversify bad_point = {generate, (void*)&nan_point};
    o = datamunge_optim_ScatterSearchOptions_default();
    o.quality_size = 9;
    CHECK_STATUS(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, NULL, &o,
                                                NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Invalid scatter search budget or reference-set controls");
    o = datamunge_optim_ScatterSearchOptions_default();
    o.evaluations = 0;
    CHECK_STATUS(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, NULL, &o,
                                                NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    o = datamunge_optim_ScatterSearchOptions_default();
    o.diversification_batch = 0;
    CHECK_STATUS(datamunge_optim_scatter_search(&type, &start, &objective, &diversify, &distance, &forward, NULL, &o,
                                                NULL, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK(r.best == NULL);
    o = datamunge_optim_ScatterSearchOptions_default();
    CHECK_STATUS(datamunge_optim_scatter_search(&type, &start, &objective, &bad_point, &distance, &forward, NULL, &o,
                                                NULL, &r),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  }
  CHECK(live == 0);
  CHECK(open_cursors == 0);
  return check_finish();
}
