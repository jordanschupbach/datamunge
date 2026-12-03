/* Tests for optim/guided_local_search.h. */
#include <datamunge/optim/guided_local_search.h>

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

/* Losses {4, 5, 1} at 0, 1, 2; NaN at 3. */
static datamunge_status table(void* user, const void* state, double* loss) {
  static const double values[] = {4, 5, 1, NAN};
  (void)user;
  *loss = values[*(const int*)state];
  return DATAMUNGE_OK;
}

/* Feature {x}; user points to a mode: 1 duplicates it, 2 adds an out-of-range index. */
static datamunge_status own_feature(void* user, const void* state, size_t** indices, size_t* count) {
  const int mode = *(const int*)user;
  size_t* out = (size_t*)datamunge_alloc(2 * sizeof(size_t));
  if (!out) return DATAMUNGE_NO_MEMORY;
  out[0] = (size_t)*(const int*)state;
  out[1] = mode == 1 ? out[0] : 99;
  *indices = out;
  *count = mode == 0 ? 1 : 2;
  return DATAMUNGE_OK;
}

typedef struct Cursor {
  int move;
  int at;
  int n;
} Cursor;

/* One move +1 while x < limit (user). */
static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)index;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
  c->move = 1;
  c->at = -1;
  c->n = *(const int*)state < *(const int*)user ? 1 : 0;
  ++open_cursors;
  *cursor = c;
  return DATAMUNGE_OK;
}

static datamunge_status next_move(void* user, void* cursor, const void** move) {
  Cursor* c = (Cursor*)cursor;
  (void)user;
  ++c->at;
  *move = c->at < c->n ? (const void*)&c->move : NULL;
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

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), sizeof(int), track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {table, NULL};
  int mode = 0, limit = 2;
  const datamunge_optim_GuidedLocalFeatures features = {own_feature, &mode};
  const datamunge_optim_NeighborhoodScan scan = {open_moves, next_move, close_moves, add, &limit};
  const double costs[] = {5, 1, 0};
  size_t penalties[4] = {9, 9, 9, 9};
  datamunge_optim_GuidedLocalOptions options = datamunge_optim_GuidedLocalOptions_default();
  datamunge_optim_NeighborhoodResult r;
  const int start = 0;

  CHECK(options.evaluations == 1000 && options.seed == 42 && options.penalty_strength == 1);

  /* The GTest example: 0 (4) is a local minimum under f, the penalty on feature 0 escapes it. */
  options.evaluations = 8;
  options.seed = 7;
  options.penalty_strength = 2;
  CHECK_OK(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 3, &features, &scan, &options, NULL,
                                               &r, penalties));
  CHECK(r.evaluations == 4);
  CHECK(r.accepted == 2);
  CHECK(*(const int*)r.best == 2);
  CHECK(r.value == 1);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  CHECK(penalties[0] == 1 && penalties[1] == 0 && penalties[2] == 0);
  datamunge_optim_NeighborhoodResult_free(&r);
  CHECK(r.best == NULL);

  /* Budget exhaustion. */
  options.evaluations = 2;
  CHECK_OK(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 3, &features, &scan, &options, NULL,
                                               &r, penalties));
  CHECK(r.evaluations == 2);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Errors. */
  options.evaluations = 8;
  mode = 1;
  CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 3, &features, &scan, &options,
                                                   NULL, &r, penalties),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Active features must contain unique valid indices");
  mode = 2;
  CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 3, &features, &scan, &options,
                                                   NULL, &r, penalties),
               DATAMUNGE_INVALID_ARGUMENT);
  mode = 0;
  options.penalty_strength = INFINITY;
  CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 3, &features, &scan, &options,
                                                   NULL, &r, penalties),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid guided local search controls or feature costs");
  options.penalty_strength = 1;
  CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, costs, 0, &features, &scan, &options,
                                                   NULL, &r, penalties),
               DATAMUNGE_INVALID_ARGUMENT);
  {
    const double bad[] = {1, -1, 0};
    CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, bad, 3, &features, &scan, &options,
                                                     NULL, &r, penalties),
                 DATAMUNGE_INVALID_ARGUMENT);
  }
  {
    const double four[] = {5, 1, 0, 0};
    limit = 4;
    CHECK_STATUS(datamunge_optim_guided_local_search(&type, &start, &objective, four, 4, &features, &scan, &options,
                                                     NULL, &r, penalties),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  }
  CHECK(live == 0);
  CHECK(open_cursors == 0);
  return check_finish();
}
