/* Tests for optim/path_relink.h. */
#include <datamunge/optim/path_relink.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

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

/* Loss 0 at 1, NaN at 7, else 4. */
static datamunge_status dip(void* user, const void* state, double* loss) {
  const int x = *(const int*)state;
  (void)user;
  *loss = x == 1 ? 0 : (x == 7 ? NAN : 4);
  return DATAMUNGE_OK;
}

/* |x - y|, or -1 when user says so. */
static datamunge_status gap(void* user, const void* from, const void* to, uint64_t* magnitude, int* negative) {
  const int d = abs(*(const int*)from - *(const int*)to);
  *negative = user != NULL;
  *magnitude = (uint64_t)d;
  return DATAMUNGE_OK;
}

typedef struct Cursor {
  int moves[2];
  int at;
} Cursor;

/* Moves {+1, -1}. */
static datamunge_status open_moves(void* user, const void* state, size_t index, datamunge_random_Source* rng,
                                   void** cursor) {
  Cursor* c = (Cursor*)datamunge_alloc(sizeof(Cursor));
  (void)user;
  (void)state;
  (void)index;
  (void)rng;
  if (!c) return DATAMUNGE_NO_MEMORY;
  c->moves[0] = 1;
  c->moves[1] = -1;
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

int main(void) {
  const datamunge_optim_ObjectType type = {sizeof(int), sizeof(int), track_copy, track_destroy, NULL};
  const datamunge_optim_NeighborhoodObjective objective = {dip, NULL};
  const datamunge_optim_PathRelinkDistance distance = {gap, NULL};
  const datamunge_optim_NeighborhoodScan scan = {open_moves, next_move, close_moves, add, NULL};
  datamunge_optim_NeighborhoodResult r;
  int reached = -1;
  const int start = 2, guide = 0;

  /* The GTest example: 2 -> 1 (best) -> 0, scoring only distance-reducing moves. */
  CHECK_OK(datamunge_optim_path_relink(&type, &start, &guide, &objective, &distance, &scan, 8, 42, NULL, &r, &reached));
  CHECK(r.evaluations == 3);
  CHECK(r.accepted == 2);
  CHECK(*(const int*)r.best == 1);
  CHECK(r.value == 0);
  CHECK(reached == 1);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE);
  datamunge_optim_NeighborhoodResult_free(&r);

  CHECK_OK(datamunge_optim_path_relink(&type, &start, &guide, &objective, &distance, &scan, 2, 42, NULL, &r, &reached));
  CHECK(r.evaluations == 2);
  CHECK(*(const int*)r.best == 1);
  CHECK(reached == 0);
  CHECK(r.stop == DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* Already at the guide: only the start is scored. */
  CHECK_OK(datamunge_optim_path_relink(&type, &guide, &guide, &objective, &distance, &scan, 5, 42, NULL, &r, &reached));
  CHECK(r.evaluations == 1 && r.accepted == 0 && reached == 1 && r.value == 4);
  datamunge_optim_NeighborhoodResult_free(&r);

  /* A negative distance never relinks nor reaches the guide. */
  {
    const datamunge_optim_PathRelinkDistance negative = {gap, (void*)&start};
    CHECK_OK(datamunge_optim_path_relink(&type, &start, &guide, &objective, &negative, &scan, 5, 42, NULL, &r,
                                         &reached));
    CHECK(r.evaluations == 1 && reached == 0);
    datamunge_optim_NeighborhoodResult_free(&r);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_optim_path_relink(&type, &start, &guide, &objective, &distance, &scan, 0, 42, NULL, &r,
                                           &reached),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Path relinking requires a positive budget");
  {
    const int nan_start = 9, nan_guide = 5; /* 9 -> 8 -> 7 (NaN) */
    CHECK_STATUS(datamunge_optim_path_relink(&type, &nan_start, &nan_guide, &objective, &distance, &scan, 10, 42, NULL,
                                             &r, &reached),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK_STR(datamunge_last_error(), "Neighborhood loss must be finite");
  }
  CHECK(live == 0);
  CHECK(open_cursors == 0);
  return check_finish();
}
