/* Seeded min-conflicts n-queens producer with optional move capture. */
#include <datamunge/algorithms/min_conflicts.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <string.h>

typedef datamunge_algorithms_NQueensResult Result;
typedef datamunge_algorithms_NQueensTrace Trace;
typedef datamunge_algorithms_NQueensMove Move;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

typedef struct board {
  int n;
  int* col;     /* n */
  int* col_cnt; /* n */
  int* d1_cnt;  /* 2n-1 */
  int* d2_cnt;  /* 2n-1 */
} board;

static void place(board* b, int r, int c) {
  b->col[r] = c;
  ++b->col_cnt[c];
  ++b->d1_cnt[r + c];
  ++b->d2_cnt[r - c + b->n - 1];
}

static void remove_queen(board* b, int r, int c) {
  --b->col_cnt[c];
  --b->d1_cnt[r + c];
  --b->d2_cnt[r - c + b->n - 1];
}

static int conflicts_at(const board* b, int r, int c) {
  const int self = b->col[r] == c ? 1 : 0;
  return (b->col_cnt[c] - self) + (b->d1_cnt[r + c] - self) + (b->d2_cnt[r - c + b->n - 1] - self);
}

static long long total_conflicts(const board* b) {
  long long t = 0;
  for (int k = 0; k < b->n; ++k) t += (long long)b->col_cnt[k] * (b->col_cnt[k] - 1) / 2;
  for (int k = 0; k < 2 * b->n - 1; ++k) t += (long long)b->d1_cnt[k] * (b->d1_cnt[k] - 1) / 2;
  for (int k = 0; k < 2 * b->n - 1; ++k) t += (long long)b->d2_cnt[k] * (b->d2_cnt[k] - 1) / 2;
  return t;
}

typedef struct runner {
  Trace* out;
  size_t cap;
  size_t move_cap;
} runner;

static datamunge_status admit(runner* r, size_t amount) {
  Trace* t = r->out;
  if (!t) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - t->captured_entries ||
      (r->cap && (t->captured_entries > r->cap || amount > r->cap - t->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "min_conflicts: capture quota exceeded");
  t->captured_entries += amount;
  return DATAMUNGE_OK;
}

static int* dup_ints(const int* p, size_t n) {
  int* out = (int*)datamunge_alloc(n ? n * sizeof(int) : 1);
  if (out && n) memcpy(out, p, n * sizeof(int));
  return out;
}

static datamunge_status new_move(runner* r, Move** out) {
  Trace* t = r->out;
  if (t->move_count == r->move_cap) {
    const size_t nc = r->move_cap ? 2 * r->move_cap : 16;
    if (nc > SIZE_MAX / sizeof *t->moves) return no_memory();
    void* p = datamunge_realloc(t->moves, nc * sizeof *t->moves);
    if (!p) return no_memory();
    t->moves = (Move*)p;
    r->move_cap = nc;
  }
  *out = &t->moves[t->move_count++];
  memset(*out, 0, sizeof **out);
  return DATAMUNGE_OK;
}

/* Fills costs[c] and the ascending minimum-cost candidates of row r. */
static size_t scan(const board* b, int r, int* costs, int* cand) {
  const int n = b->n;
  int best = -1;
  size_t count = 0;
  for (int c = 0; c < n; ++c) {
    const int cf = b->col_cnt[c] + b->d1_cnt[r + c] + b->d2_cnt[r - c + n - 1];
    costs[c] = cf;
    if (best == -1 || cf < best) {
      best = cf;
      count = 0;
      cand[count++] = c;
    } else if (cf == best) {
      cand[count++] = c;
    }
  }
  return count;
}

static datamunge_status finish_move(runner* run, Move* m, board* b, int r, const int* costs, const int* cand,
                                    size_t count, uint64_t draw) {
  const int column = cand[draw % count];
  place(b, r, column);
  if (run->out) {
    DATAMUNGE_TRY(admit(run, count));
    m->costs = dup_ints(costs, (size_t)b->n);
    m->candidates = dup_ints(cand, count);
    if (!m->costs || !m->candidates) return no_memory();
    m->cost_count = (size_t)b->n;
    m->candidate_count = count;
    m->column_draw = draw;
    m->column_after = column;
    m->conflicts_after = total_conflicts(b);
  }
  return DATAMUNGE_OK;
}

static datamunge_status search(int n, int max_steps, unsigned long long seed, runner* run, board* b, int* costs,
                               int* cand, int* conflicted, Result* result) {
  const size_t nn = (size_t)n;
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  for (int r = 0; r < n; ++r) {
    Move* m = NULL;
    if (run->out) {
      DATAMUNGE_TRY(admit(run, 1 + nn));
      DATAMUNGE_TRY(new_move(run, &m));
      m->initialization = true;
      m->row = r;
      m->column_before = -1;
      m->conflicts_before = total_conflicts(b);
    }
    const size_t count = scan(b, r, costs, cand);
    DATAMUNGE_TRY(finish_move(run, m, b, r, costs, cand, count, datamunge_random_MersenneTwister64_next(&rng)));
  }
  for (int step = 0; step < max_steps; ++step) {
    size_t nconf = 0;
    for (int r = 0; r < n; ++r)
      if (conflicts_at(b, r, b->col[r]) > 0) conflicted[nconf++] = r;
    if (!nconf) {
      result->solved = true;
      result->steps = step;
      DATAMUNGE_TRY(admit(run, nn));
      memcpy(result->queens, b->col, nn * sizeof(int));
      result->queen_count = nn;
      return DATAMUNGE_OK;
    }
    const uint64_t row_draw = datamunge_random_MersenneTwister64_next(&rng);
    const int r = conflicted[row_draw % nconf];
    Move* m = NULL;
    if (run->out) {
      DATAMUNGE_TRY(admit(run, 1 + nn));
      DATAMUNGE_TRY(admit(run, nconf));
      DATAMUNGE_TRY(new_move(run, &m));
      m->row = r;
      m->column_before = b->col[r];
      m->row_draw = row_draw;
      m->conflicted = dup_ints(conflicted, nconf);
      if (!m->conflicted) return no_memory();
      m->conflicted_count = nconf;
      m->conflicts_before = total_conflicts(b);
    }
    remove_queen(b, r, b->col[r]);
    const size_t count = scan(b, r, costs, cand);
    DATAMUNGE_TRY(finish_move(run, m, b, r, costs, cand, count, datamunge_random_MersenneTwister64_next(&rng)));
  }
  DATAMUNGE_TRY(admit(run, nn));
  result->steps = max_steps;
  memcpy(result->queens, b->col, nn * sizeof(int));
  result->queen_count = nn;
  result->solved = total_conflicts(b) == 0;
  return DATAMUNGE_OK;
}

static datamunge_status run_queens(int n, int max_steps, unsigned long long seed, Trace* out, size_t cap,
                                   Result* result) {
  if (n < 0 || max_steps < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "min_conflicts: negative size or step cap");
  if (n > INT_MAX / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "min_conflicts: count geometry exceeded");
  runner run = {out, cap, 0};
  DATAMUNGE_TRY(admit(&run, 3));
  if (n <= 0) {
    result->solved = true;
    return DATAMUNGE_OK;
  }
  const size_t nn = (size_t)n;
  /* col n, col_cnt n, d1 2n-1, d2 2n-1, costs n, cand n */
  int* pool = (int*)datamunge_calloc(8 * nn, sizeof(int));
  result->queens = (int*)datamunge_alloc(nn * sizeof(int));
  if (!pool || !result->queens) {
    datamunge_free(pool);
    return no_memory();
  }
  board b = {n, pool, pool + nn, pool + 2 * nn, pool + 4 * nn - 1};
  int* costs = pool + 6 * nn - 2;
  int* cand = costs + nn;
  int* conflicted = (int*)datamunge_alloc(nn * sizeof(int));
  datamunge_status st = conflicted ? search(n, max_steps, seed, &run, &b, costs, cand, conflicted, result) : no_memory();
  datamunge_free(conflicted);
  datamunge_free(pool);
  return st;
}

void datamunge_algorithms_NQueensResult_free(Result* p) {
  if (!p) return;
  datamunge_free(p->queens);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_NQueensTrace_free(Trace* p) {
  if (!p) return;
  for (size_t k = 0; k < p->move_count; ++k) {
    datamunge_free(p->moves[k].conflicted);
    datamunge_free(p->moves[k].costs);
    datamunge_free(p->moves[k].candidates);
  }
  datamunge_free(p->moves);
  datamunge_algorithms_NQueensResult_free(&p->result);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_min_conflicts_nqueens(int n, int max_steps, unsigned long long seed,
                                                            Result* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = run_queens(n, max_steps, seed, NULL, 0, out);
  if (st) datamunge_algorithms_NQueensResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_min_conflicts_nqueens_trace(int n, int max_steps, unsigned long long seed,
                                                                  size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  out->n = n;
  out->max_steps = max_steps;
  out->seed = seed;
  datamunge_status st = run_queens(n, max_steps, seed, out, max_entries, &out->result);
  if (st) datamunge_algorithms_NQueensTrace_free(out);
  return st;
}
