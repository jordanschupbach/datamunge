/* C tests for datamunge/optim/nsga2.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/nsga2.h>

#include "../check.h"

/* f = (x0, 1 - x0); calls counted; optionally returns a single objective or fails. */
typedef struct line_fn {
  double out[2];
  int calls;
  int mode; /* 0 normal, 1 one objective, 2 callback failure at call 3 */
} line_fn;

static datamunge_status line_eval(void* self, const double* x, size_t n, const double** out, size_t* size) {
  line_fn* f = (line_fn*)self;
  (void)n;
  ++f->calls;
  if (f->mode == 2 && f->calls == 3) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "boom");
  f->out[0] = x[0];
  f->out[1] = 1 - x[0];
  *out = f->out;
  *size = f->mode == 1 ? 1 : 2;
  return DATAMUNGE_OK;
}

static void rows_of(const double* flat, size_t count, const double** rows, size_t* sizes) {
  for (size_t i = 0; i < count; ++i) rows[i] = flat + 2 * i, sizes[i] = 2;
}

static void test_rank(void) {
  double p[12];
  const double* rows[6];
  size_t sizes[6];
  datamunge_optim_nsga2_demo_points(p);
  CHECK(p[0] == .1 && p[11] == .5);
  rows_of(p, 6, rows, sizes);
  datamunge_optim_NSGA2RankingTrace t;
  CHECK_OK(datamunge_optim_nsga2_rank_trace(rows, sizes, NULL, NULL, 6, 1000000, &t));
  CHECK(t.pair_count == 15);
  CHECK(t.ranking.front_count == 2);
  CHECK(t.ranking.front_offsets[1] == 4 && t.ranking.front_offsets[2] == 6);
  for (size_t i = 0; i < 4; ++i) CHECK(t.ranking.ranks[i] == 0 && t.ranking.front_ids[i] == i);
  CHECK(t.ranking.ranks[4] == 1 && t.ranking.ranks[5] == 1);
  CHECK(isinf(t.ranking.crowding[0]) && isinf(t.ranking.crowding[3]));
  CHECK_NEAR(t.ranking.crowding[1], 0.625 + 0.875, 1e-12);
  CHECK_NEAR(t.ranking.crowding[2], 0.75 + 0.375, 1e-12);
  CHECK(t.ranking.work.ranking_passes == 1 && t.ranking.work.ranking_pairs == 15);
  CHECK(t.ranking.x == NULL && t.ranking.f == NULL);
  /* Two fronts x two objectives of crowding orders. */
  CHECK(t.order_count == 4);
  CHECK(t.orders[0].front == 0 && t.orders[0].objective == 0 && t.orders[0].count == 4);
  CHECK(t.order_ids[t.orders[1].offset] == 3); /* objective 1 ascending starts at D */
  /* captured: 15 pairs + 4 orders (1 + size) + 6 points (1 + 0 + 2) + 18 + 2 fronts (1 + size). */
  CHECK(t.captured_entries == 15 + (5 + 5 + 3 + 3) + 18 + 18 + (5 + 3));
  datamunge_optim_NSGA2RankingTrace_free(&t);
  CHECK(t.pairs == NULL);

  datamunge_optim_NSGA2Ranking r;
  CHECK_OK(datamunge_optim_nsga2_rank(rows, sizes, NULL, NULL, 6, &r));
  CHECK(r.count == 6 && r.front_count == 2 && r.crowding_assigned[5] == 1);
  datamunge_optim_NSGA2Ranking_free(&r);

  CHECK_OK(datamunge_optim_nsga2_rank(NULL, NULL, NULL, NULL, 0, &r));
  CHECK(r.count == 0 && r.front_count == 0);
  datamunge_optim_NSGA2Ranking_free(&r);

  CHECK_STATUS(datamunge_optim_nsga2_rank_trace(rows, sizes, NULL, NULL, 6, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NSGA-II: actual capture quota");
  sizes[2] = 1;
  CHECK_STATUS(datamunge_optim_nsga2_rank(rows, sizes, NULL, NULL, 6, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II ranking: mismatched objective count");
  sizes[0] = 1;
  CHECK_STATUS(datamunge_optim_nsga2_rank(rows, sizes, NULL, NULL, 6, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II ranking: at least two fixed objectives required");
  sizes[0] = sizes[2] = 2;
  const double bad[1] = {NAN};
  const double* coords[6] = {NULL, NULL, bad, NULL, NULL, NULL};
  const size_t coord_sizes[6] = {0, 0, 1, 0, 0, 0};
  CHECK_STATUS(datamunge_optim_nsga2_rank(rows, sizes, coords, coord_sizes, 6, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II ranking: finite coordinates required");
}

static void test_survival_and_sort(void) {
  double p[12];
  const double* rows[6];
  size_t sizes[6];
  datamunge_optim_nsga2_truncation_points(p);
  rows_of(p, 6, rows, sizes);
  datamunge_optim_NSGA2SurvivalTrace s;
  CHECK_OK(datamunge_optim_nsga2_survival_trace(rows, sizes, NULL, NULL, 6, 4, 1000000, &s));
  CHECK(s.selected_count == 4);
  CHECK(s.selected[0] == 0 && s.selected[1] == 5); /* infinite boundary crowding first */
  CHECK(s.combined.ranking.front_count == 1);
  CHECK(s.captured_entries == s.combined.captured_entries + 4);
  datamunge_optim_NSGA2SurvivalTrace_free(&s);
  CHECK_OK(datamunge_optim_nsga2_survival_trace(rows, sizes, NULL, NULL, 6, 0, 0, &s));
  CHECK(s.selected_count == 0 && s.combined.order_count == 0 && s.combined.ranking.crowding_assigned[0] == 0);
  datamunge_optim_NSGA2SurvivalTrace_free(&s);
  CHECK_STATUS(datamunge_optim_nsga2_survival_trace(rows, sizes, NULL, NULL, 6, 7, 0, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II survival: capacity exceeds input pool");

  /* Presentation order: by first objective, ties stable. */
  const double q[8] = {3, 0, 1, 0, 3, 1, 2, 0};
  const double* qr[4];
  size_t qs[4];
  rows_of(q, 4, qr, qs);
  size_t order[4];
  CHECK_OK(datamunge_optim_nsga2_sorted_front(qr, qs, NULL, NULL, 4, order));
  CHECK(order[0] == 1 && order[1] == 3 && order[2] == 0 && order[3] == 2);
  qs[1] = 0;
  CHECK_STATUS(datamunge_optim_nsga2_sorted_front(qr, qs, NULL, NULL, 4, order), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II presentation: missing objective");
}

static void test_run(void) {
  line_fn f = {{0, 0}, 0, 0};
  const datamunge_optim_MultiObjectiveFunction table = {&f, line_eval};
  const double lo[1] = {0}, hi[1] = {1};
  datamunge_optim_NSGA2Options o = datamunge_optim_NSGA2Options_default();
  CHECK(o.population_size == 100 && o.max_generations == 250 && o.eta_crossover == 15 && o.seed == 42);
  o.population_size = 5; /* rounds up to 6 */
  o.max_generations = 3;
  datamunge_optim_NSGA2Run r;
  datamunge_optim_NSGA2Trace t;
  CHECK_OK(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &r, &t));
  CHECK(r.effective_population == 6 && r.objectives == 2 && r.n == 1);
  CHECK(r.work.evaluations == 24 && f.calls == 24);
  CHECK(r.work.tournaments == 18 && r.work.offspring_pairs == 9 && r.work.ranking_passes == 4);
  CHECK(r.front_count == 6); /* every point of f0 + f1 = 1 is non-dominated */
  for (size_t i = 0; i < 6; ++i) {
    CHECK(r.population_x[i] >= 0 && r.population_x[i] <= 1);
    CHECK(r.population_f[2 * i] + r.population_f[2 * i + 1] == 1 || fabs(r.population_f[2 * i] + r.population_f[2 * i + 1] - 1) < 1e-15);
  }
  CHECK(t.generation_count == 3);
  CHECK(t.initial.ranking.count == 6 && t.initial.ranking.x != NULL);
  for (size_t g = 0; g < 3; ++g) {
    CHECK(t.generations[g].tournament_count == 6 && t.generations[g].parent_count == 3);
    CHECK(t.generations[g].selected_count == 6 && t.generations[g].combined.ranking.count == 12);
    CHECK(t.generations[g].parents[0].first_child == 6);
  }
  CHECK(t.captured_entries > 0);
  /* Same seed, same result. */
  datamunge_optim_NSGA2Run again;
  CHECK_OK(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &again, NULL));
  CHECK(memcmp(again.population_x, r.population_x, 6 * sizeof(double)) == 0);
  datamunge_optim_NSGA2Run_free(&again);
  datamunge_optim_NSGA2Run_free(&r);
  datamunge_optim_NSGA2Trace_free(&t);

  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 10, &r, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NSGA-II: actual capture quota");
  CHECK(t.generations == NULL && r.population_x == NULL);
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 0, &o, 0, &r, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II: nonempty matching bounds required");
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, hi, 1, lo, 1, &o, 0, &r, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II: finite positive bound widths required");
  o.crossover_rate = 2;
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &r, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NSGA-II: invalid rates/indices");
  o.crossover_rate = .9;
  o.population_size = 1000001;
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &r, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NSGA-II: effective population cap");
  o.population_size = 4;
  f.mode = 1;
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &r, NULL), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "NSGA-II: objective count must be2..1000000");
  f.mode = 2;
  f.calls = 0;
  CHECK_STATUS(datamunge_optim_nsga2_run(&table, lo, 1, hi, 1, &o, 0, &r, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "boom");
  const datamunge_optim_MultiObjectiveFunction none = {NULL, NULL};
  CHECK_STATUS(datamunge_optim_nsga2_run(&none, lo, 1, hi, 1, &o, 0, &r, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  test_rank();
  test_survival_and_sort();
  test_run();
  return check_finish();
}
