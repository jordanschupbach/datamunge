/* C tests for datamunge/optim/spea2.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/spea2.h>

#include "../check.h"

/* ZDT1-like f = (x0, g (1 - sqrt(x0 / g))), g = 1 + 9 mean(x1..); mode 1 returns no objectives. */
typedef struct zdt_fn {
  double out[2];
  int calls;
  int mode;
} zdt_fn;

static datamunge_status zdt_eval(void* self, const double* x, size_t n, const double** out, size_t* size) {
  zdt_fn* f = (zdt_fn*)self;
  ++f->calls;
  double s = 0;
  for (size_t i = 1; i < n; ++i) s += x[i];
  const double g = 1 + 9 * s / (double)(n - 1);
  f->out[0] = x[0];
  f->out[1] = g * (1 - sqrt(x[0] / g));
  *out = f->out;
  *size = f->mode == 1 ? 0 : 2;
  return DATAMUNGE_OK;
}

static void test_select(void) {
  const double v[4] = {0, 1, 3, 10};
  const double* rows[4] = {&v[0], &v[1], &v[2], &v[3]};
  const size_t sizes[4] = {1, 1, 1, 1};
  datamunge_optim_SPEA2Selection s;
  CHECK_OK(datamunge_optim_spea2_select_trace(rows, sizes, 4, 2, NULL, &s));
  CHECK(s.pool_count == 4);
  CHECK(s.pool[0].strength == 3);
  CHECK(s.pool[0].density == 0.2);        /* k = 2: second neighbor at distance 3 */
  CHECK(s.pool[1].raw == 3);
  CHECK(s.pool[3].raw == 3 + 2 + 1);
  CHECK(s.pool[0].fitness == 0.2 && s.pool[2].pool_index == 2);
  CHECK(s.selected_count == 2 && s.selected[0] == 0 && s.selected[1] == 1);
  CHECK(s.truncated_count == 0);
  CHECK(s.dominance_tests == 12 && s.distance_calls == 12);
  datamunge_optim_SPEA2Selection_free(&s);
  CHECK(s.pool == NULL);

  /* Four mutually non-dominated points (one duplicate) truncated to two. */
  const double w[8] = {0, 1, .5, .5, 1, 0, .5, .5};
  const double* wr[4] = {&w[0], &w[2], &w[4], &w[6]};
  const size_t ws[4] = {2, 2, 2, 2};
  CHECK_OK(datamunge_optim_spea2_select_trace(wr, ws, 4, 2, NULL, &s));
  CHECK(s.selected_count == 2 && s.truncated_count == 2);
  CHECK(s.truncated[0] == 1); /* first of the coincident pair */
  CHECK(s.selected[0] == 0 && s.selected[1] == 2);
  datamunge_optim_SPEA2Selection_free(&s);

  CHECK_OK(datamunge_optim_spea2_select_trace(NULL, NULL, 0, 2, NULL, &s));
  CHECK(s.selected_count == 0);
  datamunge_optim_SPEA2Selection_free(&s);

  const size_t ragged[2] = {1, 2};
  CHECK_STATUS(datamunge_optim_spea2_select_trace(wr, ragged, 2, 2, NULL, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2: objective dimension");
  CHECK_STATUS(datamunge_optim_spea2_select_trace(wr, ws, 4, 0, NULL, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2: archive capacity");
  datamunge_optim_SPEA2Options o = datamunge_optim_SPEA2Options_default();
  o.max_distance_calls = 5;
  CHECK_STATUS(datamunge_optim_spea2_select_trace(wr, ws, 4, 2, &o, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SPEA2: work");
  o = datamunge_optim_SPEA2Options_default();
  o.max_history_values = 10;
  CHECK_STATUS(datamunge_optim_spea2_select_trace(wr, ws, 4, 2, &o, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SPEA2: history");
  o.max_history_values = 0;
  o.max_pool_size = 3;
  CHECK_STATUS(datamunge_optim_spea2_select_trace(wr, ws, 4, 2, &o, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SPEA2: objective pool");
  const double big[4] = {1e308, -1e308, -1e308, 1e308};
  const double* br[2] = {&big[0], &big[2]};
  const size_t bs[2] = {2, 2};
  CHECK_STATUS(datamunge_optim_spea2_select_trace(br, bs, 2, 1, NULL, &s), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "SPEA2: objective distance");
}

static void test_run(void) {
  zdt_fn f = {{0, 0}, 0, 0};
  const datamunge_optim_MultiObjectiveFunction table = {&f, zdt_eval};
  const double lo[3] = {0, 0, 0}, hi[3] = {1, 1, 1};
  datamunge_optim_SPEA2Options o = datamunge_optim_SPEA2Options_default();
  CHECK(o.population_size == 100 && o.archive_size == 0 && o.max_pool_size == 2000 && o.seed == 42);
  o.population_size = 8;
  o.archive_size = 4;
  o.max_generations = 4;
  o.seed = 1;
  datamunge_optim_SPEA2Run r;
  CHECK_OK(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 1, &r));
  CHECK(r.evaluations == 32 && f.calls == 32);
  CHECK(r.n == 3 && r.m == 2);
  CHECK(r.generation_count == 4);
  CHECK(r.generations[0].pool_count == 8 && r.generations[3].pool_count == 12);
  CHECK(r.generations[1].evaluations == 16);
  for (size_t g = 0; g < r.generation_count; ++g) {
    CHECK(r.generations[g].selected_count == 4);
    for (size_t i = 0; i < r.generations[g].selected_count; ++i)
      CHECK(r.generations[g].selected[i] < r.generations[g].pool_count);
  }
  CHECK(r.front_count >= 1 && r.front_count <= 4);
  for (size_t i = 0; i < r.front_count * 3; ++i) CHECK(r.front_x[i] >= 0 && r.front_x[i] <= 1);
  datamunge_optim_SPEA2Run again;
  CHECK_OK(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &again));
  CHECK(again.front_count == r.front_count && again.generation_count == 0);
  CHECK(memcmp(again.front_f, r.front_f, r.front_count * 2 * sizeof(double)) == 0);
  CHECK(again.distance_calls == r.distance_calls && again.dominance_tests == r.dominance_tests);
  datamunge_optim_SPEA2Run_free(&again);
  datamunge_optim_SPEA2Run_free(&r);

  o.max_generations = 0;
  CHECK_OK(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &r));
  CHECK(r.evaluations == 8 && r.front_count == 0);
  datamunge_optim_SPEA2Run_free(&r);

  o.crossover_rate = NAN;
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2: controls");
  o = datamunge_optim_SPEA2Options_default();
  o.max_evaluations = 1;
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SPEA2: work");
  o = datamunge_optim_SPEA2Options_default();
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 0, hi, 3, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2::optimize: bounds must not be empty");
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 3, hi, 2, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2::optimize: lower/upper bound sizes must match");
  CHECK_STATUS(datamunge_optim_spea2_run(&table, hi, 3, lo, 3, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2::optimize: lower_bound must be < upper_bound in every dimension");
  o.population_size = 1500;
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SPEA2: complete pool geometry");
  o = datamunge_optim_SPEA2Options_default();
  f.mode = 1;
  CHECK_STATUS(datamunge_optim_spea2_run(&table, lo, 3, hi, 3, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SPEA2: objective dimension");
  CHECK(r.front_x == NULL);
}

int main(void) {
  test_select();
  test_run();
  return check_finish();
}
