/** @file quality_diversity_search_test.c
 *  @brief C tests for datamunge/optim/quality_diversity_search.h. */
#include "../check.h"

#include <datamunge/optim/quality_diversity_search.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Counts live heap-like objects to check that every constructed object is destroyed. */
static int live = 0;

/** @brief Copy callback that tracks live objects. */
static datamunge_status track_copy(void* ctx, void* dst, const void* src) {
  (void)ctx;
  memcpy(dst, src, sizeof(double));
  ++live;
  return DATAMUNGE_OK;
}

/** @brief Destroy callback that tracks live objects. */
static void track_destroy(void* ctx, void* object) {
  (void)ctx;
  (void)object;
  --live;
}

/** @brief Uniform state in [-10, 10). */
static datamunge_status generate(void* user, datamunge_random_Source* rng, void* state) {
  double u = 0;
  (void)user;
  DATAMUNGE_TRY(datamunge_random_uniform(rng, -10, 10, &u));
  *(double*)state = u;
  ++live;
  return DATAMUNGE_OK;
}

/** @brief Gaussian-free mutation: a uniform step in [-1, 1). */
static datamunge_status mutate(void* user, void* state, datamunge_random_Source* rng) {
  double u = 0;
  (void)user;
  DATAMUNGE_TRY(datamunge_random_uniform(rng, -1, 1, &u));
  *(double*)state += u;
  return DATAMUNGE_OK;
}

/** @brief (x - 3)^2. */
static datamunge_status score(void* user, const void* state, double* loss) {
  const double x = *(const double*)state;
  (void)user;
  *loss = (x - 3) * (x - 3);
  return DATAMUNGE_OK;
}

/** @brief Cell floor((x + 10) / 4) clamped to [0, 4]. */
static datamunge_status cell(void* user, const void* state, size_t* index) {
  const double x = *(const double*)state;
  double c = floor((x + 10) / 4);
  (void)user;
  c = c < 0 ? 0 : (c > 4 ? 4 : c);
  *index = (size_t)c;
  return DATAMUNGE_OK;
}

/** @brief Always cell 9 (out of range for 5 cells). */
static datamunge_status bad_cell(void* user, const void* state, size_t* index) {
  (void)user;
  (void)state;
  *index = 9;
  return DATAMUNGE_OK;
}

/** @brief Behavior: the state itself (behavior objects are plain doubles). */
static datamunge_status describe(void* user, const void* state, void* behavior) {
  (void)user;
  *(double*)behavior = *(const double*)state;
  return DATAMUNGE_OK;
}

/** @brief |a - b|. */
static datamunge_status distance(void* user, const void* a, const void* b, double* out) {
  (void)user;
  *out = fabs(*(const double*)a - *(const double*)b);
  return DATAMUNGE_OK;
}

/** @brief A NaN loss. */
static datamunge_status nan_score(void* user, const void* state, double* loss) {
  (void)user;
  (void)state;
  *loss = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  const datamunge_optim_QDType state_type = {sizeof(double), 0, track_copy, track_destroy, NULL};
  const datamunge_optim_QDType plain = {sizeof(double), _Alignof(double), NULL, NULL, NULL};
  datamunge_optim_MapElitesCallbacks me = {generate, mutate, score, cell, NULL};
  datamunge_optim_MapElitesOptions mo = datamunge_optim_MapElitesOptions_default();
  datamunge_optim_MapElitesResult r, r2;
  datamunge_optim_NoveltyCallbacks nc = {generate, mutate, score, describe, distance, NULL};
  datamunge_optim_NoveltyOptions no = datamunge_optim_NoveltyOptions_default();
  datamunge_optim_NoveltyResult n, n2;
  CHECK(mo.evaluations == 1000 && mo.seed == 42 && mo.cells == 64 && mo.initial_samples == 16);
  CHECK(no.evaluations == 1000 && no.population == 24 && no.neighbors == 8 && no.archive_capacity == 256 &&
        no.archive_probability == 0.1 && !no.local_competition);

  /* MAP-Elites: each elite sits in its own cell; the best cell holds the lowest loss. */
  mo.evaluations = 300;
  mo.cells = 5;
  mo.initial_samples = 10;
  CHECK_OK(datamunge_optim_map_elites_search(&state_type, &me, &mo, NULL, &r));
  CHECK(r.evaluations == 300 && r.cells == 5);
  {
    int ok = 1;
    double best = INFINITY;
    for (size_t i = 0; i < r.cells; ++i) {
      size_t c = 99;
      double loss = 0;
      if (!r.states[i]) continue;
      cell(NULL, r.states[i], &c);
      score(NULL, r.states[i], &loss);
      ok &= c == i && loss == r.losses[i] && r.evaluation[i] < 300;
      if (loss < best) best = loss;
    }
    CHECK(ok);
    CHECK(r.states[r.best_cell] && r.losses[r.best_cell] == best);
    CHECK(best < 1e-2);
  }
  /* The seed fixes the run. */
  CHECK_OK(datamunge_optim_map_elites_search(&state_type, &me, &mo, NULL, &r2));
  CHECK(r2.best_cell == r.best_cell && r2.losses[r.best_cell] == r.losses[r.best_cell]);
  datamunge_optim_MapElitesResult_free(&r);
  datamunge_optim_MapElitesResult_free(&r2);
  CHECK(live == 0);
  datamunge_optim_MapElitesResult_free(NULL);

  /* A caller source gives the same stream as the seed. */
  {
    datamunge_random_MersenneTwister64 e;
    datamunge_random_Source src;
    datamunge_random_MersenneTwister64_seed(&e, mo.seed);
    src = datamunge_random_MersenneTwister64_source(&e);
    CHECK_OK(datamunge_optim_map_elites_search(&plain, &me, &mo, &src, &r));
    CHECK_OK(datamunge_optim_map_elites_search(&plain, &me, &mo, NULL, &r2));
    CHECK(r.best_cell == r2.best_cell && r.losses[r.best_cell] == r2.losses[r2.best_cell]);
    datamunge_optim_MapElitesResult_free(&r);
    datamunge_optim_MapElitesResult_free(&r2);
    live = 0;
  }

  /* Novelty search keeps the best quality; local competition also works. */
  no.evaluations = 200;
  no.population = 8;
  no.neighbors = 3;
  no.archive_capacity = 5;
  no.archive_probability = 0.5;
  CHECK_OK(datamunge_optim_novelty_search(&state_type, &plain, &nc, &no, NULL, &n));
  CHECK(n.evaluations == 200 && n.archive_size <= 5 && n.archive_size > 0);
  {
    double loss = -1;
    score(NULL, n.best, &loss);
    CHECK(loss == n.loss && isfinite(n.loss));
  }
  no.local_competition = 1;
  CHECK_OK(datamunge_optim_novelty_search(&state_type, &plain, &nc, &no, NULL, &n2));
  CHECK(n2.evaluations == 200);
  datamunge_optim_NoveltyResult_free(&n);
  datamunge_optim_NoveltyResult_free(&n2);
  CHECK(live == 0);
  datamunge_optim_NoveltyResult_free(NULL);

  /* Errors (and no leaks on failure). */
  mo.cells = 0;
  CHECK_STATUS(datamunge_optim_map_elites_search(&state_type, &me, &mo, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid MAP-Elites options");
  mo.cells = 5;
  me.cell = bad_cell;
  CHECK_STATUS(datamunge_optim_map_elites_search(&state_type, &me, &mo, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MAP-Elites behavior cell is out of range");
  me.cell = cell;
  me.score = nan_score;
  CHECK_STATUS(datamunge_optim_map_elites_search(&state_type, &me, &mo, NULL, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "MAP-Elites loss must be finite");
  CHECK(r.states == NULL && live == 0);
  no.population = 1;
  CHECK_STATUS(datamunge_optim_novelty_search(&state_type, &plain, &nc, &no, NULL, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid novelty search controls");
  no.population = 4;
  no.archive_probability = 2;
  CHECK_STATUS(datamunge_optim_novelty_search(&state_type, &plain, &nc, &no, NULL, &n), DATAMUNGE_INVALID_ARGUMENT);
  no.archive_probability = 0.5;
  nc.score = nan_score;
  CHECK_STATUS(datamunge_optim_novelty_search(&state_type, &plain, &nc, &no, NULL, &n), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Novelty search loss must be finite");
  CHECK(n.best == NULL && live == 0);
  return check_finish();
}
