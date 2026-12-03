/** @file ant_colony_test.c
 *  @brief C tests for datamunge/optim/ant_colony.h and datamunge/optim/pareto_ant_colony.h. */
#include "../check.h"

#include <datamunge/optim/ant_colony.h>
#include <datamunge/optim/pareto_ant_colony.h>

#include <math.h>

/** @brief Whether @p tour is a permutation of 0..n-1. */
static int is_permutation(const size_t* tour, size_t n) {
  unsigned char seen[16] = {0};
  for (size_t i = 0; i < n; ++i) {
    if (tour[i] >= n || seen[tour[i]]) return 0;
    seen[tour[i]] = 1;
  }
  return 1;
}

/** @brief Cities on a unit-spaced circle of 6 points: the optimum is the hexagon of length 6. */
static void hexagon(double d[6][6], const double* rows[6], size_t sizes[6]) {
  const double pi = 3.14159265358979323846;
  for (size_t i = 0; i < 6; ++i) {
    for (size_t j = 0; j < 6; ++j) {
      const double a = 2 * pi * (double)i / 6, b = 2 * pi * (double)j / 6;
      d[i][j] = i == j ? 0 : hypot(cos(a) - cos(b), sin(a) - sin(b));
    }
    rows[i] = d[i];
    sizes[i] = 6;
  }
  for (size_t i = 0; i < 6; ++i)
    for (size_t j = i + 1; j < 6; ++j) d[j][i] = d[i][j];
}

static void test_triangle(void) {
  const double r0[] = {0, 1, 1}, r1[] = {1, 0, 1}, r2[] = {1, 1, 0};
  const double* rows[] = {r0, r1, r2};
  const size_t sizes[] = {3, 3, 3};
  datamunge_optim_AntColonyOptions o = datamunge_optim_AntColonyOptions_default();
  datamunge_optim_AntColonyResult r;
  CHECK(o.evaluations == 1000 && o.ants == 20 && o.seed == 42 && o.rank_count == 6 && o.restart_after == 25);
  CHECK(o.policy == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_SYSTEM && o.evaporation == 0.2 && o.min_trail_ratio == 0.05);
  CHECK_OK(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r));
  CHECK(r.size == 3 && is_permutation(r.tour, 3));
  CHECK(r.length == 3);
  CHECK(r.evaluations == 1000 && r.restarts == 0);
  datamunge_optim_AntColonyResult_free(&r);
  CHECK(r.tour == NULL && r.size == 0);
  datamunge_optim_AntColonyResult_free(NULL);

  /* ACS counts its nearest-neighbour tour as the first evaluation. */
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM;
  o.evaluations = 1;
  CHECK_OK(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r));
  CHECK(r.evaluations == 1 && r.tour[0] == 0 && r.tour[1] == 1 && r.tour[2] == 2 && r.length == 3);
  datamunge_optim_AntColonyResult_free(&r);
}

static void test_hexagon(void) {
  double d[6][6];
  const double* rows[6];
  size_t sizes[6];
  hexagon(d, rows, sizes);
  for (int p = 0; p <= 4; ++p) {
    datamunge_optim_AntColonyOptions o = datamunge_optim_AntColonyOptions_default();
    datamunge_optim_AntColonyResult r;
    o.policy = (datamunge_optim_AntColonyPolicy)p;
    o.evaluations = 203; /* a partial final batch */
    o.restart_after = 2;
    CHECK_OK(datamunge_optim_ant_colony_tour(rows, sizes, 6, &o, &r));
    CHECK(is_permutation(r.tour, 6));
    CHECK_NEAR(r.length, 6.0, 1e-12);
    CHECK(r.evaluations == 203);
    CHECK(p == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN || r.restarts == 0);
    datamunge_optim_AntColonyResult_free(&r);
  }
}

static void test_errors(void) {
  const double r0[] = {0, 1, 1}, r1[] = {1, 0, 1}, r2[] = {1, 1, 0}, bad[] = {1, 1, 0}, asym[] = {2, 1, 0};
  const double* rows[] = {r0, r1, r2};
  const size_t sizes[] = {3, 3, 3}, ragged[] = {3, 2, 3};
  datamunge_optim_AntColonyOptions o = datamunge_optim_AntColonyOptions_default();
  datamunge_optim_AntColonyResult r;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid ant colony size, budget or transition controls");
  CHECK(r.tour == NULL);
  o.evaporation = 1;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_optim_AntColonyOptions_default();
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM;
  o.exploitation = 2;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid ACS probability or local decay");
  o = datamunge_optim_AntColonyOptions_default();
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN;
  o.min_trail_ratio = 0;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid MMAS trail ratio");
  o = datamunge_optim_AntColonyOptions_default();
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED;
  o.rank_count = 0;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Rank count must be positive");
  o = datamunge_optim_AntColonyOptions_default();
  o.policy = DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ELITIST;
  o.elite_weight = NAN;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid elitist deposit weight");
  o = datamunge_optim_AntColonyOptions_default();
  o.policy = (datamunge_optim_AntColonyPolicy)9;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Unknown ant colony policy");
  o = datamunge_optim_AntColonyOptions_default();
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, ragged, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distances must be a square matrix");
  rows[0] = bad;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distance diagonal must be zero");
  rows[0] = r0;
  rows[2] = asym;
  CHECK_STATUS(datamunge_optim_ant_colony_tour(rows, sizes, 3, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distances must be positive, symmetric and finite for a tour");
}

static void test_pareto(void) {
  const double r0[] = {0, 1, 1}, r1[] = {1, 0, 1}, r2[] = {1, 1, 0};
  const double* tri[] = {r0, r1, r2};
  const size_t sizes[] = {3, 3, 3};
  const double* const* costs[] = {tri, tri};
  const size_t* all_sizes[] = {sizes, sizes};
  const size_t rows[] = {3, 3}, bad_rows[] = {3, 4};
  datamunge_optim_ParetoAntOptions o = datamunge_optim_ParetoAntOptions_default();
  datamunge_optim_ParetoAntResult r;
  CHECK(o.evaluations == 1000 && o.seed == 42 && o.ants == 16 && o.capacity == 32 && o.evaporation == 0.2);
  o.evaluations = 12;
  CHECK_OK(datamunge_optim_pareto_ant_colony_tour(costs, all_sizes, rows, 2, &o, &r));
  CHECK(r.evaluations == 12 && r.count == 1 && r.cities == 3 && r.m == 2);
  CHECK(r.objectives[0] == 3 && r.objectives[1] == 3 && is_permutation(r.tours, 3));
  datamunge_optim_ParetoAntResult_free(&r);
  CHECK(r.tours == NULL && r.count == 0);

  /* Two conflicting objectives on the hexagon: every archive point is mutually nondominated. */
  {
    double d[6][6], e[6][6];
    const double* hrows[6];
    const double* erows[6];
    size_t hsizes[6];
    hexagon(d, hrows, hsizes);
    for (size_t i = 0; i < 6; ++i) {
      for (size_t j = 0; j < 6; ++j) e[i][j] = i == j ? 0 : 3 - d[i][j];
      erows[i] = e[i];
    }
    {
      const double* const* both[] = {hrows, erows};
      const size_t* both_sizes[] = {hsizes, hsizes};
      const size_t six[] = {6, 6};
      o = datamunge_optim_ParetoAntOptions_default();
      o.evaluations = 300;
      o.capacity = 3;
      CHECK_OK(datamunge_optim_pareto_ant_colony_tour(both, both_sizes, six, 2, &o, &r));
      CHECK(r.evaluations == 300 && r.count >= 1 && r.count <= 3);
      for (size_t i = 0; i < r.count; ++i) {
        CHECK(is_permutation(r.tours + 6 * i, 6));
        for (size_t j = 0; j < r.count; ++j) {
          const double *a = r.objectives + 2 * i, *b = r.objectives + 2 * j;
          CHECK(i == j || !(a[0] <= b[0] && a[1] <= b[1]));
        }
      }
      datamunge_optim_ParetoAntResult_free(&r);
    }
  }

  o = datamunge_optim_ParetoAntOptions_default();
  CHECK_STATUS(datamunge_optim_pareto_ant_colony_tour(costs, all_sizes, rows, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid Pareto ant controls or objective count");
  o.capacity = 0;
  CHECK_STATUS(datamunge_optim_pareto_ant_colony_tour(costs, all_sizes, rows, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o = datamunge_optim_ParetoAntOptions_default();
  CHECK_STATUS(datamunge_optim_pareto_ant_colony_tour(costs, all_sizes, bad_rows, 2, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Pareto tour objective shapes must match");
  CHECK(r.tours == NULL && r.objectives == NULL);
  datamunge_optim_ParetoAntResult_free(NULL);
}

int main(void) {
  test_triangle();
  test_hexagon();
  test_errors();
  test_pareto();
  return check_finish();
}
