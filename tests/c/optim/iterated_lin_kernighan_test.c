/* C tests for optim/iterated_lin_kernighan (cities on a circle: the optimum is the polygon). */
#include <datamunge/optim/iterated_lin_kernighan.h>

#include "../check.h"

#include <math.h>
#include <stdlib.h>

#define N 12

int main(void) {
  double                              storage[N][N];
  const double*                       rows[N];
  size_t                              sizes[N], perm[N], i, j;
  const double                        pi = 3.14159265358979323846;
  datamunge_optim_LinKernighanOptions o  = datamunge_optim_LinKernighanOptions_default();
  datamunge_optim_LinKernighanResult  r, r2;
  double                              perimeter = 0.0;
  int                                 seen[N]   = {0}, valid = 1;

  CHECK(o.evaluations == 1000 && o.seed == 42 && o.max_depth == 5 && o.candidate_limit == 8);
  for (i = 0; i < N; ++i) {
    for (j = 0; j < N; ++j) {
      const double a = 2 * pi * (double)i / N, b = 2 * pi * (double)j / N;
      storage[i][j]  = i == j ? 0.0 : hypot(cos(a) - cos(b), sin(a) - sin(b));
    }
    rows[i]  = storage[i];
    sizes[i] = N;
  }
  for (i = 0; i < N; ++i) perimeter += storage[i][(i + 1) % N];

  CHECK_OK(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, NULL, 0, &o, &r));
  CHECK(r.size == N);
  for (i = 0; i < r.size; ++i) {
    if (r.tour[i] >= N || seen[r.tour[i]]) valid = 0;
    else seen[r.tour[i]] = 1;
  }
  CHECK(valid);
  CHECK_NEAR(r.length, perimeter, 1e-9);
  CHECK(r.evaluations >= 1 && r.evaluations <= o.evaluations);
  CHECK(r.deepest_improvement <= o.max_depth);

  /* Deterministic for a seed. */
  CHECK_OK(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, NULL, 0, &o, &r2));
  CHECK(r2.length == r.length && r2.evaluations == r.evaluations && r2.kicks == r.kicks);
  datamunge_optim_LinKernighanResult_free(&r2);

  /* A budget of one scores only the start tour. */
  for (i = 0; i < N; ++i) perm[i] = (i * 5) % N;
  o.evaluations = 1;
  CHECK_OK(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, perm, N, &o, &r2));
  CHECK(r2.evaluations == 1 && r2.kicks == 0 && r2.tour[1] == 5);
  datamunge_optim_LinKernighanResult_free(&r2);
  CHECK(r2.tour == NULL);

  o.evaluations = 0;
  CHECK_STATUS(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, NULL, 0, &o, &r2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid iterated Lin\xE2\x80\x93Kernighan dimensions or controls");
  o = datamunge_optim_LinKernighanOptions_default();
  CHECK_STATUS(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, perm, N - 1, &o, &r2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wrong initial tour length");
  perm[0] = perm[1];
  CHECK_STATUS(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, perm, N, &o, &r2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Initial tour must be a permutation");
  sizes[3] = 2;
  CHECK_STATUS(datamunge_optim_iterated_lin_kernighan(rows, sizes, N, NULL, 0, &o, &r2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Distances must be a square matrix");
  CHECK(r2.tour == NULL);
  datamunge_optim_LinKernighanResult_free(&r);
  datamunge_optim_LinKernighanResult_free(NULL);
  return check_finish();
}
