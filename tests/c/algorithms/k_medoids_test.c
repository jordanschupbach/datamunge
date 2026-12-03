/* C tests for datamunge/algorithms/k_medoids.h */
#include "../check.h"
#include <datamunge/algorithms/k_medoids.h>

int main(void) {
  /* two tight clusters on a line: {0, 1, 2} and {100, 101, 102} */
  const double p[6][1] = {{0}, {1}, {2}, {100}, {101}, {102}};
  const double* rows[6] = {p[0], p[1], p[2], p[3], p[4], p[5]};
  const size_t sizes[6] = {1, 1, 1, 1, 1, 1};
  const size_t ragged[6] = {1, 1, 2, 1, 1, 1};
  const double nanv[1] = {NAN};
  datamunge_algorithms_KMedoidsResult r;
  datamunge_algorithms_KMedoidsTrace t;
  uint64_t seed;
  for (seed = 0; seed < 8; ++seed) {
    size_t a, b;
    CHECK_OK(datamunge_algorithms_k_medoids(rows, sizes, 6, 2, 100, seed, &r));
    a = r.medoids[0] < r.medoids[1] ? r.medoids[0] : r.medoids[1];
    b = r.medoids[0] < r.medoids[1] ? r.medoids[1] : r.medoids[0];
    CHECK(a == 1 && b == 4);
    CHECK(r.total_cost == 4.0 && r.k == 2 && r.n == 6);
    CHECK(r.assignment[0] == r.assignment[2] && r.assignment[3] != r.assignment[0]);
    datamunge_algorithms_KMedoidsResult_free(&r);
  }
  CHECK_OK(datamunge_algorithms_k_medoids_trace(rows, sizes, 6, 2, 100, 3, 0, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_K_MEDOIDS_NO_IMPROVEMENT);
  CHECK(t.state_count == t.result.iterations + 1 && t.state_costs[t.state_count - 1] == 4.0);
  CHECK(t.work.distance_pairs == 15 && t.work.candidates == t.candidate_count);
  CHECK(t.captured_entries == 6 + t.state_count + t.candidate_count);
  datamunge_algorithms_KMedoidsTrace_free(&t);
  CHECK_OK(datamunge_algorithms_k_medoids_trace(rows, sizes, 6, 2, 0, 3, 0, 0, &t));
  CHECK(t.stop == DATAMUNGE_ALGORITHMS_K_MEDOIDS_ITERATION_LIMIT && t.state_count == 1 && t.candidate_count == 0);
  datamunge_algorithms_KMedoidsTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_k_medoids(rows, sizes, 6, 0, 10, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "medoids k");
  CHECK_STATUS(datamunge_algorithms_k_medoids(rows, ragged, 6, 2, 10, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "medoids ragged");
  rows[2] = nanv;
  CHECK_STATUS(datamunge_algorithms_k_medoids(rows, sizes, 6, 2, 10, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "medoids nonfinite");
  rows[2] = p[2];
  CHECK_STATUS(datamunge_algorithms_k_medoids_trace(rows, sizes, 6, 2, 10, 0, 0, 35, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "medoids matrix quota");
  CHECK_STATUS(datamunge_algorithms_k_medoids_trace(rows, sizes, 6, 2, 10, 0, 7, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "medoids trace quota");
  {
    const double big[2][1] = {{-1.5e308}, {1.5e308}};
    const double* brows[2] = {big[0], big[1]};
    CHECK_STATUS(datamunge_algorithms_k_medoids(brows, sizes, 2, 1, 10, 0, &r), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "medoids distance");
  }
  return check_finish();
}
