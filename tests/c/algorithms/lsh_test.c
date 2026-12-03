/* C tests for datamunge/algorithms/lsh.h. */
#include "../check.h"

#include <datamunge/algorithms/lsh.h>
#include <math.h>
#include <stdint.h>

int main(void) {
  const double data[8] = {1, 0, 0, 1, -1, 0, 0.9, 0.1};
  datamunge_algorithms_CosineLSH idx;
  CHECK_OK(datamunge_algorithms_CosineLSH_create(data, 4, 2, 3, 4, 7, &idx));
  CHECK(idx.rows == 4 && idx.dim == 2 && idx.tables == 3 && idx.bits == 4);

  /* A query equal to a stored row collides with it in every table. */
  datamunge_algorithms_LSHQueryAnalysis a;
  CHECK_OK(datamunge_algorithms_CosineLSH_query_analysis(&idx, data + 2, 2, &a));
  CHECK(a.best == 1 && fabs(a.similarity - 1) < 1e-15 && a.projections == 12 && a.seen_entries == 4);
  CHECK(a.examined >= 1 && a.bucket_visits >= 3);

  datamunge_algorithms_LSHQueryTrace t;
  CHECK_OK(datamunge_algorithms_CosineLSH_query_trace(&idx, data + 2, 2, 0, &t));
  CHECK(t.query_size == 2 && t.projection_count == 12 && t.bucket_count == 3 && t.analysis.best == 1);
  CHECK(t.candidate_count == t.analysis.bucket_visits);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_LSHQueryTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_CosineLSH_query_trace(&idx, data + 2, 2, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LSH: capture quota");

  uint64_t sig = 0, again = 0;
  CHECK_OK(datamunge_algorithms_CosineLSH_signature(&idx, data, 2, 2, &sig));
  CHECK_OK(datamunge_algorithms_lsh_signature(idx.planes + 2 * 4 * 2, 4, 2, data, &again));
  CHECK(sig == again && sig < 16);
  CHECK_STATUS(datamunge_algorithms_CosineLSH_signature(&idx, data, 2, 3, &sig), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STATUS(datamunge_algorithms_CosineLSH_query_analysis(&idx, data, 1, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LSH: dimension mismatch");
  datamunge_algorithms_CosineLSH_free(&idx);

  /* Saved planes: one table, x >= 0 and y >= 0 bits. */
  const double planes[4] = {1, 0, 0, 1};
  CHECK_OK(datamunge_algorithms_CosineLSH_create_from_planes(data, 4, 2, planes, 2, &idx));
  CHECK_OK(datamunge_algorithms_CosineLSH_signature(&idx, data + 4, 2, 0, &sig));
  CHECK(sig == 2); /* (-1, 0): x bit clear, y dot 0 counts as nonnegative */
  datamunge_algorithms_CosineLSH_free(&idx);
  const double bad[4] = {1, NAN, 0, 1};
  CHECK_STATUS(datamunge_algorithms_CosineLSH_create_from_planes(data, 4, 2, bad, 2, &idx), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LSH: invalid saved plane");
  CHECK_STATUS(datamunge_algorithms_CosineLSH_create(data, 4, 2, 1, 65, 0, &idx), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(idx.data == NULL);

  double c = 0;
  const double huge[2] = {1e308, 1e308}, other[2] = {1e308, 0};
  CHECK_OK(datamunge_algorithms_lsh_cosine(huge, 2, other, 2, &c));
  CHECK(fabs(c - sqrt(0.5)) < 1e-15);
  const double zero[2] = {0, 0};
  CHECK_OK(datamunge_algorithms_lsh_cosine(zero, 2, other, 2, &c));
  CHECK(c == 0);
  CHECK_OK(datamunge_algorithms_lsh_collision_probability(0, &c));
  CHECK(c == 1);
  CHECK_STATUS(datamunge_algorithms_lsh_collision_probability(4, &c), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
