/* C tests for datamunge/algorithms/gram_schmidt.h */
#include "../check.h"
#include <datamunge/algorithms/gram_schmidt.h>

int main(void) {
  const double r0[] = {3.0, 4.0}, r1[] = {6.0, 8.0}, r2[] = {1.0, 0.0}, bad[] = {NAN, 0.0};
  const double* rows[] = {r0, r1, r2};
  const size_t sizes[] = {2, 2, 2};
  const size_t ragged[] = {2, 1, 2};
  datamunge_algorithms_GramSchmidtOptions o = {1e-12, 1, 0, 0};
  datamunge_algorithms_GramSchmidtRun r;
  datamunge_algorithms_GramSchmidtTrace t;
  CHECK_OK(datamunge_algorithms_gram_schmidt_run(rows, sizes, 3, o, &r));
  CHECK(r.basis_rows == 2 && r.input_rows[0] == 0 && r.input_rows[1] == 2);
  CHECK_NEAR(r.basis[0], 0.6, 1e-15);
  CHECK_NEAR(r.basis[1], 0.8, 1e-15);
  CHECK_NEAR(r.basis[0] * r.basis[2] + r.basis[1] * r.basis[3], 0.0, 1e-15);
  CHECK_NEAR(r.basis[2] * r.basis[2] + r.basis[3] * r.basis[3], 1.0, 1e-15);
  CHECK(r.work.rows == 3 && r.work.dimension == 2 && r.work.projections == 2 && r.work.dot_products == 5);
  CHECK(r.work.divisions == 4);
  datamunge_algorithms_GramSchmidtRun_free(&r);

  o.passes = 2;
  CHECK_OK(datamunge_algorithms_gram_schmidt_trace(rows, sizes, 3, o, &t));
  CHECK(t.projection_count == 4 && t.row_count == 3 && !t.rows[1].accepted && t.rows[1].accepted_rows == 1);
  CHECK(t.projection_values[0] == 6.0 && t.projections[0].pass == 0 && t.projections[1].pass == 1);
  CHECK(t.captured_entries == 4 * 5 + 3 * 3);
  datamunge_algorithms_GramSchmidtTrace_free(&t);

  o.max_trace_entries = 10;
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_trace(rows, sizes, 3, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gram-Schmidt floating-state quota");
  o.max_trace_entries = 0;
  o.max_input_entries = 8;
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_run(rows, sizes, 3, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gram-Schmidt complete input quota");
  o.max_input_entries = 0;
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_run(rows, ragged, 3, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gram-Schmidt needs equal row widths");
  rows[1] = bad;
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_run(rows, sizes, 3, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gram-Schmidt needs finite inputs");
  o.passes = 3;
  CHECK_STATUS(datamunge_algorithms_gram_schmidt_run(rows, sizes, 0, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gram-Schmidt tolerance/passes invalid");
  {
    const double big[] = {1e200, 1e200};
    const double* brow[] = {big};
    o.passes = 1;
    CHECK_STATUS(datamunge_algorithms_gram_schmidt_run(brow, sizes, 1, o, &r), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "Gram-Schmidt dot became nonfinite");
  }
  CHECK_OK(datamunge_algorithms_gram_schmidt_run(rows, sizes, 0, o, &r));
  CHECK(r.basis_rows == 0 && r.work.dimension == 0);
  datamunge_algorithms_GramSchmidtRun_free(&r);
  return check_finish();
}
