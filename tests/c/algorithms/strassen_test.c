/* C tests for datamunge/algorithms/strassen.h */
#include <datamunge/algorithms/strassen.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const double a[4] = {1, 2, 3, 4}, b[4] = {5, 6, 7, 8};
  datamunge_algorithms_StrassenOptions o = datamunge_algorithms_StrassenOptions_default();
  datamunge_algorithms_StrassenRun r;
  CHECK(o.leaf_size == 64 && o.max_records == 100000);
  o.leaf_size = 1; /* one level of recursion: seven 1x1 products */
  CHECK_OK(datamunge_algorithms_strassen_trace(a, 2, 2, b, 2, 2, &o, &r));
  CHECK(r.rows == 2 && r.cols == 2 && r.padded_order == 2);
  CHECK(r.product[0] == 19 && r.product[1] == 22 && r.product[2] == 43 && r.product[3] == 50);
  CHECK(r.scalar_products == 7 && r.recursive_calls == 8 && r.leaf_calls == 7 && r.block_additions == 18);
  CHECK(r.step_count == 8);
  CHECK_STR(r.steps[0].path, "root/1");
  CHECK_STR(r.steps[7].path, "root");
  CHECK(r.steps[7].order == 2 && r.steps[7].result[3] == 50 && r.steps[7].block_additions == 18);
  datamunge_algorithms_StrassenRun_free(&r);
  datamunge_algorithms_StrassenRun_free(NULL);

  CHECK_OK(datamunge_algorithms_strassen_run(a, 2, 2, b, 2, 2, NULL, &r));
  CHECK(r.scalar_products == 8 && r.leaf_calls == 1 && r.steps == NULL && r.product[2] == 43);
  datamunge_algorithms_StrassenRun_free(&r);

  /* 1x3 times 3x1 pads to 4x4 */
  const double row[3] = {1, 2, 3}, col[3] = {4, 5, 6};
  CHECK_OK(datamunge_algorithms_strassen_run(row, 1, 3, col, 3, 1, &o, &r));
  CHECK(r.rows == 1 && r.cols == 1 && r.product[0] == 32 && r.padded_order == 4);
  datamunge_algorithms_StrassenRun_free(&r);
  CHECK_OK(datamunge_algorithms_strassen_schoolbook_run(row, 1, 3, col, 3, 1, NULL, &r));
  CHECK(r.product[0] == 32 && r.scalar_products == 3 && r.padded_order == 0);
  datamunge_algorithms_StrassenRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_strassen_run(a, 2, 2, row, 1, 3, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Strassen dimensions/crossover");
  CHECK_STATUS(datamunge_algorithms_strassen_schoolbook_run(a, 2, 2, row, 1, 3, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "schoolbook dimensions");
  const double bad[4] = {1, NAN, 3, 4};
  CHECK_STATUS(datamunge_algorithms_strassen_run(bad, 2, 2, b, 2, 2, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Strassen finite operands required");
  const double huge[4] = {1e300, 1e300, 1e300, 1e300};
  CHECK_STATUS(datamunge_algorithms_strassen_run(huge, 2, 2, huge, 2, 2, NULL, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Strassen arithmetic overflow");
  o.max_block_additions = 5;
  CHECK_STATUS(datamunge_algorithms_strassen_run(a, 2, 2, b, 2, 2, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Strassen block work");
  o = datamunge_algorithms_StrassenOptions_default();
  o.max_padded_cells = 3;
  CHECK_STATUS(datamunge_algorithms_strassen_run(a, 2, 2, b, 2, 2, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Strassen square budget");

  /* empty inner dimension: 2 x 0 times 0 x 3 is a 2 x 3 zero matrix */
  CHECK_OK(datamunge_algorithms_strassen_run(NULL, 2, 0, NULL, 0, 3, NULL, &r));
  CHECK(r.rows == 2 && r.cols == 3 && r.product[5] == 0 && r.padded_order == 0);
  datamunge_algorithms_StrassenRun_free(&r);

  double* ex = NULL;
  CHECK_OK(datamunge_algorithms_strassen_example_matrices(&ex));
  {
    size_t i, ok = 1;
    for (i = 0; i < 20000; ++i) ok &= ex[i] >= -1 && ex[i] < 1;
    CHECK(ok);
  }
  datamunge_free(ex);
  return check_finish();
}
