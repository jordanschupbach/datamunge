/* C tests for datamunge/algorithms/cannon.h. */
#include "../check.h"

#include <datamunge/algorithms/cannon.h>
#include <datamunge/base/alloc.h>

int main(void) {
  datamunge_algorithms_CannonWork w;
  CHECK_OK(datamunge_algorithms_cannon_work(4, 2, &w));
  CHECK(w.block_updates == 8 && w.multiply_adds == 64 && w.skew_copies == 32 && w.shift_copies == 64);
  CHECK_OK(datamunge_algorithms_cannon_work(0, 0, &w));
  CHECK(w.block_updates == 0);
  CHECK_STATUS(datamunge_algorithms_cannon_work(4, 3, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cannon: invalid matrix/mesh dimensions");

  /* 4x4 product against the naive triple loop. */
  double A[16], B[16], C[16];
  for (int i = 0; i < 16; ++i) {
    A[i] = i - 3.5;
    B[i] = (i * 7) % 5 - 1.25;
  }
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) s += A[i * 4 + k] * B[k * 4 + j];
      C[i * 4 + j] = s;
    }
  for (int q = 1; q <= 4; q *= 2) {
    double* out = NULL;
    CHECK_OK(datamunge_algorithms_cannon_block_matmul(A, 16, B, 16, 4, q, 0, &out));
    for (int i = 0; i < 16; ++i) CHECK_NEAR(out[i], C[i], 1e-12);
    datamunge_free(out);
  }
  double* out = NULL;
  CHECK_STATUS(datamunge_algorithms_cannon_block_matmul(A, 15, B, 16, 4, 2, 0, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cannon: input length mismatch");
  CHECK_STATUS(datamunge_algorithms_cannon_block_matmul(A, 16, B, 16, 4, 2, 7, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Cannon: block-update budget exceeded");
  CHECK_OK(datamunge_algorithms_cannon_block_matmul(NULL, 0, NULL, 0, 0, 0, 0, &out));
  CHECK(out == NULL);

  datamunge_algorithms_CannonTrace t;
  CHECK_OK(datamunge_algorithms_cannon_matmul_trace(A, 16, B, 16, 4, 2, 0, &t));
  CHECK(t.dimension == 4 && t.mesh_dimension == 2 && t.block_dimension == 2 && t.round_count == 2 && t.cell_count == 4);
  /* Initial skew: cell (0,1) holds A block (0,1), cell (1,1) holds A block (1,0) = 2. */
  CHECK(t.rounds[0].a_sources[1] == 1 && t.rounds[0].a_sources[3] == 2 && t.rounds[0].b_sources[3] == 1);
  for (int i = 0; i < 16; ++i) CHECK(t.rounds[1].partial[i] == t.output[i]);
  CHECK(t.final_a_sources[0] == t.rounds[0].a_sources[0]);
  CHECK(t.work.block_updates == 8 && t.work.multiply_adds == 64);
  datamunge_algorithms_CannonTrace_free(&t);
  CHECK(t.output == NULL);
  return check_finish();
}
