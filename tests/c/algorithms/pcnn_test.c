/** @file pcnn_test.c
 *  @brief C tests for the pulse-coupled neural network (pcnn.h). */
#include <datamunge/algorithms/pcnn.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_PCNNParameters p = {1, 0.2, 0.8, 20.0, 1.0};
  const double r0[] = {0.9};
  const double* rows[] = {r0};
  const size_t w1[] = {1};
  datamunge_algorithms_PCNNTrace t;
  /* 0.9 > 1.0 * 0.8, so the single pixel fires at iteration 1; threshold becomes 20.8. */
  CHECK_OK(datamunge_algorithms_pcnn_trace(rows, w1, 1, &p, (datamunge_algorithms_PCNNOptions){0, 0}, &t));
  CHECK(t.rows == 1 && t.cols == 1 && t.iterations == 1 && t.cell_count == 1);
  CHECK(t.pulses[0] == 1 && t.time_signature[0] == 1 && t.first_fire[0] == 1);
  CHECK(t.cells[0].decayed == 0.8 && t.cells[0].after == 20.8 && t.cells[0].linking == 0.0);
  datamunge_algorithms_PCNNTrace_free(&t);

  /* 2x2 uniform: iteration 1 all fire; iteration 2 thresholds 20.8*0.8 = 16.64 exceed activity. */
  const double a[] = {1.0, 1.0}, b[] = {1.0, 1.0};
  const double* rows2[] = {a, b};
  const size_t w2[] = {2, 2};
  p.iterations = 2;
  CHECK_OK(datamunge_algorithms_pcnn_run(rows2, w2, 2, &p, &t));
  CHECK(t.iterations == 2 && t.time_signature[0] == 4 && t.time_signature[1] == 0);
  CHECK(t.pulses[4] == 0 && t.first_fire[3] == 1 && t.cells == NULL);
  datamunge_algorithms_PCNNTrace_free(&t);

  /* Iteration 2 linking for a 2x2 that all fired: three neighbours. */
  CHECK_OK(datamunge_algorithms_pcnn_trace(rows2, w2, 2, &p, (datamunge_algorithms_PCNNOptions){0, 0}, &t));
  CHECK(t.cell_count == 8 && t.cells[4].linking == 3.0 && t.cells[4].iteration == 2);
  CHECK_NEAR(t.cells[4].activity, 1.6, 1e-15);
  datamunge_algorithms_PCNNTrace_free(&t);

  /* Errors. */
  const size_t ragged[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_pcnn_run(rows2, ragged, 2, &p, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCNN rectangular image required");
  const double neg[] = {-1.0};
  const double* rown[] = {neg};
  CHECK_STATUS(datamunge_algorithms_pcnn_run(rown, w1, 1, &p, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCNN finite nonnegative input required");
  p.threshold_decay = 1.5;
  CHECK_STATUS(datamunge_algorithms_pcnn_run(rows, w1, 1, &p, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PCNN parameters");
  p.threshold_decay = 0.5;
  p.beta = 1.0;
  p.iterations = 3;
  /* 1e308 fires at iteration 1; at iteration 2 the fired neighbour doubles the activity to inf. */
  const double huge[] = {1e308, 1e308};
  const double* rowh[] = {huge};
  const size_t wh[] = {2};
  CHECK_STATUS(datamunge_algorithms_pcnn_run(rowh, wh, 1, &p, &t), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "PCNN activity/threshold overflow");
  CHECK(t.pulses == NULL);
  p.threshold_gain = 1.0;
  CHECK_STATUS(datamunge_algorithms_pcnn_trace(rows2, w2, 2, &p, (datamunge_algorithms_PCNNOptions){0, 11}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PCNN trace policy");
  CHECK_STATUS(datamunge_algorithms_pcnn_trace(rows2, w2, 2, &p, (datamunge_algorithms_PCNNOptions){18, 0}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PCNN output policy");
  CHECK_OK(datamunge_algorithms_pcnn_trace(rows2, w2, 2, &p, (datamunge_algorithms_PCNNOptions){19, 12}, &t));
  datamunge_algorithms_PCNNTrace_free(&t);
  CHECK_OK(datamunge_algorithms_pcnn_run(NULL, NULL, 0, &p, &t));
  CHECK(t.rows == 0 && t.pulses == NULL);
  datamunge_algorithms_PCNNTrace_free(NULL);
  return check_finish();
}
