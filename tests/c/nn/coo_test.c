/** @file coo_test.c
 *  @brief Direct rectangular COO multiplication with a scalar-feature backend. */

#include <datamunge/nn/coo.h>
#include <string.h>

#include "../check.h"

typedef struct fixture {
  int64_t  coordinates[3][2];
  double   weights[3], features[3], gather[3], result[3];
  int64_t  source, receiver, output_rows;
  unsigned calls;
} fixture;

static datamunge_status apply(void* user, datamunge_nn_CooOp op, int64_t first, int64_t second) {
  fixture* f = user;
  ++f->calls;
  switch (op) {
    case DATAMUNGE_NN_COO_SELECT_SOURCE:
      f->source = first;
      break;
    case DATAMUNGE_NN_COO_SELECT_RECEIVER:
      f->receiver = first;
      break;
    case DATAMUNGE_NN_COO_GATHER:
      for (size_t i = 0; i < 3; ++i)
        f->gather[i] = f->features[f->coordinates[i][f->source]];
      break;
    case DATAMUNGE_NN_COO_EXPAND_WEIGHTS:
      break;
    case DATAMUNGE_NN_COO_SCALE_MESSAGES:
      for (size_t i = 0; i < 3; ++i)
        f->gather[i] *= f->weights[i];
      break;
    case DATAMUNGE_NN_COO_ZEROS:
      CHECK(second == 1);
      f->output_rows = first;
      memset(f->result, 0, sizeof f->result);
      break;
    case DATAMUNGE_NN_COO_ACCUMULATE:
      for (size_t i = 0; i < 3; ++i)
        f->result[f->coordinates[i][f->receiver]] += f->gather[i];
      break;
    default:
      return DATAMUNGE_INVALID_ARGUMENT;
  }
  return DATAMUNGE_OK;
}

int main(void) {
  fixture f = {
      .coordinates = {{2, 1}, {0, 0}, {2, 1}}, .weights = {2, -1, 3}, .features = {2, 4, 7}};
  const int64_t indices[] = {3, 2}, weights[] = {3}, dense[] = {2, 1}, transposed[] = {3, 1};
  const datamunge_nn_CooBackend backend = {&f, apply};
  datamunge_nn_CooProblem       p       = {
                  .coordinates         = f.coordinates,
                  .coordinate_layout   = {indices, NULL, 2, 0, sizeof f.coordinates, DATAMUNGE_NN_INT64},
                  .coordinates_defined = true,
                  .coordinates_cpu     = true,
                  .weights             = {{weights, 1}, DATAMUNGE_NN_FLOAT64},
                  .features            = {{dense, 2}, DATAMUNGE_NN_FLOAT64},
                  .rows                = 3,
                  .columns             = 2,
  };
  CHECK_OK(datamunge_nn_coo_matmul(&p, &backend));
  CHECK(f.output_rows == 3 && f.result[0] == -2 && f.result[1] == 0 && f.result[2] == 20);
  p.transpose           = true;
  p.features.shape.dims = transposed;
  CHECK_OK(datamunge_nn_coo_matmul(&p, &backend));
  CHECK(f.output_rows == 2 && f.result[0] == -2 && f.result[1] == 35);

  const unsigned calls = f.calls;
  f.coordinates[0][1]  = -1;
  CHECK(datamunge_nn_coo_matmul(&p, &backend) == DATAMUNGE_OUT_OF_RANGE);
  CHECK(f.calls == calls);
  f.coordinates[0][1] = INT64_MAX;
  CHECK(datamunge_nn_coo_matmul(&p, &backend) == DATAMUNGE_OUT_OF_RANGE);
  CHECK(f.calls == calls);
  f.coordinates[0][1] = 1;

  const int64_t stride[]              = {2, -1};
  const int32_t physically_reversed[] = {1, 2, 0, 0, 1, 2};
  p.coordinates                       = physically_reversed;
  p.coordinate_layout                 = (datamunge_nn_TensorLayout){
      indices, stride, 2, 1, sizeof physically_reversed, DATAMUNGE_NN_INT32};
  CHECK_OK(datamunge_nn_coo_matmul(&p, &backend));
  CHECK(f.result[0] == -2 && f.result[1] == 35);
  p.coordinate_layout.offset = 0;
  CHECK(datamunge_nn_coo_matmul(&p, &backend) == DATAMUNGE_OUT_OF_RANGE);
  return check_finish();
}
