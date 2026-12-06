#include <datamunge/nn/chunked_attention.h>
#include <stdlib.h>

#include "../check.h"

/** @brief A dense, small attention reference and its analytic vector-Jacobian product. */
static void reference(datamunge_cmat_f64 q, datamunge_cmat_f64 k, datamunge_cmat_f64 v,
                      datamunge_cmat_f64 dy, datamunge_nn_ChunkedAttentionResult result) {
  const double scale = 1 / sqrt((double)q.cols);
  for (size_t i = 0; i < q.rows; ++i) {
    double weights[4], sum = 0;
    for (size_t j = 0; j < k.rows; ++j) {
      double dot = 0;
      for (size_t d = 0; d < q.cols; ++d)
        dot += datamunge_cmat_f64_get(q, i, d) * datamunge_cmat_f64_get(k, j, d);
      weights[j] = exp(dot * scale);
      sum += weights[j];
    }
    for (size_t d = 0; d < v.cols; ++d)
      for (size_t j = 0; j < k.rows; ++j)
        *datamunge_mat_f64_at(result.output, i, d) += weights[j] / sum * datamunge_cmat_f64_get(v, j, d);
    for (size_t j = 0; j < k.rows; ++j) {
      const double weight = weights[j] / sum;
      double ds = 0;
      for (size_t d = 0; d < v.cols; ++d) {
        const double adjoint = datamunge_cmat_f64_get(dy, i, d);
        ds += adjoint * (datamunge_cmat_f64_get(v, j, d) - *datamunge_mat_f64_at(result.output, i, d));
        *datamunge_mat_f64_at(result.dv, j, d) += weight * adjoint;
      }
      ds *= weight * scale;
      for (size_t d = 0; d < q.cols; ++d) {
        *datamunge_mat_f64_at(result.dq, i, d) += ds * datamunge_cmat_f64_get(k, j, d);
        *datamunge_mat_f64_at(result.dk, j, d) += ds * datamunge_cmat_f64_get(q, i, d);
      }
    }
  }
}

/** @brief Compare all four matrices through the public C API, including signed and zero strides. */
static void check_attention(datamunge_compute_Context* context) {
  const double q_data[] = {1, 2, 3, -2, -1, 1};
  const double k_data[] = {1, -.5, 2, -2, 0, 1, -.4, 1};
  const double v_data[] = {7, 2, -1, 3, 2, 5, 9, 1};
  const double dy_data[] = {.25, -.5, 1};
  const datamunge_cmat_f64 q = {q_data + 4, 3, 2, -2, 1}, k = {k_data, 4, 2, 1, 4};
  const datamunge_cmat_f64 v = datamunge_cmat_f64_of(v_data, 4, 2), dy = {dy_data, 3, 2, 1, 0};
  double output[6] = {0}, dq[6] = {0}, dk[8] = {0}, dv[8] = {0};
  double output_expected[6] = {0}, dq_expected[6] = {0}, dk_expected[8] = {0}, dv_expected[8] = {0};
  const datamunge_nn_ChunkedAttentionResult got = {
      datamunge_mat_f64_of(output, 3, 2), datamunge_mat_f64_of(dq, 3, 2),
      datamunge_mat_f64_of(dk, 4, 2), datamunge_mat_f64_of(dv, 4, 2)};
  const datamunge_nn_ChunkedAttentionResult expected = {
      datamunge_mat_f64_of(output_expected, 3, 2), datamunge_mat_f64_of(dq_expected, 3, 2),
      datamunge_mat_f64_of(dk_expected, 4, 2), datamunge_mat_f64_of(dv_expected, 4, 2)};
  reference(q, k, v, dy, expected);
  CHECK_OK(datamunge_nn_cuda_chunked_attention(context, q, k, v, dy, 2, 3, got));
  for (size_t i = 0; i < 6; ++i) {
    CHECK_NEAR(output[i], output_expected[i], 1e-12);
    CHECK_NEAR(dq[i], dq_expected[i], 1e-12);
  }
  for (size_t i = 0; i < 8; ++i) {
    CHECK_NEAR(dk[i], dk_expected[i], 1e-12);
    CHECK_NEAR(dv[i], dv_expected[i], 1e-12);
  }
  CHECK_STATUS(datamunge_nn_cuda_chunked_attention(context, q, k, v, dy, 0, 3, got), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_nn_ChunkedAttentionResult wrong = got;
  wrong.dk.row_stride = 3;
  CHECK_STATUS(datamunge_nn_cuda_chunked_attention(context, q, k, v, dy, 2, 3, wrong), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cuda_chunked_attention: invalid packed result views");
  datamunge_cmat_f64 invalid_strides = q;
  invalid_strides.row_stride = PTRDIFF_MIN;
  CHECK_STATUS(datamunge_nn_cuda_chunked_attention(context, invalid_strides, k, v, dy, 2, 3, got),
               DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "cuda_chunked_attention: input strides overflow");
  CHECK(datamunge_compute_Context_live_bytes(context) == 0);
}

int main(void) {
  const datamunge_cmat_f64 invalid = {0};
  const datamunge_nn_ChunkedAttentionResult absent = {0};
  CHECK_STATUS(datamunge_nn_cuda_chunked_attention(NULL, invalid, invalid, invalid, invalid, 1, 1, absent),
               DATAMUNGE_INVALID_ARGUMENT);
  uint32_t count = 0;
  const datamunge_status detected = datamunge_compute_device_count(DATAMUNGE_COMPUTE_CUDA, &count);
  if (detected != DATAMUNGE_OK || !count) {
    fprintf(stderr, "CUDA unavailable: %s\n", detected == DATAMUNGE_OK ? "no visible devices" : datamunge_last_error());
    return getenv("DATAMUNGE_REQUIRE_CUDA") || check_failures ? 1 : 77;
  }
  datamunge_compute_Context* context = NULL;
  CHECK_OK(datamunge_compute_Context_create((datamunge_compute_Device){DATAMUNGE_COMPUTE_CUDA, 0}, 1, &context));
  if (context) check_attention(context);
  datamunge_compute_Context_release(context);
  return check_finish();
}
