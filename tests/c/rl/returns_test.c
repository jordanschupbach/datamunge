/** @file returns_test.c
 *  @brief Verify source-order returns, ordered validation and ragged rollout flattening. */
#include <datamunge/rl/returns.h>
#include <math.h>
#include <string.h>

#include "../check.h"

typedef struct Rollout {
  datamunge_rl_RolloutBatch batches[3];
  int32_t                   output[3];
  size_t                    reads;
  size_t                    writes;
} Rollout;

static datamunge_rl_RolloutBatch read_batch(void* user, size_t environment) {
  Rollout* rollout = user;
  ++rollout->reads;
  return rollout->batches[environment];
}

static datamunge_status append_batch(void* user, datamunge_rl_RolloutBatch batch, size_t offset) {
  Rollout* rollout = user;
  if (offset > 3 || batch.size > 3 - offset)
    return DATAMUNGE_DOMAIN_ERROR;
  memcpy(rollout->output + offset, batch.data, batch.size * sizeof *rollout->output);
  ++rollout->writes;
  return DATAMUNGE_OK;
}

/** @brief Record an offset without touching the caller's possibly synthetic step storage. */
static datamunge_status record_offset(void* user, datamunge_rl_RolloutBatch batch, size_t offset) {
  (void)batch;
  if (offset)
    return DATAMUNGE_DOMAIN_ERROR;
  ++((Rollout*)user)->writes;
  return DATAMUNGE_OK;
}

int main(void) {
  const float              rewards[] = {4, 3, 2, 1}, done[] = {0, 1, 0, 0}, values[] = {1, 2, 3, 4};
  const datamunge_cvec_f32 r         = {rewards + 3, 4, -1};
  const datamunge_cvec_f32 d         = datamunge_cvec_f32_of(done, 4);
  const datamunge_cvec_f32 v         = datamunge_cvec_f32_of(values, 4);
  const datamunge_cvec_f32 empty     = datamunge_cvec_f32_of(NULL, 0);
  float                    result[8] = {9, 9, 9, 9, 9, 9, 9, 9};
  const datamunge_vec_f32  target    = {result, 4, 2};
  const datamunge_vec_f32  advantage = {result + 1, 4, 2};
  CHECK_OK(datamunge_rl_discounted_returns(r, d, .5f, 2, target));
  CHECK(result[0] == 2 && result[2] == 2 && result[4] == 5.5f && result[6] == 5);
  CHECK(result[1] == 9 && result[3] == 9 && result[5] == 9 && result[7] == 9);
  CHECK_OK(datamunge_rl_discounted_returns(empty, empty, 1, -1, datamunge_vec_f32_of(NULL, 0)));

  CHECK_OK(datamunge_rl_gae(r, v, d, 2, .5f, .5f, advantage, target));
  CHECK(result[1] == 1 && result[3] == 0 && result[5] == 2.25f && result[7] == 1);
  CHECK(result[0] == 2 && result[2] == 2 && result[4] == 5.25f && result[6] == 5);
  float saved[8];
  memcpy(saved, result, sizeof saved);
  CHECK_STATUS(
      datamunge_rl_gae(r, v, d, 0, .5f, NAN, advantage, target), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "aligned finite GAE values and distinct output vectors required");
  CHECK_STATUS(datamunge_rl_gae(r, v, d, 0, .5f, 1, target, target), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_rl_discounted_returns(r, d, .5f, INFINITY, target), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite bootstrap required");
  const float              nan       = NAN;
  const datamunge_cvec_f32 nonfinite = {&nan, 4, 0};
  CHECK_STATUS(
      datamunge_rl_gae(r, nonfinite, d, 0, .5f, 1, advantage, target), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite GAE values required");
  CHECK_STATUS(
      datamunge_rl_gae(nonfinite, v, d, 0, .5f, NAN, advantage, target),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "finite rewards and binary terminal flags required");
  CHECK(memcmp(saved, result, sizeof saved) == 0);
  CHECK_STATUS(datamunge_rl_returns_trajectory(r, empty, 1), DATAMUNGE_INVALID_ARGUMENT);

  const int32_t first[] = {-1, 5}, last[] = {21};
  Rollout       rollout = {.batches = {{first, 2}, {NULL, 0}, {last, 1}}};
  CHECK_OK(datamunge_rl_rollout_flatten(3, read_batch, append_batch, &rollout));
  CHECK(rollout.reads == 3 && rollout.writes == 2);
  CHECK(rollout.output[0] == -1 && rollout.output[1] == 5 && rollout.output[2] == 21);
  rollout.batches[1] = (datamunge_rl_RolloutBatch){NULL, 1};
  CHECK_STATUS(
      datamunge_rl_rollout_flatten(3, read_batch, append_batch, &rollout),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(rollout.reads == 5 && rollout.writes == 3);
  rollout.batches[1] = (datamunge_rl_RolloutBatch){last, SIZE_MAX};
  CHECK_STATUS(
      datamunge_rl_rollout_flatten(3, read_batch, record_offset, &rollout), DATAMUNGE_LENGTH_ERROR);
  CHECK(rollout.reads == 7 && rollout.writes == 4);
  return check_finish();
}
