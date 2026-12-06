/** @file trajectory_beam_test.c
 *  @brief Verify native ranking, callback order and rollback on failed predictions. */
#include <datamunge/rl/trajectory_beam.h>
#include <stdbool.h>

#include "../check.h"

typedef struct Stream {
  float  logits[40];
  size_t calls, fail_at;
  bool   tie, invalid, strided;
} Stream;

static datamunge_status
predict(void* user, const int32_t* prefix, size_t count, datamunge_cvec_f32* out) {
  Stream* stream = user;
  if (++stream->calls == stream->fail_at)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "predictor failed");
  const ptrdiff_t stride     = stream->strided ? 2 : 1;
  stream->logits[4 * stride] = !stream->tie && count % 3 == 2 && prefix[count - 1] == 1 ? 1 : 0;
  *out = (datamunge_cvec_f32){stream->logits, stream->invalid ? 2 : 20, stride};
  return DATAMUNGE_OK;
}

int main(void) {
  const int32_t            history[] = {0}, actions[] = {2, 1}, states[] = {0};
  const double             rewards[] = {0, 1};
  const datamunge_cvec_i32 h         = datamunge_cvec_i32_of(history, 1);
  const datamunge_cvec_i32 a         = datamunge_cvec_i32_of(actions, 2);
  const datamunge_cvec_i32 s         = datamunge_cvec_i32_of(states, 1);
  const datamunge_cvec_f64 r         = datamunge_cvec_f64_of(rewards, 2);
  Stream                   stream    = {0};
  int32_t*                 result    = NULL;
  CHECK_OK(datamunge_rl_trajectory_beam_plan(h, a, s, r, 3, predict, &stream, 2, 2, .95, &result));
  CHECK(stream.calls == 18);
  CHECK(result[0] == 1 && result[1] == 4 && result[2] == 0);
  CHECK(result[3] == 1 && result[4] == 4 && result[5] == 0);
  datamunge_free(result);

  stream = (Stream){.tie = true, .strided = true};
  CHECK_OK(datamunge_rl_trajectory_beam_plan(h, a, s, r, 3, predict, &stream, 1, 1, 0, &result));
  CHECK(stream.calls == 6 && result[0] == 2 && result[1] == 3 && result[2] == 0);
  datamunge_free(result);

  stream = (Stream){.tie = true};
  CHECK_OK(datamunge_rl_trajectory_beam_plan(h, a, s, r, 3, predict, &stream, 5, 20, 1, &result));
  CHECK(stream.calls == 186);
  for (size_t i = 0; i < 15; i += 3)
    CHECK(result[i] == 2 && result[i + 1] == 3 && result[i + 2] == 0);
  datamunge_free(result);

  const int32_t long_history[35] = {0};
  const double  more_rewards[17] = {0};
  stream                         = (Stream){.tie = true};
  CHECK_OK(datamunge_rl_trajectory_beam_plan(
      datamunge_cvec_i32_of(long_history, 35),
      a,
      s,
      datamunge_cvec_f64_of(more_rewards, 17),
      3,
      predict,
      &stream,
      1,
      2,
      1,
      &result));
  CHECK(stream.calls == 6 && result[0] == 2 && result[1] == 3 && result[2] == 0);
  datamunge_free(result);

  result = NULL;
  stream = (Stream){.fail_at = 5};
  CHECK_STATUS(
      datamunge_rl_trajectory_beam_plan(h, a, s, r, 3, predict, &stream, 2, 2, .95, &result),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "predictor failed");
  CHECK(!result && stream.calls == 5);
  stream = (Stream){.invalid = true};
  CHECK_STATUS(
      datamunge_rl_trajectory_beam_plan(h, a, s, r, 3, predict, &stream, 1, 1, 0, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trajectory_beam_plan: invalid candidate logit");
  CHECK(!result && stream.calls == 1);
  return check_finish();
}
