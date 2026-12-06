/** @file off_policy_test.c
 *  @brief Check native Retrace and V-trace terminal and importance computations. */
#include <datamunge/rl/off_policy.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const float              rewards[] = {1, 2}, done[] = {0, 1}, value[] = {0, 0, 0};
  const float              behavior[]    = {.5, .5, .5, .5};
  const float              probability[] = {.5, .5, .25, .75, .5, .5}, q[6] = {0};
  const int32_t            actions[] = {0, 0}, bad_actions[] = {0, 3};
  const datamunge_cvec_f32 r         = datamunge_cvec_f32_of(rewards, 2);
  const datamunge_cvec_f32 d         = datamunge_cvec_f32_of(done, 2);
  const datamunge_cvec_f32 v         = datamunge_cvec_f32_of(value, 3);
  const datamunge_cvec_f32 mu        = datamunge_cvec_f32_of(behavior, 4);
  const datamunge_cvec_f32 p         = datamunge_cvec_f32_of(probability, 6);
  const datamunge_cvec_f32 qv        = datamunge_cvec_f32_of(q, 6);
  float                    returns[] = {-1, -1};
  const datamunge_vec_f32  reverse   = {returns + 1, 2, -1};
  CHECK_OK(
      datamunge_rl_retrace(r, d, datamunge_cvec_i32_of(actions, 2), mu, p, qv, v, 2, .5, reverse));
  CHECK(returns[1] == 1.5f && returns[0] == 2);
  CHECK_STATUS(
      datamunge_rl_retrace(
          r, d, datamunge_cvec_i32_of(bad_actions, 2), mu, p, qv, v, 2, .5, reverse),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Retrace action index");
  CHECK(returns[1] == 1.5f && returns[0] == 2);

  const float log_behavior[] = {0, 0}, log_pi[] = {-.6931471805599453f, -.6931471805599453f};
  const float high[] = {1000, 1000};
  float       corrected[3];
  const datamunge_vec_f32  corrected_view = datamunge_vec_f32_of(corrected, 3);
  const datamunge_cvec_f32 log_mu         = datamunge_cvec_f32_of(log_behavior, 2);
  CHECK_OK(datamunge_rl_v_trace(
      datamunge_cvec_f32_of(log_pi, 2), v, r, d, log_mu, .5, corrected_view, reverse));
  CHECK_NEAR(corrected[0], .75, 1e-7);
  CHECK_NEAR(corrected[1], 1, 1e-7);
  CHECK(corrected[2] == 0);
  CHECK_NEAR(returns[1], .75, 1e-7);
  CHECK_NEAR(returns[0], 1, 1e-7);
  CHECK_OK(datamunge_rl_v_trace(
      datamunge_cvec_f32_of(high, 2), v, r, d, log_mu, .5, corrected_view, reverse));
  CHECK(corrected[0] == 2 && corrected[1] == 2 && corrected[2] == 0 && returns[1] == 2);

  const datamunge_cvec_f32 empty     = {0};
  const datamunge_vec_f32  empty_out = {0};
  const float              bootstrap = -3;
  float                    last      = 0;
  CHECK_OK(datamunge_rl_v_trace(
      empty,
      datamunge_cvec_f32_of(&bootstrap, 1),
      empty,
      empty,
      empty,
      1,
      datamunge_vec_f32_of(&last, 1),
      empty_out));
  CHECK(last == -3);
  return check_finish();
}
