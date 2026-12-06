/** @file bandit_selection_test.c
 *  @brief Check native arm choices, draw order and validation before RNG consumption. */
#include <datamunge/rl/bandit_selection.h>
#include <float.h>
#include <math.h>

#include "../check.h"

typedef struct Samples {
  size_t uniforms, raw, normals, gammas;
  float  means[3], scales[3], shapes[6];
} Samples;

static float uniform(void* user) {
  ++((Samples*)user)->uniforms;
  return .125f;
}

static uint64_t raw(void* user) {
  ++((Samples*)user)->raw;
  return 8;
}

static float normal(void* user, float mean, float sd) {
  Samples* samples                    = user;
  samples->means[samples->normals]    = mean;
  samples->scales[samples->normals++] = sd;
  return mean;
}

static float gamma_sample(void* user, float shape) {
  Samples* samples                   = user;
  samples->shapes[samples->gammas++] = shape;
  return shape;
}

int main(void) {
  const int32_t                  counts[]    = {2, 0, 0};
  const float                    estimates[] = {FLT_MAX, 1, 1};
  const float                    sums[] = {3, 2, -1}, wins[] = {0, 3, 3}, losses[] = {2, 1, 1};
  const datamunge_cvec_i32       n       = datamunge_cvec_i32_of(counts, 3);
  const datamunge_cvec_f32       q       = datamunge_cvec_f32_of(estimates, 3);
  Samples                        samples = {0};
  const datamunge_rl_BanditDraws draws   = {&samples, uniform, raw, normal, gamma_sample};
  int32_t                        arm     = -1;
  CHECK_OK(datamunge_rl_bandit_epsilon_greedy(q, 0, &draws, &arm));
  CHECK(arm == 0 && samples.uniforms == 1 && samples.raw == 0);
  CHECK_OK(datamunge_rl_bandit_epsilon_greedy(q, 1, &draws, &arm));
  CHECK(arm == 2 && samples.uniforms == 2 && samples.raw == 1);
  CHECK_STATUS(
      datamunge_rl_bandit_epsilon_greedy(q, NAN, &draws, &arm), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "epsilon outside[0,1]");
  CHECK(arm == 2 && samples.uniforms == 2 && samples.raw == 1);

  CHECK_OK(datamunge_rl_bandit_ucb(n, q, 0, 0, &arm));
  CHECK(arm == 1);
  CHECK_OK(datamunge_rl_bandit_ucb(n, q, 100, FLT_MAX, &arm));
  CHECK(arm == 0);
  CHECK_OK(datamunge_rl_bandit_thompson_gaussian(n, datamunge_cvec_f32_of(sums, 3), &draws, &arm));
  CHECK(arm == 1 && samples.normals == 3);
  CHECK(samples.means[0] == 1 && samples.scales[0] == 1.f / sqrtf(3) && samples.means[2] == -1);
  CHECK_OK(datamunge_rl_bandit_thompson_beta(
      datamunge_cvec_f32_of(wins, 3), datamunge_cvec_f32_of(losses, 3), &draws, &arm));
  CHECK(arm == 1 && samples.gammas == 6);
  CHECK(
      samples.shapes[0] == 1 && samples.shapes[1] == 3 && samples.shapes[2] == 4 &&
      samples.shapes[3] == 2);
  return check_finish();
}
