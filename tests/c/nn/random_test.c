/** @file random_test.c
 *  @brief Reproducibility, packed draws, and discrete sampler failure behavior. */
#include <datamunge/nn/random.h>

#include "../check.h"

/** @brief Check seed expansion, scalar draws, and copying the cached sample. */
static void test_stream(void) {
  datamunge_nn_Generator rng;
  datamunge_random_Xoshiro256StarStar engine;
  datamunge_nn_Generator_seed(&rng, 42);
  datamunge_random_Xoshiro256StarStar_seed(&engine, 42);
  CHECK(datamunge_nn_Generator_next_u64(&rng) == datamunge_random_Xoshiro256StarStar_next(&engine));
  const double uniform = (double)(datamunge_random_Xoshiro256StarStar_next(&engine) >> 11) * 0x1.0p-53;
  CHECK(datamunge_nn_Generator_uniform01(&rng) == uniform);
  const double first = datamunge_nn_Generator_normal(&rng);
  CHECK(isfinite(first));
  CHECK(rng.has_spare);
  datamunge_nn_Generator copy = rng;
  CHECK(datamunge_nn_Generator_normal(&rng) == datamunge_nn_Generator_normal(&copy));
  CHECK(!rng.has_spare);
  CHECK(datamunge_nn_Generator_next_u64(&rng) == datamunge_nn_Generator_next_u64(&copy));

  datamunge_nn_Generator_seed(&rng, 42);
  uint64_t draw = UINT64_MAX;
  CHECK_STATUS(datamunge_nn_Generator_below(&rng, 0, &draw), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(draw == UINT64_MAX);
  CHECK_OK(datamunge_nn_Generator_below(&rng, 1, &draw));
  CHECK(draw == 0);
}

/** @brief Check draw order in typed fills, range limits, and empty buffers. */
static void test_packed(void) {
  datamunge_nn_Generator rng;
  datamunge_nn_Generator_seed(&rng, 7);
  datamunge_nn_Generator scalar = rng;
  float uniform[11];
  double normal[9];
  CHECK_OK(datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_UNIFORM, -2, 3, uniform, 11));
  for (size_t i = 0; i < 11; ++i)
    CHECK(uniform[i] == (float)(-2 + 5 * datamunge_nn_Generator_uniform01(&scalar)));
  CHECK_OK(datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_NORMAL, 1, 2, normal, 9));
  for (size_t i = 0; i < 9; ++i)
    CHECK(normal[i] == 1 + 2 * datamunge_nn_Generator_normal(&scalar));

  CHECK_OK(datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_TRUNCATED_NORMAL, 1, 2, normal, 9));
  for (size_t i = 0; i < 9; ++i) {
    double value;
    do {
      value = datamunge_nn_Generator_normal(&scalar);
    } while (fabs(value) > 2);
    CHECK(normal[i] == 1 + 2 * value);
  }
  float draws[3];
  const float probabilities[] = {0, 0.25f, 1};
  CHECK_OK(datamunge_nn_bernoulli_probabilities(&rng, probabilities, DATAMUNGE_NN_FLOAT32, draws, 3));
  for (size_t i = 0; i < 3; ++i)
    CHECK(draws[i] == (datamunge_nn_Generator_uniform01(&scalar) < probabilities[i] ? 1 : 0));
  CHECK_OK(datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_BERNOULLI, 0.25, 0, normal, 9));
  for (size_t i = 0; i < 9; ++i)
    CHECK(normal[i] == (datamunge_nn_Generator_uniform01(&scalar) < 0.25 ? 1 : 0));

  int64_t integers[11];
  CHECK_OK(datamunge_nn_randint(&rng, INT64_MIN, INT64_MAX, integers, 11));
  for (size_t i = 0; i < 11; ++i) {
    uint64_t offset = 0;
    CHECK_OK(datamunge_nn_Generator_below(&scalar, UINT64_MAX, &offset));
    const uint64_t sign = UINT64_C(1) << 63;
    const int64_t expected = offset < sign ? INT64_MIN + (int64_t)offset : (int64_t)(offset - sign);
    CHECK(integers[i] == expected);
  }
  CHECK_OK(datamunge_nn_randint(&rng, 3, 5, NULL, 0));
  CHECK_OK(datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_UNIFORM, 0, 1, NULL, 0));
  CHECK_STATUS(datamunge_nn_randint(&rng, 5, 5, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_randint(&rng, 3, 5, integers, SIZE_MAX), DATAMUNGE_OVERFLOW);
  CHECK(datamunge_nn_Generator_next_u64(&rng) == datamunge_nn_Generator_next_u64(&scalar));
}

/** @brief Check row order, replacement, fallback, and partial generator advancement. */
static void test_discrete(void) {
  datamunge_nn_Generator rng;
  datamunge_nn_Generator_seed(&rng, 23);
  int64_t draws[10] = {0};
  int32_t logits[2][65] = {{0}, {0}};
  logits[0][64] = 1000;
  logits[1][61] = 1000;
  CHECK_OK(datamunge_nn_categorical(&rng, logits, DATAMUNGE_NN_INT32, 2, 65, 5, draws));
  for (size_t i = 0; i < 10; ++i) CHECK(draws[i] == (i < 5 ? 64 : 61));
  CHECK_OK(datamunge_nn_categorical(&rng, NULL, DATAMUNGE_NN_INT32, 1, 0, 1, draws));
  CHECK(draws[0] == 0);

  const double weights[] = {0, 0, 21};
  CHECK_OK(datamunge_nn_multinomial(&rng, weights, DATAMUNGE_NN_FLOAT64, 1, 3, 3, true, draws));
  CHECK(draws[0] == 2 && draws[1] == 2 && draws[2] == 2);
  datamunge_nn_Generator reference = rng;
  CHECK_STATUS(datamunge_nn_multinomial(&rng, weights, DATAMUNGE_NN_FLOAT64, 1, 3, 3, false, draws),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial: weights sum to zero");
  (void)datamunge_nn_Generator_uniform01(&reference);
  CHECK(datamunge_nn_Generator_next_u64(&rng) == datamunge_nn_Generator_next_u64(&reference));

  const double invalid_weights[] = {NAN, -1};
  CHECK_STATUS(datamunge_nn_multinomial(&rng, invalid_weights, DATAMUNGE_NN_FLOAT64, 1, 2, 0, true, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial: weights must be finite and >= 0");
  CHECK_OK(datamunge_nn_multinomial(&rng, (double[]){0, 3, 1}, DATAMUNGE_NN_FLOAT64, 1, 3, 2, false, draws));
  CHECK((draws[0] == 1 && draws[1] == 2) || (draws[0] == 2 && draws[1] == 1));

  CHECK_OK(datamunge_nn_permutation(&rng, NULL, 0));
  CHECK_OK(datamunge_nn_permutation(&rng, draws, 10));
  for (int64_t index = 0; index < 10; ++index) {
    int seen = 0;
    for (size_t i = 0; i < 10; ++i) seen += (draws[i] == index);
    CHECK(seen == 1);
  }
}

int main(void) {
  test_stream();
  test_packed();
  test_discrete();
  return check_finish();
}
