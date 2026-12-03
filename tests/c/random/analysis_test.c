/* C tests for random/variates.h and random/analysis.h: sampler moments, simplex invariants,
 * and the engine traces against direct engine calls. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/analysis.h>
#include <datamunge/random/variates.h>

#include "../check.h"

static datamunge_random_SplitMix64 engine;

static datamunge_random_Source fresh(uint64_t seed) {
  datamunge_random_SplitMix64_seed(&engine, seed);
  return datamunge_random_SplitMix64_source(&engine);
}

static void test_variates(void) {
  datamunge_random_Source source = fresh(7);
  const int n = 20000;
  double v = 0, sum = 0;
  for (int i = 0; i < n; ++i) {
    CHECK_OK(datamunge_random_gamma_variate(&source, 2.5, 2, &v));
    sum += v;
  }
  CHECK_NEAR(sum / n, 5, 0.1);
  size_t k = 0, total = 0;
  for (int i = 0; i < 2000; ++i) {
    CHECK_OK(datamunge_random_binomial_variate(&source, 1000, 0.3, &k));
    total += k;
  }
  CHECK_NEAR((double)total / 2000, 300, 1.5);
  CHECK_OK(datamunge_random_binomial_variate(&source, 50, 1, &k));
  CHECK(k == 50);
  CHECK_STATUS(datamunge_random_binomial_variate(&source, 5, 1.5, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_random_gamma_variate(&source, 0, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gamma_variate: shape and scale must be positive and finite");

  const double alpha[] = {1, 1, 1};
  double point[3];
  CHECK_OK(datamunge_random_dirichlet_sample(&source, alpha, 3, point));
  CHECK_NEAR(point[0] + point[1] + point[2], 1, 1e-15);
  const double centre[] = {0.2, 0.3, 0.5};
  CHECK_OK(datamunge_random_dirichlet_log_pdf(centre, 3, alpha, 3, &v));
  CHECK_NEAR(v, log(2), 1e-14); /* Dirichlet(1, 1, 1) is uniform with density 2 */
  const size_t counts[] = {1, 1};
  const double ab[] = {1, 1};
  CHECK_OK(datamunge_random_dirichlet_multinomial_log_pmf(counts, 2, ab, 2, &v));
  CHECK_NEAR(v, log(1.0 / 3), 1e-14);
  size_t draws[3];
  CHECK_OK(datamunge_random_dirichlet_multinomial_sample(&source, 25, alpha, 3, draws));
  CHECK(draws[0] + draws[1] + draws[2] == 25);
  const double bad[] = {1, -1};
  CHECK_STATUS(datamunge_random_check_concentration(bad, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Dirichlet: concentrations must be finite and positive");
}

static void test_engines(void) {
  /* Blum Blum Shub: the trace follows the engine; the orbit closes */
  datamunge_random_BlumBlumShub a, b;
  CHECK_OK(datamunge_random_BlumBlumShub_seed(&a, 3, 11, 19));
  b = a;
  datamunge_random_BlumBlumShubStep steps[8];
  datamunge_random_blum_blum_shub_trace(&a, 8, steps);
  for (int i = 0; i < 8; ++i) {
    const uint64_t before = b.state, bit = datamunge_random_BlumBlumShub_next_bit(&b);
    CHECK(steps[i].before == before && steps[i].after == b.state && steps[i].bit == bit);
  }
  uint64_t* states = NULL;
  size_t count = 0, transient = 0, period = 0;
  int closed = 0;
  CHECK_OK(datamunge_random_blum_blum_shub_orbit(&a, 1000, &states, &count, &closed, &transient, &period));
  CHECK(closed && period > 0 && count == transient + period + 1 && states[count - 1] == states[transient]);
  datamunge_free(states);

  /* ChaCha20: the trace reports block counter and word, and refuses more than remains */
  uint32_t key[8] = {0};
  datamunge_random_ChaCha20 c;
  datamunge_random_ChaCha20_init(&c, key, NULL, 0xFFFFFFFFu);
  datamunge_random_ChaCha20Draw draw[8];
  CHECK_STATUS(datamunge_random_chacha20_trace(&c, 9, draw), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_random_chacha20_trace(&c, 8, draw));
  CHECK(draw[0].counter == 0xFFFFFFFFu && draw[0].word_index == 0 && draw[7].word_index == 7);
  CHECK(datamunge_random_ChaCha20_remaining(&c) == 0);

  /* SFC64: outputs and summary agree with the engine */
  uint64_t outputs[100];
  datamunge_random_Sfc64Step sfc_steps[100];
  datamunge_random_Sfc64Summary summary;
  CHECK_OK(datamunge_random_sfc64_sample(42, 100, 0, 0, 1, outputs, sfc_steps, &summary));
  datamunge_random_Sfc64 s;
  datamunge_random_Sfc64_seed(&s, 42);
  size_t bit0 = 0;
  for (int i = 0; i < 100; ++i) {
    CHECK(outputs[i] == datamunge_random_Sfc64_next(&s, NULL, NULL) && sfc_steps[i].value == outputs[i]);
    bit0 += outputs[i] & 1;
  }
  CHECK(summary.ones[0] == bit0 && summary.final[3] == 101);
  CHECK_STATUS(datamunge_random_sfc64_sample(42, 100, 50, 0, 0, NULL, NULL, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SFC64: complete sample/capture policy");

  /* LCG: the jump equals repeated steps; low-bit orbits of a full-period LCG have period 2^bits */
  uint64_t x = 12345;
  for (int i = 0; i < 1000; ++i) x = datamunge_random_lcg64_step(x, 6364136223846793005ULL, 1442695040888963407ULL).after;
  datamunge_random_LCG64JumpStage stages[64];
  size_t nstages = 0;
  CHECK(datamunge_random_lcg64_jump(12345, 6364136223846793005ULL, 1442695040888963407ULL, 1000, stages,
                                    &nstages) == x);
  CHECK(nstages == 10);
  uint64_t residues[300];
  int complete = 0;
  size_t offset = 0;
  CHECK_OK(datamunge_random_lcg64_low_bits_orbit(5, 6364136223846793005ULL, 1442695040888963407ULL, 8, 299, residues,
                                                 &count, &complete, &offset, &period));
  CHECK(complete && offset == 0 && period == 256 && count == 257);
  CHECK_STATUS(datamunge_random_lcg64_low_bits_orbit(5, 5, 1, 0, 10, residues, &count, &complete, &offset, &period),
               DATAMUNGE_INVALID_ARGUMENT);

  /* lagged Fibonacci: trace equals stepping a copy; parity masks repeat */
  uint64_t ring[7], copy[7];
  size_t index = 0, index2 = 0, captured = 0;
  CHECK_OK(datamunge_random_lagged_fibonacci_seed(1, 3, 7, ring));
  for (int i = 0; i < 7; ++i) copy[i] = ring[i];
  datamunge_random_LaggedFibonacciStep lsteps[20];
  CHECK_OK(datamunge_random_lagged_fibonacci_trace(ring, 7, 3, &index, 20, 0, lsteps, &captured));
  CHECK(captured == 34);
  for (int i = 0; i < 20; ++i)
    CHECK(datamunge_random_lagged_fibonacci_step(copy, 7, 3, &index2, NULL) == lsteps[i].value);
  uint64_t* masks = NULL;
  CHECK_OK(datamunge_random_lagged_fibonacci_parity_orbit(ring, 7, 3, index, 0, &masks, &count, &complete, &offset,
                                                          &period));
  CHECK(complete && period > 0 && count == offset + period);
  datamunge_free(masks);
}

static void test_sampling(void) {
  const datamunge_random_SamplingParameters p = {3, 11, 0.3, 10, 2, 4, -2, 5};
  datamunge_random_SamplingTuple tuples[500];
  datamunge_random_SamplingSummary summary;
  uint64_t* words = NULL;
  size_t nwords = 0;
  CHECK_OK(datamunge_random_sample_distributions(9, 500, &p, 0, 0, 0, tuples, &words, &nwords, &summary));
  CHECK(nwords == summary.raw_draws && summary.uniform_raw_begin + 1 == summary.raw_draws);
  CHECK(summary.minimum >= 3 && summary.maximum <= 11);
  CHECK_NEAR(summary.normal_mean, 10, 0.3);
  CHECK(summary.final_uniform >= -2 && summary.final_uniform < 5);
  /* the raw words are SplitMix64(9) */
  datamunge_random_SplitMix64 e;
  datamunge_random_SplitMix64_seed(&e, 9);
  CHECK(words[0] == datamunge_random_SplitMix64_next(&e));
  datamunge_free(words);
  CHECK_STATUS(datamunge_random_sample_distributions(9, 500, &p, 0, 100, 0, tuples, NULL, NULL, &summary),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sampling: raw/history policy");
}

int main(void) {
  test_variates();
  test_engines();
  test_sampling();
  return check_finish();
}
