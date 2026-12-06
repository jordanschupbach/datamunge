/** @file random.h
 *  @brief Reproducible NN random draws. C++: random.hpp.
 *  Packed buffers use the natural alignment of their element type.
 *  @par References
 *  - D. Blackman and S. Vigna, Scrambled Linear Pseudorandom Number Generators,
 *    ACM Transactions on Mathematical Software 47 (2021), https://doi.org/10.1145/3460772.
 *  - G. E. P. Box and M. E. Muller, A Note on the Generation of Random Normal Deviates,
 *    Annals of Mathematical Statistics 29 (1958), https://doi.org/10.1214/aoms/1177706645. */
#ifndef DATAMUNGE_NN_RANDOM_H
#define DATAMUNGE_NN_RANDOM_H

#include <datamunge/nn/dtype.h>
#include <datamunge/random/random.h>

DATAMUNGE_C_BEGIN

/** @brief xoshiro256** and its cached Box-Muller sample.
 *  Seed before drawing. Copying copies the state and reproduces subsequent draws.
 *  Shared mutation needs external synchronization.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Generator rng;
 *  datamunge_nn_Generator_seed(&rng, 0x5eed);
 *  @endcode
 *  @see datamunge_nn_Generator_next_u64() */
typedef struct datamunge_nn_Generator {
  datamunge_random_Xoshiro256StarStar engine; /**< Raw engine state with at least one nonzero word. */
  bool has_spare;                            /**< Whether a second normal sample remains. */
  double spare;                              /**< Value of the second sample. */
} datamunge_nn_Generator;

/** @brief Restart a generator and invalidate any previous normal sample.
 *  @param generator Writable state.
 *  @param seed SplitMix64 seed.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Generator rng;
 *  datamunge_nn_Generator_seed(&rng, 23);
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_Generator_seed(datamunge_nn_Generator* generator, uint64_t seed);

/** @brief Advance the engine by one raw word.
 *  @param generator Seeded mutable state.
 *  @return Next xoshiro256** word.
 *  @par Example
 *  @code{.c}
 *  uint64_t word = datamunge_nn_Generator_next_u64(&rng);
 *  @endcode */
DATAMUNGE_C_API uint64_t datamunge_nn_Generator_next_u64(datamunge_nn_Generator* generator);

/** @brief Draw a uniform sample from [0, 1) using 53 bits.
 *  @param generator Seeded mutable state.
 *  @return Double-precision uniform value.
 *  @par Example
 *  @code{.c}
 *  double u = datamunge_nn_Generator_uniform01(&rng);
 *  @endcode */
DATAMUNGE_C_API double datamunge_nn_Generator_uniform01(datamunge_nn_Generator* generator);

/** @brief Draw one standard normal value, using or preparing a second Box-Muller sample.
 *  @param generator Seeded mutable state.
 *  @return Double-precision standard normal value.
 *  @par Example
 *  @code{.c}
 *  double z = datamunge_nn_Generator_normal(&rng);
 *  @endcode */
DATAMUNGE_C_API double datamunge_nn_Generator_normal(datamunge_nn_Generator* generator);

/** @brief Draw a uniform integer in [0, limit) by rejection sampling.
 *  @param generator Seeded mutable state.
 *  @param limit Positive exclusive upper bound.
 *  @param out Receives the sampled integer.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  uint64_t face;
 *  datamunge_nn_Generator_below(&rng, 6, &face);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_Generator_below(
    datamunge_nn_Generator* generator, uint64_t limit, uint64_t* out);

/** @brief Select a floating sampler for a packed buffer.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_RandomDistribution distribution = DATAMUNGE_NN_NORMAL;
 *  @endcode
 *  @see datamunge_nn_random_fill() */
typedef enum datamunge_nn_RandomDistribution {
  DATAMUNGE_NN_UNIFORM,          /**< Uniform interval. */
  DATAMUNGE_NN_NORMAL,           /**< Gaussian with a mean and standard deviation. */
  DATAMUNGE_NN_TRUNCATED_NORMAL, /**< Gaussian rejecting draws beyond two standard deviations. */
  DATAMUNGE_NN_BERNOULLI        /**< Zero or one for a scalar probability. */
} datamunge_nn_RandomDistribution;

/** @brief Generate and cast samples in the same order as scalar draws.
 *  Sampling parameters are passed through without clipping or validation.
 *  @param generator Seeded mutable state.
 *  @param dtype Float32 or Float64.
 *  @param distribution A datamunge_nn_RandomDistribution code.
 *  @param first Lower bound, Gaussian mean, or probability of one.
 *  @param second Upper bound or Gaussian standard deviation. Ignored for Bernoulli.
 *  @param out Packed writable output. May be null for zero draws.
 *  @param count Number of draws.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  float result[5];
 *  datamunge_nn_random_fill(&rng, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_NORMAL, 0, 1, result, 5);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_random_fill(
    datamunge_nn_Generator* generator, int dtype, datamunge_nn_RandomDistribution distribution,
    double first, double second, void* out, size_t count);

/** @brief Draw packed Int64 values from a half-open interval, including ranges wider than INT64_MAX.
 *  @param generator Seeded mutable state.
 *  @param low Inclusive lower bound.
 *  @param high Exclusive upper bound, strictly greater than low.
 *  @param out Writable array of count integers. May be null when empty.
 *  @param count Number of draws.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t values[3];
 *  datamunge_nn_randint(&rng, -4, 5, values, 3);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_randint(
    datamunge_nn_Generator* generator, int64_t low, int64_t high, int64_t* out, size_t count);

/** @brief Draw Bernoulli values from separate probabilities in packed Float32 or Float64 storage.
 *  Each result is one when the uniform sample is strictly below its probability.
 *  @param generator Seeded mutable state.
 *  @param probabilities Packed probabilities with count elements.
 *  @param dtype Shared dtype of probabilities and output.
 *  @param out Packed writable output disjoint from probabilities.
 *  @param count Number of draws. The buffers may be null when zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  float probabilities[] = {0, 1}, draws[2];
 *  datamunge_nn_bernoulli_probabilities(&rng, probabilities, DATAMUNGE_NN_FLOAT32, draws, 2);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_bernoulli_probabilities(
    datamunge_nn_Generator* generator, const void* probabilities, int dtype, void* out, size_t count);

/** @brief Draw class indices independently from each row of unnormalized logits.
 *  Each row is shifted by its maximum before exponentiation. Logits should be finite.
 *  An empty row produces index zero and advances the generator once per sample.
 *  @param generator Seeded mutable state.
 *  @param logits Packed row-major input.
 *  @param dtype Input dtype. Values are read as doubles.
 *  @param rows Number of input rows.
 *  @param classes Number of classes in one row.
 *  @param samples Number of independent draws per row.
 *  @param out Writable row-major buffer with rows times samples Int64 values, disjoint from the input.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  float logits[] = {0, 1};
 *  int64_t draws[3];
 *  datamunge_nn_categorical(&rng, logits, DATAMUNGE_NN_FLOAT32, 1, 2, 3, draws);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_categorical(
    datamunge_nn_Generator* generator, const void* logits, int dtype,
    size_t rows, size_t classes, size_t samples, int64_t* out);

/** @brief Draw class indices from nonnegative finite weights in row-major order.
 *  On failure, earlier rows or draws may already have advanced the generator.
 *  @param generator Seeded mutable state.
 *  @param weights Packed row-major input.
 *  @param dtype Input dtype. Values are read as doubles.
 *  @param rows Number of rows.
 *  @param classes Number of classes in a row.
 *  @param samples Number of draws per row.
 *  @param replacement True to leave the sampled weight available for future draws.
 *  @param out Writable row-major buffer with rows times samples Int64 values, disjoint from the input.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  double weights[] = {1, 2};
 *  int64_t draws[2];
 *  datamunge_nn_multinomial(&rng, weights, DATAMUNGE_NN_FLOAT64, 1, 2, 2, false, draws);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_multinomial(
    datamunge_nn_Generator* generator, const void* weights, int dtype,
    size_t rows, size_t classes, size_t samples, bool replacement, int64_t* out);

/** @brief Write a Fisher-Yates permutation of the integers 0 through count minus one.
 *  @param generator Seeded mutable state.
 *  @param out Writable array of count Int64 values.
 *  @param count Number of elements.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  int64_t order[3];
 *  datamunge_nn_permutation(&rng, order, 3);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_permutation(
    datamunge_nn_Generator* generator, int64_t* out, size_t count);

DATAMUNGE_C_END
#endif
