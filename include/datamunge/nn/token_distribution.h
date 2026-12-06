/** @file token_distribution.h
 *  @brief Deterministic logit filtering and sampling with a caller-supplied uniform.
 *  C++: token_distribution.hpp. */
#ifndef DATAMUNGE_NN_TOKEN_DISTRIBUTION_H
#define DATAMUNGE_NN_TOKEN_DISTRIBUTION_H
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Apply temperature, top-k and nucleus filtering in descending logit order.
 *  Ties favor lower indices. The nucleus includes the token that reaches its threshold.
 *  @param logits Array of count scores. Negative infinity is allowed if some score is finite.
 *  @param count Vocabulary size, between 1 and INT_MAX.
 *  @param temperature Finite positive temperature.
 *  @param top_k Maximum number of tokens considered, zero for all.
 *  @param top_p Finite cumulative mass fraction in (0,1] after top-k.
 *  @param probability Array of count output probabilities in vocabulary order.
 *  @param retained Array with capacity for count ranked output IDs.
 *  @param kept Receives the number of ranked IDs written to retained.
 *  @param retained_mass Receives the original tempered probability mass of the kept tokens.
 *  @return DATAMUNGE_OK or an argument or allocation error. Inputs and outputs must be disjoint.
 *  @par Example
 *  @code
 *  const double logits[] = {0, 0, 0};
 *  double probability[3], mass;
 *  int retained[3];
 *  size_t kept;
 *  datamunge_nn_filter_tokens(logits, 3, 1, 2, 1, probability, retained, &kept, &mass);
 *  // retained starts with {0, 1}, probability is {0.5, 0.5, 0}.
 *  @endcode
 *  @par References
 *  - Holtzman et al. (2020), The Curious Case of Neural Text Degeneration.
 *    https://arxiv.org/abs/1904.09751
 *  @see datamunge_nn_draw_token(), datamunge_nn_draw_ranked_token() */
DATAMUNGE_C_API datamunge_status datamunge_nn_filter_tokens(
    const double* logits, size_t count, double temperature, int top_k, double top_p,
    double* probability, int* retained, size_t* kept, double* retained_mass);

/** @brief Sample a categorical distribution in vocabulary order.
 *  @param probability Array of count finite nonnegative masses, summing to one within 1e-9.
 *  @param count Vocabulary size, between 1 and INT_MAX.
 *  @param uniform Caller-supplied finite value in [0,1).
 *  @param token Receives the first token whose cumulative probability exceeds uniform,
 *  or the last positive-mass token if rounding leaves the threshold unmet.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  int token;
 *  datamunge_nn_draw_token((double[]){0.25, 0.75}, 2, 0.5, &token); // token == 1
 *  @endcode
 *  @see datamunge_nn_draw_ranked_token() */
DATAMUNGE_C_API datamunge_status datamunge_nn_draw_token(
    const double* probability, size_t count, double uniform, int* token);

/** @brief Sample a filtered distribution in caller-supplied rank order.
 *  @param probability Array of count vocabulary-indexed probabilities, summing to one within 1e-9.
 *  @param count Vocabulary size, between 1 and INT_MAX.
 *  @param retained Array of unique valid vocabulary IDs including every nonzero mass.
 *  @param kept Number of retained IDs.
 *  @param uniform Caller-supplied finite value in [0,1).
 *  @param token Receives the selected vocabulary ID.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @par Example
 *  @code
 *  int token;
 *  datamunge_nn_draw_ranked_token((double[]){0.25, 0.75}, 2, (int[]){1, 0}, 2, 0.5, &token);
 *  // token == 1
 *  @endcode
 *  @see datamunge_nn_filter_tokens(), datamunge_nn_draw_token() */
DATAMUNGE_C_API datamunge_status datamunge_nn_draw_ranked_token(
    const double* probability, size_t count, const int* retained, size_t kept, double uniform, int* token);

/** @brief Find the highest scoring token, breaking ties by vocabulary order.
 *  @param logits Array of count scores. Negative infinity is allowed if some score is finite.
 *  @param count Vocabulary size, between 1 and INT_MAX.
 *  @param token Receives the earliest maximum index.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code
 *  int token;
 *  datamunge_nn_greedy_token((double[]){0, 1, 1}, 3, &token); // token == 1
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_greedy_token(const double* logits, size_t count, int* token);

DATAMUNGE_C_END
#endif
