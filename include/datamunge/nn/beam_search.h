/** @file beam_search.h
 *  @brief Bounded autoregressive decoding over caller-owned hypotheses.
 *  C++: beam_search.hpp. */
#ifndef DATAMUNGE_NN_BEAM_SEARCH_H
#define DATAMUNGE_NN_BEAM_SEARCH_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed prefix and its cumulative log probability.
 *  The prefix storage stays valid until the next selection callback. */
typedef struct datamunge_nn_BeamPrefix {
  const int* tokens;        /**< Emitted tokens, excluding BOS. NULL for the empty prefix. */
  size_t count;             /**< Number of emitted tokens. */
  double log_probability;  /**< Finite or negative-infinite cumulative score. */
} datamunge_nn_BeamPrefix;

/** @brief Append an expanded candidate in vocabulary order.
 *  @param user Caller-provided state for this expansion.
 *  @param token Next token ID.
 *  @param log_probability Cumulative normalized log score of the child.
 *  @return DATAMUNGE_OK or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_BeamAppend)(void* user, int token, double log_probability);

/** @brief Submit logits and synchronously append all children of one prefix.
 *  @param expansion Native context supplied by the search.
 *  @param logits Array of count finite logits. Must include the EOS index.
 *  @param count Size of the decoder vocabulary.
 *  @param append Called for each token in vocabulary order.
 *  @param user Borrowed context for append.
 *  @return DATAMUNGE_OK or a validation, allocation, or append failure. */
typedef datamunge_status (*datamunge_nn_BeamEmit)(
    void* expansion, const double* logits, size_t count, datamunge_nn_BeamAppend append, void* user);

/** @brief Borrow a prefix from the current beam.
 *  @param user Caller-owned beam.
 *  @param parent Zero-based index in the current beam.
 *  @param out Receives its prefix and score.
 *  @return DATAMUNGE_OK or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_BeamRead)(void* user, size_t parent, datamunge_nn_BeamPrefix* out);

/** @brief Expand a prefix by calling emit exactly once.
 *  @param user Caller-owned beam and decoder.
 *  @param parent Zero-based index in the current beam.
 *  @param last Most recent token, or BOS for the empty prefix.
 *  @param emit Native logit normalization and candidate scoring callback.
 *  @param expansion Borrowed context for emit, valid until decode returns.
 *  @return The status from emit, or a decoder failure. */
typedef datamunge_status (*datamunge_nn_BeamDecode)(
    void* user, size_t parent, int last, datamunge_nn_BeamEmit emit, void* expansion);

/** @brief Append a finished parent unchanged to the current candidate buffer.
 *  @param user Caller-owned beam and candidate buffer.
 *  @param parent Zero-based index in the current beam.
 *  @return DATAMUNGE_OK or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_BeamCarry)(void* user, size_t parent);

/** @brief Replace the current beam with the selected candidates in ranked order.
 *  @param user Caller-owned beam and candidate buffer.
 *  @param indices Array of count positions in the candidate buffer.
 *  @param count Number of survivors.
 *  @return DATAMUNGE_OK or a status that stops the search. */
typedef datamunge_status (*datamunge_nn_BeamSelect)(void* user, const size_t* indices, size_t count);

/** @brief Run bounded beam search, starting with one caller-owned empty prefix.
 *  The caller appends children and carried paths into one empty candidate buffer
 *  per step and clears it when applying a selection. If every path has finished,
 *  carry callbacks run and the search returns without selecting a new beam.
 *  Equal scores are ordered lexicographically by token sequences.
 *  @param bos Token passed to the decoder for an empty prefix.
 *  @param eos Nonnegative end token ID.
 *  @param width Positive maximum number of survivors.
 *  @param max_steps Positive maximum number of decoding steps.
 *  @param read Borrow a current prefix and its score.
 *  @param decode Submit the logits for one unfinished parent.
 *  @param carry Append a finished parent to the candidate buffer.
 *  @param select Apply the ranked selection to the caller-owned beam.
 *  @param user Borrowed context for all callbacks.
 *  @return DATAMUNGE_OK, an argument, extent or allocation error, or the first callback failure.
 *  @see beam_search.hpp for a C++ example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_beam_search(
    int bos, int eos, int width, int max_steps, datamunge_nn_BeamRead read,
    datamunge_nn_BeamDecode decode, datamunge_nn_BeamCarry carry, datamunge_nn_BeamSelect select, void* user);

DATAMUNGE_C_END
#endif
