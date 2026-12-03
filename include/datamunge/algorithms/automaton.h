/** @file automaton.h
 *  @brief Finite-automaton aggregates with integer symbols and an implicit rejecting sink:
 *         shape/index validation and DFA acceptance.
 *
 *  Rows are given with explicit widths so malformed machines can be diagnosed: a well-formed
 *  machine has row_count == num_states and every row width == num_symbols, so delta[s][a] of
 *  a validated DFA is targets[s * num_symbols + a].
 *
 *  C++: datamunge/algorithms/automaton.hpp (NFA, DFA, validate_nfa, validate_dfa, dfa_accepts)
 *  wraps this API.
 *
 *  Reference: Rabin and Scott (1959), Finite Automata and Their Decision Problems.
 */
#ifndef DATAMUNGE_ALGORITHMS_AUTOMATON_H
#define DATAMUNGE_ALGORITHMS_AUTOMATON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed epsilon-free NFA. Row r has row_widths[r] destination lists; the lists
 *         of all rows are concatenated (row-major) and list k has list_sizes[k] targets, the
 *         targets of all lists concatenated in @ref targets. */
typedef struct datamunge_algorithms_NFA {
  int num_states;           /**< Number of states. */
  int num_symbols;          /**< Alphabet size. */
  size_t row_count;         /**< Number of delta rows. */
  const size_t* row_widths; /**< Destination lists per row. */
  const size_t* list_sizes; /**< Targets per list. */
  const int* targets;       /**< All destinations. */
  const int* start_states;  /**< Initial states (duplicates allowed). */
  size_t start_count;       /**< Number of initial states. */
  const char* accept;       /**< Accepting flags (nonzero = accepting). */
  size_t accept_size;       /**< Number of flags. */
} datamunge_algorithms_NFA;

/** @brief Borrowed possibly partial DFA. Row r has row_widths[r] targets, rows concatenated
 *         in @ref targets; -1 is the implicit rejecting sink. */
typedef struct datamunge_algorithms_DFA {
  int num_states;           /**< Number of explicit states. */
  int num_symbols;          /**< Alphabet size. */
  size_t row_count;         /**< Number of delta rows. */
  const size_t* row_widths; /**< Targets per row. */
  const int* targets;       /**< All targets. */
  int start;                /**< Initial state, or -1 for the empty language. */
  const char* accept;       /**< Accepting flags. */
  size_t accept_size;       /**< Number of flags. */
} datamunge_algorithms_DFA;

/** @brief Checks the complete shape and every index of an NFA.
 *  @param nfa The machine.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("NFA: invalid counts or dimensions",
 *          "NFA: invalid row width", "NFA: invalid target", "NFA: invalid start"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_validate_nfa(const datamunge_algorithms_NFA* nfa);

/** @brief Checks the complete shape and every index of a DFA.
 *  @param dfa The machine.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("DFA: invalid counts or dimensions",
 *          "DFA: invalid start", "DFA: invalid row width", "DFA: invalid target"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_validate_dfa(const datamunge_algorithms_DFA* dfa);

/** @brief Runs a DFA on a word (validating machine and word first).
 *  @param dfa The machine.
 *  @param input Symbols in [0, num_symbols).
 *  @param size Word length.
 *  @param out Receives whether the word ends in an accepting explicit state.
 *  @return DATAMUNGE_OK, validation errors, or DATAMUNGE_INVALID_ARGUMENT ("DFA: invalid input symbol"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dfa_accepts(const datamunge_algorithms_DFA* dfa,
                                                                  const int* input, size_t size, bool* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_AUTOMATON_H */
