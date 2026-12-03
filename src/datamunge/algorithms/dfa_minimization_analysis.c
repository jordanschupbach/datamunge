/** @file dfa_minimization_analysis.c
 *  @brief Fixture and threshold DFAs behind datamunge/algorithms/dfa_minimization_analysis.h. */
#include <datamunge/algorithms/dfa_minimization_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

static datamunge_status new_dfa(size_t states, int symbols, datamunge_algorithms_CompleteDfa* out) {
  memset(out, 0, sizeof *out);
  const size_t cells = states * (size_t)symbols;
  out->targets = (int*)datamunge_alloc((cells != 0 ? cells : 1) * sizeof(int));
  out->accept = (char*)datamunge_alloc(states ? states : 1);
  if (!out->targets || !out->accept) {
    datamunge_algorithms_CompleteDfa_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "DFA: out of memory");
  }
  memset(out->accept, 0, states);
  out->num_states = (int)states;
  out->num_symbols = symbols;
  out->start = 0;
  out->added_sink = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopcroft_example_dfa(datamunge_algorithms_CompleteDfa* out) {
  static const int delta[12] = {1, 2, 0, 3, 4, 5, 4, 5, 4, 5, 5, 5};
  static const char accept[6] = {0, 0, 1, 1, 1, 0};
  DATAMUNGE_TRY(new_dfa(6, 2, out));
  memcpy(out->targets, delta, sizeof delta);
  memcpy(out->accept, accept, sizeof accept);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_dfa_unary_threshold(size_t minimum_length, size_t max_states,
                                                          datamunge_algorithms_CompleteDfa* out) {
  memset(out, 0, sizeof *out);
  if (1 > SIZE_MAX - minimum_length) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft count overflow");
  const size_t count = minimum_length + 1;
  if (count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DFA threshold int count");
  if (max_states && count > max_states) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft policy limit");
  DATAMUNGE_TRY(new_dfa(count, 1, out));
  for (size_t i = 0; i < count; ++i) out->targets[i] = (int)(i + 1 < count ? i + 1 : i);
  out->accept[count - 1] = 1;
  return DATAMUNGE_OK;
}
