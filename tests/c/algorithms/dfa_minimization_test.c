/** @file dfa_minimization_test.c
 *  @brief C tests for Moore and Hopcroft DFA minimization. */
#include <datamunge/algorithms/dfa_minimization.h>
#include "../check.h"

/* Borrowed DFA view of an owned complete machine. */
static datamunge_algorithms_DFA view(const datamunge_algorithms_CompleteDfa* c, size_t* widths) {
  for (int s = 0; s < c->num_states; ++s) widths[s] = (size_t)c->num_symbols;
  const datamunge_algorithms_DFA d = {c->num_states, c->num_symbols, (size_t)c->num_states, widths,
                                      c->targets,    c->start,       c->accept,             (size_t)c->num_states};
  return d;
}

int main(void) {
  datamunge_algorithms_CompleteDfa demo;
  CHECK_OK(datamunge_algorithms_moore_demo_dfa(&demo));
  size_t widths[8];
  const datamunge_algorithms_DFA d = view(&demo, widths);

  datamunge_algorithms_MooreTrace mt;
  CHECK_OK(datamunge_algorithms_moore_minimize_trace(&d, NULL, &mt));
  CHECK(mt.run.completed.num_states == 6 && !mt.run.completed.added_sink);
  CHECK(mt.run.result.num_states == 3 && mt.run.result.start == 0 && mt.run.block_count == 3);
  CHECK(mt.round_count == mt.run.work.rounds && mt.rounds[mt.round_count - 1].stable);
  CHECK(mt.initial_partition[2] == 1 && mt.initial_partition[0] == 0);
  CHECK(mt.run.block_offsets[3] == 6);
  CHECK(mt.run.work.state_visits == 6 * mt.run.work.rounds);

  datamunge_algorithms_HopcroftTrace ht;
  CHECK_OK(datamunge_algorithms_hopcroft_minimize_trace(&d, NULL, &ht));
  CHECK(ht.run.result.num_states == 3 && ht.run.completed_states == 6);
  CHECK(ht.initial_block_count == 2 && ht.initial_blocks[0].count == 3);
  CHECK(ht.pass_count == ht.run.work.symbol_passes);
  /* both minimal machines are the same up to BFS numbering, which is canonical */
  for (int i = 0; i < 6; ++i) CHECK(ht.run.result.targets[i] == mt.run.result.targets[i]);
  for (int i = 0; i < 3; ++i) CHECK(ht.run.result.accept[i] == mt.run.result.accept[i]);
  datamunge_algorithms_HopcroftTrace_free(&ht);
  datamunge_algorithms_MooreTrace_free(&mt);
  CHECK(mt.rounds == NULL);

  datamunge_algorithms_MooreOptions mo = datamunge_algorithms_MooreOptions_default();
  mo.max_states = 5;
  datamunge_algorithms_MooreRun mr;
  CHECK_STATUS(datamunge_algorithms_moore_minimize_run(&d, &mo, &mr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Moore: policy limit exceeded");
  datamunge_algorithms_HopcroftOptions ho = datamunge_algorithms_HopcroftOptions_default();
  ho.max_trace_entries = 3;
  CHECK_STATUS(datamunge_algorithms_hopcroft_minimize_trace(&d, &ho, &ht), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopcroft policy limit");
  datamunge_algorithms_CompleteDfa_free(&demo);

  /* a partial machine gains a sink; the chain stays minimal */
  datamunge_algorithms_CompleteDfa chain;
  CHECK_OK(datamunge_algorithms_moore_chain_dfa(4, &chain));
  CHECK(chain.targets[3] == 3 && chain.accept[3] == 1 && chain.accept[0] == 0);
  chain.targets[3] = -1;
  const datamunge_algorithms_DFA c = view(&chain, widths);
  CHECK_OK(datamunge_algorithms_moore_minimize_run(&c, NULL, &mr));
  CHECK(mr.completed.added_sink && mr.completed.num_states == 5 && mr.result.num_states == 5);
  datamunge_algorithms_HopcroftRun hr;
  CHECK_OK(datamunge_algorithms_hopcroft_minimize_run(&c, NULL, &hr));
  CHECK(hr.completed_states == 5 && hr.result.num_states == 5);
  datamunge_algorithms_HopcroftRun_free(&hr);
  datamunge_algorithms_MooreRun_free(&mr);
  datamunge_algorithms_CompleteDfa_free(&chain);
  CHECK_STATUS(datamunge_algorithms_moore_chain_dfa(0, &chain), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Moore chain: positive state count required");
  CHECK_STATUS(datamunge_algorithms_moore_chain_dfa(100001, &chain), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
