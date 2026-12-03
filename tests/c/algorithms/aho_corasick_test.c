/** @file aho_corasick_test.c
 *  @brief C tests for the Aho-Corasick automaton. */
#include <datamunge/algorithms/aho_corasick.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../check.h"

int main(void) {
  /* The classic dictionary {he, she, his, hers} over "ushers". */
  const datamunge_text pats[] = {{"he", 2}, {"she", 3}, {"his", 3}, {"hers", 4}, {"", 0}};
  datamunge_algorithms_AhoCorasick* ac = NULL;
  CHECK_OK(datamunge_algorithms_AhoCorasick_create(pats, 5, &ac));
  CHECK(datamunge_algorithms_AhoCorasick_pattern_count(ac) == 5);
  CHECK(datamunge_algorithms_AhoCorasick_state_count(ac) == 10);
  datamunge_algorithms_AhoCorasickMatch* m = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_AhoCorasick_search(ac, "ushers", 6, &m, &n));
  /* "she" and "he" end at index 3, "hers" at 5. */
  CHECK(n == 3);
  CHECK(m[0].position == 1 && m[0].pattern_index == 1);
  CHECK(m[1].position == 2 && m[1].pattern_index == 0);
  CHECK(m[2].position == 2 && m[2].pattern_index == 3);
  datamunge_free(m);

  size_t counts[5];
  datamunge_algorithms_AhoCorasick_count(ac, "hishershe", 9, counts);
  CHECK(counts[0] == 2 && counts[1] == 2 && counts[2] == 1 && counts[3] == 1 && counts[4] == 0);

  CHECK_OK(datamunge_algorithms_AhoCorasick_longest_at(ac, "ushers", 6, &m, &n));
  CHECK(n == 2 && m[0].position == 1 && m[0].pattern_index == 1 && m[1].position == 2 && m[1].pattern_index == 3);
  datamunge_free(m);

  datamunge_algorithms_AhoCorasickScanStats st;
  datamunge_algorithms_AhoCorasick_scan_stats(ac, "ushers", 6, &st);
  CHECK(st.characters == 6 && st.matches == 3 && st.goto_steps >= 5);

  /* Automaton shape: BFS order starts at the root; the root has edges 'h' and 's'. */
  const size_t* order = datamunge_algorithms_AhoCorasick_bfs_order(ac);
  CHECK(order[0] == 0);
  datamunge_algorithms_AhoCorasickState s;
  datamunge_algorithms_AhoCorasick_state(ac, 0, &s);
  CHECK(s.edge_count == 2 && s.edge_labels[0] == 'h' && s.edge_labels[1] == 's' && s.depth == 0);
  /* State for "she": its dictionary link is the "he" state. */
  size_t she = s.edge_targets[1];
  datamunge_algorithms_AhoCorasick_state(ac, she, &s);
  she = s.edge_targets[0];
  datamunge_algorithms_AhoCorasick_state(ac, she, &s);
  she = s.edge_targets[0];
  datamunge_algorithms_AhoCorasick_state(ac, she, &s);
  CHECK(s.depth == 3 && s.output_count == 1 && s.outputs[0] == 1);
  char buf[8];
  datamunge_algorithms_AhoCorasick_prefix(ac, she, buf);
  CHECK(memcmp(buf, "she", 3) == 0);
  datamunge_algorithms_AhoCorasick_prefix(ac, s.dict, buf);
  CHECK(memcmp(buf, "he", 2) == 0);
  datamunge_algorithms_AhoCorasick_destroy(ac);
  datamunge_algorithms_AhoCorasick_destroy(NULL);

  /* One-shot search; no patterns gives no matches. */
  CHECK_OK(datamunge_algorithms_aho_corasick_search("aaaa", 4, pats + 4, 1, &m, &n));
  CHECK(n == 0 && m == NULL);
  const datamunge_text aa[] = {{"aa", 2}};
  CHECK_OK(datamunge_algorithms_aho_corasick_search("aaaa", 4, aa, 1, &m, &n));
  CHECK(n == 3 && m[2].position == 2);
  datamunge_free(m);
  return check_finish();
}
