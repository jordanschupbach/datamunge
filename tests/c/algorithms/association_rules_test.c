#include <assert.h>
#include <datamunge/algorithms/association_rules.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#define V datamunge_cvec_sz_of

static void apriori(void) {
  const size_t                            a[] = {2, 1, 1}, b[] = {1, 3};
  const datamunge_cvec_sz                 rows[]       = {V(a, 3), V(b, 2), V(NULL, 0)};
  const datamunge_algorithms_Transactions transactions = {rows, 3};
  datamunge_algorithms_AprioriResult      result       = {0};

  assert(datamunge_algorithms_apriori(transactions, 1, &result) == DATAMUNGE_OK);
  assert(result.count == 5 && result.level_count == 3);
  assert(result.itemsets[0].items[0] == 1 && result.itemsets[0].support == 2);
  assert(result.itemsets[3].items[0] == 1 && result.itemsets[3].items[1] == 2);
  assert(
      result.levels[1].joined == 3 && result.levels[1].candidates == 3 &&
      result.levels[1].frequent == 2);
  assert(
      result.levels[2].joined == 1 && result.levels[2].candidates == 0 &&
      result.levels[2].frequent == 0);
  datamunge_algorithms_AprioriResult_free(&result);

  assert(datamunge_algorithms_apriori(transactions, 0, &result) == DATAMUNGE_OK);
  assert(result.count == 7 && result.level_count == 3);
  assert(result.itemsets[6].count == 3 && result.itemsets[6].support == 0);
  datamunge_algorithms_AprioriResult_free(&result);
}

static void rules(void) {
  const size_t                              a[] = {1}, b[] = {2}, both[] = {1, 99, 2};
  const datamunge_cvec_sz                   strided = {both, 2, 2};
  const datamunge_algorithms_ItemsetSupport sets[]  = {
      {V(a, 1), 4}, {V(b, 1), 2}, {V(a, 1), 2}, {strided, 1}};
  datamunge_algorithms_RuleList out = {0};
  assert(datamunge_algorithms_association_rules(sets, 4, 8, 0.5, &out) == DATAMUNGE_OK);
  assert(out.count == 2);
  assert(out.rules[0].antecedent.data[0] == 1 && out.rules[1].antecedent.data[0] == 2);
  assert(out.rules[0].confidence == 0.5 && out.rules[0].lift == 2 && out.rules[0].support == 1);
  double scores[2];
  assert(datamunge_algorithms_rule_improvements(out.rules, 2, sets, 4, 8, scores) == DATAMUNGE_OK);
  assert(scores[0] == 0.25 && scores[1] == 0.25);
  datamunge_algorithms_RuleList_free(&out);

  const datamunge_algorithms_ItemsetSupport zero[] = {{V(a, 1), 1}, {V(b, 1), 0}, {strided, 1}};
  assert(datamunge_algorithms_association_rules(zero, 3, 1, NAN, &out) == DATAMUNGE_OK);
  assert(out.count == 1 && isinf(out.rules[0].lift));
  datamunge_algorithms_RuleList_free(&out);

  size_t                                    wide[sizeof(size_t) * CHAR_BIT] = {0};
  const datamunge_algorithms_ItemsetSupport oversized = {V(wide, sizeof wide / sizeof *wide), 1};
  assert(
      datamunge_algorithms_association_rules(&oversized, 1, 1, 0, &out) == DATAMUNGE_LENGTH_ERROR);
  assert(!out.rules && !out.count);
}

static datamunge_status
read_cell(void* user, size_t row, size_t col, datamunge_text* value, bool* present) {
  size_t* calls = user;
  assert((*calls)++ == row * 3 + col);
  *present = row != 2 && !(row == 1 && col == 1);
  *value   = col == 1 ? datamunge_text_of("10") : datamunge_text_n("a\0b", 3);
  return DATAMUNGE_OK;
}

static void encode(void) {
  const datamunge_text names[] = {
      datamunge_text_of("x"), datamunge_text_of("y"), datamunge_text_of("x")};
  datamunge_algorithms_TransactionData data  = {0};
  size_t                               calls = 0;
  assert(
      datamunge_algorithms_encode_transactions(3, names, 3, read_cell, &calls, &data) ==
      DATAMUNGE_OK);
  assert(calls == 9 && data.row_count == 3 && data.label_count == 2);
  assert(
      data.rows[0].size == 3 && data.rows[0].data[0] == 0 && data.rows[0].data[1] == 0 &&
      data.rows[0].data[2] == 1);
  assert(data.rows[1].size == 2 && data.rows[1].data[1] == 0 && data.rows[2].size == 0);
  assert(data.labels[0].size == 5 && !memcmp(data.labels[0].data, "x=a\0b", 5));
  const size_t   ids[] = {1, 0}, invalid[] = {2};
  datamunge_text text = {0};
  assert(datamunge_algorithms_itemset_label(V(ids, 2), data.labels, 2, &text) == DATAMUNGE_OK);
  assert(text.size == 13 && !memcmp(text.data, "{y=10, x=a\0b}", 13));
  datamunge_free((void*)text.data);
  assert(
      datamunge_algorithms_itemset_label(V(invalid, 1), data.labels, 2, &text) ==
      DATAMUNGE_OUT_OF_RANGE);
  datamunge_algorithms_TransactionData_free(&data);
}

int main(void) {
  apriori();
  rules();
  encode();
  return 0;
}
