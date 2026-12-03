/* C tests for datamunge/stats/train_test_split.h. */
#include <datamunge/stats/train_test_split.h>

#include <string.h>

#include "../check.h"

int main(void) {
  size_t train[20], test[20], ntrain = 0, ntest = 0;
  /* Plain split: 10 rows, 30% -> 3 test rows; both parts ascending and disjoint. */
  CHECK_OK(datamunge_stats_train_test_split(10, 0.3, 42, NULL, 0, NULL, train, &ntrain, test, &ntest));
  CHECK(ntrain == 7 && ntest == 3);
  int seen[10] = {0};
  for (size_t i = 0; i < ntrain; ++i) seen[train[i]]++;
  for (size_t i = 0; i < ntest; ++i) seen[test[i]]++;
  int all_once = 1;
  for (int i = 0; i < 10; ++i) all_once &= seen[i] == 1;
  CHECK(all_once);
  for (size_t i = 1; i < ntrain; ++i) CHECK(train[i - 1] < train[i]);
  for (size_t i = 1; i < ntest; ++i) CHECK(test[i - 1] < test[i]);
  /* Same seed -> same split. */
  size_t train2[20], test2[20], ntrain2 = 0, ntest2 = 0;
  CHECK_OK(datamunge_stats_train_test_split(10, 0.3, 42, "", 0, NULL, train2, &ntrain2, test2, &ntest2));
  CHECK(ntest2 == ntest && memcmp(test, test2, ntest * sizeof(size_t)) == 0);

  /* Stratified: levels a (4 rows), b (4 rows), null (2 rows); 50% -> 2 + 2 + 1 test rows. */
  const datamunge_text s[10] = {{"a", 1}, {"b", 1}, {"a", 1}, {"b", 1}, {"x", 1},
                                {"a", 1}, {"b", 1}, {"a", 1}, {"b", 1}, {"y", 1}};
  const unsigned char valid[10] = {1, 1, 1, 1, 0, 1, 1, 1, 1, 0};
  datamunge_dstruct_ColumnView strata = {1, 10, NULL, s, valid};
  CHECK_OK(datamunge_stats_train_test_split(10, 0.5, 7, "g", 1, &strata, train, &ntrain, test, &ntest));
  CHECK(ntest == 5 && ntrain == 5);
  int na = 0, nb = 0, nn = 0;
  for (size_t i = 0; i < ntest; ++i) {
    const size_t r = test[i];
    if (!valid[r]) ++nn;
    else if (s[r].data[0] == 'a') ++na;
    else ++nb;
  }
  CHECK(na == 2 && nb == 2 && nn == 1);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_train_test_split(10, 1.0, 1, NULL, 0, NULL, train, &ntrain, test, &ntest),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "train_test_split: test_fraction must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_train_test_split(10, 0.5, 1, "zz", 2, NULL, train, &ntrain, test, &ntest),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "train_test_split: no column named 'zz'");
  datamunge_dstruct_ColumnView numeric = {0, 10, NULL, NULL, NULL};
  CHECK_STATUS(datamunge_stats_train_test_split(10, 0.5, 1, "v", 1, &numeric, train, &ntrain, test, &ntest),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "train_test_split: stratify column 'v' must be a string column");

  /* Empty frame. */
  CHECK_OK(datamunge_stats_train_test_split(0, 0.5, 1, NULL, 0, NULL, train, &ntrain, test, &ntest));
  CHECK(ntrain == 0 && ntest == 0);
  return check_finish();
}
