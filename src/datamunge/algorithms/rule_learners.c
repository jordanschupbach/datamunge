/** @file rule_learners.c
 *  @brief ZeroR: label counts in ascending label order by sorting a copy.
 */
#include <datamunge/algorithms/rule_learners.h>
#include <datamunge/base/alloc.h>

#include <stdlib.h>
#include <string.h>

static int compare_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

double datamunge_algorithms_ZeroRModel_accuracy(const datamunge_algorithms_ZeroRModel* model) {
  return model->total ? (double)model->majority_count / (double)model->total : 0.0;
}

datamunge_status datamunge_algorithms_zero_r_train(const int* labels, size_t n, datamunge_algorithms_ZeroRModel* out) {
  datamunge_algorithms_ZeroRModel m = {0, 0, 0};
  if (n > 0) {
    int* sorted = (int*)datamunge_alloc(n * sizeof(int));
    if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "zero_r_train: out of memory");
    memcpy(sorted, labels, n * sizeof(int));
    qsort(sorted, n, sizeof(int), compare_int);
    for (size_t i = 0; i < n;) {
      size_t j = i + 1;
      while (j < n && sorted[j] == sorted[i]) ++j;
      if (j - i > m.majority_count) {
        m.majority_count = j - i;
        m.prediction = sorted[i];
      }
      i = j;
    }
    datamunge_free(sorted);
  }
  m.total = n;
  *out = m;
  return DATAMUNGE_OK;
}

int datamunge_algorithms_zero_r_predict(const datamunge_algorithms_ZeroRModel* model) { return model->prediction; }
