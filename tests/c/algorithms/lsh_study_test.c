/** @file lsh_study_test.c
 *  @brief C tests for lsh_study.h. */
#include "../check.h"
#include <datamunge/algorithms/lsh_study.h>
#include <math.h>
#include <stdint.h>

int main(void) {
  datamunge_algorithms_LSHDemoStudy s;
  size_t t, recall = 0, sourced = 0;
  CHECK_OK(datamunge_algorithms_lsh_original_study(&s));
  CHECK(s.angles[0].degrees == 0 && s.angles[9].degrees == 180);
  CHECK(s.angles[0].agreements == 20000 && s.angles[0].trials == 20000 && s.angles[0].theory == 1.0);
  CHECK(s.angles[9].agreements == 0 && s.angles[9].theory == 0.0);
  CHECK(fabs(s.angles[4].empirical - s.angles[4].theory) < 0.02);
  for (t = 0; t < DATAMUNGE_ALGORITHMS_LSH_STUDY_QUERIES; ++t) {
    const datamunge_algorithms_LSHDemoQuery* q = &s.queries[t];
    CHECK(q->source < DATAMUNGE_ALGORITHMS_LSH_STUDY_ROWS);
    recall += q->approximate == q->exact;
    sourced += q->exact == q->source;
    CHECK(q->approximate == SIZE_MAX || q->approximate_similarity <= q->exact_similarity);
  }
  CHECK(recall > 150 && sourced > 190);
  datamunge_algorithms_LSHDemoStudy_free(&s);
  datamunge_algorithms_LSHDemoStudy_free(&s);
  return check_finish();
}
