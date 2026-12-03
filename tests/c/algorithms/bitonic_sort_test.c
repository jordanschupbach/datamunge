/* C tests for datamunge/algorithms/bitonic_sort.h. */
#include <datamunge/algorithms/bitonic_sort.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_BitonicComparator* net = NULL;
  size_t count = 0, stages = 0;
  CHECK_OK(datamunge_algorithms_bitonic_network(4, &net, &count, &stages));
  CHECK(count == 6 && stages == 3 && net[0].first == 0 && net[0].second == 1);
  for (size_t k = 1; k < count; ++k) CHECK(net[k - 1].stage <= net[k].stage);
  datamunge_free(net);
  CHECK_OK(datamunge_algorithms_bitonic_network(8, &net, &count, &stages));
  CHECK(count == 24 && stages == 6);
  datamunge_free(net);
  CHECK_OK(datamunge_algorithms_bitonic_network(1, &net, &count, &stages));
  CHECK(count == 0 && stages == 0 && net == NULL);

  int v[] = {8, 3, 1, 7, 2};
  datamunge_algorithms_bitonic_sort_int(v, 5);
  CHECK(v[0] == 1 && v[1] == 2 && v[2] == 3 && v[3] == 7 && v[4] == 8);
  double d[] = {0.5, -2, 9, 3, 3, -7, 1};
  datamunge_algorithms_bitonic_sort_double(d, 7);
  for (int k = 1; k < 7; ++k) CHECK(d[k - 1] <= d[k]);

  const int in[] = {3, 1, 4, 2};
  datamunge_algorithms_BitonicTrace t;
  CHECK_OK(datamunge_algorithms_bitonic_sort_trace(in, 4, &t));
  CHECK(t.step_count == 6 && t.stages == 3 && t.size == 4);
  CHECK(t.output[0] == 1 && t.output[3] == 4 && in[0] == 3);
  CHECK(t.steps[0].first_before == 3 && t.steps[0].second_before == 1 && !t.steps[0].swapped); /* left half descends */
  datamunge_algorithms_BitonicTrace_free(&t);
  return check_finish();
}
