/** @file graph_walks_test.c
 *  @brief Exercise native second-order draws, context order and failure cleanup. */

#include <datamunge/nn/graph_walks.h>
#include <float.h>
#include <limits.h>
#include <string.h>

#include "../check.h"

typedef struct random_fixture {
  size_t calls;
  size_t limit;
} random_fixture;

static datamunge_status next(void* user, uint32_t* value) {
  random_fixture* f = user;
  if (f->calls++ >= f->limit)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "draw fixture exhausted");
  *value = UINT32_C(2147483648);
  return DATAMUNGE_OK;
}

int main(void) {
  int64_t                      edges[] = {0, 1, 0, 1, 0, 1, 0, 1, 0};
  const int64_t                shape[] = {3, 3}, flipped[] = {3, -1};
  datamunge_nn_TensorLayout    graph   = {shape, flipped, 2, 2, sizeof edges, DATAMUNGE_NN_INT64};
  datamunge_nn_NodeWalkOptions options = {1, 3, 2, 4.0, .25};
  datamunge_nn_NodeWalkCorpus  corpus  = {0};
  random_fixture               rng     = {0, 6};
  CHECK_OK(datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus));
  CHECK(corpus.walk_rows == 3 && corpus.pair_rows == 18 && rng.calls == 6);
  const int32_t walks[] = {0, 1, 2, 1, 2, 1, 2, 1, 0};
  CHECK(corpus.walks && memcmp(corpus.walks, walks, sizeof walks) == 0);
  const int32_t pairs[] = {0, 1, 0, 2, 1, 0, 1, 2, 2, 0, 2, 1};
  CHECK(corpus.pairs && memcmp(corpus.pairs, pairs, sizeof pairs) == 0);
  CHECK(corpus.draws && corpus.draws[5] == .5 + .5 / 4294967296.);
  datamunge_nn_node_walk_corpus_clear(&corpus);
  CHECK(!corpus.walks && !corpus.pairs && !corpus.draws && corpus.walk_rows == 0);

  rng = (random_fixture){0, 2};
  CHECK(
      datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus) ==
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(rng.calls == 3 && !corpus.walks && !corpus.pairs && !corpus.draws);
  rng.calls = 0;
  edges[1]  = INT64_MAX;
  CHECK(
      datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(rng.calls == 0);
  edges[1] = 0;
  CHECK(
      datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(rng.calls == 0);
  edges[1]  = 1;
  options.q = DBL_TRUE_MIN;
  CHECK(
      datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(rng.calls == 0);
  options = (datamunge_nn_NodeWalkOptions){INT_MAX, INT_MAX, INT_MAX, 1, 1};
  CHECK(
      datamunge_nn_node_walk_corpus(edges, graph, true, options, next, &rng, &corpus) ==
      DATAMUNGE_LENGTH_ERROR);
  CHECK(rng.calls == 0);
  return check_finish();
}
