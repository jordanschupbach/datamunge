/** @file beam_search_test.c
 *  @brief C beam callbacks, finished paths, tie order and decoder failures. */
#include <datamunge/nn/beam_search.h>
#include <stdbool.h>
#include "../check.h"

typedef struct Hypothesis {
  int tokens[4];
  size_t count;
  double score;
} Hypothesis;

typedef struct Beam {
  Hypothesis parents[24], candidates[48];
  size_t count, expanded, pending, copied, selected, parent;
  size_t vocabulary;
  bool broken;
} Beam;

static datamunge_status read_parent(void* user, size_t i, datamunge_nn_BeamPrefix* out) {
  const Beam* beam = user;
  CHECK(i < beam->count);
  const Hypothesis* parent = beam->parents + i;
  *out = (datamunge_nn_BeamPrefix){parent->tokens, parent->count, parent->score};
  return DATAMUNGE_OK;
}

static datamunge_status append(void* user, int token, double score) {
  Beam* beam = user;
  Hypothesis child = beam->parents[beam->parent];
  child.tokens[child.count++] = token;
  child.score = score;
  beam->candidates[beam->pending++] = child;
  return DATAMUNGE_OK;
}

static datamunge_status decode(void* user, size_t index, int token,
                               datamunge_nn_BeamEmit emit, void* expansion) {
  Beam* beam = user;
  if (beam->expanded++ == 0)
    CHECK(token == 17);
  beam->parent = index;
  const double logits[24] = {0, beam->broken ? INFINITY : 0};
  return emit(expansion, logits, beam->vocabulary ? beam->vocabulary : 2, append, beam);
}

static datamunge_status carry(void* user, size_t index) {
  Beam* beam = user;
  ++beam->copied;
  beam->candidates[beam->pending++] = beam->parents[index];
  return DATAMUNGE_OK;
}

static datamunge_status select_beam(void* user, const size_t* indices, size_t count) {
  Beam* beam = user;
  for (size_t i = 0; i < count; ++i) {
    CHECK(indices[i] < beam->pending);
    beam->parents[i] = beam->candidates[indices[i]];
  }
  beam->count = count;
  beam->pending = 0;
  ++beam->selected;
  return DATAMUNGE_OK;
}

int main(void) {
  Beam beam = {.count = 1};
  CHECK_OK(datamunge_nn_beam_search(17, 1, 2, 3, read_parent, decode, carry, select_beam, &beam));
  CHECK(beam.count == 2 && beam.expanded == 3 && beam.copied == 2 && beam.selected == 3);
  CHECK(beam.parents[0].count == 1 && beam.parents[0].tokens[0] == 1);
  CHECK(beam.parents[1].count == 3 && beam.parents[1].tokens[0] == 0 && beam.parents[1].tokens[2] == 0);
  CHECK_NEAR(beam.parents[0].score, -log(2), 1e-15);
  CHECK_NEAR(beam.parents[1].score, -3 * log(2), 1e-15);
  Beam wide = {.count = 1, .vocabulary = 24};
  CHECK_OK(datamunge_nn_beam_search(17, 1, 20, 1, read_parent, decode, carry, select_beam, &wide));
  CHECK(wide.count == 20);
  for (size_t i = 0; i < wide.count; ++i)
    CHECK(wide.parents[i].count == 1 && wide.parents[i].tokens[0] == (int)i);
  Beam invalid = {.count = 1, .broken = true};
  CHECK_STATUS(datamunge_nn_beam_search(17, 1, 2, 3, read_parent, decode, carry, select_beam, &invalid),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(invalid.selected == 0 && invalid.pending == 0);
  CHECK_STATUS(datamunge_nn_beam_search(17, 1, 0, 3, read_parent, decode, carry, select_beam, &invalid),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
