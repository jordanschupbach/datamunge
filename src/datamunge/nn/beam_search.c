/** @file beam_search.c
 *  @brief Native beam traversal, normalization and bounded ranking. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/beam_search.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Candidate ranking metadata borrowing tokens from the current beam. */
typedef struct Candidate {
  datamunge_nn_BeamPrefix prefix;
  size_t index;
  double score;
  int token; /* -1 means the prefix is carried without a new token. */
} Candidate;

/** @brief Compare score first, then token sequence, then append order. */
static bool better(const Candidate* a, const Candidate* b) {
  if (a->score != b->score)
    return a->score > b->score;
  const size_t an = a->prefix.count + (a->token >= 0);
  const size_t bn = b->prefix.count + (b->token >= 0);
  const size_t common = an < bn ? an : bn;
  for (size_t i = 0; i < common; ++i) {
    const int x = i < a->prefix.count ? a->prefix.tokens[i] : a->token;
    const int y = i < b->prefix.count ? b->prefix.tokens[i] : b->token;
    if (x != y) return x < y;
  }
  return an == bn ? a->index < b->index : an < bn;
}

/** @brief Bounded maximum-of-worst heap and per-step append position. */
typedef struct Ranking {
  Candidate* heap;
  Candidate local[16];
  size_t width, count, capacity, next_index;
} Ranking;

/** @brief Move the worst retained candidate to the root. */
static void sift_down(Candidate* heap, size_t count, Candidate root) {
  size_t parent = 0;
  while (parent < count / 2) {
    size_t child = 2 * parent + 1;
    if (child + 1 < count && better(heap + child, heap + child + 1))
      ++child;
    if (!better(&root, heap + child))
      break;
    heap[parent] = heap[child];
    parent = child;
  }
  heap[parent] = root;
}

/** @brief Remember the candidate only when it belongs in the top width. */
static datamunge_status rank_candidate(Ranking* rank, Candidate entry) {
  if (rank->next_index == SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "beam candidate count overflow");
  entry.index = rank->next_index++;
  if (rank->count == rank->width) {
    if (better(&entry, rank->heap))
      sift_down(rank->heap, rank->count, entry);
    return DATAMUNGE_OK;
  }
  if (rank->count == rank->capacity) {
    const size_t max = SIZE_MAX / sizeof *rank->heap;
    const size_t limit = rank->width < max ? rank->width : max;
    if (rank->capacity == limit)
      return datamunge_error(DATAMUNGE_OVERFLOW, "beam candidate workspace overflow");
    const size_t alloc = rank->capacity > limit / 2 ? limit : rank->capacity * 2;
    Candidate* heap = rank->heap == rank->local ? datamunge_alloc(alloc * sizeof *heap) :
        datamunge_realloc(rank->heap, alloc * sizeof *heap);
    if (!heap)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "beam candidate workspace");
    if (rank->heap == rank->local)
      memcpy(heap, rank->local, rank->count * sizeof *heap);
    rank->heap = heap;
    rank->capacity = alloc;
  }
  size_t index = rank->count++;
  while (index) {
    const size_t parent = (index - 1) / 2;
    if (!better(rank->heap + parent, &entry))
      break;
    rank->heap[index] = rank->heap[parent];
    index = parent;
  }
  rank->heap[index] = entry;
  return DATAMUNGE_OK;
}

/** @brief One parent awaiting its logits. */
typedef struct Expansion {
  Ranking* rank;
  datamunge_nn_BeamPrefix prefix;
  int eos;
  bool emitted;
} Expansion;

/** @brief Validate and normalize finite logits before appending children in token order. */
static datamunge_status emit_logits(
    void* user, const double* logits, size_t count, datamunge_nn_BeamAppend append, void* payload) {
  Expansion* expansion = user;
  if (expansion->emitted || !append || !logits || (size_t)expansion->eos >= count || count > INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid beam decoder logits");

  double largest = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(logits[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid beam decoder logits");
    if (logits[i] > largest)
      largest = logits[i];
  }
  double sum = 0;
  for (size_t i = 0; i < count; ++i)
    sum += exp(logits[i] - largest);
  const double log_sum = log(sum);
  expansion->emitted = true;
  for (size_t i = 0; i < count; ++i) {
    const double contribution = (logits[i] - largest) - log_sum;
    const double score = expansion->prefix.log_probability + contribution;
    DATAMUNGE_TRY(append(payload, (int)i, score));
    DATAMUNGE_TRY(rank_candidate(expansion->rank,
        (Candidate){.prefix = expansion->prefix, .score = score, .token = (int)i}));
  }
  return DATAMUNGE_OK;
}

/** @brief Deliver the heap in best-first order to the caller. */
static datamunge_status select_ranked(Ranking* rank, datamunge_nn_BeamSelect select, void* user) {
  size_t local[16];
  size_t* indices = rank->count <= sizeof local / sizeof *local ? local :
      datamunge_alloc(rank->count * sizeof *indices);
  if (!indices)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "beam selection workspace");
  size_t i = rank->count;
  while (i > 1) {
    indices[--i] = rank->heap[0].index;
    sift_down(rank->heap, i, rank->heap[i]);
  }
  indices[0] = rank->heap[0].index;
  const datamunge_status status = select(user, indices, rank->count);
  if (indices != local)
    datamunge_free(indices);
  return status;
}

/** @brief Callback table and bounds for a single beam search. */
typedef struct Beam {
  datamunge_nn_BeamRead read;
  datamunge_nn_BeamDecode decode;
  datamunge_nn_BeamCarry carry;
  datamunge_nn_BeamSelect select;
  void* user;
  int bos, eos, max_steps;
} Beam;

/** @brief Traverse prefixes and promote ranked candidates until the step cap or all-EOS. */
static datamunge_status decode_beam(const Beam* beam, Ranking* rank) {
  size_t parents = 1;
  for (int depth = 0; depth < beam->max_steps; ++depth) {
    rank->count = rank->next_index = 0;
    bool expanded = false;
    for (size_t i = 0; i < parents; ++i) {
      datamunge_nn_BeamPrefix prefix = {0};
      DATAMUNGE_TRY(beam->read(beam->user, i, &prefix));
      if (prefix.count > (size_t)depth || (prefix.count && !prefix.tokens) ||
          isnan(prefix.log_probability) || prefix.log_probability == INFINITY)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid beam prefix");
      const int last = prefix.count ? prefix.tokens[prefix.count - 1] : beam->bos;
      if (prefix.count && last == beam->eos) {
        DATAMUNGE_TRY(beam->carry(beam->user, i));
        DATAMUNGE_TRY(rank_candidate(rank, (Candidate){.prefix = prefix, .score = prefix.log_probability, .token = -1}));
      } else {
        Expansion expansion = {.rank = rank, .prefix = prefix, .eos = beam->eos};
        DATAMUNGE_TRY(beam->decode(beam->user, i, last, emit_logits, &expansion));
        if (!expansion.emitted)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beam decoder did not submit logits");
        expanded = true;
      }
    }
    if (!expanded)
      break;
    DATAMUNGE_TRY(select_ranked(rank, beam->select, beam->user));
    parents = rank->count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_beam_search(
    int bos, int eos, int width, int max_steps, datamunge_nn_BeamRead read,
    datamunge_nn_BeamDecode decode, datamunge_nn_BeamCarry carry, datamunge_nn_BeamSelect select, void* user) {
  if (width <= 0 || max_steps <= 0 || eos < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "beam width, step cap or EOS");
  if (!read || !decode || !carry || !select)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing beam callback");
  Ranking rank = {.width = (size_t)width};
  rank.heap = rank.local;
  rank.capacity = sizeof rank.local / sizeof *rank.local;
  const Beam beam = {read, decode, carry, select, user, bos, eos, max_steps};
  const datamunge_status status = decode_beam(&beam, &rank);
  if (rank.heap != rank.local)
    datamunge_free(rank.heap);
  return status;
}
