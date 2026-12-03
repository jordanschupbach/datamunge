/** @file grasp.c
 *  @brief GRASP over type-erased states (see grasp.h). The restricted-candidate pick draws
 *         datamunge_random_uniform_u64() (replaces std::uniform_int_distribution), a shuffled descent
 *         order is a Fisher-Yates pass over datamunge_random_uniform_u64() (replaces std::shuffle) and
 *         the alpha choice is a cumulative-weight roulette over datamunge_random_uniform01() (replaces
 *         std::discrete_distribution; a single alpha takes no draw). */
#include <datamunge/optim/grasp.h>

#include <datamunge/base/alloc.h>

#include "neighborhood_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static const char k_nonfinite[] = "Neighborhood loss must be finite";
static const double k_default_alphas[1] = {0.3};

datamunge_optim_GraspOptions datamunge_optim_GraspOptions_default(void) {
  datamunge_optim_GraspOptions o;
  o.local = datamunge_optim_VariableNeighborhoodOptions_default();
  o.alphas = k_default_alphas;
  o.alpha_count = 1;
  o.adaptation_interval = 8;
  return o;
}

void datamunge_optim_GraspResult_free(datamunge_optim_GraspResult* result) {
  if (!result) return;
  datamunge_optim_NeighborhoodResult_free(&result->search);
  datamunge_free(result->alpha_probabilities);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_optim_grasp_choose(const double* costs, size_t count, double alpha,
                                              datamunge_random_Source* rng, size_t* index, int* has_index) {
  double best, worst, threshold;
  size_t i, eligible = 0;
  uint64_t pick = 0;
  *has_index = 0;
  *index = 0;
  if (!(alpha >= 0 && alpha <= 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP alpha must be in [0, 1]");
  if (count == 0) return DATAMUNGE_OK;
  best = costs[0];
  worst = best;
  for (i = 0; i < count; ++i) {
    const double c = costs[i];
    if (!isfinite(c)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GRASP heuristic must be finite");
    best = c < best ? c : best;
    worst = worst < c ? c : worst;
  }
  threshold = nb_lerp(best, worst, alpha);
  for (i = 0; i < count; ++i)
    if (costs[i] <= threshold) ++eligible;
  if (eligible == 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "GRASP restricted candidate list is empty");
  DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)(eligible - 1), &pick));
  for (i = 0; i < count; ++i) {
    if (!(costs[i] <= threshold)) continue;
    if (pick == 0) break;
    --pick;
  }
  *index = i;
  *has_index = 1;
  return DATAMUNGE_OK;
}

/** @brief One shared evaluator, budget and incumbent (C++ detail::NeighborhoodBudget). */
typedef struct Budget {
  const datamunge_optim_NeighborhoodObjective* objective; /**< Loss. */
  size_t cap;                                             /**< Maximum evaluations. */
  datamunge_optim_NeighborhoodResult result;              /**< Incumbent and work. */
} Budget;

/** @brief Scores @p point, counts the call and updates the incumbent. */
static datamunge_status budget_evaluate(Budget* b, const void* point, double* out) {
  double value = 0;
  DATAMUNGE_TRY(nb_score(b->objective, point, k_nonfinite, &value));
  ++b->result.evaluations;
  if (value < b->result.value) DATAMUNGE_TRY(nb_set_best(&b->result, point, value));
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Exhausts first-improvement scans of the neighborhoods in @p order, restarting at the first
 *         after an improvement (C++ detail::descend; same as variable_neighborhood_search.c). */
static datamunge_status descend(Budget* b, void** current, double* current_value,
                                const datamunge_optim_NeighborhoodScan* scan, const size_t* order, size_t n,
                                datamunge_random_Source* rng) {
  const datamunge_optim_ObjectType* type = &b->result.type;
  size_t k = 0;
  while (k < n && b->result.evaluations < b->cap) {
    int improved = 0;
    void* cursor = NULL;
    void* replaced = NULL;
    datamunge_status st = scan->open(scan->user, *current, order[k], rng, &cursor);
    if (st != DATAMUNGE_OK) return st;
    for (;;) {
      const void* move = NULL;
      void* candidate = NULL;
      double value = 0;
      st = scan->next(scan->user, cursor, &move);
      if (st != DATAMUNGE_OK || !move) break;
      if (b->result.evaluations == b->cap) break;
      st = datamunge_optim_object_clone(type, *current, &candidate);
      if (st == DATAMUNGE_OK) st = scan->apply(scan->user, candidate, move);
      if (st == DATAMUNGE_OK) st = budget_evaluate(b, candidate, &value);
      if (st == DATAMUNGE_OK && value < *current_value) {
        replaced = *current; /* destroyed after the scan closes */
        *current = candidate;
        *current_value = value;
        ++b->result.accepted;
        improved = 1;
        break;
      }
      datamunge_optim_object_delete(type, candidate);
      if (st != DATAMUNGE_OK) break;
    }
    scan->close(scan->user, cursor);
    datamunge_optim_object_delete(type, replaced);
    if (st != DATAMUNGE_OK) return st;
    k = improved ? 0 : k + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Picks index i with probability weights[i] / total: the first i whose running sum exceeds
 *         uniform01() * total (the last index if none does); a single weight takes no draw. */
static datamunge_status roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0, u = 0, acc = 0;
  size_t i;
  if (size == 1) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  for (i = 0; i < size; ++i) total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (i = 0; i < size; ++i) {
    acc += weights[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

/** @brief Constructs a state for @p alpha into new storage; *state is NULL without one. */
static datamunge_status construct_state(const datamunge_optim_ObjectType* type,
                                        const datamunge_optim_GraspConstruct* construct, double alpha,
                                        datamunge_random_Source* rng, void** state) {
  int has_state = 0;
  datamunge_status st;
  void* storage = datamunge_optim_object_alloc(type);
  *state = NULL;
  if (!storage) return datamunge_optim_object_no_memory();
  st = construct->construct(construct->user, alpha, rng, storage, &has_state);
  if (st != DATAMUNGE_OK || !has_state) {
    if (st != DATAMUNGE_OK && has_state && type->destroy) type->destroy(type->ctx, storage);
    datamunge_optim_object_release(storage);
    return st;
  }
  *state = storage;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_grasp_search(const datamunge_optim_ObjectType* state_type, const void* initial,
                                              const datamunge_optim_NeighborhoodObjective* objective,
                                              const datamunge_optim_GraspConstruct* construct,
                                              const datamunge_optim_NeighborhoodScan* scan,
                                              const datamunge_optim_GraspRelink* relink,
                                              const datamunge_optim_GraspOptions* o, datamunge_random_Source* rng,
                                              datamunge_optim_GraspResult* out) {
  const datamunge_optim_VariableNeighborhoodOptions* local = &o->local;
  const size_t n = o->alpha_count;
  Budget b;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source own;
  void* current = NULL;
  size_t* order = NULL;
  double* weights = NULL;  /* n selection weights, then n means */
  size_t* uses = NULL;
  double value = 0;
  size_t starts = 0, i;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  {
    int valid = local->evaluations != 0 && local->neighborhoods != 0 && n != 0;
    for (i = 0; valid && i < n; ++i) valid = o->alphas[i] >= 0 && o->alphas[i] <= 1;
    if (!valid) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid GRASP evaluation cap or construction controls");
  }
  memset(&b, 0, sizeof b);
  b.objective = objective;
  b.cap = local->evaluations;
  b.result.type = *state_type;
  b.result.value = INFINITY;
  b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_BUDGET;
  st = datamunge_optim_object_clone(state_type, initial, &b.result.best);
  if (st != DATAMUNGE_OK) goto done;
  rng = nb_stream(rng, local->seed, &engine, &own);
  if (local->neighborhoods <= SIZE_MAX / sizeof(size_t))
    order = (size_t*)datamunge_alloc(local->neighborhoods * sizeof(size_t));
  if (n <= SIZE_MAX / (2 * sizeof(double))) {
    weights = (double*)datamunge_alloc(2 * n * sizeof(double));
    uses = (size_t*)datamunge_alloc(n * sizeof(size_t));
  }
  if (!order || !weights || !uses) {
    st = datamunge_optim_object_no_memory();
    goto done;
  }
  for (i = 0; i < n; ++i) {
    weights[i] = 1;
    weights[n + i] = 0;
    uses[i] = 0;
  }
  st = datamunge_optim_object_clone(state_type, initial, &current);
  if (st == DATAMUNGE_OK) st = budget_evaluate(&b, current, &value);
  if (st == DATAMUNGE_OK) st = nb_descent_order(order, local->neighborhoods, local->shuffle_order, rng);
  if (st == DATAMUNGE_OK) st = descend(&b, &current, &value, scan, order, local->neighborhoods, rng);
  datamunge_optim_object_delete(state_type, current);
  current = NULL;
  if (st != DATAMUNGE_OK) goto done;

  while (b.result.evaluations < b.cap) {
    double* means = weights + n;
    size_t alpha_index = 0;
    void* guide = NULL;
    st = roulette(rng, weights, n, &alpha_index);
    if (st == DATAMUNGE_OK) st = construct_state(state_type, construct, o->alphas[alpha_index], rng, &current);
    if (st != DATAMUNGE_OK) goto done;
    if (!current) {
      b.result.stop = DATAMUNGE_OPTIM_NEIGHBORHOOD_STOP_NO_MOVE;
      break;
    }
    ++starts;
    if (relink) st = datamunge_optim_object_clone(state_type, b.result.best, &guide);
    if (st == DATAMUNGE_OK) st = budget_evaluate(&b, current, &value);
    if (st == DATAMUNGE_OK) st = nb_descent_order(order, local->neighborhoods, local->shuffle_order, rng);
    if (st == DATAMUNGE_OK) st = descend(&b, &current, &value, scan, order, local->neighborhoods, rng);
    if (st == DATAMUNGE_OK && relink && b.result.evaluations < b.cap) {
      int reached = 0;
      if (relink->set_guide) relink->set_guide(relink->forward.user, guide);
      st = datamunge_optim_relink(&current, guide, objective, &relink->distance, &relink->forward, b.cap, rng,
                                  &b.result, &reached);
    }
    datamunge_optim_object_delete(state_type, guide);
    datamunge_optim_object_delete(state_type, current);
    current = NULL;
    if (st != DATAMUNGE_OK) goto done;
    if (n == 1 || o->adaptation_interval == 0) continue;

    {
      const size_t count = ++uses[alpha_index];
      double best = INFINITY, worst = -INFINITY, spread;
      means[alpha_index] = nb_lerp(means[alpha_index], value, 1.0 / (double)count);
      if (starts % o->adaptation_interval != 0) continue;
      for (i = 0; i < n; ++i) {
        if (uses[i] == 0) continue;
        best = means[i] < best ? means[i] : best;
        worst = worst < means[i] ? means[i] : worst;
      }
      spread = worst / 2 - best / 2;
      if (spread > 0) {
        for (i = 0; i < n; ++i) {
          double relative;
          if (uses[i] == 0) continue;
          relative = (means[i] / 2 - best / 2) / spread;
          weights[i] = 1 / pow(1 + relative, 4);
        }
      }
    }
  }

  {
    double total = 0;
    double* probabilities = (double*)datamunge_alloc(n * sizeof(double));
    if (!probabilities) {
      st = datamunge_optim_object_no_memory();
      goto done;
    }
    for (i = 0; i < n; ++i) total += weights[i];
    for (i = 0; i < n; ++i) probabilities[i] = weights[i] / total;
    out->alpha_probabilities = probabilities;
  }

done:
  datamunge_free(order);
  datamunge_free(weights);
  datamunge_free(uses);
  if (st != DATAMUNGE_OK) {
    datamunge_optim_NeighborhoodResult_free(&b.result);
    return st;
  }
  out->search = b.result;
  out->alpha_count = n;
  out->constructions = starts;
  return DATAMUNGE_OK;
}
