/** @file simulated_annealing.c
 *  @brief Simulated annealing loop (C port of the former simulated_annealing.cpp).
 *
 *  std::normal_distribution / std::uniform_real_distribution are replaced by
 *  datamunge_random_normal / datamunge_random_uniform01 on the same MT19937-64 stream. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/simulated_annealing.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_SimulatedAnnealingOptions datamunge_optim_SimulatedAnnealingOptions_default(void) {
  datamunge_optim_SimulatedAnnealingOptions o;
  o.initial_temperature = 10.0;
  o.cooling_rate = 0.98;
  o.max_iterations = 10000;
  o.step_std_dev = 1.0;
  o.seed = 42;
  return o;
}

void datamunge_optim_AnnealingHistory_free(datamunge_optim_AnnealingHistory* history) {
  if (!history) return;
  datamunge_free(history->temperature);
  datamunge_free(history->proposal_value);
  datamunge_free(history->current_value);
  datamunge_free(history->best_value);
  datamunge_free(history->accepted);
  memset(history, 0, sizeof *history);
}

/** @brief Grows the five history arrays to hold @p cap entries. */
static datamunge_status grow(datamunge_optim_AnnealingHistory* h, size_t cap) {
  double* p;
  unsigned char* a;
  if (cap > (size_t)-1 / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "SimulatedAnnealing: out of memory");
#define DM_GROW(field)                                                                    \
  p = (double*)datamunge_realloc(h->field, cap * sizeof(double));                         \
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "SimulatedAnnealing: out of memory"); \
  h->field = p;
  DM_GROW(temperature)
  DM_GROW(proposal_value)
  DM_GROW(current_value)
  DM_GROW(best_value)
#undef DM_GROW
  a = (unsigned char*)datamunge_realloc(h->accepted, cap);
  if (!a) return datamunge_error(DATAMUNGE_NO_MEMORY, "SimulatedAnnealing: out of memory");
  h->accepted = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SimulatedAnnealing_optimize(const datamunge_optim_SimulatedAnnealingOptions* options,
                                                              const datamunge_optim_ArbitraryFunction* function,
                                                              double* coordinates, size_t n, double* value,
                                                              datamunge_optim_AnnealingHistory* history) {
  const datamunge_optim_SimulatedAnnealingOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  double *base, *current, *best, *candidate, *t;
  double current_value = 0.0, best_value, temperature;
  size_t iter, j, cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (history) memset(history, 0, sizeof *history);
  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  if (n > (size_t)-1 / sizeof(double) / 3 - 1)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "SimulatedAnnealing: out of memory");
  base = (double*)datamunge_alloc((3 * n + 1) * sizeof(double));
  if (!base) return datamunge_error(DATAMUNGE_NO_MEMORY, "SimulatedAnnealing: out of memory");
  current = base;
  best = current + n;
  candidate = best + n;
  if (n) memcpy(current, coordinates, n * sizeof(double));
  if ((st = function->evaluate(function->self, current, n, &current_value)) != DATAMUNGE_OK) goto done;
  if (n) memcpy(best, current, n * sizeof(double));
  best_value = current_value;

  temperature = o.initial_temperature;
  for (iter = 0; iter < o.max_iterations; ++iter) {
    double candidate_value = 0.0, delta;
    int accept;
    for (j = 0; j < n; ++j) {
      double z = 0.0;
      if ((st = datamunge_random_normal(&source, &z)) != DATAMUNGE_OK) goto done;
      candidate[j] = current[j] + o.step_std_dev * z;
    }
    if ((st = function->evaluate(function->self, candidate, n, &candidate_value)) != DATAMUNGE_OK) goto done;
    delta = candidate_value - current_value;
    accept = delta < 0.0;
    if (!accept) {
      double u = 0.0;
      if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
      accept = u < exp(-delta / (temperature < 1e-12 ? 1e-12 : temperature));
    }
    if (accept) {
      t = current;
      current = candidate;
      candidate = t;
      current_value = candidate_value;
      if (current_value < best_value) {
        if (n) memcpy(best, current, n * sizeof(double));
        best_value = current_value;
      }
    }
    if (history) {
      if (history->size == cap) {
        size_t next = cap ? 2 * cap : 64;
        if (next > o.max_iterations) next = o.max_iterations;
        if ((st = grow(history, next)) != DATAMUNGE_OK) goto done;
        cap = next;
      }
      history->temperature[history->size] = temperature;
      history->proposal_value[history->size] = candidate_value;
      history->current_value[history->size] = current_value;
      history->best_value[history->size] = best_value;
      history->accepted[history->size] = (unsigned char)(accept ? 1 : 0);
      ++history->size;
    }
    temperature *= o.cooling_rate;
  }
  if (n) memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(base);
  return st;
}
