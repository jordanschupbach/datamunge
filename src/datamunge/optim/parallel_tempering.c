/** @file parallel_tempering.c
 *  @brief Parallel tempering sweeps and exchanges (C port of the former parallel_tempering.cpp).
 *
 *  std::normal_distribution / std::uniform_real_distribution are replaced by
 *  datamunge_random_normal / datamunge_random_uniform01 on the same MT19937-64 stream. */
#include <datamunge/base/alloc.h>
#include <datamunge/optim/parallel_tempering.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

datamunge_optim_ParallelTemperingOptions datamunge_optim_ParallelTemperingOptions_default(void) {
  datamunge_optim_ParallelTemperingOptions o;
  o.num_replicas = 10;
  o.initial_temperature = 10.0;
  o.final_temperature = 0.1;
  o.step_std_dev = 1.0;
  o.swap_interval = 10;
  o.max_sweeps = 2000;
  o.seed = 42;
  return o;
}

void datamunge_optim_TemperingHistory_free(datamunge_optim_TemperingHistory* history) {
  if (!history) return;
  datamunge_free(history->temperatures);
  datamunge_free(history->accepted);
  datamunge_free(history->value);
  datamunge_free(history->replica);
  datamunge_free(history->best_value);
  datamunge_free(history->swaps);
  memset(history, 0, sizeof *history);
}

#define PT_NO_MEMORY() datamunge_error(DATAMUNGE_NO_MEMORY, "ParallelTempering: out of memory")

/** @brief Grows the per-sweep tables to @p cap sweeps of @p r slots. */
static datamunge_status grow_sweeps(datamunge_optim_TemperingHistory* h, size_t cap, size_t r) {
  void* p;
  if (cap > (size_t)-1 / sizeof(double) / r) return PT_NO_MEMORY();
  if (!(p = datamunge_realloc(h->accepted, cap * r))) return PT_NO_MEMORY();
  h->accepted = (unsigned char*)p;
  if (!(p = datamunge_realloc(h->value, cap * r * sizeof(double)))) return PT_NO_MEMORY();
  h->value = (double*)p;
  if (!(p = datamunge_realloc(h->replica, cap * r * sizeof(size_t)))) return PT_NO_MEMORY();
  h->replica = (size_t*)p;
  if (!(p = datamunge_realloc(h->best_value, cap * sizeof(double)))) return PT_NO_MEMORY();
  h->best_value = (double*)p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_ParallelTempering_optimize(const datamunge_optim_ParallelTemperingOptions* options,
                                                             const datamunge_optim_ArbitraryFunction* function,
                                                             double* coordinates, size_t n, double* value,
                                                             datamunge_optim_TemperingHistory* history) {
  const datamunge_optim_ParallelTemperingOptions o = *options;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source source;
  size_t R, i, j, sweep, sweep_cap = 0, swap_cap = 0;
  double t_min, t_max, best_value;
  double *temperature = NULL, *storage = NULL, *current_value, *best, *candidate, **current = NULL;
  size_t* identity = NULL;
  unsigned char* accepted_now = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (history) memset(history, 0, sizeof *history);
  if (o.num_replicas < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParallelTempering: num_replicas must be at least 2");
  if (o.final_temperature <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParallelTempering: final_temperature must be positive");
  if (o.initial_temperature <= o.final_temperature)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ParallelTempering: initial_temperature must exceed final_temperature");
  if (o.step_std_dev <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParallelTempering: step_std_dev must be positive");
  if (o.swap_interval < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParallelTempering: swap_interval must be at least 1");

  datamunge_random_MersenneTwister64_seed(&engine, o.seed);
  source = datamunge_random_MersenneTwister64_source(&engine);
  R = o.num_replicas;
  t_min = o.final_temperature;
  t_max = o.initial_temperature;
  if (R > (size_t)-1 / sizeof(double) / (n + 2) - 2) return PT_NO_MEMORY();
  temperature = (double*)datamunge_alloc(R * sizeof(double));
  identity = (size_t*)datamunge_alloc(R * sizeof(size_t));
  accepted_now = (unsigned char*)datamunge_alloc(R);
  current = (double**)datamunge_alloc(R * sizeof(double*));
  /* R replica states + spare candidate + best, then R values */
  storage = (double*)datamunge_alloc(((R + 2) * n + R + 1) * sizeof(double));
  if (!temperature || !identity || !accepted_now || !current || !storage) {
    st = PT_NO_MEMORY();
    goto done;
  }
  /* Geometric ladder: slot 0 = t_max (hottest), slot R-1 = t_min (coldest); fixed for the run. */
  for (i = 0; i < R; ++i) {
    const double exponent = (double)i / (double)(R - 1);
    temperature[i] = t_max * pow(t_min / t_max, exponent);
  }
  if (history) {
    if (!(history->temperatures = (double*)datamunge_alloc(R * sizeof(double)))) {
      st = PT_NO_MEMORY();
      goto done;
    }
    memcpy(history->temperatures, temperature, R * sizeof(double));
    history->num_replicas = R;
  }
  for (i = 0; i < R; ++i) {
    identity[i] = i;
    accepted_now[i] = 0;
    current[i] = storage + i * n;
    if (n) memcpy(current[i], coordinates, n * sizeof(double));
  }
  candidate = storage + R * n;
  best = candidate + n;
  current_value = best + n;
  for (i = 0; i < R; ++i)
    if ((st = function->evaluate(function->self, current[i], n, &current_value[i])) != DATAMUNGE_OK) goto done;
  if (n) memcpy(best, coordinates, n * sizeof(double));
  best_value = current_value[0];
  for (i = 1; i < R; ++i)
    if (current_value[i] < best_value) {
      if (n) memcpy(best, current[i], n * sizeof(double));
      best_value = current_value[i];
    }

  for (sweep = 0; sweep < o.max_sweeps; ++sweep) {
    /* 1. Independent Metropolis update of each slot at its own temperature. */
    for (i = 0; i < R; ++i) {
      const double t_i = temperature[i];
      const double step = o.step_std_dev * sqrt(t_i / t_min);
      double candidate_value = 0.0, delta;
      int accept;
      for (j = 0; j < n; ++j) {
        double z = 0.0;
        if ((st = datamunge_random_normal(&source, &z)) != DATAMUNGE_OK) goto done;
        candidate[j] = current[i][j] + step * z;
      }
      if ((st = function->evaluate(function->self, candidate, n, &candidate_value)) != DATAMUNGE_OK) goto done;
      delta = candidate_value - current_value[i];
      accept = delta < 0.0;
      if (!accept) {
        double u = 0.0;
        if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
        accept = u < exp(-delta / (t_i < 1e-12 ? 1e-12 : t_i));
      }
      accepted_now[i] = (unsigned char)(accept ? 1 : 0);
      if (accept) {
        double* t = current[i];
        current[i] = candidate;
        candidate = t;
        current_value[i] = candidate_value;
        if (current_value[i] < best_value) {
          if (n) memcpy(best, current[i], n * sizeof(double));
          best_value = current_value[i];
        }
      }
    }
    /* 2. Every swap_interval sweeps, attempt an exchange for every adjacent pair. */
    if ((sweep + 1) % o.swap_interval == 0) {
      for (i = 0; i + 1 < R; ++i) {
        const double t_i = temperature[i];
        const double t_next = temperature[i + 1];
        const double log_accept = (1.0 / t_i - 1.0 / t_next) * (current_value[i] - current_value[i + 1]);
        const double e = exp(log_accept);
        const double accept_prob = e < 1.0 ? e : 1.0;
        double u = 0.0;
        int exchanged;
        if ((st = datamunge_random_uniform01(&source, &u)) != DATAMUNGE_OK) goto done;
        exchanged = u < accept_prob;
        if (exchanged) {
          double* ts = current[i];
          double tv = current_value[i];
          size_t ti = identity[i];
          current[i] = current[i + 1];
          current[i + 1] = ts;
          current_value[i] = current_value[i + 1];
          current_value[i + 1] = tv;
          identity[i] = identity[i + 1];
          identity[i + 1] = ti;
        }
        if (history) {
          datamunge_optim_SwapAttempt* s;
          if (history->swap_count == swap_cap) {
            size_t next = swap_cap ? 2 * swap_cap : 64;
            void* p;
            if (next > (size_t)-1 / sizeof(datamunge_optim_SwapAttempt)) {
              st = PT_NO_MEMORY();
              goto done;
            }
            if (!(p = datamunge_realloc(history->swaps, next * sizeof(datamunge_optim_SwapAttempt)))) {
              st = PT_NO_MEMORY();
              goto done;
            }
            history->swaps = (datamunge_optim_SwapAttempt*)p;
            swap_cap = next;
          }
          s = &history->swaps[history->swap_count++];
          s->sweep = sweep;
          s->slot = i;
          s->probability = accept_prob;
          s->accepted = exchanged;
        }
      }
    }
    if (history) {
      const size_t k = history->sweeps;
      if (k == sweep_cap) {
        size_t next = sweep_cap ? 2 * sweep_cap : 64;
        if (next > o.max_sweeps) next = o.max_sweeps;
        if ((st = grow_sweeps(history, next, R)) != DATAMUNGE_OK) goto done;
        sweep_cap = next;
      }
      memcpy(history->accepted + k * R, accepted_now, R);
      memcpy(history->value + k * R, current_value, R * sizeof(double));
      memcpy(history->replica + k * R, identity, R * sizeof(size_t));
      history->best_value[k] = best_value;
      history->sweeps = k + 1;
    }
  }
  if (n) memcpy(coordinates, best, n * sizeof(double));
  *value = best_value;
done:
  datamunge_free(temperature);
  datamunge_free(identity);
  datamunge_free(accepted_now);
  datamunge_free(current);
  datamunge_free(storage);
  return st;
}
