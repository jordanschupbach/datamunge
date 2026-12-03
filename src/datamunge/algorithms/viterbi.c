/** @file viterbi.c
 *  @brief Log-space Viterbi tables, backpointers and explicit impossibility (C port of viterbi.cpp). */
#include <datamunge/algorithms/viterbi.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

void datamunge_algorithms_ViterbiWork_free(datamunge_algorithms_ViterbiWork* work) {
  if (!work) return;
  datamunge_free(work->states);
  datamunge_free(work->delta);
  datamunge_free(work->predecessor);
  memset(work, 0, sizeof *work);
}

/** @brief log(p), with -infinity for nonpositive (and NaN) weights. */
static double log_mass(double p) { return p > 0 ? log(p) : -INFINITY; }

datamunge_status datamunge_algorithms_viterbi_work(const datamunge_algorithms_HiddenMarkovModel* hmm,
                                                   const size_t* obs, size_t t,
                                                   datamunge_algorithms_ViterbiWork* out) {
  DATAMUNGE_TRY(datamunge_algorithms_hmm_validate(hmm, obs, t));
  const size_t n = hmm->states;
  datamunge_algorithms_ViterbiWork w;
  memset(&w, 0, sizeof w);
  if (!t) {
    w.possible = true;
    *out = w;
    return DATAMUNGE_OK;
  }
  if (!n || t > 1000000 / n || n > 20000000 / n || (t - 1) > 20000000 / (n * n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Viterbi budget");
  const double neg = -INFINITY;
  w.rows = t;
  w.cols = n;
  w.delta = (double*)datamunge_alloc(t * n * sizeof(double));
  w.predecessor = (size_t*)datamunge_alloc(t * n * sizeof(size_t));
  if (!w.delta || !w.predecessor) {
    datamunge_algorithms_ViterbiWork_free(&w);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Viterbi: out of memory");
  }
  for (size_t k = 0; k < t * n; ++k) {
    w.delta[k] = neg;
    w.predecessor[k] = 0;
  }
  for (size_t i = 0; i < n; ++i) w.delta[i] = log_mass(hmm->initial[i]) + log_mass(hmm->emission[i][obs[0]]);
  for (size_t step = 1; step < t; ++step)
    for (size_t j = 0; j < n; ++j) {
      double best = neg;
      size_t arg = 0;
      for (size_t i = 0; i < n; ++i) {
        ++w.transition_terms;
        const double candidate = w.delta[(step - 1) * n + i] + log_mass(hmm->transition[i][j]);
        if (candidate > best) {
          best = candidate;
          arg = i;
        }
      }
      w.delta[step * n + j] = best + log_mass(hmm->emission[j][obs[step]]);
      w.predecessor[step * n + j] = arg;
    }
  double best = neg;
  size_t last = 0;
  for (size_t i = 0; i < n; ++i)
    if (w.delta[(t - 1) * n + i] > best) {
      best = w.delta[(t - 1) * n + i];
      last = i;
    }
  w.log_probability = best;
  if (best == neg) {
    *out = w;
    return DATAMUNGE_OK;
  }
  w.states = (size_t*)datamunge_alloc(t * sizeof(size_t));
  if (!w.states) {
    datamunge_algorithms_ViterbiWork_free(&w);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Viterbi: out of memory");
  }
  w.possible = true;
  w.state_count = t;
  w.states[t - 1] = last;
  for (size_t step = t - 1; step > 0; --step) w.states[step - 1] = w.predecessor[step * n + w.states[step]];
  *out = w;
  return DATAMUNGE_OK;
}
