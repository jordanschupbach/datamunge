/** @file hmm.c
 *  @brief Baum-Welch re-estimation over the C forward-backward pass (see hmm.h). */
#include <datamunge/algorithms/forward_backward.h>
#include <datamunge/algorithms/hmm.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_BaumWelchRun_free(datamunge_algorithms_BaumWelchRun* r) {
  if (!r) return;
  datamunge_free(r->log_likelihood_history);
  memset(r, 0, sizeof *r);
}

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status push_history(datamunge_algorithms_BaumWelchRun* r, size_t* cap, double v) {
  if (r->history_count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    if (next > SIZE_MAX / sizeof(double)) return oom();
    double* grown = (double*)datamunge_realloc(r->log_likelihood_history, next * sizeof(double));
    if (!grown) return oom();
    r->log_likelihood_history = grown;
    *cap = next;
  }
  r->log_likelihood_history[r->history_count++] = v;
  return DATAMUNGE_OK;
}

/** @brief The EM loop; @p acc holds pi(n), a_num(n*n), a_den(n), b_num(n*m), b_den(n), xi(n*n). */
static datamunge_status run(const size_t* const* sequences, const size_t* lengths, size_t count,
                            datamunge_algorithms_BaumWelchModel* model, size_t n, size_t m, size_t max_iterations,
                            double tolerance, double* acc, datamunge_algorithms_BaumWelchRun* out) {
  double* pi_acc = acc;
  double* a_num = pi_acc + n;
  double* a_den = a_num + n * n;
  double* b_num = a_den + n;
  double* b_den = b_num + n * m;
  double* xi = b_den + n;
  const size_t acc_size = n + n * n + n + n * m + n;
  const datamunge_algorithms_HiddenMarkovModel view = {
      model->initial,         model->states,        (const double* const*)model->transition,
      model->transition_widths, model->transition_rows, (const double* const*)model->emission,
      model->emission_widths, model->emission_rows};
  size_t cap = 0;
  double prev_ll = -INFINITY;
  for (size_t iter = 0; iter < max_iterations; ++iter) {
    for (size_t k = 0; k < acc_size; ++k) acc[k] = 0.0;
    double total_ll = 0.0;
    size_t used = 0;
    for (size_t s = 0; s < count; ++s) {
      const size_t* obs = sequences[s];
      const size_t t = lengths[s];
      if (t == 0) continue;
      ++used;
      datamunge_algorithms_ForwardBackwardResult fb;
      memset(&fb, 0, sizeof fb);
      DATAMUNGE_TRY(datamunge_algorithms_forward_backward_work(&view, obs, t, 0, &fb, NULL));
      total_ll += fb.log_likelihood;
      for (size_t i = 0; i < n; ++i) pi_acc[i] += fb.gamma[i];
      for (size_t step = 0; step + 1 < t; ++step) {
        double norm = 0.0;
        const double* alpha = fb.alpha + step * n;
        const double* beta = fb.beta + (step + 1) * n;
        for (size_t i = 0; i < n; ++i)
          for (size_t j = 0; j < n; ++j) {
            xi[i * n + j] = alpha[i] * model->transition[i][j] * model->emission[j][obs[step + 1]] * beta[j];
            norm += xi[i * n + j];
          }
        if (norm > 0.0)
          for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j) {
              const double v = xi[i * n + j] / norm;
              a_num[i * n + j] += v;
              a_den[i] += v;
            }
      }
      for (size_t step = 0; step < t; ++step)
        for (size_t i = 0; i < n; ++i) {
          b_num[i * m + obs[step]] += fb.gamma[step * n + i];
          b_den[i] += fb.gamma[step * n + i];
        }
      datamunge_algorithms_ForwardBackwardResult_free(&fb);
    }
    if (used > 0)
      for (size_t i = 0; i < n; ++i) model->initial[i] = pi_acc[i] / (double)used;
    for (size_t i = 0; i < n; ++i) {
      if (a_den[i] > 0.0)
        for (size_t j = 0; j < n; ++j) model->transition[i][j] = a_num[i * n + j] / a_den[i];
      if (b_den[i] > 0.0)
        for (size_t k = 0; k < m; ++k) model->emission[i][k] = b_num[i * m + k] / b_den[i];
    }
    DATAMUNGE_TRY(push_history(out, &cap, total_ll));
    out->iterations = iter + 1;
    if (total_ll - prev_ll < tolerance && iter > 0) break;
    prev_ll = total_ll;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_baum_welch(const size_t* const* sequences, const size_t* lengths, size_t count,
                                                 datamunge_algorithms_BaumWelchModel* model, size_t max_iterations,
                                                 double tolerance, datamunge_algorithms_BaumWelchRun* out) {
  memset(out, 0, sizeof *out);
  const size_t n = model->states;
  const size_t m = model->emission_rows ? model->emission_widths[0] : 0;
  if (n == 0 || m == 0 || count == 0 || max_iterations == 0) return DATAMUNGE_OK;
  /* pi, a_num, a_den, b_num, b_den and xi. */
  if (n > SIZE_MAX / n / 4 || m > (SIZE_MAX / sizeof(double) - 2 * n * n - 3 * n) / n) return oom();
  const size_t total = 2 * n * n + 3 * n + n * m;
  double* acc = (double*)datamunge_alloc(total * sizeof(double));
  if (!acc) return oom();
  datamunge_algorithms_BaumWelchRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status st = run(sequences, lengths, count, model, n, m, max_iterations, tolerance, acc, &r);
  datamunge_free(acc);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_BaumWelchRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
