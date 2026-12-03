/** @file log_axis.c
 *  @brief Decade ticks for log-transformed axes (log_axis.h).
 */
#include <datamunge/plot/log_axis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdbool.h>
#include <string.h>

void datamunge_plot_AxisTicks_free(datamunge_plot_AxisTicks* t) {
  if (!t) return;
  if (t->labels) {
    for (size_t i = 0; i < t->n; ++i) datamunge_free(t->labels[i]);
  }
  datamunge_free(t->labels);
  datamunge_free(t->positions);
  t->labels = NULL;
  t->positions = NULL;
  t->n = 0;
}

/* Label of m * 10^k (v): fixed decimals for -3 <= k <= 4, else "<m>e<k>". */
static void tick_label(char* buf, size_t size, double v, double m, int k) {
  if (k >= -3 && k <= 4) {
    datamunge_text_snprintf(buf, size, "%.*f", k < 0 ? -k : 0, v);
  } else if (m == 1) {
    const double mant = v / pow(10.0, k);
    if (fabs(mant - 1) < 1e-9) datamunge_text_snprintf(buf, size, "1e%d", k);
    else datamunge_text_snprintf(buf, size, "%de%d", (int)lround(mant), k);
  } else {
    datamunge_text_snprintf(buf, size, "%de%d", (int)m, k);
  }
}

static datamunge_status push_tick(datamunge_plot_AxisTicks* t, size_t* cap, double p, const char* label) {
  if (t->n == *cap) {
    const size_t next = *cap ? *cap * 2 : 16;
    double* pos = (double*)datamunge_realloc(t->positions, next * sizeof *pos);
    if (!pos) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    t->positions = pos;
    char** labels = (char**)datamunge_realloc(t->labels, next * sizeof *labels);
    if (!labels) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    t->labels = labels;
    *cap = next;
  }
  const size_t len = strlen(label);
  char* copy = (char*)datamunge_alloc(len + 1);
  if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memcpy(copy, label, len + 1);
  t->positions[t->n] = p;
  t->labels[t->n] = copy;
  ++t->n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_log10_ticks(double lo, double hi, datamunge_plot_AxisTicks* out) {
  out->positions = NULL;
  out->labels = NULL;
  out->n = 0;
  if (!(lo > 0) || !(hi >= lo) || !isfinite(hi)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "log10_ticks: need 0 < min <= max, finite");
  }
  const double a = log10(lo), b = log10(hi);
  const int k0 = (int)ceil(a - 1e-9), k1 = (int)floor(b + 1e-9);
  const bool fine = k1 - k0 < 2;
  static const double fine_steps[3] = {1, 2, 5};
  static const double coarse_steps[1] = {1};
  const double* steps = fine ? fine_steps : coarse_steps;
  const size_t nsteps = fine ? 3 : 1;
  size_t cap = 0;
  for (int k = (int)floor(a); k <= k1; ++k) {
    for (size_t s = 0; s < nsteps; ++s) {
      const double m = steps[s];
      const double v = m * pow(10.0, k), p = log10(v);
      if (p < a - 1e-9 || p > b + 1e-9) continue;
      char label[64];
      tick_label(label, sizeof label, v, m, k);
      const datamunge_status st = push_tick(out, &cap, p, label);
      if (st != DATAMUNGE_OK) {
        datamunge_plot_AxisTicks_free(out);
        return st;
      }
    }
  }
  return DATAMUNGE_OK;
}
