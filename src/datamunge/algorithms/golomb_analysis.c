/** @file golomb_analysis.c
 *  @brief Geometric-source expectations, length tables and length plot (see golomb_analysis.h). */
#include <datamunge/algorithms/golomb_analysis.h>
#include <datamunge/algorithms/golomb_coding.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdint.h>

datamunge_status datamunge_algorithms_golomb_geometric_expected(double a, int M, double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(M));
  if (!isfinite(a) || a < 0 || a >= 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric tail ratio must be in [0,1)");
  if (a == 0) {
    size_t bits = 0;
    DATAMUNGE_TRY(datamunge_algorithms_golomb_code_length(0, M, &bits));
    *out = (double)bits;
    return DATAMUNGE_OK;
  }
  const double loga = log(a);
  *out = datamunge_algorithms_golomb_width(M) +
         exp((double)datamunge_algorithms_golomb_cutoff(M) * loga) / (-expm1((double)M * loga));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_geometric_table(double a, const int* parameters, size_t count,
                                                            size_t window, double* out) {
  double unused = 0;
  DATAMUNGE_TRY(datamunge_algorithms_golomb_geometric_expected(a, 1, &unused));
  if (!window) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric window must be positive");
  for (size_t k = 0; k < count; ++k) DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(parameters[k]));
  for (size_t k = 0; k < count; ++k) {
    const int M = parameters[k];
    double weight = 1, sum = 0, mass = 0;
    for (size_t n = 0; n < window; ++n) {
      size_t bits = 0;
      DATAMUNGE_TRY(datamunge_algorithms_golomb_code_length(n, M, &bits));
      sum += weight * (double)bits;
      mass += weight;
      weight *= a;
    }
    double full = 0;
    DATAMUNGE_TRY(datamunge_algorithms_golomb_geometric_expected(a, M, &full));
    out[k] = M;
    out[count + k] = full;
    out[2 * count + k] = sum / mass;
    out[3 * count + k] = pow(a, (double)window);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_length_table(const uint64_t* values, size_t nvalues, const int* parameters,
                                                         size_t nparameters, double** out, size_t* rows) {
  *out = NULL;
  *rows = 0;
  for (size_t k = 0; k < nparameters; ++k) DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(parameters[k]));
  if (nvalues == 0 || nparameters == 0) return DATAMUNGE_OK;
  if (nparameters > SIZE_MAX / nvalues || nvalues * nparameters > SIZE_MAX / (5 * sizeof(double)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Golomb length table");
  const size_t n = nvalues * nparameters;
  double* t = (double*)datamunge_alloc(5 * n * sizeof(double));
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "Golomb length table");
  size_t r = 0;
  for (size_t i = 0; i < nvalues; ++i)
    for (size_t k = 0; k < nparameters; ++k, ++r) {
      const uint64_t v = values[i];
      const int M = parameters[k];
      size_t bits = 0;
      const datamunge_status s = datamunge_algorithms_golomb_code_length(v, M, &bits);
      if (s != DATAMUNGE_OK) {
        datamunge_free(t);
        return s;
      }
      t[r] = (double)v;
      t[n + r] = M;
      t[2 * n + r] = (double)bits;
      t[3 * n + r] = (double)(v / (uint64_t)M) + 1;
      t[4 * n + r] = (double)datamunge_algorithms_golomb_payload(v, M);
    }
  *out = t;
  *rows = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_golomb_length_plot(datamunge_plot_PlotBuilder* p, const uint64_t* values,
                                                        size_t nvalues, const int* parameters, size_t nparameters) {
  if (nvalues == 0 || nparameters == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Golomb plot needs values and parameters");
  for (size_t k = 0; k < nparameters; ++k) DATAMUNGE_TRY(datamunge_algorithms_golomb_parameter(parameters[k]));
  static const datamunge_plot_RGB colors[4] = {
      {37, 99, 235, 1.0}, {220, 38, 38, 1.0}, {5, 150, 105, 1.0}, {202, 138, 4, 1.0}};
  double* x = (double*)datamunge_alloc(2 * nvalues * sizeof(double));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "Golomb length plot");
  double* y = x + nvalues;
  for (size_t i = 0; i < nvalues; ++i) x[i] = (double)values[i];
  double maximum = 0;
  datamunge_status s = DATAMUNGE_OK;
  for (size_t j = 0; j < nparameters && s == DATAMUNGE_OK; ++j) {
    for (size_t i = 0; i < nvalues && s == DATAMUNGE_OK; ++i) {
      size_t bits = 0;
      s = datamunge_algorithms_golomb_code_length(values[i], parameters[j], &bits);
      const double l = (double)bits;
      y[i] = l;
      maximum = maximum < l ? l : maximum;
    }
    if (s != DATAMUNGE_OK) break;
    char label[32];
    const int len = datamunge_text_snprintf(label, sizeof label, "M=%d", parameters[j]);
    s = datamunge_plot_line(p, x, nvalues, y, nvalues, datamunge_text_n(label, (size_t)len), colors[j % 4], 2);
  }
  datamunge_free(x);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                        datamunge_text_of("Golomb codeword length: unary versus remainder")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("nonnegative source value")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("logical codeword bits")));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, maximum * 1.3 + 1);
}
