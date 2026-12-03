/* C tests for datamunge/stats/spectral_density.h. */
#include <datamunge/stats/spectral_density.h>

#include "../check.h"

static datamunge_stats_WelchOptions welch_defaults(void) {
  datamunge_stats_WelchOptions o = {1, 256, false, 0, 0, DATAMUNGE_STATS_SPECTRAL_WINDOW_HANN,
                                    DATAMUNGE_STATS_SEGMENT_DETREND_CONSTANT, DATAMUNGE_STATS_SPECTRAL_SCALING_DENSITY,
                                    DATAMUNGE_STATS_SEGMENT_AVERAGE_MEAN, 0.95};
  return o;
}

int main(void) {
  const double pi = 3.141592653589793;
  enum { N = 64 };
  double x[N], s[N];
  unsigned state = 12345u;
  double mean = 0;
  for (int i = 0; i < N; ++i) {
    state = state * 1103515245u + 12345u;
    x[i] = (double)(state >> 8) / 16777216.0 - 0.5;
    mean += x[i];
    s[i] = 2 * cos(2 * pi * 8 * i / N);
  }
  mean /= N;
  double var = 0;
  for (int i = 0; i < N; ++i) var += (x[i] - mean) * (x[i] - mean);
  var /= N;

  /* One rectangular segment: Parseval, the density integrates to the variance. */
  datamunge_stats_WelchOptions o = welch_defaults();
  o.window = DATAMUNGE_STATS_SPECTRAL_WINDOW_RECTANGULAR;
  o.segment_length = N;
  datamunge_stats_SpectralEstimate e;
  CHECK_OK(datamunge_stats_welch_spectrum(x, N, &o, &e));
  CHECK(e.bins == N / 2 + 1 && e.averaged == 1);
  CHECK(e.frequencies[0] == 0 && e.frequencies[N / 2] == 0.5);
  double integral = 0;
  for (size_t k = 0; k < e.bins; ++k) integral += e.density[k] / N;
  CHECK_NEAR(integral, var, 1e-15);
  CHECK(e.degrees_of_freedom[1] == 2 && e.degrees_of_freedom[0] == 1);
  CHECK(e.lower[1] < e.density[1] && e.density[1] < e.upper[1]);
  datamunge_stats_SpectralEstimate_free(&e);

  /* Spectrum scaling: a sinusoid of amplitude 2 on a bin peaks at A^2/2 = 2. */
  o.scaling = DATAMUNGE_STATS_SPECTRAL_SCALING_SPECTRUM;
  CHECK_OK(datamunge_stats_welch_spectrum(s, N, &o, &e));
  CHECK_NEAR(e.density[8], 2.0, 1e-12);
  CHECK_NEAR(e.density[7], 0.0, 1e-12);
  datamunge_stats_SpectralEstimate_free(&e);

  /* Median averaging with overlapping Hann segments. */
  o = welch_defaults();
  o.segment_length = 16;
  o.average = DATAMUNGE_STATS_SEGMENT_AVERAGE_MEDIAN;
  CHECK_OK(datamunge_stats_welch_spectrum(x, N, &o, &e));
  CHECK(e.bins == 9 && e.averaged == 7 && isnan(e.lower[0]) && isnan(e.degrees_of_freedom[3]));
  datamunge_stats_SpectralEstimate_free(&e);

  o = welch_defaults();
  o.has_overlap = true;
  o.overlap = 300;
  CHECK_STATUS(datamunge_stats_welch_spectrum(x, N, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "welch_spectrum: overlap must be smaller than the segment length");
  o = welch_defaults();
  o.sampling_rate = 0;
  CHECK_STATUS(datamunge_stats_welch_spectrum(x, N, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "welch_spectrum: sampling rate must be positive");

  /* Slepian tapers: unit energy, orthogonal, the first highly concentrated. */
  datamunge_stats_DpssTapers t;
  CHECK_OK(datamunge_stats_dpss_tapers(N, 4, 3, &t));
  CHECK(t.n == N && t.count == 3);
  double e00 = 0, e01 = 0, e11 = 0, sum0 = 0;
  for (int i = 0; i < N; ++i) {
    e00 += t.tapers[i * 3] * t.tapers[i * 3];
    e11 += t.tapers[i * 3 + 1] * t.tapers[i * 3 + 1];
    e01 += t.tapers[i * 3] * t.tapers[i * 3 + 1];
    sum0 += t.tapers[i * 3];
  }
  CHECK_NEAR(e00, 1, 1e-12);
  CHECK_NEAR(e11, 1, 1e-12);
  CHECK_NEAR(e01, 0, 1e-10);
  CHECK(sum0 > 0);
  CHECK(t.concentrations[0] > 0.9999999 && t.concentrations[0] < 1.0000001);
  CHECK(t.concentrations[2] < t.concentrations[0]);
  datamunge_stats_DpssTapers_free(&t);
  CHECK_STATUS(datamunge_stats_dpss_tapers(N, 40, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dpss_tapers: time-bandwidth must be in (0, n/2)");

  datamunge_stats_MultitaperOptions m = {1, 4, 0, true, 0, true, 0.95, 100};
  CHECK_OK(datamunge_stats_multitaper_spectrum(x, N, &m, &e));
  CHECK(e.averaged == 7 && e.bins == 65);
  for (size_t k = 0; k < e.bins; ++k) CHECK(e.density[k] > 0 && e.degrees_of_freedom[k] > 0);
  datamunge_stats_SpectralEstimate_free(&e);
  CHECK_STATUS(datamunge_stats_multitaper_spectrum(x, 3, &m, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multitaper_spectrum: need at least four values");

  /* A series is perfectly coherent with itself, at zero phase. */
  datamunge_stats_Coherence c;
  o = welch_defaults();
  o.segment_length = 16;
  CHECK_OK(datamunge_stats_welch_coherence(x, N, x, N, &o, &c));
  CHECK(c.segments == 7 && c.bins == 9);
  for (size_t k = 1; k < c.bins; ++k) {
    CHECK_NEAR(c.coherence[k], 1, 1e-12);
    CHECK(c.phase[k] == 0);
  }
  CHECK_NEAR(c.threshold, 1 - pow(0.05, 1.0 / 6.0), 1e-15);
  datamunge_stats_Coherence_free(&c);
  o.segment_length = N;
  CHECK_STATUS(datamunge_stats_welch_coherence(x, N, x, N, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "welch_coherence: need at least two segments (coherence of one segment is 1)");
  CHECK_STATUS(datamunge_stats_welch_coherence(x, N, x, N - 1, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "welch_coherence: series must have the same length");
  return check_finish();
}
