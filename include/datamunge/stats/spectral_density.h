/** @file spectral_density.h
 *  @brief Welch averaged-periodogram and Thomson multitaper spectral density estimates with
 *         chi-square bands, discrete prolate spheroidal (Slepian) tapers, and Welch coherence.
 *
 *  Result arrays are allocated with datamunge_alloc() and released with the result's `_free`.
 *
 *  C++: datamunge/stats/spectral_density.hpp wraps this API.
 *
 *  References: Welch (1967); Percival and Walden (1993), Spectral Analysis for Physical
 *  Applications; Thomson (1982), Spectrum estimation and harmonic analysis; Slepian (1978).
 */
#ifndef DATAMUNGE_STATS_SPECTRAL_DENSITY_H
#define DATAMUNGE_STATS_SPECTRAL_DENSITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Data window applied to each Welch segment (periodic forms). */
typedef enum datamunge_stats_SpectralWindow {
  DATAMUNGE_STATS_SPECTRAL_WINDOW_HANN = 0,       /**< 0.5 - 0.5 cos(2 pi k/N). */
  DATAMUNGE_STATS_SPECTRAL_WINDOW_HAMMING = 1,    /**< 0.54 - 0.46 cos(2 pi k/N). */
  DATAMUNGE_STATS_SPECTRAL_WINDOW_BLACKMAN = 2,   /**< 0.42 - 0.5 cos(2 pi k/N) + 0.08 cos(4 pi k/N). */
  DATAMUNGE_STATS_SPECTRAL_WINDOW_RECTANGULAR = 3 /**< All ones. */
} datamunge_stats_SpectralWindow;

/** @brief Trend removed from each segment before tapering. */
typedef enum datamunge_stats_SegmentDetrend {
  DATAMUNGE_STATS_SEGMENT_DETREND_NONE = 0,     /**< Use the segment as is. */
  DATAMUNGE_STATS_SEGMENT_DETREND_CONSTANT = 1, /**< Subtract the segment mean. */
  DATAMUNGE_STATS_SEGMENT_DETREND_LINEAR = 2    /**< Subtract the least-squares line. */
} datamunge_stats_SegmentDetrend;

/** @brief Units of the Welch estimate. */
typedef enum datamunge_stats_SpectralScaling {
  DATAMUNGE_STATS_SPECTRAL_SCALING_DENSITY = 0, /**< Power per unit frequency. */
  DATAMUNGE_STATS_SPECTRAL_SCALING_SPECTRUM = 1 /**< Power per bin. */
} datamunge_stats_SpectralScaling;

/** @brief How segment periodograms are combined. */
typedef enum datamunge_stats_SegmentAverage {
  DATAMUNGE_STATS_SEGMENT_AVERAGE_MEAN = 0,  /**< Arithmetic mean (Welch's method). */
  DATAMUNGE_STATS_SEGMENT_AVERAGE_MEDIAN = 1 /**< Bias-corrected median. */
} datamunge_stats_SegmentAverage;

/** @brief Options for datamunge_stats_welch_spectrum() and datamunge_stats_welch_coherence()
 *  (C++ defaults: rate 1, 256, half-segment overlap, 0, Hann, constant, density, mean, 0.95). */
typedef struct datamunge_stats_WelchOptions {
  double sampling_rate;                   /**< Samples per unit time. */
  size_t segment_length;                  /**< Samples per segment (reduced to the series length). */
  bool has_overlap;                       /**< Whether @p overlap is set (otherwise half a segment). */
  size_t overlap;                         /**< Overlapping samples when has_overlap. */
  size_t fft_length;                      /**< Zero-padded transform length (0: the segment length). */
  datamunge_stats_SpectralWindow window;  /**< Segment window. */
  datamunge_stats_SegmentDetrend detrend; /**< Per-segment detrending. */
  datamunge_stats_SpectralScaling scaling; /**< Output units. */
  datamunge_stats_SegmentAverage average; /**< Averaging rule. */
  double confidence;                      /**< Coverage of the chi-square bands. */
} datamunge_stats_WelchOptions;

/** @brief A one-sided spectral estimate on @p bins frequencies; release with datamunge_stats_SpectralEstimate_free(). */
typedef struct datamunge_stats_SpectralEstimate {
  double* frequencies;        /**< Grid k fs / nfft from 0 to the Nyquist frequency. */
  double* density;            /**< Estimate at each frequency. */
  double* lower;              /**< Lower chi-square band (NaN when undefined). */
  double* upper;              /**< Upper chi-square band (NaN when undefined). */
  double* degrees_of_freedom; /**< Equivalent degrees of freedom at each frequency. */
  size_t bins;                /**< Number of frequencies, nfft/2 + 1. */
  size_t averaged;            /**< Segments (Welch) or tapers (multitaper) combined. */
} datamunge_stats_SpectralEstimate;

/** @brief Releases the arrays of @p estimate (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_SpectralEstimate_free(datamunge_stats_SpectralEstimate* estimate);

/** @brief Welch's averaged modified periodogram (as scipy.signal.welch).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("welch_spectrum: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_welch_spectrum(const double* x, size_t n,
                                                                const datamunge_stats_WelchOptions* options,
                                                                datamunge_stats_SpectralEstimate* out);

/** @brief Discrete prolate spheroidal sequences; release with datamunge_stats_DpssTapers_free(). */
typedef struct datamunge_stats_DpssTapers {
  double* tapers;         /**< n x count row-major matrix of unit-energy tapers, one per column. */
  size_t n;               /**< Taper length. */
  size_t count;           /**< Number of tapers. */
  double* concentrations; /**< Fraction of each taper's energy inside |f| <= W (count values). */
} datamunge_stats_DpssTapers;

/** @brief Releases the arrays of @p tapers (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_DpssTapers_free(datamunge_stats_DpssTapers* tapers);

/** @brief The @p count most band-concentrated sequences of length @p n with W = time_bandwidth / n
 *         (Sturm bisection and inverse iteration on the tridiagonal Slepian matrix; SciPy signs).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("dpss_tapers: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dpss_tapers(size_t n, double time_bandwidth, size_t count,
                                                             datamunge_stats_DpssTapers* out);

/** @brief Options for datamunge_stats_multitaper_spectrum() (C++ defaults: 1, 4, 0, true, 0,
 *  true, 0.95, 100). */
typedef struct datamunge_stats_MultitaperOptions {
  double sampling_rate;  /**< Samples per unit time. */
  double time_bandwidth; /**< NW. */
  size_t tapers;         /**< Number of tapers K (0: floor(2NW) - 1, at least 1). */
  bool adaptive;         /**< Thomson's adaptive weights instead of a plain average. */
  size_t fft_length;     /**< Zero-padded transform length (0: 2^(ceil(log2 n) + 1)). */
  bool demean;           /**< Subtract the sample mean first. */
  double confidence;     /**< Coverage of the chi-square bands. */
  size_t max_iterations; /**< Adaptive iterations per frequency. */
} datamunge_stats_MultitaperOptions;

/** @brief Thomson's multitaper spectral estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("multitaper_spectrum: ..." or
 *          "dpss_tapers: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multitaper_spectrum(const double* x, size_t n,
                                                                     const datamunge_stats_MultitaperOptions* options,
                                                                     datamunge_stats_SpectralEstimate* out);

/** @brief Squared coherence and phase on @p bins frequencies; release with datamunge_stats_Coherence_free(). */
typedef struct datamunge_stats_Coherence {
  double* frequencies; /**< Grid k fs / nfft from 0 to the Nyquist frequency. */
  double* coherence;   /**< |Sxy|^2 / (Sxx Syy), in [0, 1]. */
  double* phase;       /**< arg Sxy in radians with Sxy = E[conj(X) Y]. */
  size_t bins;         /**< Number of frequencies. */
  double threshold;    /**< Level a zero-coherence estimate exceeds with probability 1 - confidence. */
  size_t segments;     /**< Number of segments averaged. */
} datamunge_stats_Coherence;

/** @brief Releases the arrays of @p coherence (NULL is allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_Coherence_free(datamunge_stats_Coherence* coherence);

/** @brief Welch-averaged squared coherence and cross-spectral phase of two series.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("welch_coherence: ...") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_welch_coherence(const double* x, size_t n, const double* y,
                                                                 size_t y_size,
                                                                 const datamunge_stats_WelchOptions* options,
                                                                 datamunge_stats_Coherence* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPECTRAL_DENSITY_H */
