/** @file point_pattern.h
 *  @brief Second-order summaries (K, L, pair correlation, G, F), CSR simulation and envelopes,
 *         kernel intensity, and Berman-Turner Poisson intensity regression for planar point
 *         patterns in a rectangular window.
 *
 *  C++: datamunge/stats/point_pattern.hpp wraps this API. Points are n x 2 matrix views.
 */
#ifndef DATAMUNGE_STATS_POINT_PATTERN_H
#define DATAMUNGE_STATS_POINT_PATTERN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Axis-aligned rectangular observation window (C++ RectangleWindow). */
typedef struct datamunge_stats_RectangleWindow {
  double xmin; /**< Left edge. */
  double xmax; /**< Right edge. */
  double ymin; /**< Bottom edge. */
  double ymax; /**< Top edge. */
} datamunge_stats_RectangleWindow;

/** @brief Edge correction for second-order summaries. */
typedef enum datamunge_stats_EdgeCorrection {
  DATAMUNGE_STATS_EDGE_NONE = 0,        /**< No correction. */
  DATAMUNGE_STATS_EDGE_BORDER = 1,      /**< Reduced sample (K and L only). */
  DATAMUNGE_STATS_EDGE_TRANSLATION = 2, /**< Ohser-Stoyan translation weights. */
  DATAMUNGE_STATS_EDGE_ISOTROPIC = 3    /**< Ripley's isotropic weights (capped at 100). */
} datamunge_stats_EdgeCorrection;

/** @brief Options of datamunge_stats_pair_correlation() (C++ PairCorrelationOptions). */
typedef struct datamunge_stats_PairCorrelationOptions {
  datamunge_stats_EdgeCorrection correction; /**< none, translation or isotropic (default translation). */
  double bandwidth;                          /**< Kernel SD; NaN uses stoyan / sqrt(5 lambda). */
  double stoyan;                             /**< Stoyan's rule constant (default 0.15). */
  int divide_by_distance;                    /**< Divide each pair by 2 pi d_ij instead of 2 pi r. */
} datamunge_stats_PairCorrelationOptions;

/** @brief Berman-Turner quadrature scheme; arrays are owned (release with _clear()). */
typedef struct datamunge_stats_QuadratureScheme {
  double* points;     /**< rows x 2 row-major coordinates: data points first, then dummies. */
  double* weights;    /**< rows weights summing to the window area. */
  size_t rows;        /**< Number of quadrature points. */
  size_t data_points; /**< Number of data points n. */
} datamunge_stats_QuadratureScheme;

/** @brief Covariate row z(x, y): stores a borrowed pointer to its values in @p values and their
 *  count in @p size; the array must stay valid until the next call. A non-OK status aborts. */
typedef datamunge_status (*datamunge_stats_PointCovariatesFn)(void* user, double x, double y, const double** values,
                                                               size_t* size);

/** @brief Options of datamunge_stats_poisson_process_regression() (defaults 0, 0, 100, 1e-10). */
typedef struct datamunge_stats_PoissonProcessOptions {
  size_t grid_x;         /**< Quadrature grid along x (0: spatstat default). */
  size_t grid_y;         /**< Quadrature grid along y (0: spatstat default). */
  size_t max_iterations; /**< Newton iterations. */
  double tolerance;      /**< Relative log-likelihood change tolerance. */
} datamunge_stats_PoissonProcessOptions;

/** @brief Log-linear Poisson intensity fit; arrays are owned (release with _clear()). */
typedef struct datamunge_stats_PoissonProcessFit {
  size_t p;                /**< Number of coefficients. */
  double* coefficients;    /**< p coefficients. */
  double* standard_errors; /**< p standard errors. */
  double* covariance;      /**< p x p row-major inverse Fisher information. */
  double log_likelihood;   /**< Berman-Turner log-likelihood. */
  double aic;              /**< -2 log_likelihood + 2p. */
  double expected_count;   /**< Fitted integral of the intensity. */
  size_t iterations;       /**< Newton iterations used. */
  int converged;           /**< Whether the tolerance was met. */
} datamunge_stats_PoissonProcessFit;

/** @brief Summary function used by datamunge_stats_csr_envelope(). */
typedef enum datamunge_stats_PointPatternSummary {
  DATAMUNGE_STATS_POINT_SUMMARY_K = 0, /**< Ripley's K. */
  DATAMUNGE_STATS_POINT_SUMMARY_L = 1, /**< Besag's L. */
  DATAMUNGE_STATS_POINT_SUMMARY_G = 2, /**< Nearest-neighbour G. */
  DATAMUNGE_STATS_POINT_SUMMARY_F = 3  /**< Empty-space F. */
} datamunge_stats_PointPatternSummary;

/** @brief Options of datamunge_stats_kernel_intensity(). */
typedef struct datamunge_stats_KernelIntensityOptions {
  double bandwidth;    /**< Gaussian kernel SD; NaN uses 1/8 of the shorter side. */
  int edge_correction; /**< Divide by the kernel mass inside the window. */
} datamunge_stats_KernelIntensityOptions;

/** @brief Area (xmax - xmin)(ymax - ymin). */
DATAMUNGE_C_API double datamunge_stats_RectangleWindow_area(const datamunge_stats_RectangleWindow* w);
/** @brief Default pair-correlation options. */
DATAMUNGE_C_API datamunge_stats_PairCorrelationOptions datamunge_stats_PairCorrelationOptions_default(void);
/** @brief Default Poisson process options. */
DATAMUNGE_C_API datamunge_stats_PoissonProcessOptions datamunge_stats_PoissonProcessOptions_default(void);
/** @brief Releases the arrays of a quadrature scheme (NULL allowed). */
DATAMUNGE_C_API void datamunge_stats_QuadratureScheme_clear(datamunge_stats_QuadratureScheme* q);
/** @brief Releases the arrays of a Poisson process fit (NULL allowed). */
DATAMUNGE_C_API void datamunge_stats_PoissonProcessFit_clear(datamunge_stats_PoissonProcessFit* f);

/** @brief Ripley's K at each of the @p nr distances into @p out.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT (window, fewer than two points, points outside,
 *          negative or nonfinite distances). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ripley_k(datamunge_cmat_f64 points,
                                                          const datamunge_stats_RectangleWindow* window,
                                                          const double* r, size_t nr,
                                                          datamunge_stats_EdgeCorrection correction, double* out);
/** @brief Besag's L = sqrt(K / pi).  @return As datamunge_stats_ripley_k(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_besag_l(datamunge_cmat_f64 points,
                                                         const datamunge_stats_RectangleWindow* window,
                                                         const double* r, size_t nr,
                                                         datamunge_stats_EdgeCorrection correction, double* out);
/** @brief Epanechnikov-kernel pair correlation function.
 *  @return As datamunge_stats_ripley_k(), plus INVALID_ARGUMENT for the border correction or a
 *          nonpositive bandwidth. */
DATAMUNGE_C_API datamunge_status datamunge_stats_pair_correlation(
    datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window, const double* r, size_t nr,
    const datamunge_stats_PairCorrelationOptions* options, double* out);
/** @brief spatstat's default Berman-Turner quadrature (nx = ny = 0 selects the default grid).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_berman_turner_quadrature(datamunge_cmat_f64 points,
                                                                          const datamunge_stats_RectangleWindow* window,
                                                                          size_t nx, size_t ny,
                                                                          datamunge_stats_QuadratureScheme* out);
/** @brief Maximum-likelihood log-linear Poisson intensity regression.
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (points, window, covariate rows); RUNTIME_ERROR
 *          (singular Fisher information); the callback's status; NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_poisson_process_regression(
    datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window,
    datamunge_stats_PointCovariatesFn covariates, void* user, const datamunge_stats_PoissonProcessOptions* options,
    datamunge_stats_PoissonProcessFit* out);
/** @brief exp(beta' z(x, y)) for coefficients beta (p values).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT (row length differs from p) or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_poisson_process_intensity(const double* coefficients, size_t p,
                                                                           datamunge_stats_PointCovariatesFn covariates,
                                                                           void* user, double x, double y,
                                                                           double* out);
/** @brief Reduced-sample nearest-neighbour distribution G.  @return As datamunge_stats_ripley_k(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_nearest_neighbour_g(datamunge_cmat_f64 points,
                                                                     const datamunge_stats_RectangleWindow* window,
                                                                     const double* r, size_t nr, double* out);
/** @brief Reduced-sample empty-space function F on a grid x grid lattice (grid >= 2).
 *  @return As datamunge_stats_ripley_k(), plus INVALID_ARGUMENT for grid < 2. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empty_space_f(datamunge_cmat_f64 points,
                                                               const datamunge_stats_RectangleWindow* window,
                                                               const double* r, size_t nr, size_t grid, double* out);
/** @brief n uniform points in the window (SplitMix64 seeded with @p seed) into the n x 2 @p out.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT (window). */
DATAMUNGE_C_API datamunge_status datamunge_stats_simulate_csr(size_t n, const datamunge_stats_RectangleWindow* window,
                                                              uint64_t seed, datamunge_mat_f64 out);
/** @brief Pointwise Monte Carlo CSR envelope of a summary function (each output has nr values).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_csr_envelope(
    datamunge_cmat_f64 points, const datamunge_stats_RectangleWindow* window, const double* r, size_t nr,
    datamunge_stats_PointPatternSummary summary, size_t simulations, uint64_t seed,
    datamunge_stats_EdgeCorrection correction, double* observed, double* theoretical, double* lower,
    double* upper);
/** @brief Gaussian kernel intensity at (x[i], y[j]) into out[i * ny + j].
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT (window, points, empty grid, bandwidth). */
DATAMUNGE_C_API datamunge_status datamunge_stats_kernel_intensity(datamunge_cmat_f64 points,
                                                                  const datamunge_stats_RectangleWindow* window,
                                                                  const double* x, size_t nx, const double* y,
                                                                  size_t ny,
                                                                  const datamunge_stats_KernelIntensityOptions* options,
                                                                  double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_POINT_PATTERN_H */
