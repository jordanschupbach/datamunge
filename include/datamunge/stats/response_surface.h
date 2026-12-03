/** @file response_surface.h
 *  @brief Response-surface designs (central composite, Box-Behnken), second-order model fits
 *         and canonical analysis of the fitted quadratic surface.
 *
 *  Designs are in coded units. The quadratic fit is a Householder-QR least squares fit of
 *  [1, x_j, x_i x_j (i < j), x_j^2]; the canonical analysis uses the symmetric
 *  eigendecomposition of B (off-diagonals are half the interaction coefficients).
 *
 *  C++: datamunge/stats/response_surface.hpp wraps this API.
 *
 *  References: G. E. P. Box and K. B. Wilson (1951), JRSS B 13(1); G. E. P. Box and
 *  D. W. Behnken (1960), Technometrics 2(4); R. H. Myers, D. C. Montgomery and
 *  C. M. Anderson-Cook (2016), Response Surface Methodology, 4th ed., Wiley.
 */
#ifndef DATAMUNGE_STATS_RESPONSE_SURFACE_H
#define DATAMUNGE_STATS_RESPONSE_SURFACE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Choice of the axial distance alpha (same order as AxialDistance). */
typedef enum datamunge_stats_AxialDistance {
  DATAMUNGE_STATS_AXIAL_DISTANCE_ROTATABLE,     /**< alpha = F^(1/4). */
  DATAMUNGE_STATS_AXIAL_DISTANCE_FACE_CENTERED, /**< alpha = 1. */
  DATAMUNGE_STATS_AXIAL_DISTANCE_SPHERICAL,     /**< alpha = sqrt(k). */
  DATAMUNGE_STATS_AXIAL_DISTANCE_CUSTOM         /**< The given alpha. */
} datamunge_stats_AxialDistance;

/** @brief Central composite design options (C++ defaults: rotatable, 0, no generators, 2, 2). */
typedef struct datamunge_stats_CentralCompositeOptions {
  datamunge_stats_AxialDistance axial;   /**< How alpha is chosen. */
  double alpha;                          /**< Custom axial distance (positive, finite). */
  const datamunge_text* generators;      /**< Fractional generator words (none: full factorial). */
  size_t generator_count;                /**< Number of generators. */
  size_t factorial_center_points;        /**< Center runs after the factorial portion. */
  size_t axial_center_points;            /**< Center runs after the axial portion. */
} datamunge_stats_CentralCompositeOptions;

/** @brief Library-owned central composite design; release with
 *         datamunge_stats_CentralCompositeDesign_clear(). */
typedef struct datamunge_stats_CentralCompositeDesign {
  double* runs;          /**< run_count x factor_count coded settings, row-major. */
  size_t run_count;      /**< Rows. */
  size_t factor_count;   /**< Columns. */
  double alpha;          /**< Axial distance used. */
  size_t factorial_runs; /**< Number of corner runs. */
} datamunge_stats_CentralCompositeDesign;

/** @brief Canonical classification of the stationary point (same order as StationaryKind). */
typedef enum datamunge_stats_StationaryKind {
  DATAMUNGE_STATS_STATIONARY_KIND_MAXIMUM, /**< All eigenvalues negative. */
  DATAMUNGE_STATS_STATIONARY_KIND_MINIMUM, /**< All eigenvalues positive. */
  DATAMUNGE_STATS_STATIONARY_KIND_SADDLE,  /**< Eigenvalues of both signs. */
  DATAMUNGE_STATS_STATIONARY_KIND_RIDGE    /**< Some eigenvalue numerically zero. */
} datamunge_stats_StationaryKind;

/** @brief Library-owned fitted quadratic surface; release with
 *         datamunge_stats_QuadraticSurface_clear(). */
typedef struct datamunge_stats_QuadraticSurface {
  size_t factor_count;                 /**< k. */
  size_t coefficient_count;            /**< p = (k + 1)(k + 2) / 2. */
  double* coefficients;                /**< p coefficients in model order. */
  double intercept;                    /**< b0. */
  double* linear;                      /**< k first-order coefficients. */
  double* quadratic;                   /**< k x k symmetric B, row-major. */
  double residual_sd;                  /**< sqrt(RSS / (n - p)). */
  double r_squared;                    /**< Coefficient of determination. */
  double* stationary_point;            /**< k coordinates. */
  double stationary_response;          /**< Prediction at the stationary point. */
  double* eigenvalues;                 /**< k eigenvalues of B, decreasing. */
  double* eigenvectors;                /**< k x k, eigenvectors as columns, row-major. */
  datamunge_stats_StationaryKind kind; /**< Classification. */
} datamunge_stats_QuadraticSurface;

/** @brief Releases a design and zeroes it (NULL is accepted).  @param design The design. */
DATAMUNGE_C_API void datamunge_stats_CentralCompositeDesign_clear(datamunge_stats_CentralCompositeDesign* design);

/** @brief Releases a surface and zeroes it (NULL is accepted).  @param surface The surface. */
DATAMUNGE_C_API void datamunge_stats_QuadraticSurface_clear(datamunge_stats_QuadraticSurface* surface);

/** @brief Central composite design: corners, center runs, axial pairs, center runs.
 *  @param factors Number of factors (2 to 20).  @param options Options.
 *  @param out Receives the design (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("central_composite_design: need 2 to 20
 *          factors", "central_composite_design: custom alpha must be positive and finite",
 *          "central_composite_design: invalid axial distance", fractional design errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_central_composite_design(
    size_t factors, const datamunge_stats_CentralCompositeOptions* options,
    datamunge_stats_CentralCompositeDesign* out);

/** @brief Box-Behnken design: for every factor pair the four +-1 corners (others 0), then
 *         center runs.
 *  @param factors Number of factors (3 to 20).  @param center_points Center runs.
 *  @param runs Receives a library-allocated rows x factors row-major array (datamunge_free).
 *  @param rows Receives 2 k (k - 1) + center_points.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("box_behnken_design: need 3 to 20
 *          factors"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_box_behnken_design(size_t factors, size_t center_points,
                                                                    double** runs, size_t* rows);

/** @brief Fits the full second-order model and its canonical analysis.
 *  @param x n x k coded settings (1 to 20 factors).  @param y n responses.  @param ny Their number.
 *  @param out Receives the surface (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_quadratic_surface: need 1 to 20
 *          factors", "...: y must have one value per run", "...: nonfinite response", "...:
 *          nonfinite factor setting", "...: need more runs than second-order coefficients");
 *          DATAMUNGE_RUNTIME_ERROR ("fit_quadratic_surface: design cannot estimate all
 *          second-order terms", eigensolver); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_quadratic_surface(datamunge_cmat_f64 x, const double* y, size_t ny,
                                                                       datamunge_stats_QuadraticSurface* out);

/** @brief b0 + b^T x + x^T B x.
 *  @param intercept b0.  @param linear k coefficients b.  @param k Number of factors.
 *  @param quadratic B (at least k x k).  @param x Point.  @param nx Its length (must be k).
 *  @param out Receives the prediction.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("predict_quadratic_surface: point has the
 *          wrong number of factors", "predict_quadratic_surface: quadratic matrix is smaller
 *          than the number of factors"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_predict_quadratic_surface(double intercept, const double* linear,
                                                                           size_t k, datamunge_cmat_f64 quadratic,
                                                                           const double* x, size_t nx, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RESPONSE_SURFACE_H */
