/** @file compositional.h
 *  @brief Compositional data analysis (Aitchison 1986): closure, clr/alr/ilr log-ratio transforms
 *         and inverses, ilr and balance bases, Aitchison distances, centre, variation matrix and
 *         total variance, and multiplicative / count zero replacement.
 *
 *  Inputs are read-only strided matrix views; outputs are caller buffers written row-major with
 *  the documented shape. C++: datamunge/stats/compositional.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_COMPOSITIONAL_H
#define DATAMUNGE_STATS_COMPOSITIONAL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief alr reference meaning "the last part" (C++ last_part). */
#define DATAMUNGE_STATS_LAST_PART ((size_t)-1)

/** @brief Orthonormal ilr basis family (C++ IlrBasis, same values). */
typedef enum datamunge_stats_IlrBasis {
  DATAMUNGE_STATS_ILR_HELMERT = 0, /**< Coordinate j contrasts part j+1 with parts 1..j. */
  DATAMUNGE_STATS_ILR_PIVOT   = 1  /**< Coordinate j contrasts part j with all later parts. */
} datamunge_stats_IlrBasis;

/** @brief Prior of count zero replacement (C++ CountZeroMethod, same values). */
typedef enum datamunge_stats_CountZeroMethod {
  DATAMUNGE_STATS_COUNT_ZERO_GEOMETRIC_BAYESIAN  = 0, /**< GBM: strength 1 / geometric mean of the prior. */
  DATAMUNGE_STATS_COUNT_ZERO_SQUARE_ROOT         = 1, /**< SQ: strength sqrt(row total). */
  DATAMUNGE_STATS_COUNT_ZERO_BAYES_LAPLACE       = 2, /**< BL: strength D. */
  DATAMUNGE_STATS_COUNT_ZERO_MULTIPLICATIVE      = 3  /**< CZM: fraction x threshold / row total. */
} datamunge_stats_CountZeroMethod;

/** @brief Controls of count zero replacement (C++ CountZeroOptions). */
typedef struct datamunge_stats_CountZeroOptions {
  datamunge_stats_CountZeroMethod method; /**< Prior. Default GBM. */
  double fraction;  /**< CZM and adjustment fraction. Default 0.65. */
  double threshold; /**< CZM count threshold. Default 0.5. */
  int    adjust;    /**< Cap replacements at fraction x the column's minimum nonzero proportion. Default 1. */
} datamunge_stats_CountZeroOptions;

/** @brief The documented defaults of datamunge_stats_CountZeroOptions. */
DATAMUNGE_C_API datamunge_stats_CountZeroOptions datamunge_stats_CountZeroOptions_default(void);

/** @brief Rows rescaled to sum to @p total (out: rows x cols).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("closure: total must be positive", "closure:
 *          entries must be nonnegative and finite", "closure: every row needs a positive sum"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_closure(datamunge_cmat_f64 x, double total, double* out);

/** @brief Centred log-ratio transform (out: rows x cols).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("clr: parts must be strictly positive and
 *          finite (replace zeros first)"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_clr(datamunge_cmat_f64 x, double* out);

/** @brief Inverse clr: row softmax, closed to 1 (out: rows x cols).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("clr_inverse: input must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_clr_inverse(datamunge_cmat_f64 z, double* out);

/** @brief Additive log-ratio against part @p reference (DATAMUNGE_STATS_LAST_PART = last)
 *         (out: rows x (cols - 1)).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("alr: parts must be strictly positive and
 *          finite (replace zeros first)", "alr: need at least 2 parts", "alr: reference part out of
 *          range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_alr(datamunge_cmat_f64 x, size_t reference, double* out);

/** @brief Inverse alr (out: rows x (cols + 1)).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("alr_inverse: input must be finite", "alr:
 *          reference part out of range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_alr_inverse(datamunge_cmat_f64 z, size_t reference, double* out);

/** @brief Orthonormal ilr basis (out: parts x (parts - 1)).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("ilr_basis: need at least 2 parts"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ilr_basis(size_t parts, datamunge_stats_IlrBasis basis, double* out);

/** @brief Balance basis of a D x (D - 1) sign partition (+1, -1, 0) (out: D x (D - 1)).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("balance_basis: partition must be D x (D - 1)",
 *          "balance_basis: entries must be -1, 0 or 1", "balance_basis: each balance needs parts on
 *          both sides"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_balance_basis(datamunge_cmat_f64 partition, double* out);

/** @brief Isometric log-ratio coordinates clr(x) * basis (out: rows x basis.cols).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ilr: basis must be D x (D - 1)" or the clr
 *          error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ilr(datamunge_cmat_f64 x, datamunge_cmat_f64 basis, double* out);

/** @brief Inverse ilr: clr_inverse(z * basis^T) (out: rows x basis.rows).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ilr_inverse: basis must be D x (D - 1) with
 *          D - 1 = coordinates", "ilr_inverse: input must be finite") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ilr_inverse(datamunge_cmat_f64 z, datamunge_cmat_f64 basis,
                                                             double* out);

/** @brief Aitchison distance of two compositions of @p n parts.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("aitchison_distance: compositions must have
 *          the same nonzero length", "aitchison_distance: parts must be strictly positive and
 *          finite") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_aitchison_distance(const double* a, size_t a_size, const double* b,
                                                                    size_t b_size, double* out);

/** @brief Pairwise Aitchison distances of the rows (out: rows x rows).
 *  @return DATAMUNGE_OK, the clr error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_aitchison_distances(datamunge_cmat_f64 x, double* out);

/** @brief Closed geometric-mean centre (out: cols values).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("compositional_center: no rows" or the clr
 *          error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_compositional_center(datamunge_cmat_f64 x, double* out);

/** @brief Variation matrix var(log(x_j / x_k)) (out: cols x cols).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("variation_matrix: parts must be strictly
 *          positive and finite (replace zeros first)", "variation_matrix: need at least 2 rows"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_variation_matrix(datamunge_cmat_f64 x, double* out);

/** @brief Total variance: sum of the variation matrix over 2D.
 *  @return DATAMUNGE_OK, the variation_matrix() errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_total_variance(datamunge_cmat_f64 x, double* out);

/** @brief Multiplicative replacement of zeros by fraction x detection limit (out: rows x cols).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the multiplicative_replacement messages) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multiplicative_replacement(datamunge_cmat_f64 x,
                                                                            const double* detection_limits,
                                                                            size_t limit_count, double fraction,
                                                                            double* out);

/** @brief Bayesian-multiplicative count zero replacement to proportions (out: rows x cols).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the count_zero_replacement messages) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_count_zero_replacement(datamunge_cmat_f64 counts,
                                                                        const datamunge_stats_CountZeroOptions* options,
                                                                        double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_COMPOSITIONAL_H */
