/** @file permanova.h
 *  @brief PERMANOVA (adonis2-style partitions on Gower's matrix), Bray-Curtis distances,
 *         design-term helpers and the PCoA-based multivariate dispersion test (betadisper).
 *
 *  Sums of squares are quadratic forms of Gower's double-centred -D^2/2 in orthonormal
 *  (modified Gram-Schmidt, two passes) bases of the centred term columns. Random permutations
 *  are Fisher-Yates shuffles within strata (ascending stratum keys) driven by SplitMix64
 *  uniform_u64; explicit permutations may be given instead. Permutation p-values are
 *  (#{F* >= F - sqrt(eps)} + 1) / (B + 1).
 *
 *  C++: datamunge/stats/permanova.hpp wraps this API.
 *
 *  References: M. J. Anderson (2001), A new method for non-parametric multivariate analysis of
 *  variance, Austral Ecology 26; M. J. Anderson (2006), Distance-based tests for homogeneity of
 *  multivariate dispersions, Biometrics 62(1); vegan's adonis2 and betadisper.
 */
#ifndef DATAMUNGE_STATS_PERMANOVA_H
#define DATAMUNGE_STATS_PERMANOVA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A named block of design columns (borrowed). */
typedef struct datamunge_stats_PermanovaTerm {
  datamunge_text name;        /**< Label in the output table. */
  datamunge_cmat_f64 columns; /**< n x k design columns. */
} datamunge_stats_PermanovaTerm;

/** @brief Partition of the model sum of squares (same order as PermanovaBy). */
typedef enum datamunge_stats_PermanovaBy {
  DATAMUNGE_STATS_PERMANOVA_BY_OVERALL, /**< One test of all terms together. */
  DATAMUNGE_STATS_PERMANOVA_BY_TERMS,   /**< Sequential (type I) sums of squares. */
  DATAMUNGE_STATS_PERMANOVA_BY_MARGIN   /**< Each term adjusted for all others. */
} datamunge_stats_PermanovaBy;

/** @brief Explicit permutations: row r is rows[r][0 .. sizes[r]). */
typedef struct datamunge_stats_PermutationRows {
  const size_t* const* rows; /**< Row pointers. */
  const size_t* sizes;       /**< Row lengths (each must be n). */
  size_t count;              /**< Number of rows (0: random permutations). */
} datamunge_stats_PermutationRows;

/** @brief PERMANOVA options (C++ defaults: terms, 999, 1, no strata, no explicit permutations). */
typedef struct datamunge_stats_PermanovaOptions {
  datamunge_stats_PermanovaBy by;                     /**< Partition. */
  size_t permutations;                                /**< Random permutations. */
  uint64_t seed;                                      /**< SplitMix64 seed. */
  const size_t* strata;                               /**< Block of each observation, or NULL. */
  size_t strata_size;                                 /**< Entries of @p strata (0 or n). */
  datamunge_stats_PermutationRows permutation_matrix; /**< Explicit permutations. */
} datamunge_stats_PermanovaOptions;

/** @brief One row of the PERMANOVA table. */
typedef struct datamunge_stats_PermanovaRow {
  datamunge_text term;   /**< Term name (borrowed from the input), or a static "Model", "Residual", "Total". */
  size_t df;             /**< Degrees of freedom. */
  double sum_of_squares; /**< Sum of squares. */
  double r_squared;      /**< Share of the total. */
  double f;              /**< Pseudo-F (NaN for Residual and Total). */
  double p_value;        /**< Permutation p-value (NaN when unavailable). */
} datamunge_stats_PermanovaRow;

/** @brief Library-owned PERMANOVA table; release with datamunge_stats_Permanova_clear(). */
typedef struct datamunge_stats_Permanova {
  datamunge_stats_PermanovaRow* rows; /**< Terms (or Model), Residual, Total. */
  size_t row_count;                   /**< Number of rows. */
  size_t permutations;                /**< Permutations used. */
} datamunge_stats_Permanova;

/** @brief Group center of the dispersion test (same order as DispersionCenter). */
typedef enum datamunge_stats_DispersionCenter {
  DATAMUNGE_STATS_DISPERSION_CENTER_MEDIAN,  /**< Spatial median per real/imaginary block. */
  DATAMUNGE_STATS_DISPERSION_CENTER_CENTROID /**< Group centroid. */
} datamunge_stats_DispersionCenter;

/** @brief Dispersion test options (C++ defaults: median, false, 999, 1, none). */
typedef struct datamunge_stats_DispersionOptions {
  datamunge_stats_DispersionCenter center;            /**< Group center. */
  bool bias_adjust;                                   /**< Multiply by sqrt(n_g / (n_g - 1)). */
  size_t permutations;                                /**< Random permutations of the residuals. */
  uint64_t seed;                                      /**< SplitMix64 seed. */
  datamunge_stats_PermutationRows permutation_matrix; /**< Explicit permutations. */
} datamunge_stats_DispersionOptions;

/** @brief Library-owned dispersion test; release with datamunge_stats_Dispersion_clear(). */
typedef struct datamunge_stats_Dispersion {
  size_t n;                     /**< Observations. */
  size_t group_count;           /**< Number of groups g. */
  size_t* group_rows;           /**< For each sorted level, the first observation carrying it. */
  double* distances;            /**< n distances to the group center. */
  double* group_mean_distances; /**< g mean distances. */
  size_t axis_count;            /**< Kept PCoA axes. */
  double* eigenvalues;          /**< axis_count eigenvalues. */
  double* coordinates;          /**< n x axis_count coordinates, row-major. */
  size_t df_groups;             /**< g - 1. */
  size_t df_residual;           /**< n - g. */
  double sum_sq_groups;         /**< Between-group sum of squares. */
  double sum_sq_residual;       /**< Within-group sum of squares. */
  double f;                     /**< ANOVA F. */
  double parametric_p_value;    /**< F-distribution p-value. */
  double permutation_p_value;   /**< Permutation p-value (NaN with no permutations). */
  size_t permutations;          /**< Permutations used. */
} datamunge_stats_Dispersion;

/** @brief Releases a table and zeroes it (NULL is accepted).  @param p The table. */
DATAMUNGE_C_API void datamunge_stats_Permanova_clear(datamunge_stats_Permanova* p);

/** @brief Releases a dispersion test and zeroes it (NULL is accepted).  @param d The test. */
DATAMUNGE_C_API void datamunge_stats_Dispersion_clear(datamunge_stats_Dispersion* d);

/** @brief Bray-Curtis dissimilarities sum|x_i - x_j| / sum(x_i + x_j) (0 when both rows are 0).
 *  @param x n x p nonnegative finite abundances.
 *  @param out Receives the n x n row-major matrix.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("bray_curtis_distances: abundances must
 *          be nonnegative and finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_bray_curtis_distances(datamunge_cmat_f64 x, double* out);

/** @brief Treatment-coded dummy columns of a factor (first sorted level is the baseline).
 *  @param labels Labels.  @param n Their number (positive).
 *  @param columns Receives a library-allocated n x (levels - 1) row-major array (datamunge_free).
 *  @param cols Receives levels - 1.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("factor_term: no labels"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factor_term_columns(const datamunge_text* labels, size_t n,
                                                                     double** columns, size_t* cols);

/** @brief Products of every column pair: column q * ka + p is a_p * b_q.
 *  @param a n x ka columns.  @param b n x kb columns.
 *  @param out Receives n x (ka kb) values, row-major.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("interaction_term: terms must have the same rows"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_interaction_columns(datamunge_cmat_f64 a, datamunge_cmat_f64 b,
                                                                     double* out);

/** @brief Permutational multivariate ANOVA.
 *  @param distances n x n finite, nonnegative, symmetric dissimilarities (n >= 2).
 *  @param terms Model terms.  @param nterms Their number (positive).
 *  @param options Options.  @param out Receives the table (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("permanova: distances must be a square
 *          matrix with n >= 2", "...: distances must be finite and nonnegative", "...: distances
 *          must be symmetric", "permanova: need at least one term", "permanova: every term needs
 *          one row per observation", "permanova: the model needs 1 <= rank <= n - 2",
 *          "permutation_matrix rows must have n entries", "permutation_matrix rows must be
 *          permutations of 0..n-1", "strata must have one entry per observation");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_permanova(datamunge_cmat_f64 distances,
                                                           const datamunge_stats_PermanovaTerm* terms, size_t nterms,
                                                           const datamunge_stats_PermanovaOptions* options,
                                                           datamunge_stats_Permanova* out);

/** @brief Homogeneity of multivariate dispersions (PCoA distances to group centers, one-way
 *         ANOVA, permutation of residuals).
 *  @param distances n x n dissimilarities.  @param groups n group labels.  @param ngroups n.
 *  @param options Options.  @param out Receives the test (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (distance errors prefixed "dispersion_test",
 *          "dispersion_test: one group label per observation", "dispersion_test: need 2 <=
 *          groups < n", permutation errors); F-distribution and eigensolver errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dispersion_test(datamunge_cmat_f64 distances,
                                                                 const datamunge_text* groups, size_t ngroups,
                                                                 const datamunge_stats_DispersionOptions* options,
                                                                 datamunge_stats_Dispersion* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PERMANOVA_H */
