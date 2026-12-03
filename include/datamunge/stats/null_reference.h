/** @file null_reference.h
 *  @brief Null reference distributions for test statistics: normal, t, chi-square, F and exact
 *         discrete laws (Wilcoxon signed-rank, Mann–Whitney rank-sum), with p-values and critical
 *         values.
 *
 *  C++: datamunge/stats/null_reference.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_NULL_REFERENCE_H
#define DATAMUNGE_STATS_NULL_REFERENCE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Reference family. */
typedef enum datamunge_stats_NullReferenceFamily {
  DATAMUNGE_STATS_NULL_REFERENCE_NORMAL = 0,      /**< Standard normal. */
  DATAMUNGE_STATS_NULL_REFERENCE_STUDENT_T = 1,   /**< Student t with df1 degrees of freedom. */
  DATAMUNGE_STATS_NULL_REFERENCE_CHI_SQUARED = 2, /**< Chi-square with df1 degrees of freedom. */
  DATAMUNGE_STATS_NULL_REFERENCE_F = 3,           /**< F with df1 and df2 degrees of freedom. */
  DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE = 4     /**< Probabilities mass on increasing support. */
} datamunge_stats_NullReferenceFamily;

/** @brief A null reference distribution. The discrete arrays are borrowed by the query functions;
 *  the constructors below allocate them (release with datamunge_stats_NullReference_clear()). */
typedef struct datamunge_stats_NullReference {
  datamunge_stats_NullReferenceFamily family; /**< Family. */
  double df1;                                 /**< First degrees of freedom (t, chi-square, F). */
  double df2;                                 /**< Second degrees of freedom (F). */
  const double* support;                      /**< Increasing support points (discrete only). */
  size_t support_size;                        /**< Number of support points. */
  const double* mass;                         /**< Probability of each support point (discrete only). */
  size_t mass_size;                           /**< Number of mass entries (at least support_size). */
  int symmetric;                              /**< Nonzero when two-sided tests use both tails. */
} datamunge_stats_NullReference;

/** @brief Frees arrays allocated by the signed-rank and rank-sum constructors and zeroes @p r
 *  (NULL is ignored). Do not call on a reference whose arrays you own. */
DATAMUNGE_C_API void datamunge_stats_NullReference_clear(datamunge_stats_NullReference* r);

/** @brief Standard normal, symmetric. */
DATAMUNGE_C_API void datamunge_stats_null_reference_standard_normal(datamunge_stats_NullReference* out);
/** @brief Student t, symmetric.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("NullReference::t: degrees of freedom must
 *          be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_t(double df, datamunge_stats_NullReference* out);
/** @brief Chi-square, one-sided.  @return As datamunge_stats_null_reference_t() ("NullReference::chi_squared: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_chi_squared(double df,
                                                                           datamunge_stats_NullReference* out);
/** @brief F, one-sided.  @return As datamunge_stats_null_reference_t() ("NullReference::f: ..."). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_f(double df1, double df2,
                                                                 datamunge_stats_NullReference* out);
/** @brief Exact Wilcoxon signed-rank law of V on 0..n(n+1)/2 (allocated).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NullReference::signed_rank: n must be 1 to
 *          1000"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_signed_rank(size_t n,
                                                                           datamunge_stats_NullReference* out);
/** @brief Exact Mann–Whitney law of U on 0..mn (allocated).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NullReference::rank_sum: need 1 <= m, n and
 *          m n <= 250000"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_rank_sum(size_t m, size_t n,
                                                                        datamunge_stats_NullReference* out);

/** @brief P(T <= x) (discrete: support points up to x + 1e-9).
 *  @return DATAMUNGE_OK; the distribution's error for invalid degrees of freedom;
 *          DATAMUNGE_INVALID_ARGUMENT ("NullReference: mass must have an entry per support point"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_cdf(const datamunge_stats_NullReference* r, double x,
                                                                   double* out);
/** @brief P(T >= x) (continuous: 1 - cdf, chi-square by the survival function).
 *  @return As datamunge_stats_null_reference_cdf(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_upper_tail(const datamunge_stats_NullReference* r,
                                                                          double x, double* out);
/** @brief Density, or the mass at a support point within 1e-9.
 *  @return As datamunge_stats_null_reference_cdf(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_null_reference_density(const datamunge_stats_NullReference* r,
                                                                       double x, double* out);

/** @brief P-value of @p statistic; a two-sided test doubles the smaller tail of a symmetric
 *         reference and uses the upper tail otherwise.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reference_p_value: statistic must be
 *          finite"); errors of datamunge_stats_null_reference_cdf(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_reference_p_value(const datamunge_stats_NullReference* r,
                                                                  double statistic,
                                                                  datamunge_stats_Alternative alternative,
                                                                  double* out);

/** @brief Lower and upper critical values at level @p alpha (-Inf/+Inf for an unused side).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("reference_critical_values: alpha must lie in
 *          (0, 1)"); quantile errors; DATAMUNGE_LOGIC_ERROR for an unknown family. */
DATAMUNGE_C_API datamunge_status datamunge_stats_reference_critical_values(const datamunge_stats_NullReference* r,
                                                                          double alpha,
                                                                          datamunge_stats_Alternative alternative,
                                                                          double* lower, double* upper);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NULL_REFERENCE_H */
