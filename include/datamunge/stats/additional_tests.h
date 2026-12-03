/** @file additional_tests.h
 *  @brief Known-variance z tests, the Chow test, unconditional exact 2x2 tests (Barnard,
 *         Boschloo), Shapiro-Wilk and Lilliefors normality tests, and bounded exhaustive null
 *         enumerations (multinomial, exact relabeling, Fisher-Freeman-Halton).
 *
 *  C++: datamunge/stats/additional_tests.hpp wraps this API. Every function fills an initialized
 *  datamunge_stats_HypothesisTestResult (see hypothesis_test_result.h), replaced only on success;
 *  release it with datamunge_stats_HypothesisTestResult_clear().
 */
#ifndef DATAMUNGE_STATS_ADDITIONAL_TESTS_H
#define DATAMUNGE_STATS_ADDITIONAL_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One-sample z test of the mean with known standard deviation (estimate1 = mean).
 *  @param x Nonempty finite sample.  @param n Its length.  @param sigma Known standard deviation.
 *  @param mu Finite null mean.  @param alternative Tail.  @param out Initialized result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("z test: null mean must be finite", sample checks,
 *          "z test: standard deviation must be positive and finite", "z test: standard error
 *          underflow", alternative check). */
DATAMUNGE_C_API datamunge_status datamunge_stats_z_test_one_sample(const double* x, size_t n, double sigma, double mu,
                                                                   datamunge_stats_Alternative alternative,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample z test of a mean difference with known standard deviations
 *         (estimate1, estimate2 = the means).
 *  @param x First sample.  @param nx Its length.  @param y Second sample.  @param ny Its length.
 *  @param sigma_x Known sd of x.  @param sigma_y Known sd of y.  @param difference Finite null difference.
 *  @param alternative Tail.  @param out Initialized result.
 *  @return As datamunge_stats_z_test_one_sample() ("z test: null difference must be finite"). The
 *          standard error of y is validated before that of x. */
DATAMUNGE_C_API datamunge_status datamunge_stats_z_test_two_sample(const double* x, size_t nx, const double* y,
                                                                   size_t ny, double sigma_x, double sigma_y,
                                                                   double difference,
                                                                   datamunge_stats_Alternative alternative,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Exact multinomial goodness-of-fit test (statistic = observed probability).
 *  @param observed Category counts.  @param n_observed Their number.
 *  @param probabilities Null probabilities (sum 1 within 1e-12).  @param n_probabilities Their number.
 *  @param max_states Enumeration limit.  @param out Initialized result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (mismatch, invalid probability or overflow, zero
 *          total or bad sum); DATAMUNGE_LENGTH_ERROR ("multinomial test: state limit exceeded");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_multinomial_test(const size_t* observed, size_t n_observed,
                                                                  const double* probabilities, size_t n_probabilities,
                                                                  size_t max_states,
                                                                  datamunge_stats_HypothesisTestResult* out);

/** @brief Chow test of equal regression coefficients in two samples (F, df in parameter1/2).
 *  @param x First design (n1 x p).  @param y First response.  @param ny Its length.
 *  @param z Second design (n2 x p).  @param w Second response.  @param nw Its length.
 *  @param out Initialized result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Chow test: incompatible designs or no residual
 *          degrees of freedom", sample checks, "Chow test: design must be finite", "Chow test:
 *          rank-deficient design", "Chow test: unrestricted residual variance must be finite and
 *          positive"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_chow_test(datamunge_cmat_f64 x, const double* y, size_t ny,
                                                           datamunge_cmat_f64 z, const double* w, size_t nw,
                                                           datamunge_stats_HypothesisTestResult* out);

/** @brief Barnard's unconditional exact test of two binomials (pooled score statistic).
 *  @param a First-sample successes.  @param b Second-sample successes.  @param c First-sample
 *         failures.  @param d Second-sample failures (at most 256 in total).
 *  @param alternative Tail.  @param out Initialized result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (alternative check, "unconditional exact test:
 *          need two nonempty samples with at most 256 total observations"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_barnard_exact_test(size_t a, size_t b, size_t c, size_t d,
                                                                    datamunge_stats_Alternative alternative,
                                                                    datamunge_stats_HypothesisTestResult* out);

/** @brief Boschloo's unconditional exact test (Fisher p-value ordering; statistic = Fisher p).
 *  @param a First-sample successes.  @param b Second-sample successes.  @param c First-sample
 *         failures.  @param d Second-sample failures (at most 256 in total).
 *  @param alternative Tail.  @param out Initialized result.
 *  @return As datamunge_stats_barnard_exact_test(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_boschloo_exact_test(size_t a, size_t b, size_t c, size_t d,
                                                                     datamunge_stats_Alternative alternative,
                                                                     datamunge_stats_HypothesisTestResult* out);

/** @brief Shapiro-Wilk normality test (Royston weights and p-value approximations).
 *  @param x 3 to 5000 finite observations.  @param n Their count.  @param out Initialized result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample checks, "Shapiro–Wilk test: at most 5000
 *          observations", "Shapiro–Wilk test: sample must have finite positive variance");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_shapiro_wilk_test(const double* x, size_t n,
                                                                   datamunge_stats_HypothesisTestResult* out);

/** @brief Lilliefors (fitted-normal Kolmogorov-Smirnov) test with a Monte Carlo p-value.
 *
 *  Null samples are standard normals (datamunge_random_normal) from an MT19937-64 engine seeded
 *  with @p seed.
 *  @param x At least four finite observations.  @param n Their count.  @param draws Simulations.
 *  @param seed Engine seed.  @param out Initialized result (parameter1 = draws).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (sample checks, "Lilliefors test: invalid
 *          simulation count", "Lilliefors test: sample must have finite positive variance");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lilliefors_test(const double* x, size_t n, size_t draws,
                                                                 uint64_t seed,
                                                                 datamunge_stats_HypothesisTestResult* out);

/** @brief Exact permutation test of equal means over all distinct group relabelings.
 *  @param groups Two or more nonempty finite groups.  @param k Number of groups.
 *  @param max_states Positive enumeration limit.  @param out Initialized result (parameter1 = states).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("exact relabeling: need two or more groups and a
 *          positive work limit", sample checks, "exact relabeling: statistic exceeds numeric range");
 *          DATAMUNGE_LENGTH_ERROR ("exact relabeling: state limit exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_permutation_test_exact(const datamunge_cvec_f64* groups, size_t k,
                                                                        size_t max_states,
                                                                        datamunge_stats_HypothesisTestResult* out);

/** @brief Exact Kruskal-Wallis test (tie-corrected H) over all distinct relabelings of the ranks.
 *  @param groups Two or more nonempty finite groups.  @param k Number of groups.
 *  @param max_states Positive enumeration limit.  @param out Initialized result (parameter1 = states).
 *  @return As datamunge_stats_permutation_test_exact(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_kruskal_wallis_test_exact(const datamunge_cvec_f64* groups, size_t k,
                                                                           size_t max_states,
                                                                           datamunge_stats_HypothesisTestResult* out);

/** @brief Fisher-Freeman-Halton exact test of an r x c table (C++ fisher_exact_test(table)).
 *  @param rows One view per table row, all of the same length.  @param n_rows Number of rows.
 *  @param max_states Positive enumeration limit.  @param out Initialized result (parameter1 = states).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Fisher exact test: invalid table or state limit",
 *          "Fisher exact test: ragged table", "Fisher exact test: at most 256 observations", "Fisher
 *          exact test: at most 64 nonempty-margin cells"); DATAMUNGE_LENGTH_ERROR ("Fisher exact
 *          test: state limit exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fisher_exact_test_table(const datamunge_cvec_sz* rows, size_t n_rows,
                                                                         size_t max_states,
                                                                         datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ADDITIONAL_TESTS_H */
