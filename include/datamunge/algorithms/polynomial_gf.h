/** @file polynomial_gf.h
 *  @brief Checked prime-field polynomial arithmetic, Chien root search and Cantor-Zassenhaus factorization.
 *
 *  Polynomials are low-to-high int64 coefficients over GF(p) for a prime p in [2, INT64_MAX]
 *  (validated with the deterministic 64-bit Miller-Rabin test). Inputs are arbitrary signed
 *  coefficients (trailing zeros allowed) given as (pointer, count); outputs are normalized into
 *  [0,p) and trimmed, with the empty polynomial representing zero. 128-bit intermediates avoid
 *  overflow. Division, Chien and factorization variants can retain the actual records of the
 *  executing kernel together with checked work counters.
 *
 *  C++: datamunge/algorithms/polynomial_gf.hpp wraps this API (datamunge::algorithms::poly_normalize_gf,
 *  poly_multiply_gf, poly_divmod_gf, poly_divmod_gf_trace, poly_gcd_gf, poly_evaluate_gf,
 *  poly_derivative_gf, poly_is_squarefree_gf, poly_is_irreducible_gf, poly_string_gf, chien_search,
 *  chien_search_with_options, chien_search_trace, cantor_zassenhaus, cantor_zassenhaus_with_options,
 *  cantor_zassenhaus_trace).
 *
 *  Errors: an invalid modulus gives DATAMUNGE_INVALID_ARGUMENT ("GF polynomial: modulus must be prime");
 *  caps and size limits give DATAMUNGE_LENGTH_ERROR; work-counter overflow gives DATAMUNGE_OVERFLOW
 *  ("GF polynomial: work count overflow"); allocation failure gives DATAMUNGE_NO_MEMORY. On failure no
 *  output is written.
 *
 *  References: V. Shoup, A Computational Introduction to Number Theory and Algebra, chapters 17 and 20;
 *  R. T. Chien (1964), doi:10.1109/TIT.1964.1053699; D. G. Cantor and H. Zassenhaus (1981),
 *  doi:10.1090/S0025-5718-1981-0606517-5.
 */
#ifndef DATAMUNGE_ALGORITHMS_POLYNOMIAL_GF_H
#define DATAMUNGE_ALGORITHMS_POLYNOMIAL_GF_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Owned normalized polynomial (C++ GFPoly): coefficients low to high, size 0 for zero.
 *  @p coefficients is library-allocated (NULL when @p size is zero); release with
 *  datamunge_algorithms_GFPoly_free() unless it belongs to a larger record. */
typedef struct datamunge_algorithms_GFPoly {
  int64_t* coefficients; /**< Residues in [0,p), highest entry nonzero (except division quotient snapshots). */
  size_t size;           /**< Coefficient count; degree is size-1 for nonzero polynomials. */
} datamunge_algorithms_GFPoly;

/** @brief Normalized quotient and remainder (C++ PolyDivMod); release with datamunge_algorithms_PolyDivMod_free(). */
typedef struct datamunge_algorithms_PolyDivMod {
  datamunge_algorithms_GFPoly quotient;  /**< Normalized quotient. */
  datamunge_algorithms_GFPoly remainder; /**< Normalized remainder, empty for exact divisibility. */
} datamunge_algorithms_PolyDivMod;

/** @brief Division history policies (C++ PolynomialDivisionOptions; defaults 1000000 and 1000000, zero disables). */
typedef struct datamunge_algorithms_PolynomialDivisionOptions {
  size_t max_steps;         /**< Maximum leading-term cancellation steps. */
  size_t max_trace_entries; /**< Maximum retained coefficients (inputs plus per-step copies). */
} datamunge_algorithms_PolynomialDivisionOptions;

/** @brief One leading-term cancellation (C++ PolynomialDivisionStep). */
typedef struct datamunge_algorithms_PolynomialDivisionStep {
  size_t shift;                         /**< Degree difference before this cancellation. */
  int64_t coefficient;                  /**< Quotient coefficient selected at this shift. */
  datamunge_algorithms_GFPoly before;   /**< Working dividend before subtraction. */
  datamunge_algorithms_GFPoly after;    /**< Working remainder after subtraction and trimming. */
  datamunge_algorithms_GFPoly quotient; /**< Quotient storage after this step (untrimmed, may end in zeros). */
} datamunge_algorithms_PolynomialDivisionStep;

/** @brief Division result and cancellation history (C++ PolynomialDivisionTrace).
 *  Release with datamunge_algorithms_PolynomialDivisionTrace_free(). */
typedef struct datamunge_algorithms_PolynomialDivisionTrace {
  datamunge_algorithms_PolyDivMod result; /**< Normalized quotient and remainder. */
  datamunge_algorithms_GFPoly dividend;   /**< Normalized dividend. */
  datamunge_algorithms_GFPoly divisor;    /**< Normalized nonzero divisor. */
  bool has_inverse;                       /**< Whether a leading-coefficient inverse was computed. */
  int64_t leading_inverse;                /**< That inverse, zero when not needed. */
  size_t coefficient_updates;             /**< Working-coefficient subtractions. */
  datamunge_algorithms_PolynomialDivisionStep* steps; /**< Cancellation steps. */
  size_t step_count;                      /**< Number of steps. */
} datamunge_algorithms_PolynomialDivisionTrace;

/** @brief One distinct-degree step (C++ CZDistinctDegreeStep). */
typedef struct datamunge_algorithms_CZDistinctDegreeStep {
  size_t degree;                                /**< Irreducible degree being extracted, from one. */
  datamunge_algorithms_GFPoly remaining_before; /**< Monic remainder before this step. */
  datamunge_algorithms_GFPoly frobenius;        /**< Reduced Frobenius iterate x^(p^degree). */
  datamunge_algorithms_GFPoly bucket;           /**< Monic gcd with frobenius-x, [1] when empty. */
  datamunge_algorithms_GFPoly remaining_after;  /**< Remainder after bucket division. */
} datamunge_algorithms_CZDistinctDegreeStep;

/** @brief One random equal-degree splitting attempt (C++ CZEqualDegreeTrial). */
typedef struct datamunge_algorithms_CZEqualDegreeTrial {
  size_t attempt;                          /**< Zero-based whole-call attempt index. */
  size_t degree;                           /**< Common irreducible degree of the target. */
  datamunge_algorithms_GFPoly target;      /**< Pending monic polynomial being split. */
  datamunge_algorithms_GFPoly candidate;   /**< Normalized random polynomial of lower degree. */
  datamunge_algorithms_GFPoly initial_gcd; /**< gcd(candidate,target), empty if skipped. */
  bool used_character;                     /**< Whether a character power and second gcd were computed. */
  datamunge_algorithms_GFPoly character;   /**< Character value h^((p^d-1)/2) mod target. */
  datamunge_algorithms_GFPoly split_gcd;   /**< Proposed monic factor, possibly trivial. */
  datamunge_algorithms_GFPoly quotient;    /**< Complementary factor of an accepted split. */
  bool accepted;                           /**< True only for a proper nonconstant split. */
} datamunge_algorithms_CZEqualDegreeTrial;

/** @brief Seed and whole-call caps (C++ CantorZassenhausOptions; seed 0x9E3779B97F4A7C15, caps zero = unlimited). */
typedef struct datamunge_algorithms_CantorZassenhausOptions {
  uint64_t seed;               /**< Xorshift seed; zero maps to 0x1234567. */
  size_t max_random_trials;    /**< Random-attempt cap. */
  size_t max_modular_products; /**< Modular polynomial-product cap. */
} datamunge_algorithms_CantorZassenhausOptions;

/** @brief Factorization work counters (C++ CantorZassenhausWork). */
typedef struct datamunge_algorithms_CantorZassenhausWork {
  size_t distinct_degree_steps; /**< DDF iterations. */
  size_t random_trials;         /**< Candidate polynomials drawn. */
  size_t random_words;          /**< Xorshift outputs consumed. */
  size_t modular_power_calls;   /**< Binary polynomial-powering requests. */
  size_t modular_products;      /**< Multiply-and-reduce requests in powering/characters. */
  size_t gcd_calls;             /**< Polynomial gcd requests, including squarefree validation. */
} datamunge_algorithms_CantorZassenhausWork;

/** @brief Factorization with DDF/EDF provenance (C++ CantorZassenhausTrace).
 *  Release with datamunge_algorithms_CantorZassenhausTrace_free(). */
typedef struct datamunge_algorithms_CantorZassenhausTrace {
  int64_t modulus;                            /**< Odd prime p. */
  int64_t leading_coefficient;                /**< Normalized input leading coefficient. */
  datamunge_algorithms_GFPoly input;          /**< Normalized input. */
  datamunge_algorithms_GFPoly monic_input;    /**< Input divided by its leading coefficient. */
  datamunge_algorithms_GFPoly squarefree_gcd; /**< gcd(monic_input, derivative), [1]. */
  datamunge_algorithms_GFPoly residual;       /**< Final DDF remainder, possibly [1]. */
  datamunge_algorithms_GFPoly* factors;       /**< Monic irreducibles in degree-bucket then EDF depth-first order. */
  size_t factor_count;                        /**< Number of factors. */
  datamunge_algorithms_CZDistinctDegreeStep* distinct_degree; /**< DDF steps. */
  size_t distinct_degree_count;               /**< Number of DDF steps. */
  datamunge_algorithms_CZEqualDegreeTrial* equal_degree; /**< EDF attempts, including failures. */
  size_t equal_degree_count;                  /**< Number of EDF attempts. */
  datamunge_algorithms_CantorZassenhausOptions options; /**< Effective options. */
  datamunge_algorithms_CantorZassenhausWork work;       /**< Work counters. */
} datamunge_algorithms_CantorZassenhausTrace;

/** @brief Chien whole-call limits (C++ ChienOptions; zero is unlimited). */
typedef struct datamunge_algorithms_ChienOptions {
  size_t max_points;          /**< Field-point checks including the zero check. */
  size_t max_term_products;   /**< Coefficient-state update products. */
  size_t max_generator_steps; /**< Trial divisors plus generator power tests. */
} datamunge_algorithms_ChienOptions;

/** @brief Chien branch (C++ ChienPath). */
typedef enum datamunge_algorithms_ChienPath {
  DATAMUNGE_ALGORITHMS_CHIEN_ZERO = 0,       /**< Zero polynomial: no roots enumerated. */
  DATAMUNGE_ALGORITHMS_CHIEN_CONSTANT = 1,   /**< Nonzero constant. */
  DATAMUNGE_ALGORITHMS_CHIEN_LINEAR = 2,     /**< Linear, solved by inversion. */
  DATAMUNGE_ALGORITHMS_CHIEN_INCREMENTAL = 3 /**< Primitive-root sweep. */
} datamunge_algorithms_ChienPath;

/** @brief Chien operation counters (C++ ChienWork). */
typedef struct datamunge_algorithms_ChienWork {
  size_t field_points;       /**< Zero/nonzero point checks. */
  size_t generator_steps;    /**< Trial divisors plus primitive-root power tests. */
  size_t generator_divisors; /**< Trial divisors while factoring p-1. */
  size_t generator_tests;    /**< Power tests g^((p-1)/q). */
  size_t generator_products; /**< Modular products inside those tests. */
  size_t setup_products;     /**< Modular products computing g^j. */
  size_t term_products;      /**< Coefficient-state updates. */
  size_t point_products;     /**< point*=g updates. */
  size_t sum_additions;      /**< Accumulator additions. */
  size_t linear_products;    /**< Linear-shortcut products. */
} datamunge_algorithms_ChienWork;

/** @brief One generator power test (C++ ChienGeneratorTest). */
typedef struct datamunge_algorithms_ChienGeneratorTest {
  int64_t candidate; /**< Generator candidate. */
  int64_t q;         /**< Distinct prime divisor of p-1. */
  int64_t value;     /**< candidate^((p-1)/q) mod p. */
} datamunge_algorithms_ChienGeneratorTest;

/** @brief Coefficient states at one nonzero point (C++ ChienStep). */
typedef struct datamunge_algorithms_ChienStep {
  size_t exponent;                   /**< i in point=g^i. */
  int64_t point;                     /**< Nonzero field element. */
  datamunge_algorithms_GFPoly terms; /**< States input[j]*point^j before the update (untrimmed). */
  int64_t value;                     /**< Their modular sum. */
  bool root;                         /**< Whether value is zero. */
} datamunge_algorithms_ChienStep;

/** @brief Chien search provenance (C++ ChienTrace); release with datamunge_algorithms_ChienTrace_free(). */
typedef struct datamunge_algorithms_ChienTrace {
  int64_t modulus;                         /**< Prime p. */
  datamunge_algorithms_GFPoly input;       /**< Normalized input. */
  datamunge_algorithms_ChienPath path;     /**< Branch taken. */
  int64_t generator;                       /**< Smallest primitive root (Incremental), zero otherwise. */
  int64_t* generator_factors;              /**< Distinct prime factors of p-1. */
  size_t generator_factor_count;           /**< Number of factors. */
  datamunge_algorithms_ChienGeneratorTest* generator_tests; /**< Power tests, including rejections. */
  size_t generator_test_count;             /**< Number of tests. */
  datamunge_algorithms_GFPoly multipliers; /**< g^j per coefficient (untrimmed). */
  bool zero_checked;                       /**< Whether f(0) was checked. */
  int64_t zero_value;                      /**< f(0) when checked. */
  datamunge_algorithms_ChienStep* steps;   /**< Nonzero evaluations in multiplicative order. */
  size_t step_count;                       /**< Number of steps. */
  datamunge_algorithms_GFPoly final_terms; /**< States after the closing update (untrimmed). */
  int64_t final_point;                     /**< Point after all updates. */
  int64_t* roots;                          /**< Distinct roots in legacy order. */
  size_t root_count;                       /**< Number of roots. */
  datamunge_algorithms_ChienWork work;     /**< Operation counters. */
} datamunge_algorithms_ChienTrace;

/** @brief Default division options (1000000 steps, 1000000 retained coefficients). */
DATAMUNGE_C_API datamunge_algorithms_PolynomialDivisionOptions datamunge_algorithms_polynomial_division_default_options(void);

/** @brief Default factorization options (seed 0x9E3779B97F4A7C15, unlimited caps). */
DATAMUNGE_C_API datamunge_algorithms_CantorZassenhausOptions datamunge_algorithms_cantor_zassenhaus_default_options(void);

/** @brief Reduces @p f into [0,p) and trims trailing zeros.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonprime modulus, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_normalize_gf(const int64_t* f, size_t n, int64_t p,
                                                                        datamunge_algorithms_GFPoly* out);

/** @brief Schoolbook product of @p a and @p b over GF(p).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_LENGTH_ERROR ("GF polynomial: product size
 *          overflow"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_multiply_gf(const int64_t* a, size_t a_size,
                                                                       const int64_t* b, size_t b_size, int64_t p,
                                                                       datamunge_algorithms_GFPoly* out);

/** @brief Long division a = q*b + r over GF(p).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonprime modulus or "GF polynomial: zero divisor",
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_divmod_gf(const int64_t* a, size_t a_size,
                                                                     const int64_t* b, size_t b_size, int64_t p,
                                                                     datamunge_algorithms_PolyDivMod* out);

/** @brief Long division retaining every cancellation; @p options may be NULL for the defaults.
 *  @return As datamunge_algorithms_poly_divmod_gf(), plus DATAMUNGE_LENGTH_ERROR when a step or history cap
 *          is exceeded and DATAMUNGE_OVERFLOW for counter overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_divmod_gf_trace(
    const int64_t* a, size_t a_size, const int64_t* b, size_t b_size, int64_t p,
    const datamunge_algorithms_PolynomialDivisionOptions* options, datamunge_algorithms_PolynomialDivisionTrace* out);

/** @brief Monic Euclidean gcd (empty for two zero inputs).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_gcd_gf(const int64_t* a, size_t a_size, const int64_t* b,
                                                                  size_t b_size, int64_t p,
                                                                  datamunge_algorithms_GFPoly* out);

/** @brief Horner evaluation of @p f at @p x (both reduced) into @p out in [0,p).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_evaluate_gf(const int64_t* f, size_t n, int64_t x,
                                                                       int64_t p, int64_t* out);

/** @brief Normalized formal derivative.
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_derivative_gf(const int64_t* f, size_t n, int64_t p,
                                                                         datamunge_algorithms_GFPoly* out);

/** @brief Whether @p f is nonzero and gcd(f, f') = 1.
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_is_squarefree_gf(const int64_t* f, size_t n, int64_t p,
                                                                            bool* out);

/** @brief Whether @p f is nonconstant and irreducible over GF(p) (Frobenius gcd test).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_is_irreducible_gf(const int64_t* f, size_t n, int64_t p,
                                                                             bool* out);

/** @brief Descending-power text such as "x^2 + 4" ("0" for zero); @p out is a library-allocated
 *  NUL-terminated string (datamunge_free()), @p out_size its length (may be NULL).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_poly_string_gf(const int64_t* f, size_t n, int64_t p,
                                                                     char** out, size_t* out_size);

/** @brief Distinct roots in legacy Chien order (zero polynomial: none); @p roots is library-allocated
 *  (datamunge_free(), NULL when empty).
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus), DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chien_search(const int64_t* f, size_t n, int64_t p,
                                                                   int64_t** roots, size_t* root_count);

/** @brief As datamunge_algorithms_chien_search() with whole-call limits (@p options NULL = unlimited).
 *  @return Also DATAMUNGE_LENGTH_ERROR ("Chien search: complete field-point budget exceeded",
 *          "... complete term-product budget exceeded", "... generator step budget exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chien_search_with_options(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_ChienOptions* options, int64_t** roots,
    size_t* root_count);

/** @brief As datamunge_algorithms_chien_search_with_options(), retaining generator tests and every state.
 *  @return Also DATAMUNGE_LENGTH_ERROR ("Chien search: record capacity exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_chien_search_trace(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_ChienOptions* options,
    datamunge_algorithms_ChienTrace* out);

/** @brief Monic irreducible factors of a nonzero squarefree polynomial over an odd prime field.
 *  @p factors is library-allocated; release with datamunge_algorithms_GFPoly_array_free().
 *  @return DATAMUNGE_INVALID_ARGUMENT (modulus, "Cantor-Zassenhaus: odd prime required", "... zero
 *          polynomial", "... squarefree polynomial required"), DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cantor_zassenhaus(const int64_t* f, size_t n, int64_t p,
                                                                        uint64_t seed,
                                                                        datamunge_algorithms_GFPoly** factors,
                                                                        size_t* factor_count);

/** @brief As datamunge_algorithms_cantor_zassenhaus() with caps (@p options NULL = defaults).
 *  @return Also DATAMUNGE_LENGTH_ERROR ("Cantor-Zassenhaus: random-trial budget exceeded",
 *          "Cantor-Zassenhaus: modular-product budget exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cantor_zassenhaus_with_options(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_CantorZassenhausOptions* options,
    datamunge_algorithms_GFPoly** factors, size_t* factor_count);

/** @brief As datamunge_algorithms_cantor_zassenhaus_with_options(), retaining DDF/EDF records. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cantor_zassenhaus_trace(
    const int64_t* f, size_t n, int64_t p, const datamunge_algorithms_CantorZassenhausOptions* options,
    datamunge_algorithms_CantorZassenhausTrace* out);

/** @brief Releases @p poly's coefficients and empties it (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_GFPoly_free(datamunge_algorithms_GFPoly* poly);

/** @brief Releases @p count polynomials and the array itself (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_GFPoly_array_free(datamunge_algorithms_GFPoly* polys, size_t count);

/** @brief Releases both members and empties @p qr (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_PolyDivMod_free(datamunge_algorithms_PolyDivMod* qr);

/** @brief Releases every owned member and empties @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_PolynomialDivisionTrace_free(datamunge_algorithms_PolynomialDivisionTrace* trace);

/** @brief Releases every owned member and empties @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_ChienTrace_free(datamunge_algorithms_ChienTrace* trace);

/** @brief Releases every owned member and empties @p trace (NULL-safe). */
DATAMUNGE_C_API void datamunge_algorithms_CantorZassenhausTrace_free(datamunge_algorithms_CantorZassenhausTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_POLYNOMIAL_GF_H */
