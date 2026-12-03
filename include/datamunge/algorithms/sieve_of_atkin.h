/** @file sieve_of_atkin.h
 *  @brief The quadratic forms behind the Sieve of Atkin, operation counts for prime sieves, and
 *         analytic approximations of the prime-counting function.
 *
 *  Atkin and Bernstein's sieve marks a squarefree n > 3 as prime when the number of positive
 *  solutions of one quadratic form is odd: 4x^2+y^2=n for n = 1, 5 (mod 12), 3x^2+y^2=n for
 *  n = 7 (mod 12), and 3x^2-y^2=n with x > y for n = 11 (mod 12).
 *
 *  C++: datamunge/algorithms/sieve_of_atkin.hpp (and atkin_primes() in primality.hpp) wrap
 *  this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SIEVE_OF_ATKIN_H
#define DATAMUNGE_ALGORITHMS_SIEVE_OF_ATKIN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The three quadratic forms of the Sieve of Atkin. */
typedef enum datamunge_algorithms_AtkinForm {
  DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED = 0,  /**< 4x^2+y^2, n = 1, 5 (mod 12). */
  DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_PLUS_Y_SQUARED = 1, /**< 3x^2+y^2, n = 7 (mod 12). */
  DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_MINUS_Y_SQUARED = 2 /**< 3x^2-y^2 with x > y, n = 11 (mod 12). */
} datamunge_algorithms_AtkinForm;

/** @brief Operation counts of one run of a prime sieve. */
typedef struct datamunge_algorithms_SieveWork {
  uint64_t limit;           /**< Inclusive upper bound sieved. */
  uint64_t primes;          /**< pi(limit). */
  uint64_t lattice_points;  /**< Atkin: (x, y) pairs visited across the three forms. */
  uint64_t toggles;         /**< Atkin: flags flipped (a residue test passed). */
  uint64_t square_removals; /**< Atkin: multiples of p^2 cleared. */
  uint64_t crossings;       /**< Eratosthenes: multiples of primes crossed out. */
} datamunge_algorithms_SieveWork;

/** @brief Number of solutions of form(x, y) = n in positive integers (x > y for the third form).
 *  @param n The target.
 *  @param form The quadratic form (an unknown value gives 0).
 *  @return The number of representations. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_atkin_form_representations(uint64_t n,
                                                                         datamunge_algorithms_AtkinForm form);

/** @brief The form the Sieve of Atkin uses for @p n, chosen by n mod 12.
 *  @param n The number.
 *  @param form Receives the form when the result is nonzero (left unchanged otherwise).
 *  @return 1 when n mod 12 is 1, 5, 7 or 11; 0 otherwise. */
DATAMUNGE_C_API int datamunge_algorithms_atkin_form_for(uint64_t n, datamunge_algorithms_AtkinForm* form);

/** @brief All primes <= @p limit by the Sieve of Atkin.
 *  @param limit Inclusive upper bound.
 *  @param out Receives a datamunge_alloc'd array (NULL when empty), freed with datamunge_free().
 *  @param count Receives the number of primes.
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_atkin_primes(uint64_t limit, uint64_t** out, size_t* count);

/** @brief Runs the Sieve of Atkin up to @p limit, counting its operations.
 *  @param limit Inclusive upper bound.
 *  @param out Receives the counts.
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_atkin_sieve_work(uint64_t limit,
                                                                       datamunge_algorithms_SieveWork* out);

/** @brief Runs the Sieve of Eratosthenes (crossing out from p^2) up to @p limit, counting crossings.
 *  @param limit Inclusive upper bound.
 *  @param out Receives the counts.
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_eratosthenes_sieve_work(uint64_t limit,
                                                                              datamunge_algorithms_SieveWork* out);

/** @brief The logarithmic integral li(x) (principal value) by Ramanujan's series, for x > 1.
 *  @param x The argument.
 *  @param out Receives li(x).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT if x <= 1 or NaN. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_logarithmic_integral(double x, double* out);

/** @brief Riemann's prime-counting approximation R(x) by the Gram series, for x >= 1.
 *  @param x The argument.
 *  @param out Receives R(x).
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT if x < 1 or NaN. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_riemann_prime_count(double x, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SIEVE_OF_ATKIN_H */
