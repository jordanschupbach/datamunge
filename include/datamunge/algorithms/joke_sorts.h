/** @file joke_sorts.h
 *  @brief Teaching curiosities: bogosort (shuffle until sorted, capped) and slowsort
 *         (Broder and Stolfi's "multiply and surrender").
 *
 *  One function per element type: _f64 (double), _i64 (int64_t), _i32 (int32_t). Elements are
 *  compared with `<` only.
 *
 *  C++: datamunge/algorithms/joke_sorts.hpp wraps this API (other element types keep a
 *  generic C++ loop).
 */
#ifndef DATAMUNGE_ALGORITHMS_JOKE_SORTS_H
#define DATAMUNGE_ALGORITHMS_JOKE_SORTS_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Next value of the xorshift64 stream bogosort shuffles with (13, 7, 17 shifts).
 *  @param state The state (a zero seed is replaced by 0x9E3779B97F4A7C15 at seeding).
 *  @return The new state. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_joke_rng_next(uint64_t* state);

/** @brief Bogosort in place: Fisher-Yates shuffle until sorted, at most @p max_shuffles times.
 *  @param values The elements (may remain unsorted when the cap is hit).
 *  @param n Element count.
 *  @param seed Shuffle seed (0 selects 0x9E3779B97F4A7C15).
 *  @param max_shuffles Shuffle cap. */
DATAMUNGE_C_API void datamunge_algorithms_bogosort_f64(double* values, size_t n, uint64_t seed, long max_shuffles);
/** @copydoc datamunge_algorithms_bogosort_f64 */
DATAMUNGE_C_API void datamunge_algorithms_bogosort_i64(int64_t* values, size_t n, uint64_t seed, long max_shuffles);
/** @copydoc datamunge_algorithms_bogosort_f64 */
DATAMUNGE_C_API void datamunge_algorithms_bogosort_i32(int32_t* values, size_t n, uint64_t seed, long max_shuffles);

/** @brief Slowsort in place (correct, superpolynomial time; recursion depth O(n)).
 *  @param values The elements.
 *  @param n Element count. */
DATAMUNGE_C_API void datamunge_algorithms_slowsort_f64(double* values, size_t n);
/** @copydoc datamunge_algorithms_slowsort_f64 */
DATAMUNGE_C_API void datamunge_algorithms_slowsort_i64(int64_t* values, size_t n);
/** @copydoc datamunge_algorithms_slowsort_f64 */
DATAMUNGE_C_API void datamunge_algorithms_slowsort_i32(int32_t* values, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_JOKE_SORTS_H */
