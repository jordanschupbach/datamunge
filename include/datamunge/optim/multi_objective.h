/** @file multi_objective.h
 *  @brief Pareto dominance, non-dominated fronts, exact 2-D/3-D hypervolume and the real-coded
 *         variation operators (SBX, polynomial mutation) shared by multi-objective optimizers.
 *
 *  C++: datamunge/optim/multi_objective.hpp wraps this API. Objective vectors are passed as row
 *  pointers with their lengths.
 *
 *  References: Zitzler and Thiele (1998); Fonseca, Paquete and López-Ibáñez (2006);
 *  Deb and Agrawal (1995), Complex Systems 9; Deb and Goyal (1996).
 */
#ifndef DATAMUNGE_OPTIM_MULTI_OBJECTIVE_H
#define DATAMUNGE_OPTIM_MULTI_OBJECTIVE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Minimization dominance: a <= b everywhere and a < b somewhere (over the first m entries).
 *  @return 1 or 0. */
DATAMUNGE_C_API int datamunge_optim_dominates(const double* a, const double* b, size_t m);

/** @brief Indices of the points that no other point dominates (dominance over the dominating
 *         point's length), in input order.
 *  @param objectives Row pointers.  @param sizes Row lengths.  @param n Number of points.
 *  @param indices Receives up to @p n indices (caller buffer).  @param count Receives their number. */
DATAMUNGE_C_API void datamunge_optim_non_dominated_front(const double* const* objectives, const size_t* sizes, size_t n,
                                                         size_t* indices, size_t* count);

/** @brief Exact hypervolume dominated by the objective vectors and bounded by @p reference.
 *  @param reference Reference point of m = 2 or 3 objectives.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (other m, a length mismatch or a nonfinite
 *          value) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_hypervolume(const double* const* objectives, const size_t* sizes,
                                                             size_t n, const double* reference, size_t m, double* out);

/** @brief Simulated binary crossover of parents p1, p2 into c1, c2 (all of length n), clamped to
 *         [lower, upper]; applied with probability crossover_rate, else the children copy the parents.
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_sbx_crossover(const double* p1, const double* p2, double* c1,
                                                               double* c2, size_t n, const double* lower,
                                                               const double* upper, double crossover_rate,
                                                               double eta_c, datamunge_random_Source* source);

/** @brief Polynomial mutation of x (length n) in place, clamped to [lower, upper].
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_polynomial_mutation(double* x, size_t n, const double* lower,
                                                                     const double* upper, double mutation_rate,
                                                                     double eta_m, datamunge_random_Source* source);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_MULTI_OBJECTIVE_H */
