/** @file moead_examples.h
 *  @brief ZDT1 benchmark objective, its analytic front and front summary, and the original
 *         five-point MOEA/D Tchebycheff decomposition illustration.
 *
 *  C++: datamunge/optim/moead.hpp wraps this API (ZDT1Objective, zdt1_front_summary,
 *  zdt1_front, moead_original_choices).
 *
 *  Reference: E. Zitzler, K. Deb and L. Thiele (2000), Comparison of multiobjective evolutionary
 *  algorithms: Empirical results, Evolutionary Computation 8(2), 173-195.
 */
#ifndef DATAMUNGE_OPTIM_MOEAD_EXAMPLES_H
#define DATAMUNGE_OPTIM_MOEAD_EXAMPLES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/moead.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief ZDT1 objective state; usable as a multi-objective callback table through
 *         datamunge_optim_ZDT1Objective_function(). */
typedef struct datamunge_optim_ZDT1Objective {
  size_t variables;     /**< Decision dimension (at least 2). */
  double objectives[2]; /**< Storage of the last evaluation. */
} datamunge_optim_ZDT1Objective;

/** @brief Initializes a ZDT1 objective.
 *  @param f The objective.  @param variables Dimension (C++ default 30).
 *  @return DATAMUNGE_INVALID_ARGUMENT "ZDT1Objective: at least two variables required". */
DATAMUNGE_C_API datamunge_status datamunge_optim_ZDT1Objective_init(datamunge_optim_ZDT1Objective* f,
                                                                    size_t variables);

/** @brief f1 = x0, f2 = g (1 - sqrt(x0 / g)) with g = 1 + 9 sum(x1..) / (n - 1).
 *  @param f The objective.  @param x Coordinates.  @param n Their number.  @param out Receives (f1, f2).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("ZDT1Objective: invalid dimension", "ZDT1Objective: finite
 *          unit bounds required"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_ZDT1Objective_evaluate(const datamunge_optim_ZDT1Objective* f,
                                                                        const double* x, size_t n, double out[2]);

/** @brief Callback table over @p f (outputs point into f->objectives).
 *  @param f The objective (must outlive the table).  @return The table. */
DATAMUNGE_C_API datamunge_optim_MultiObjectiveFunction
datamunge_optim_ZDT1Objective_function(datamunge_optim_ZDT1Objective* f);

/** @brief Coverage and vertical gaps f2 - (1 - sqrt(f1)) of an approximate ZDT1 front. */
typedef struct datamunge_optim_ZDT1FrontSummary {
  size_t points;   /**< Supplied points. */
  double min_f1;   /**< Minimum first objective. */
  double max_f1;   /**< Maximum first objective. */
  double mean_gap; /**< Mean signed gap. */
  double max_gap;  /**< Maximum signed gap. */
} datamunge_optim_ZDT1FrontSummary;

/** @brief Summarizes objective vectors against the analytic ZDT1 curve.
 *  @param objectives Objective vector of each point.  @param sizes Their lengths.
 *  @param count Points (nonzero).  @param out Receives the summary.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("zdt1_front_summary: nonempty front required",
 *          "zdt1_front_summary: invalid objectives"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_zdt1_front_summary(const double* const* objectives,
                                                                    const size_t* sizes, size_t count,
                                                                    datamunge_optim_ZDT1FrontSummary* out);

/** @brief Samples the analytic front at f1 = i / (points - 1).
 *  @param points 2..1000000 (C++ default 101).
 *  @param out Receives 2 points values (f1, f2 pairs; datamunge_free).
 *  @return DATAMUNGE_INVALID_ARGUMENT "zdt1_front: at least two points required";
 *          DATAMUNGE_LENGTH_ERROR "zdt1_front: point cap exceeded"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_zdt1_front(size_t points, double** out);

/** @brief One discrete scalarization choice. */
typedef struct datamunge_optim_MOEADDiscreteChoice {
  double weight[2];     /**< Weight. */
  double objectives[2]; /**< Chosen rounded objective pair. */
  double score;         /**< Tchebycheff score (ideal (0,0), weight floor 1e-6). */
} datamunge_optim_MOEADDiscreteChoice;

/** @brief Number of choices of datamunge_optim_moead_original_choices(). */
#define DATAMUNGE_OPTIM_MOEAD_ORIGINAL_CHOICES 5

/** @brief The original five-point/five-weight illustration (first strict minimum wins).
 *  @param out Receives 5 choices in weight order. */
DATAMUNGE_C_API void datamunge_optim_moead_original_choices(datamunge_optim_MOEADDiscreteChoice* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_MOEAD_EXAMPLES_H */
