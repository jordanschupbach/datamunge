/** @file index_calculus_analysis.h
 *  @brief Illustrative cost models and preparation diagrams over real trace records.
 *
 *  C++: datamunge/algorithms/index_calculus_analysis.hpp wraps these functions. */
#ifndef DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_ANALYSIS_H

#include <datamunge/algorithms/index_calculus.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief One pair of formula values in log space. */
typedef struct datamunge_algorithms_IndexCalculusModelPoint {
  double bits;          /**< Hypothetical log2 of the modulus. */
  double index_log10;   /**< c sqrt(ln p ln ln p) / ln 10. */
  double generic_log10; /**< log10(sqrt(p)). */
} datamunge_algorithms_IndexCalculusModelPoint;

/** @brief Evaluate the illustrative index-calculus and square-root models in log space.
 *  @param bits Borrowed finite hypothetical bit lengths, each at least two.
 *  @param count Number of bit lengths.
 *  @param c Positive finite illustrative constant.
 *  @param out Receives an owned array in input order, or NULL for no input. Release with
 * datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT on bad input, DATAMUNGE_OVERFLOW on a
 *          nonfinite result, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus_cost_models(
    const double*                                  bits,
    size_t                                         count,
    double                                         c,
    datamunge_algorithms_IndexCalculusModelPoint** out);

/** @brief Scalars and dimensions of a borrowed relation record. */
typedef struct datamunge_algorithms_IndexCalculusRelationShape {
  size_t   attempt;     /**< One-based trial position. */
  uint64_t exponent;    /**< Actual sampled exponent. */
  uint64_t residue;     /**< Actual modular residue. */
  size_t   power_count; /**< Number of factor-base exponents. */
} datamunge_algorithms_IndexCalculusRelationShape;

/** @brief Borrow relation metadata at an admitted index during the diagram call.
 *  @param context Caller context. @param index Zero-based accepted-relation index.
 *  @return Relation metadata copied by value. */
typedef datamunge_algorithms_IndexCalculusRelationShape (
    *datamunge_algorithms_IndexCalculusRelationAt)(const void* context, size_t index);

/** @brief Borrow stage metadata at an admitted index during the diagram call.
 *  @param context Caller context. @param index Zero-based linear-stage index.
 *  @return Stage metadata copied by value. The diagram uses solution_count and leaves solution
 * unused. */
typedef datamunge_algorithms_IndexCalculusStage (
    *datamunge_algorithms_IndexCalculusStageAt)(const void* context, size_t index);

/** @brief Borrow preparation history without copying its powered factors or solutions. */
typedef struct datamunge_algorithms_IndexCalculusHistoryView {
  const void* context;        /**< Context for both accessors. */
  size_t      relation_count; /**< Number of accepted relation records. */
  datamunge_algorithms_IndexCalculusRelationAt
         relation_at; /**< Required when relation_count is nonzero. */
  size_t stage_count; /**< Number of producing linear stage records. */
  datamunge_algorithms_IndexCalculusStageAt stage_at; /**< Required when stage_count is nonzero. */
} datamunge_algorithms_IndexCalculusHistoryView;

/** @brief Draw actual preparation summaries after checking the public table and history dimensions.
 *  @param table Borrowed preparation table, validated by a zero-budget query at target one.
 *  @param history Borrowed history in producing order; accessors are called only within this call.
 *  @param max_variables Factor-base display cap (zero disables).
 *  @param max_stages Linear-stage display cap (zero disables).
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR on exceeded cap, DATAMUNGE_INVALID_ARGUMENT on bad
 *          table/history, DATAMUNGE_NO_MEMORY, or an error from the table validator or diagram. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_index_calculus_preparation_diagram(
    const datamunge_algorithms_IndexCalculusTable* table,
    datamunge_algorithms_IndexCalculusHistoryView  history,
    size_t                                         max_variables,
    size_t                                         max_stages,
    datamunge_plot_Diagram**                       out);

DATAMUNGE_C_END
#endif
