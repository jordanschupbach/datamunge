/** @file conjugate_gradient.h
 *  @brief Checked conjugate-gradient solver, actual steps and Dirichlet fixtures (C++:
 * conjugate_gradient.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_CONJUGATE_GRADIENT_H
#define DATAMUNGE_ALGORITHMS_CONJUGATE_GRADIENT_H

#include <datamunge/algorithms/linear_solvers.h>
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Matrix presented as borrowed strided rows for separate shape and value validation. */
typedef struct datamunge_algorithms_IterativeMatrix {
  const datamunge_cvec_f64* rows;  /**< Row views. */
  size_t                    count; /**< Number of rows. */
} datamunge_algorithms_IterativeMatrix;

/** @brief Computed stopping reason for conjugate gradient. */
typedef enum datamunge_algorithms_CGStop {
  DATAMUNGE_CG_CONVERGED,             /**< True residual reached the tolerance. */
  DATAMUNGE_CG_ITERATION_LIMIT,       /**< Requested step budget was exhausted. */
  DATAMUNGE_CG_NONPOSITIVE_CURVATURE, /**< Actual p transpose A p was nonpositive. */
  DATAMUNGE_CG_RESIDUAL_GAP           /**< Recursive residual stopped without true convergence. */
} datamunge_algorithms_CGStop;

/** @brief Absolute stopping and optional snapshot admission policy. */
typedef struct datamunge_algorithms_ConjugateGradientOptions {
  int    max_iterations;   /**< Nonnegative iteration budget. */
  double tolerance;        /**< Nonnegative, finite absolute tolerance. */
  size_t max_trace_values; /**< Online cap on observed vector entries; zero is unlimited. */
} datamunge_algorithms_ConjugateGradientOptions;

/** @brief Actual completed step. Vector views are valid only during the callback. */
typedef struct datamunge_algorithms_ConjugateGradientStep {
  int                iteration;          /**< One-based completed iteration. */
  datamunge_cvec_f64 x;                  /**< Actual new iterate. */
  datamunge_cvec_f64 r;                  /**< Actual new recursive residual vector. */
  datamunge_cvec_f64 p;                  /**< Direction used. */
  datamunge_cvec_f64 ap;                 /**< Actual rounded A p. */
  long double        alpha;              /**< Step size. */
  long double        beta;               /**< Next direction coefficient, zero when unused. */
  long double        recursive_residual; /**< Norm of r. */
  long double        true_residual;      /**< Norm of b - A x. */
  bool               has_next_direction; /**< Whether the solver forms another direction. */
} datamunge_algorithms_ConjugateGradientStep;

/** @brief Receive a completed actual CG step.
 *  @param userdata Observer context.
 *  @param step Borrowed step record.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_ConjugateGradientObserver)(
    void*                                             userdata,
    const datamunge_algorithms_ConjugateGradientStep* step);

/** @brief Owned solution, stop reason and actual work. Release solution with
 * datamunge_algorithms_IterativeSolution_free(). */
typedef struct datamunge_algorithms_ConjugateGradientRun {
  datamunge_algorithms_IterativeSolution solution; /**< Owned iterate and true residual. */
  datamunge_algorithms_CGStop            stop;     /**< Computed stop reason. */
  size_t                                 products; /**< Actual operator applications. */
  long double initial_residual;                    /**< Norm of the RHS at the zero start. */
  long double recursive_residual;                  /**< Norm of the last recursive residual. */
} datamunge_algorithms_ConjugateGradientRun;

/** @brief Solve a finite, exactly symmetric dense system from zero.
 *  @param a Square matrix; positive definiteness is a precondition.
 *  @param b Borrowed RHS view.
 *  @param options Absolute controls; the trace cap applies only when observing.
 *  @param observe Optional callback for each completed step.
 *  @param userdata Observer context.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY, or an observer error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_conjugate_gradient_dense(
    datamunge_algorithms_IterativeMatrix           a,
    datamunge_cvec_f64                             b,
    datamunge_algorithms_ConjugateGradientOptions  options,
    datamunge_algorithms_ConjugateGradientObserver observe,
    void*                                          userdata,
    datamunge_algorithms_ConjugateGradientRun*     out);

/** @brief Solve a system from zero using a caller-supplied operator.
 *  @param apply Operator producing a finite vector of the same length as its input.
 *  @param operator_data Context passed to the operator.
 *  @param b Borrowed RHS view.
 *  @param options Absolute controls; the trace cap applies only when observing.
 *  @param observe Optional callback for each completed step.
 *  @param userdata Observer context.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_OVERFLOW,
 *          DATAMUNGE_NO_MEMORY, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_conjugate_gradient_operator(
    datamunge_algorithms_LinearOperator            apply,
    void*                                          operator_data,
    datamunge_cvec_f64                             b,
    datamunge_algorithms_ConjugateGradientOptions  options,
    datamunge_algorithms_ConjugateGradientObserver observe,
    void*                                          userdata,
    datamunge_algorithms_ConjugateGradientRun*     out);

/** @brief Check the dense Laplacian dimensions and optional entry cap.
 *  @param n Number of coordinates.
 *  @param cap Maximum entries or zero for no policy limit.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_laplacian_1d_matrix_check(size_t n, size_t cap);

/** @brief Fill one row of the Dirichlet tridiagonal matrix.
 *  @param n Number of coordinates.
 *  @param row Zero-based valid row index.
 *  @param out Caller buffer of n values. */
DATAMUNGE_C_API void datamunge_algorithms_laplacian_1d_row(size_t n, size_t row, double* out);

/** @brief Apply the Dirichlet stencil to a finite vector.
 *  @param x Borrowed input view.
 *  @param out Disjoint destination of x.size values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_laplacian_1d_apply(datamunge_cvec_f64 x, double* out);

/** @brief Fill the exact-form solution to the unit RHS.
 *  @param n Number of coordinates.
 *  @param cap Maximum dimension or zero for no policy limit.
 *  @param out Caller buffer of n values, unused when the cap is exceeded.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_laplacian_1d_unit_solution(size_t n, size_t cap, double* out);

DATAMUNGE_C_END
#endif
