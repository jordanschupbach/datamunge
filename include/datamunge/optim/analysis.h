/** @file analysis.h
 *  @brief Optimizer experiment fixtures, callback traces and post-run diagnostics in C.
 *
 *  Backs datamunge/optim/analysis.hpp:
 *  - datamunge_optim_OptimizationTrace (opaque) stores callback requests (kind, coordinates,
 *    value, gradient norm, component, cumulative term-gradient cost); the trace tables are
 *    library-allocated (release with datamunge_optim_TraceTable_free()).
 *  - The fixtures (QuadraticObjective, SmoothBenchmark, EqualityQuadratic,
 *    NonnegativeQuadratic, LeastSquaresObjective, L1LeastSquaresObjective, CurveResidual) are
 *    stateless kernels over borrowed fixture views: the caller owns the arrays a view points
 *    to (the C++ classes keep them in their members; LeastSquaresObjective::design() hands out
 *    a reference to its rows, so the design is a row-pointer array). Fixed-size outputs go to
 *    caller buffers.
 *  - proximal_mapping_norm, check_residual_jacobian and residual_gradient_norm run over the
 *    callback tables of function_types.h; optimization_comparison writes onto a plot builder.
 *
 *  Errors keep the C++ exception types and messages (std::invalid_argument ->
 *  DATAMUNGE_INVALID_ARGUMENT, std::overflow_error -> DATAMUNGE_OVERFLOW). Every fixture call
 *  validates its coordinates first: "optimization fixture: coordinate shape" (wrong length or
 *  zero dimension) and "optimization fixture: nonfinite coordinates".
 */
#ifndef DATAMUNGE_OPTIM_ANALYSIS_H
#define DATAMUNGE_OPTIM_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/optim/function_types.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* ------------------------------------------------------------------ helpers */

/** @brief Euclidean norm accumulated with hypot (nonfinite if any component is). */
DATAMUNGE_C_API double datamunge_optim_analysis_norm(const double* x, size_t n);
/** @brief Half the sum of squared residuals, accumulated in long double. */
DATAMUNGE_C_API double datamunge_optim_analysis_half_sse(const double* r, size_t n);
/** @brief Requires @p size == @p n, @p n > 0 and finite entries (the fixtures' coordinate check).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("optimization fixture: coordinate shape" /
 *          "optimization fixture: nonfinite coordinates"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_analysis_check_point(const double* x, size_t size, size_t n);
/** @brief Formats @p value like `std::format("{:.6g}")` (C locale) into @p buffer.
 *  @return The length the full text needs (as snprintf). 32 bytes always suffice. */
DATAMUNGE_C_API int datamunge_optim_analysis_format_compact(double value, char* buffer, size_t size);

/* ------------------------------------------------------------------ trace */

/** @brief Owned callback history (C++ OptimizationTrace). NULL is a valid empty trace for every
 *         read-only function. */
typedef struct datamunge_optim_OptimizationTrace datamunge_optim_OptimizationTrace;

/** @brief Creates an empty trace.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_create(datamunge_optim_OptimizationTrace** out);
/** @brief Releases a trace (NULL is ignored). */
DATAMUNGE_C_API void datamunge_optim_OptimizationTrace_free(datamunge_optim_OptimizationTrace* t);
/** @brief Deep copy (NULL copies to NULL).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_clone(const datamunge_optim_OptimizationTrace* t,
                                                                        datamunge_optim_OptimizationTrace** out);
/** @brief Appends one callback request (coordinates and kind copied).
 *  @param terms Nominal component gradients charged, added to the cumulative cost.
 *  @param component Sampled term index, NaN for a full callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("trace coordinate dimensions differ") when
 *          @p n differs from the first event's dimension, or DATAMUNGE_NO_MEMORY (trace
 *          unchanged on failure). */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_record(datamunge_optim_OptimizationTrace* t,
                                                                         datamunge_text kind, const double* x,
                                                                         size_t n, double value, double norm,
                                                                         size_t terms, double component);
/** @brief Number of stored events. */
DATAMUNGE_C_API size_t datamunge_optim_OptimizationTrace_calls(const datamunge_optim_OptimizationTrace* t);
/** @brief Coordinate count of the events (0 when empty). */
DATAMUNGE_C_API size_t datamunge_optim_OptimizationTrace_dimension(const datamunge_optim_OptimizationTrace* t);
/** @brief Kind of event @p i (< calls), borrowed until the trace changes. */
DATAMUNGE_C_API datamunge_text datamunge_optim_OptimizationTrace_kind(const datamunge_optim_OptimizationTrace* t,
                                                                     size_t i);
/** @brief Coordinates of event @p i (< calls; dimension values), borrowed until the trace changes. */
DATAMUNGE_C_API const double* datamunge_optim_OptimizationTrace_point(const datamunge_optim_OptimizationTrace* t,
                                                                     size_t i);
/** @brief Stored value of event @p i (NaN when unavailable). */
DATAMUNGE_C_API double datamunge_optim_OptimizationTrace_value(const datamunge_optim_OptimizationTrace* t, size_t i);
/** @brief Stored gradient norm of event @p i (NaN when unavailable). */
DATAMUNGE_C_API double datamunge_optim_OptimizationTrace_norm(const datamunge_optim_OptimizationTrace* t, size_t i);
/** @brief Component index of event @p i (NaN for full callbacks). */
DATAMUNGE_C_API double datamunge_optim_OptimizationTrace_component(const datamunge_optim_OptimizationTrace* t,
                                                                  size_t i);
/** @brief Cumulative nominal term-gradient cost after event @p i. */
DATAMUNGE_C_API double datamunge_optim_OptimizationTrace_term_cost(const datamunge_optim_OptimizationTrace* t,
                                                                  size_t i);

/** @brief Selected trace rows, column by column (library-allocated; NULL when rows is 0). */
typedef struct datamunge_optim_TraceTable {
  size_t rows;            /**< Selected events. */
  size_t dimension;       /**< Coordinate columns (0 when rows is 0). */
  size_t* index;          /**< Zero-based event index of each row. */
  double* event;          /**< One-based event number of each row. */
  double* value;          /**< Stored or sampled value. */
  double* gradient_norm;  /**< Stored gradient norm. */
  double* term_gradients; /**< Cumulative nominal term-gradient cost. */
  double* component;      /**< Component index (NaN for full callbacks). */
  double* x;              /**< Coordinates, column-major: x[j * rows + i]. */
} datamunge_optim_TraceTable;

/** @brief Releases a table's arrays and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_optim_TraceTable_free(datamunge_optim_TraceTable* table);
/** @brief Events of kind @p kind, evaluating @p objective once at each (in event order).
 *  @return DATAMUNGE_OK, the callback's status (table empty) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_sample(const datamunge_optim_OptimizationTrace* t,
                                                                         datamunge_optim_ArbitraryFunction objective,
                                                                         datamunge_text kind,
                                                                         datamunge_optim_TraceTable* out);
/** @brief "value" and "residuals" events with their stored values (no callbacks).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_values(const datamunge_optim_OptimizationTrace* t,
                                                                         datamunge_optim_TraceTable* out);
/** @brief Every event with its stored values (no callbacks).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_requests(const datamunge_optim_OptimizationTrace* t,
                                                                           datamunge_optim_TraceTable* out);
/** @brief Calls per kind in byte-lexicographic kind order, then a "term_gradient_equivalents" row
 *         holding the final cumulative cost.
 *  @param kinds Receives the kinds (library-allocated array of views borrowed from the trace;
 *         valid until it changes; free the array with datamunge_free).
 *  @param calls Receives the counts (library-allocated, free with datamunge_free).
 *  @param n Receives the number of rows (distinct kinds plus one).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_OptimizationTrace_counts(const datamunge_optim_OptimizationTrace* t,
                                                                         datamunge_text** kinds, double** calls,
                                                                         size_t* n);

/* ------------------------------------------------------------------ QuadraticObjective */

/** @brief Borrowed view of .5*(x-centre)'H*(x-centre) (C++ QuadraticObjective). */
typedef struct datamunge_optim_QuadraticObjective {
  size_t dimension;     /**< Coordinate count (> 0). */
  const double* centre; /**< Minimizer, dimension values. */
  const double* matrix; /**< Row-major dimension x dimension SPD curvature. */
} datamunge_optim_QuadraticObjective;

/** @brief Validates the controls and builds H: diagonal + coupling*11', first plane rotated by
 *         @p angle.
 *  @param matrix Receives the row-major @p ndiagonal x @p ndiagonal matrix.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks of diagonal and centre,
 *          "quadratic coupling/angle", "quadratic curvature must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_QuadraticObjective_build(const double* diagonal, size_t ndiagonal,
                                                                         const double* centre, size_t ncentre,
                                                                         double coupling, double angle,
                                                                         double* matrix);
/** @brief Half quadratic form at @p x.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (coordinate checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_QuadraticObjective_evaluate(
    const datamunge_optim_QuadraticObjective* f, const double* x, size_t n, double* value);
/** @brief H*(x-centre) into @p gradient (dimension values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_QuadraticObjective_gradient(
    const datamunge_optim_QuadraticObjective* f, const double* x, size_t n, double* gradient);
/** @brief Copies H into @p hessian (row-major, dimension^2 values) after checking @p x.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_QuadraticObjective_hessian(
    const datamunge_optim_QuadraticObjective* f, const double* x, size_t n, double* hessian);

/* ------------------------------------------------------------------ SmoothBenchmark */

/** @brief Named two-dimensional benchmark surfaces (C++ SmoothBenchmark). */
typedef enum datamunge_optim_SmoothBenchmark {
  DATAMUNGE_OPTIM_SMOOTH_ROSENBROCK = 0, /**< (1-x)^2+100*(y-x^2)^2. */
  DATAMUNGE_OPTIM_SMOOTH_RASTRIGIN = 1,  /**< 20+sum(x_j^2-10*cos(2*pi*x_j)). */
  DATAMUNGE_OPTIM_SMOOTH_BUMPY = 2       /**< (x-3)^2+(y+1)^2+5*sin(x)*cos(y). */
} datamunge_optim_SmoothBenchmark;

/** @brief Parses "rosenbrock", "rastrigin" or "bumpy".
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("unknown smooth benchmark"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SmoothBenchmark_parse(datamunge_text name,
                                                                      datamunge_optim_SmoothBenchmark* out);
/** @brief Objective value at two coordinates.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SmoothBenchmark_evaluate(datamunge_optim_SmoothBenchmark f,
                                                                         const double* x, size_t n, double* value);
/** @brief Exact gradient (2 values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SmoothBenchmark_gradient(datamunge_optim_SmoothBenchmark f,
                                                                         const double* x, size_t n,
                                                                         double* gradient);
/** @brief Exact Hessian (row-major 2x2).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_SmoothBenchmark_hessian(datamunge_optim_SmoothBenchmark f,
                                                                        const double* x, size_t n, double* hessian);

/* ------------------------------------------------------------------ EqualityQuadratic */

/** @brief Borrowed view of .5*||x-target||^2 subject to sum(x)=total (C++ EqualityQuadratic). */
typedef struct datamunge_optim_EqualityQuadratic {
  size_t dimension;     /**< Coordinate count (> 0). */
  const double* target; /**< Unconstrained target. */
  double total;         /**< Required sum. */
} datamunge_optim_EqualityQuadratic;

/** @brief Post-run KKT control of an EqualityQuadratic point. */
typedef struct datamunge_optim_EqualityDiagnostics {
  double feasibility;  /**< |sum(x)-total|. */
  double stationarity; /**< Norm of gradient + multiplier. */
  double distance;     /**< Distance to the exact optimum. */
  double multiplier;   /**< Exact multiplier (sum(target)-total)/dimension. */
} datamunge_optim_EqualityDiagnostics;

/** @brief Validates a fixture view.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks of the target,
 *          "nonfinite equality total"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EqualityQuadratic_validate(const datamunge_optim_EqualityQuadratic* f);
/** @brief .5*||x-target||^2.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (coordinate checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_EqualityQuadratic_evaluate(const datamunge_optim_EqualityQuadratic* f,
                                                                           const double* x, size_t n, double* value);
/** @brief x-target into @p gradient.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EqualityQuadratic_gradient(const datamunge_optim_EqualityQuadratic* f,
                                                                           const double* x, size_t n,
                                                                           double* gradient);
/** @brief The single equality sum(x)-total.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_EqualityQuadratic_constraint(
    const datamunge_optim_EqualityQuadratic* f, const double* x, size_t n, double* value);
/** @brief Exact constrained optimum into @p out (dimension values). */
DATAMUNGE_C_API void datamunge_optim_EqualityQuadratic_optimum(const datamunge_optim_EqualityQuadratic* f,
                                                              double* out);
/** @brief Feasibility, stationarity, distance and multiplier at @p x.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (coordinate checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_EqualityQuadratic_diagnostics(
    const datamunge_optim_EqualityQuadratic* f, const double* x, size_t n, datamunge_optim_EqualityDiagnostics* out);

/* ------------------------------------------------------------------ NonnegativeQuadratic */

/** @brief Borrowed view of .5*||x-target||^2 subject to x>=0 (C++ NonnegativeQuadratic). */
typedef struct datamunge_optim_NonnegativeQuadratic {
  size_t dimension;     /**< Coordinate count (> 0). */
  const double* target; /**< Unconstrained target. */
} datamunge_optim_NonnegativeQuadratic;

/** @brief Post-run KKT control of a NonnegativeQuadratic point. */
typedef struct datamunge_optim_NonnegativeDiagnostics {
  double feasibility;     /**< max(0, max_j -x_j). */
  double stationarity;    /**< Norm of gradient minus candidate multipliers max(gradient, 0). */
  double complementarity; /**< max_j |lambda_j x_j|. */
  double distance;        /**< Distance to the exact optimum. */
} datamunge_optim_NonnegativeDiagnostics;

/** @brief Validates a fixture view.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks of the target). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_validate(
    const datamunge_optim_NonnegativeQuadratic* f);
/** @brief .5*||x-target||^2.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (coordinate checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_evaluate(
    const datamunge_optim_NonnegativeQuadratic* f, const double* x, size_t n, double* value);
/** @brief x-target into @p gradient.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_gradient(
    const datamunge_optim_NonnegativeQuadratic* f, const double* x, size_t n, double* gradient);
/** @brief -x into @p out (solver convention c(x)<=0).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_inequalities(
    const datamunge_optim_NonnegativeQuadratic* f, const double* x, size_t n, double* out);
/** @brief Exact optimum max(target, 0) into @p out. */
DATAMUNGE_C_API void datamunge_optim_NonnegativeQuadratic_optimum(const datamunge_optim_NonnegativeQuadratic* f,
                                                                 double* out);
/** @brief Log-barrier path point for weight @p mu into @p out.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("invalid barrier weight"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_barrier_optimum(
    const datamunge_optim_NonnegativeQuadratic* f, double mu, double* out);
/** @brief Orthant KKT residuals at @p x.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (coordinate checks) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_NonnegativeQuadratic_diagnostics(
    const datamunge_optim_NonnegativeQuadratic* f, const double* x, size_t n,
    datamunge_optim_NonnegativeDiagnostics* out);

/* ------------------------------------------------------------------ LeastSquaresObjective */

/** @brief Borrowed view of sum_i .5*(a_i'x-y_i)^2 (C++ LeastSquaresObjective). */
typedef struct datamunge_optim_LeastSquaresObjective {
  size_t rows;                 /**< Observations (> 0). */
  size_t cols;                 /**< Parameters (> 0). */
  const double* const* design; /**< rows pointers to cols values each. */
  const double* response;      /**< rows outcomes. */
} datamunge_optim_LeastSquaresObjective;

/** @brief Validates ragged input rows before they form a view.
 *  @param design Row pointers; @p row_sizes their lengths; @p nrows their count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks of the response against
 *          the row count, then of every row against the first row's length). */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_validate(const double* const* design,
                                                                               const size_t* row_sizes,
                                                                               size_t nrows, const double* response,
                                                                               size_t nresponse);
/** @brief Full-sum half SSE.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_evaluate(
    const datamunge_optim_LeastSquaresObjective* f, const double* x, size_t n, double* value);
/** @brief Summed gradient X'(Xx-y) into @p gradient (cols values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_gradient(
    const datamunge_optim_LeastSquaresObjective* f, const double* x, size_t n, double* gradient);
/** @brief Term @p i: .5*(a_i'x-y_i)^2.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks, "least squares
 *          component index"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_evaluate_term(
    const datamunge_optim_LeastSquaresObjective* f, const double* x, size_t n, size_t i, double* value);
/** @brief Gradient of term @p i, a_i*(a_i'x-y_i), into @p gradient (cols values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks, "least squares
 *          component index"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_gradient_term(
    const datamunge_optim_LeastSquaresObjective* f, const double* x, size_t n, size_t i, double* gradient);
/** @brief Largest eigenvalue of X'X/rows, floored at zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_OVERFLOW ("nonfinite mean-loss Gram matrix" / "nonfinite
 *          mean-loss Lipschitz constant"), DATAMUNGE_NO_MEMORY or the eigensolver's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_LeastSquaresObjective_mean_loss_lipschitz(
    const datamunge_optim_LeastSquaresObjective* f, double* out);

/* ------------------------------------------------------------------ L1LeastSquaresObjective */

/** @brief Borrowed view of .5*mean residual^2 + lambda*L1 (C++ L1LeastSquaresObjective). */
typedef struct datamunge_optim_L1LeastSquaresObjective {
  datamunge_optim_LeastSquaresObjective least_squares; /**< Sum-loss data. */
  double lambda;                                       /**< Nonnegative penalty. */
  bool penalize_first;                                 /**< Whether coefficient 0 is penalised. */
} datamunge_optim_L1LeastSquaresObjective;

/** @brief Validates the penalty.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("invalid L1 penalty"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_L1LeastSquaresObjective_validate_lambda(double lambda);
/** @brief Composite objective value.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_L1LeastSquaresObjective_evaluate(
    const datamunge_optim_L1LeastSquaresObjective* f, const double* x, size_t n, double* value);
/** @brief Smooth mean-loss gradient into @p gradient (cols values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_L1LeastSquaresObjective_gradient(
    const datamunge_optim_L1LeastSquaresObjective* f, const double* x, size_t n, double* gradient);
/** @brief Soft threshold at step*lambda into @p out (cols values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks, "positive finite
 *          proximal step required"). */
DATAMUNGE_C_API datamunge_status datamunge_optim_L1LeastSquaresObjective_proximal(
    const datamunge_optim_L1LeastSquaresObjective* f, const double* x, size_t n, double step, double* out);

/* ------------------------------------------------------------------ CurveResidual */

/** @brief Curve families of CurveResidual and optimization_curve_data. */
typedef enum datamunge_optim_CurveModel {
  DATAMUNGE_OPTIM_CURVE_EXPONENTIAL = 0,        /**< A*exp(-k*x); parameters (A,k). */
  DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET = 1, /**< A*exp(-k*x)+c; parameters (A,k,c). */
  DATAMUNGE_OPTIM_CURVE_LOGISTIC = 2            /**< L/(1+exp(-k*(x-mid))); parameters (L,k,mid). */
} datamunge_optim_CurveModel;

/** @brief Borrowed view of a curve-fitting sample (C++ CurveResidual). */
typedef struct datamunge_optim_CurveResidual {
  size_t n;                         /**< Observations (> 0). */
  const double* x;                  /**< Sample inputs. */
  const double* y;                  /**< Observed outcomes. */
  datamunge_optim_CurveModel model; /**< Curve family. */
} datamunge_optim_CurveResidual;

/** @brief Parses "exponential", "exponential_offset" or "logistic".
 *  @param what Message on failure ("unknown curve family" for CurveResidual).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (@p what). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CurveModel_parse(datamunge_text name, const char* what,
                                                                 datamunge_optim_CurveModel* out);
/** @brief Parameter count of a family (2 or 3). */
DATAMUNGE_C_API size_t datamunge_optim_CurveModel_parameters(datamunge_optim_CurveModel model);
/** @brief Validates the sample: coordinate checks of x then y against @p n. */
DATAMUNGE_C_API datamunge_status datamunge_optim_CurveResidual_validate(const datamunge_optim_CurveResidual* f);
/** @brief Fitted values at the sample inputs into @p out (n values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CurveResidual_predict(const datamunge_optim_CurveResidual* f,
                                                                      const double* x, size_t n, double* out);
/** @brief Fitted minus observed values into @p out (n values).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CurveResidual_residuals(const datamunge_optim_CurveResidual* f,
                                                                        const double* x, size_t n, double* out);
/** @brief Analytic Jacobian into @p out (row-major n x parameters).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (coordinate checks). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CurveResidual_jacobian(const datamunge_optim_CurveResidual* f,
                                                                       const double* x, size_t n, double* out);

/** @brief Noisy curve sample (C++ optimization_curve_data): MT19937-64 seeded with @p seed and the
 *         library normal sampler (draws differ from the pre-port std::normal_distribution).
 *  @param x,y,truth Receive library-allocated arrays of @p n values (free with datamunge_free).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("invalid curve recipe": n < 3 or unknown
 *          model) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_optimization_curve_data(datamunge_text model, size_t n, uint64_t seed,
                                                                        double** x, double** y, double** truth);

/* ------------------------------------------------------------------ diagnostics */

/** @brief Norm of (x-prox(x-step*gradient(x),step))/step: one gradient and one prox call.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("positive mapping step required", "mapping
 *          gradient dimension", "mapping proximal dimension"), DATAMUNGE_NO_MEMORY or a callback's
 *          status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_proximal_mapping_norm(datamunge_optim_ProximalFunction f,
                                                                      const double* x, size_t n, double step,
                                                                      double* out);
/** @brief Max absolute error of each Jacobian column against central differences.
 *  @param errors Receives @p n values (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("invalid derivative check step", "residual
 *          Jacobian rows", "residual Jacobian columns"), DATAMUNGE_NO_MEMORY or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_check_residual_jacobian(datamunge_optim_ResidualFunction f,
                                                                        const double* x, size_t n, double step,
                                                                        double* errors);
/** @brief Norm of J'r at @p x: one residual and one Jacobian call.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("residual gradient rows", "residual gradient
 *          columns"), DATAMUNGE_NO_MEMORY or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_optim_residual_gradient_norm(datamunge_optim_ResidualFunction f,
                                                                       const double* x, size_t n, double* out);

/** @brief Plots sampled objective gaps of several traces (C++ optimization_comparison).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("optimization labels mismatch", "no finite
 *          optimization samples"), a callback's status or a plot builder failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_optimization_comparison(
    datamunge_plot_PlotBuilder* p, datamunge_optim_ArbitraryFunction objective,
    const datamunge_optim_OptimizationTrace* const* traces, size_t ntraces, const datamunge_text* labels,
    size_t nlabels, datamunge_text kind, double reference, bool best_observed, bool term_axis);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ANALYSIS_H */
