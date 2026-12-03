/** @file ellipsoid.h
 *  @brief Factored central ellipsoid cuts, callback-driven convex minimisation with explicit
 *         stop reasons, optional actual-history capture and two-dimensional outlines.
 *
 *  An ellipsoid is E = {center + L*u : ||u|| <= 1} with an n by n lower-triangular factor L
 *  (finite, exactly zero above the diagonal, positive diagonal). Central cuts use scaled
 *  projections and a triangular rank-one factor update in long double, never forming
 *  P = L*L^T. The one-dimensional cut halves the interval.
 *
 *  Input states are borrowed views whose factor is a list of row views, so ragged shapes are
 *  reported exactly; outputs are owned and released with the matching _free function.
 *
 *  Errors (message in datamunge_last_error()): DATAMUNGE_INVALID_ARGUMENT for invalid
 *  states, parameters, callback shapes or nonfinite callback values; DATAMUNGE_LENGTH_ERROR
 *  for count/geometry limits and history quotas; DATAMUNGE_OVERFLOW for nonfinite computed
 *  geometry; DATAMUNGE_RUNTIME_ERROR for lost positive representability; DATAMUNGE_NO_MEMORY;
 *  a callback's own status is returned unchanged.
 *
 *  C++: datamunge/algorithms/ellipsoid.hpp wraps this API.
 *
 *  Reference: S. Boyd (2018), Ellipsoid Method, Stanford EE364b notes.
 */
#ifndef DATAMUNGE_ALGORITHMS_ELLIPSOID_H
#define DATAMUNGE_ALGORITHMS_ELLIPSOID_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/diagram.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed ellipsoid state (C++ `EllipsoidState`): center coordinates and one view per
 *         factor row; shapes are validated by every entry point. */
typedef struct datamunge_algorithms_EllipsoidStateView {
  const double* center;            /**< Center coordinates (n). */
  size_t n;                        /**< Center length. */
  const datamunge_cvec_f64* lower; /**< Factor rows (row_count views). */
  size_t row_count;                /**< Number of factor rows (must equal n). */
} datamunge_algorithms_EllipsoidStateView;

/** @brief Owned ellipsoid state; release with datamunge_algorithms_EllipsoidState_free(). */
typedef struct datamunge_algorithms_EllipsoidState {
  size_t n;      /**< Dimension. */
  double* center; /**< Center (n). */
  double* lower;  /**< Row-major n by n lower factor, stored upper zeros included. */
} datamunge_algorithms_EllipsoidState;

/** @brief Owned central cut (C++ `EllipsoidCut`); release with datamunge_algorithms_EllipsoidCut_free(). */
typedef struct datamunge_algorithms_EllipsoidCut {
  datamunge_algorithms_EllipsoidState state; /**< Candidate enclosing ellipsoid. */
  double support_bound;                      /**< ||L^T*g|| at the input state. */
  double log_volume_before;                  /**< Measured log volume before the cut. */
  double log_volume_after;                   /**< Measured log volume after the cut. */
  bool center_changed;                       /**< Whether a center coordinate changed. */
} datamunge_algorithms_EllipsoidCut;

/** @brief Why the optimizer stopped (C++ `EllipsoidStop`, same order). */
typedef enum datamunge_algorithms_EllipsoidStop {
  DATAMUNGE_ALGORITHMS_ELLIPSOID_ITERATION_LIMIT = 0,  /**< Reached max_iter, including zero. */
  DATAMUNGE_ALGORITHMS_ELLIPSOID_ZERO_SUBGRADIENT = 1, /**< Oracle returned exactly zero. */
  DATAMUNGE_ALGORITHMS_ELLIPSOID_SUPPORT_TOLERANCE = 2, /**< Support bound <= tolerance. */
  DATAMUNGE_ALGORITHMS_ELLIPSOID_CENTER_STAGNATION = 3 /**< Cut left every center coordinate unchanged. */
} datamunge_algorithms_EllipsoidStop;

/** @brief Logical work counters (C++ `EllipsoidWork`). */
typedef struct datamunge_algorithms_EllipsoidWork {
  size_t objective_calls;        /**< One initial call plus one per committed update. */
  size_t subgradient_calls;      /**< Attempted iterations. */
  size_t updates;                /**< Committed central cuts. */
  size_t support_products;       /**< Terms used in L^T*g projections of nonzero gradients. */
  size_t factor_entries_updated; /**< updates*n*(n+1)/2. */
} datamunge_algorithms_EllipsoidWork;

/** @brief Detailed outcome (C++ `EllipsoidOutcome` with its `EllipsoidResult`); release with
 *         datamunge_algorithms_EllipsoidOutcome_free(). */
typedef struct datamunge_algorithms_EllipsoidOutcome {
  double* x;                                 /**< Best evaluated point (state.n entries). */
  double value;                              /**< Objective at x. */
  int iterations;                            /**< Attempted subgradient iterations. */
  datamunge_algorithms_EllipsoidState state; /**< Last committed ellipsoid. */
  datamunge_algorithms_EllipsoidStop stop;   /**< Actual terminal reason. */
  bool has_support_bound;                    /**< Whether a subgradient query occurred. */
  double last_support_bound;                 /**< Most recent support norm. */
  datamunge_algorithms_EllipsoidWork work;   /**< Counters from this run. */
} datamunge_algorithms_EllipsoidOutcome;

/** @brief Scalars of one objective sample (C++ `EllipsoidSample` without its state). */
typedef struct datamunge_algorithms_EllipsoidSample {
  double objective;  /**< Callback result at the sample center. */
  double best_value; /**< Best objective observed through this sample. */
  double log_volume; /**< Measured log volume of the sample state. */
} datamunge_algorithms_EllipsoidSample;

/** @brief Scalars of one subgradient attempt (C++ `EllipsoidIteration` without its gradient). */
typedef struct datamunge_algorithms_EllipsoidIteration {
  size_t state_index;   /**< Sample queried before this attempt. */
  double support_bound; /**< ||L^T*g||, or zero for g = 0. */
  bool updated;         /**< Whether this attempt committed a cut and a new sample. */
} datamunge_algorithms_EllipsoidIteration;

/** @brief Owned history of one optimizer run (C++ `EllipsoidTrace`); release with
 *         datamunge_algorithms_EllipsoidTrace_free(). */
typedef struct datamunge_algorithms_EllipsoidTrace {
  datamunge_algorithms_EllipsoidOutcome outcome;       /**< The detailed outcome. */
  size_t n;                                            /**< Dimension. */
  datamunge_algorithms_EllipsoidSample* samples;       /**< Objective samples (sample_count). */
  double* sample_centers;                              /**< Sample centers, sample_count x n. */
  double* sample_lowers;                               /**< Sample factors, sample_count x n x n row-major. */
  size_t sample_count;                                 /**< Number of samples. */
  datamunge_algorithms_EllipsoidIteration* iterations; /**< Subgradient attempts (iteration_count). */
  double* gradients;                                   /**< Attempt gradients, iteration_count x n. */
  size_t iteration_count;                              /**< Number of attempts. */
  size_t captured_entries;                             /**< samples*(1+n+n*n) + iterations*(1+n). */
} datamunge_algorithms_EllipsoidTrace;

/** @brief Objective callback: writes f(x) to *out; a non-OK status stops and is returned. */
typedef datamunge_status (*datamunge_algorithms_EllipsoidObjective)(void* context, const double* x, size_t n,
                                                                    double* out);
/** @brief Subgradient callback: writes up to n entries to @p out and the actual length to
 *         *size (preset to n); a length other than n is rejected ("ellipsoid subgradient
 *         dimension mismatch"). A non-OK status stops and is returned. */
typedef datamunge_status (*datamunge_algorithms_EllipsoidSubgradient)(void* context, const double* x, size_t n,
                                                                      double* out, size_t* size);

/** @brief Releases an owned state and zeroes it (NULL allowed).
 *  @param s The state. */
DATAMUNGE_C_API void datamunge_algorithms_EllipsoidState_free(datamunge_algorithms_EllipsoidState* s);
/** @brief Releases an owned cut and zeroes it (NULL allowed).
 *  @param c The cut. */
DATAMUNGE_C_API void datamunge_algorithms_EllipsoidCut_free(datamunge_algorithms_EllipsoidCut* c);
/** @brief Releases an owned outcome and zeroes it (NULL allowed).
 *  @param o The outcome. */
DATAMUNGE_C_API void datamunge_algorithms_EllipsoidOutcome_free(datamunge_algorithms_EllipsoidOutcome* o);
/** @brief Releases an owned trace and zeroes it (NULL allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_EllipsoidTrace_free(datamunge_algorithms_EllipsoidTrace* t);

/** @brief Fills @p rows (s->n views) with the rows of an owned state and returns its view.
 *  @param s The owned state.
 *  @param rows Caller storage for s->n row views.
 *  @return A view valid while @p s and @p rows live. */
DATAMUNGE_C_API datamunge_algorithms_EllipsoidStateView
datamunge_algorithms_ellipsoid_state_view(const datamunge_algorithms_EllipsoidState* s, datamunge_cvec_f64* rows);

/** @brief Ball with factor radius*I (C++ ellipsoid_ball()).
 *  @param center Finite coordinates.
 *  @param n Their number (nonzero).
 *  @param radius Positive finite radius.
 *  @param out Receives the owned state.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ellipsoid radius must be positive and
 *          finite", "ellipsoid needs a nonempty center", "ellipsoid center must be finite");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_ball(const double* center, size_t n, double radius,
                                                                   datamunge_algorithms_EllipsoidState* out);

/** @brief Natural log volume from the factor diagonal (C++ ellipsoid_log_volume()).
 *  @param state The validated state.
 *  @param out Receives the log volume.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid state); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_OVERFLOW ("ellipsoid arithmetic exceeds finite double range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_log_volume(
    const datamunge_algorithms_EllipsoidStateView* state, double* out);

/** @brief log of the exact central-cut volume ratio (C++ ellipsoid_log_volume_ratio()).
 *  @param dimension Positive dimension.
 *  @param out Receives log(rho) (< 0).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("ellipsoid volume ratio needs positive
 *          dimension"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_log_volume_ratio(size_t dimension, double* out);

/** @brief Central cut through the center with normal @p gradient (C++ ellipsoid_central_cut()).
 *  @param state The validated state.
 *  @param gradient Finite nonzero gradient.
 *  @param gradient_size Its length (must equal the dimension).
 *  @param out Receives the owned cut.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid state, "ellipsoid subgradient
 *          dimension mismatch", "ellipsoid subgradient must be finite", "ellipsoid central cut
 *          needs nonzero gradient"); DATAMUNGE_OVERFLOW; DATAMUNGE_RUNTIME_ERROR;
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_central_cut(
    const datamunge_algorithms_EllipsoidStateView* state, const double* gradient, size_t gradient_size,
    datamunge_algorithms_EllipsoidCut* out);

/** @brief Closed boundary polyline of a two-dimensional state (C++ ellipsoid_outline()).
 *  @param state The validated two-dimensional state.
 *  @param segments Segments (at least eight).
 *  @param max_segments Optional segment cap; zero disables it.
 *  @param out Receives segments+1 points, released with datamunge_free().
 *  @param count Receives segments+1.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid state, "ellipsoid outline needs
 *          dimension two and at least eight segments"); DATAMUNGE_LENGTH_ERROR ("ellipsoid
 *          outline sample limit exceeded"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_outline(
    const datamunge_algorithms_EllipsoidStateView* state, size_t segments, size_t max_segments,
    datamunge_plot_DiagramPoint** out, size_t* count);

/** @brief Minimise with factored central cuts (C++ ellipsoid_minimize_work()).
 *
 *  Calls f once initially and after each committed cut and the subgradient once per attempt.
 *  @param f Objective callback (non-NULL).
 *  @param subgradient Subgradient callback (non-NULL).
 *  @param context Passed to both callbacks.
 *  @param center Finite initial center.
 *  @param n Its length (nonzero).
 *  @param radius Positive finite initial radius.
 *  @param max_iter Nonnegative attempt cap (C++ default 1000).
 *  @param tol Finite nonnegative support tolerance (C++ default 1e-10).
 *  @param out Receives the owned outcome.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("invalid ellipsoid callbacks/radius/
 *          iteration cap/tolerance", center errors, "ellipsoid objective must return finite
 *          values", subgradient shape/finiteness); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_RUNTIME_ERROR; DATAMUNGE_NO_MEMORY; a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_minimize_work(
    datamunge_algorithms_EllipsoidObjective f, datamunge_algorithms_EllipsoidSubgradient subgradient, void* context,
    const double* center, size_t n, double radius, int max_iter, double tol,
    datamunge_algorithms_EllipsoidOutcome* out);

/** @brief datamunge_algorithms_ellipsoid_minimize_work() that also records every sample and
 *         attempt (C++ ellipsoid_minimize_trace()).
 *  @param f Objective callback.
 *  @param subgradient Subgradient callback.
 *  @param context Passed to both callbacks.
 *  @param center Finite initial center.
 *  @param n Its length.
 *  @param radius Positive finite initial radius.
 *  @param max_iter Nonnegative attempt cap.
 *  @param tol Finite nonnegative support tolerance.
 *  @param max_entries Retained-entry quota (C++ default 1000000); zero disables it.
 *  @param out Receives the owned trace; nothing is returned on failure.
 *  @return As datamunge_algorithms_ellipsoid_minimize_work(), plus DATAMUNGE_LENGTH_ERROR
 *          ("ellipsoid capture limit exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ellipsoid_minimize_trace(
    datamunge_algorithms_EllipsoidObjective f, datamunge_algorithms_EllipsoidSubgradient subgradient, void* context,
    const double* center, size_t n, double radius, int max_iter, double tol, size_t max_entries,
    datamunge_algorithms_EllipsoidTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ELLIPSOID_H */
