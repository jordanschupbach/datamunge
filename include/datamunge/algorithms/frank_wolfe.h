/** @file frank_wolfe.h
 *  @brief Frank-Wolfe (conditional gradient) minimisation over a compact convex set given by
 *         its linear minimisation oracle, with vanilla, away-step and pairwise variants, three
 *         step rules, standard oracles and Gaussian-location NPMLE of mixing weights.
 *
 *  The iterate is kept as a convex combination of "atoms" (the starting points and the vertices
 *  the oracle returns), each of the problem dimension n. Callbacks return a datamunge_status;
 *  a non-OK status stops the run and is returned as is.
 *
 *  C++: datamunge/algorithms/frank_wolfe.hpp wraps this API.
 *
 *  References: Frank and Wolfe (1956), An algorithm for quadratic programming, Naval Res. Logist.
 *  Q. 3; Lacoste-Julien and Jaggi (2015), On the global linear convergence of Frank-Wolfe
 *  optimization variants, NeurIPS; Lindsay (1983), The geometry of mixture likelihoods, Ann. Stat. 11.
 */
#ifndef DATAMUNGE_ALGORITHMS_FRANK_WOLFE_H
#define DATAMUNGE_ALGORITHMS_FRANK_WOLFE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Step-size rule. */
typedef enum datamunge_algorithms_FrankWolfeStep {
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_STANDARD = 0,   /**< gamma_k = 2 / (k + 2); vanilla only. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_SHORT_STEP = 1, /**< min(gamma_max, <-grad, d> / (L |d|^2)). */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_LINE_SEARCH = 2 /**< Safeguarded Illinois regula falsi on the slope. */
} datamunge_algorithms_FrankWolfeStep;

/** @brief Directions allowed. */
typedef enum datamunge_algorithms_FrankWolfeVariant {
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_VANILLA = 0,   /**< Always towards the oracle vertex. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_AWAY_STEP = 1, /**< Towards the oracle vertex or away from the worst active one. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_PAIRWISE = 2   /**< Weight moves from the worst active vertex to the oracle vertex. */
} datamunge_algorithms_FrankWolfeVariant;

/** @brief What one iteration did (character codes). */
typedef enum datamunge_algorithms_FrankWolfeMove {
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_FORWARD = 'F',  /**< Towards the oracle vertex. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_AWAY = 'A',     /**< Away from an active vertex that stays active. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_DROP = 'D',     /**< Away or pairwise step that removed a vertex. */
  DATAMUNGE_ALGORITHMS_FRANK_WOLFE_MOVE_PAIRWISE = 'P'  /**< Pairwise step that kept both vertices. */
} datamunge_algorithms_FrankWolfeMove;

/** @brief Options; see datamunge_algorithms_frank_wolfe_default_options(). */
typedef struct datamunge_algorithms_FrankWolfeOptions {
  int max_iter;                                   /**< Maximum steps (1000). */
  double tolerance;                               /**< Stop when the gap is at most this (0). */
  datamunge_algorithms_FrankWolfeVariant variant; /**< Directions (vanilla). */
  datamunge_algorithms_FrankWolfeStep step;       /**< Step rule (standard). */
  double lipschitz;                               /**< Gradient Lipschitz constant for the short step (0). */
  int line_search_iters;                          /**< Slope evaluations per line search (60). */
  bool record_path;                               /**< Keep every iterate (false). */
} datamunge_algorithms_FrankWolfeOptions;

/** @brief Objective: writes f(x) to @p out. */
typedef datamunge_status (*datamunge_algorithms_FrankWolfeObjective)(void* context, const double* x, size_t n,
                                                                      double* out);
/** @brief Gradient: writes the n entries of grad f(x) to @p out. */
typedef datamunge_status (*datamunge_algorithms_FrankWolfeGradient)(void* context, const double* x, size_t n,
                                                                     double* out);
/** @brief Linear minimisation oracle: writes a point s of the set minimising <g, s> (n entries) to @p out. */
typedef datamunge_status (*datamunge_algorithms_FrankWolfeOracle)(void* context, const double* g, size_t n,
                                                                   double* out);

/** @brief Final iterate and trace. Release with datamunge_algorithms_FrankWolfeResult_free(). */
typedef struct datamunge_algorithms_FrankWolfeResult {
  size_t n;                                   /**< Dimension. */
  double* x;                                  /**< Final iterate (n). */
  double* objective;                          /**< f(x_k), k = 0..K (record_count). */
  double* gap;                                /**< Frank-Wolfe gap g_k (record_count). */
  size_t record_count;                        /**< K + 1. */
  double* step_size;                          /**< gamma_k of each step (iterations). */
  datamunge_algorithms_FrankWolfeMove* moves; /**< Kind of each step (iterations). */
  int* active_atoms;                          /**< Active vertices after each step (iterations). */
  double* path;                               /**< x_0..x_K row-major (path_count x n) when recorded. */
  size_t path_count;                          /**< Rows of path (0 unless record_path). */
  double* atoms;                              /**< Final active vertices (atom_count x n). */
  double* weights;                            /**< Their convex weights (atom_count). */
  size_t atom_count;                          /**< Active vertices. */
  int iterations;                             /**< Steps taken, K. */
  bool converged;                             /**< Whether the gap reached the tolerance. */
} datamunge_algorithms_FrankWolfeResult;

/** @brief Fit of mixing weights on a fixed grid. Release with datamunge_algorithms_MixingWeightsFit_free(). */
typedef struct datamunge_algorithms_MixingWeightsFit {
  double* grid;          /**< Component locations (grid_count). */
  double* weights;       /**< Mixing weights (grid_count). */
  size_t grid_count;     /**< Grid size J. */
  double log_likelihood; /**< Final log-likelihood. */
  double* objective;     /**< Mean negative log-likelihood per iteration (record_count). */
  double* gap;           /**< max_j D_j - 1 per iteration (record_count). */
  int* support;          /**< Support size per iteration (record_count). */
  size_t record_count;   /**< Iterations + 1. */
  int iterations;        /**< Iterations run. */
  bool converged;        /**< Whether the gap reached the tolerance. */
} datamunge_algorithms_MixingWeightsFit;

/** @brief The default options (1000 steps, tolerance 0, vanilla, standard step, 60 line-search slopes). */
DATAMUNGE_C_API datamunge_algorithms_FrankWolfeOptions datamunge_algorithms_frank_wolfe_default_options(void);

/** @brief Releases the arrays of @p r and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FrankWolfeResult_free(datamunge_algorithms_FrankWolfeResult* r);
/** @brief Releases the arrays of @p fit and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_MixingWeightsFit_free(datamunge_algorithms_MixingWeightsFit* fit);

/** @brief Minimises f from the convex combination of @p atom_count starting atoms (row-major,
 *         each of length n) with @p weights.
 *  @return DATAMUNGE_INVALID_ARGUMENT if there are no atoms, the weight count differs, a standard step
 *          is asked for with away or pairwise moves, or a short step lacks a positive Lipschitz constant;
 *          DATAMUNGE_LOGIC_ERROR if no active vertex can be chosen (NaN gradient products);
 *          a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_frank_wolfe(
    datamunge_algorithms_FrankWolfeObjective f, datamunge_algorithms_FrankWolfeGradient grad,
    datamunge_algorithms_FrankWolfeOracle lmo, void* context, const double* atoms, size_t atom_count, size_t n,
    const double* weights, size_t weight_count, const datamunge_algorithms_FrankWolfeOptions* options,
    datamunge_algorithms_FrankWolfeResult* out);

/** @brief Simplex oracle: the unit vector on the first smallest gradient entry (zeros when n = 0). */
DATAMUNGE_C_API void datamunge_algorithms_simplex_lmo(const double* g, size_t n, double* out);
/** @brief l1-ball oracle: -radius sign(g_i) e_i on the first largest |g_i|. */
DATAMUNGE_C_API void datamunge_algorithms_l1_ball_lmo(const double* g, size_t n, double radius, double* out);
/** @brief Vertex-list oracle: index of the first vertex minimising <g, v> (each vertex has n entries).
 *  @return DATAMUNGE_INVALID_ARGUMENT if there are no vertices. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vertex_lmo(const double* g, size_t n,
                                                                 const double* const* vertices, size_t count,
                                                                 size_t* best);

/** @brief Kiefer-Wolfowitz NPMLE of a Gaussian location mixture on a fixed grid by Frank-Wolfe over the simplex.
 *  @return DATAMUNGE_INVALID_ARGUMENT for empty data or grid, sigma not positive, or invalid options;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_location_npmle(
    const double* data, size_t data_count, const double* grid, size_t grid_count, double sigma,
    const datamunge_algorithms_FrankWolfeOptions* options, datamunge_algorithms_MixingWeightsFit* out);

/** @brief The same problem by EM from uniform weights.
 *  @return DATAMUNGE_INVALID_ARGUMENT for empty data or grid or sigma not positive; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_gaussian_location_em(const double* data, size_t data_count,
                                                                           const double* grid, size_t grid_count,
                                                                           double sigma, int max_iter,
                                                                           double tolerance,
                                                                           datamunge_algorithms_MixingWeightsFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FRANK_WOLFE_H */
