/** @file terrain_search.h
 *  @brief A*, best-first, beam, beam-stack and Dijkstra searches on 8-connected elevation grids,
 *         edge lists for Bellman-Ford, and long-format table to grid conversion.
 *
 *  A step to a neighbour costs its horizontal length (cell_size, or sqrt(2) cell_size on a
 *  diagonal) plus climb_cost times the height gained. Cell (i, j) has index i * cols + j.
 *  A cost counts as an improvement only when it beats the current one by more than
 *  1e-12 (1 + |candidate|), so last-bit differences between equal-cost paths do not reopen cells.
 *
 *  C++: datamunge/algorithms/terrain_search.hpp wraps this API (DataFrame access stays C++).
 *
 *  References: P. E. Hart, N. J. Nilsson and B. Raphael (1968), A formal basis for the heuristic
 *  determination of minimum cost paths, IEEE TSSC 4(2); R. Zhou and E. A. Hansen (2005), Beam-stack
 *  search: integrating backtracking with beam search, ICAPS.
 */
#ifndef DATAMUNGE_ALGORITHMS_TERRAIN_SEARCH_H
#define DATAMUNGE_ALGORITHMS_TERRAIN_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed elevation grid (rows * cols row-major elevations). */
typedef struct datamunge_algorithms_TerrainGrid {
  size_t rows;              /**< Grid lines along the first axis. */
  size_t cols;              /**< Grid lines along the second axis. */
  const double* elevation;  /**< Heights, row-major. */
  size_t elevation_size;    /**< Number of heights (must be rows * cols, both positive). */
  double cell_size;         /**< Horizontal distance between adjacent cells. */
  double climb_cost;        /**< Extra cost per unit of height gained. */
} datamunge_algorithms_TerrainGrid;

/** @brief Heuristic kinds. */
typedef enum datamunge_algorithms_TerrainHeuristic {
  DATAMUNGE_ALGORITHMS_TERRAIN_ZERO = 0,        /**< h = 0 (Dijkstra). */
  DATAMUNGE_ALGORITHMS_TERRAIN_EUCLIDEAN = 1,   /**< Straight-line horizontal distance. */
  DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE = 2,      /**< max + (sqrt 2 - 1) min of the axis offsets. */
  DATAMUNGE_ALGORITHMS_TERRAIN_OCTILE_CLIMB = 3 /**< Octile plus climb_cost times the net height to gain. */
} datamunge_algorithms_TerrainHeuristic;

/** @brief Beam ranking. */
typedef enum datamunge_algorithms_BeamRanking {
  DATAMUNGE_ALGORITHMS_BEAM_COST_PLUS_HEURISTIC = 0, /**< f = g + h. */
  DATAMUNGE_ALGORITHMS_BEAM_HEURISTIC = 1            /**< h alone (greedy beam). */
} datamunge_algorithms_BeamRanking;

/** @brief A search result (arrays library-allocated; release with datamunge_algorithms_TerrainPath_free()). */
typedef struct datamunge_algorithms_TerrainPath {
  int found;                /**< 1 if the goal was reached. */
  double cost;              /**< Path cost. */
  size_t* path;             /**< Cells from start to goal. */
  size_t path_size;         /**< Number of path cells. */
  size_t* expansion_order;  /**< Cells in expansion order (repeats if reopened). */
  size_t expansion_count;   /**< Number of expansions. */
  size_t pushes;            /**< Priority-queue pushes. */
  double length;            /**< Horizontal path length. */
  double ascent;            /**< Height gained. */
  double descent;           /**< Height lost. */
} datamunge_algorithms_TerrainPath;

/** @brief Beam search result (release with datamunge_algorithms_TerrainBeamResult_free()). */
typedef struct datamunge_algorithms_TerrainBeamResult {
  datamunge_algorithms_TerrainPath best; /**< Cheapest path found; expansion_order lists every expansion. */
  double first_cost;                     /**< Best goal cost at the end of the first goal-reaching layer. */
  size_t first_layer;                    /**< Layer in which the goal was first reached. */
  size_t layers;                         /**< Layers expanded. */
  size_t max_beam;                       /**< Largest beam. */
  size_t width_pruned;                   /**< Candidates dropped by the width. */
  size_t bound_pruned;                   /**< Candidates dropped by the incumbent bound. */
  size_t* layer_start;                   /**< Index into best.expansion_order where each layer starts (layers). */
  double* incumbent_costs;               /**< Goal cost after each improvement. */
  size_t* incumbent_layers;              /**< Layer of each improvement. */
  size_t incumbent_count;                /**< Number of improvements. */
} datamunge_algorithms_TerrainBeamResult;

/** @brief Beam-stack search result (release with datamunge_algorithms_TerrainBeamStackResult_free()). */
typedef struct datamunge_algorithms_TerrainBeamStackResult {
  datamunge_algorithms_TerrainPath best; /**< Best path; expansion_order lists every expansion. */
  size_t backtracks;                     /**< Layer regenerations. */
  size_t max_stored;                     /**< Largest number of stored nodes. */
  size_t max_depth;                      /**< Deepest layer. */
  double* incumbent_costs;               /**< Goal cost after each improvement. */
  size_t* incumbent_expansions;          /**< Expansions done at each improvement. */
  size_t incumbent_count;                /**< Number of improvements. */
  int exhausted;                         /**< 1 if the search finished (optimal), 0 if the budget ran out. */
} datamunge_algorithms_TerrainBeamStackResult;

/** @brief A directed grid edge. */
typedef struct datamunge_algorithms_TerrainEdge {
  size_t from;  /**< Source cell. */
  size_t to;    /**< Target cell. */
  double cost;  /**< Step cost. */
} datamunge_algorithms_TerrainEdge;

/** @brief Releases the arrays of @p p (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_TerrainPath_free(datamunge_algorithms_TerrainPath* p);
/** @brief Releases the arrays of @p r (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_TerrainBeamResult_free(datamunge_algorithms_TerrainBeamResult* r);
/** @brief Releases the arrays of @p r (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_TerrainBeamStackResult_free(datamunge_algorithms_TerrainBeamStackResult* r);

/** @brief Grid axes of a long-format table: sorted distinct x (rows) and y (cols) values with
 *         one uniform spacing shared by both axes, and the cell of every table row.
 *  @param x X coordinates (@p n).
 *  @param x_valid Validity flags of @p x (nonzero = present), or NULL.
 *  @param y Y coordinates (@p n).
 *  @param y_valid Validity flags of @p y, or NULL.
 *  @param n Table rows.
 *  @param rows Receives the number of distinct x values.
 *  @param cols Receives the number of distinct y values.
 *  @param cell_size Receives the x spacing.
 *  @param cells Caller buffer of @p n cell indices.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null, NaN, an incomplete grid or non-uniform/unequal
 *          spacing, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_frame_axes(const double* x, const uint8_t* x_valid,
                                                                         const double* y, const uint8_t* y_valid,
                                                                         size_t n, size_t* rows, size_t* cols,
                                                                         double* cell_size, size_t* cells);

/** @brief Scatters table elevations into a grid, rejecting repeated cells.
 *  @param cells Cell of each row (from datamunge_algorithms_terrain_frame_axes()).
 *  @param elevation Elevations (@p n).
 *  @param valid Validity flags, or NULL.
 *  @param n Table rows (= grid cells).
 *  @param out Caller buffer of @p n heights (set to NaN first).
 *  @return DATAMUNGE_INVALID_ARGUMENT for a repeated cell or a null elevation. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_frame_fill(const size_t* cells, const double* elevation,
                                                                         const uint8_t* valid, size_t n, double* out);

/** @brief Cost of the step between neighbouring cells.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an inconsistent grid, a cell outside it, or non-neighbours. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_step_cost(const datamunge_algorithms_TerrainGrid* grid,
                                                                        size_t from, size_t to, double* out);

/** @brief Heuristic estimate of the cost from @p cell to @p goal.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an inconsistent grid or a cell outside it. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_heuristic(const datamunge_algorithms_TerrainGrid* grid,
                                                                        size_t cell, size_t goal,
                                                                        datamunge_algorithms_TerrainHeuristic kind,
                                                                        double* out);

/** @brief Weighted A* (f = g + weight h), optionally without reopening closed cells.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad cells or weight < 1, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_a_star(const datamunge_algorithms_TerrainGrid* grid,
                                                                     size_t start, size_t goal,
                                                                     datamunge_algorithms_TerrainHeuristic kind,
                                                                     double weight, int reopen,
                                                                     datamunge_algorithms_TerrainPath* out);

/** @brief Best-first search ordered by g_weight g + h with a per-cell heuristic table.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad cells, a heuristic of the wrong size or a negative
 *          g_weight, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_best_first(const datamunge_algorithms_TerrainGrid* grid,
                                                                         size_t start, size_t goal,
                                                                         const double* heuristic, size_t heuristic_size,
                                                                         double g_weight,
                                                                         datamunge_algorithms_TerrainPath* out);

/** @brief Layered beam search of the given width with incumbent bounding.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad cells or width 0, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_beam_search(
    const datamunge_algorithms_TerrainGrid* grid, size_t start, size_t goal, datamunge_algorithms_TerrainHeuristic kind,
    size_t width, datamunge_algorithms_BeamRanking ranking, int stop_at_first,
    datamunge_algorithms_TerrainBeamResult* out);

/** @brief Beam-stack search: beam search that backtracks into the next f-slice of a layer.
 *  @param max_expansions Expansion budget (0 = none).
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad cells or width 0, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_beam_stack_search(
    const datamunge_algorithms_TerrainGrid* grid, size_t start, size_t goal, datamunge_algorithms_TerrainHeuristic kind,
    size_t width, double upper_bound, int remember_finished, size_t max_expansions,
    datamunge_algorithms_TerrainBeamStackResult* out);

/** @brief Dijkstra cost from every cell to @p goal.
 *  @param out Caller buffer of elevation_size costs (infinity when unreachable).
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_cost_to_go(const datamunge_algorithms_TerrainGrid* grid,
                                                                         size_t goal, double* out);

/** @brief Dijkstra cost from @p start to every cell.
 *  @param out Caller buffer of elevation_size costs.
 *  @return DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_cost_from(const datamunge_algorithms_TerrainGrid* grid,
                                                                        size_t start, double* out);

/** @brief Every directed neighbour step with its cost, in cell then neighbour order.
 *  @param edges Receives library-allocated edges (free with datamunge_free()).
 *  @param count Receives the number of edges.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an inconsistent grid, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_edges(const datamunge_algorithms_TerrainGrid* grid,
                                                                    datamunge_algorithms_TerrainEdge** edges,
                                                                    size_t* count);

/** @brief Edges whose cost is reduced by descent_credit times the height lost.
 *  @return As datamunge_algorithms_terrain_edges(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_terrain_energy_edges(const datamunge_algorithms_TerrainGrid* grid,
                                                                           double descent_credit,
                                                                           datamunge_algorithms_TerrainEdge** edges,
                                                                           size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TERRAIN_SEARCH_H */
