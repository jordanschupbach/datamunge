/** @file d_star.h
 *  @brief Exact bounded-label D* Lite on four-neighbour unit grids: indexed-heap repairs with
 *         work counters and pop traces, greedy route extraction, and route plots.
 *
 *  C++: datamunge/algorithms/d_star.hpp wraps this API (DStarLiteGrid, d_star_replan,
 *  grid_obstacle_mask, plot_grid_route). The planner state is a datamunge_algorithms_DStarLite
 *  whose arrays the caller owns; occupancy is read and written through callbacks so the caller
 *  chooses its storage. Occupancy must change only through
 *  datamunge_algorithms_DStarLite_update_cells(): the planner relies on blocked cells having an
 *  infinite rhs to skip occupancy reads.
 *
 *  Reference: S. Koenig and M. Likhachev (2002), D* Lite, AAAI.
 */
#ifndef DATAMUNGE_ALGORITHMS_D_STAR_H
#define DATAMUNGE_ALGORITHMS_D_STAR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief The infinite label. */
#define DATAMUNGE_D_STAR_INFINITY UINT64_MAX

/** @brief Lexicographic priority (C++ DStarKey). */
typedef struct datamunge_algorithms_DStarKey {
  uint64_t first;  /**< min(g, rhs) + heuristic + modifier. */
  uint64_t second; /**< min(g, rhs). */
} datamunge_algorithms_DStarKey;

/** @brief Work counters (layout-identical to C++ DStarWork). */
typedef struct datamunge_algorithms_DStarWork {
  size_t changed_cells;   /**< Effective occupancy changes. */
  size_t start_moves;     /**< Start moves. */
  size_t vertex_updates;  /**< UpdateVertex calls. */
  size_t neighbor_checks; /**< Neighbours visited by Bellman backups. */
  size_t queue_inserts;   /**< Queue insertions. */
  size_t queue_removals;  /**< Queue removals. */
  size_t pops;            /**< Minimum-key removals. */
  size_t lowerings;       /**< Overconsistent pops. */
  size_t raisings;        /**< Underconsistent pops. */
  size_t key_refreshes;   /**< Stale-key reinsertions. */
  size_t queue_peak;      /**< Largest queue size. */
} datamunge_algorithms_DStarWork;

/** @brief Branch taken by a pop (C++ DStarAction). */
typedef enum datamunge_algorithms_DStarAction {
  DATAMUNGE_D_STAR_REKEY = 0, /**< Stale key refreshed. */
  DATAMUNGE_D_STAR_LOWER = 1, /**< g lowered to rhs. */
  DATAMUNGE_D_STAR_RAISE = 2  /**< g invalidated. */
} datamunge_algorithms_DStarAction;

/** @brief One pop (layout-identical to C++ DStarStep). */
typedef struct datamunge_algorithms_DStarStep {
  size_t vertex;                             /**< Row-major vertex. */
  datamunge_algorithms_DStarKey old_key;     /**< Stored key removed. */
  datamunge_algorithms_DStarKey current_key; /**< Recomputed key. */
  uint64_t g_before;                         /**< g before. */
  uint64_t rhs_before;                       /**< rhs before. */
  uint64_t g_after;                          /**< g after. */
  uint64_t rhs_after;                        /**< rhs after. */
  datamunge_algorithms_DStarAction action;   /**< Branch. */
} datamunge_algorithms_DStarStep;

/** @brief Occupancy read callback. */
typedef int (*datamunge_algorithms_DStarBlocked)(void* ctx, int row, int column);
/** @brief Occupancy write callback. */
typedef void (*datamunge_algorithms_DStarSetBlocked)(void* ctx, int row, int column, int blocked);

/** @brief Appends @p vertex to caller-managed heap storage. */
typedef void (*datamunge_algorithms_DStarHeapPush)(void* ctx, size_t vertex);
/** @brief Removes the last entry of caller-managed heap storage. */
typedef void (*datamunge_algorithms_DStarHeapPop)(void* ctx);

/** @brief Receives one route cell. */
typedef void (*datamunge_algorithms_DStarRoutePush)(void* ctx, int row, int column);

/** @brief Planner state over caller-owned arrays. */
typedef struct datamunge_algorithms_DStarLite {
  int rows;                                    /**< Positive rows. */
  int columns;                                 /**< Positive columns. */
  size_t count;                                /**< rows * columns (at most INT_MAX). */
  void* ctx;                                   /**< Occupancy context. */
  datamunge_algorithms_DStarBlocked blocked;   /**< Occupancy read. */
  datamunge_algorithms_DStarSetBlocked set_blocked; /**< Occupancy write. */
  int start_row;                               /**< Query start row. */
  int start_column;                            /**< Query start column. */
  int goal_row;                                /**< Goal row. */
  int goal_column;                             /**< Goal column. */
  uint64_t modifier;                           /**< Accumulated start movement. */
  uint64_t* g;                                 /**< count committed labels. */
  uint64_t* rhs;                               /**< count one-step labels. */
  size_t* heap;                                /**< Heap storage with room for count entries. */
  size_t heap_size;                            /**< Live heap entries. */
  void* heap_ctx;                              /**< Context of heap_push / heap_pop. */
  datamunge_algorithms_DStarHeapPush heap_push; /**< Optional: appends an entry instead of writing heap[heap_size]
                                                     (heap must keep pointing at the storage). */
  datamunge_algorithms_DStarHeapPop heap_pop;   /**< Optional: removes the last entry (set with heap_push). */
  size_t* position;                            /**< count inverse positions (SIZE_MAX = absent). */
  datamunge_algorithms_DStarKey* keys;         /**< count stored priorities. */
  datamunge_algorithms_DStarWork pending;      /**< Work since the previous successful repair. */
  void* route_ctx;                             /**< Context of route_push. */
  datamunge_algorithms_DStarRoutePush route_push; /**< Optional: receives the route cells in order instead of
                                                       DStarRoute::cells (which then stays NULL). */
} datamunge_algorithms_DStarLite;

/** @brief A route (C++ GridPathResult). Release with datamunge_algorithms_DStarRoute_free(). */
typedef struct datamunge_algorithms_DStarRoute {
  int* cells;   /**< Interleaved row, column pairs (library-allocated). */
  size_t length; /**< Number of cells. */
  double cost;  /**< length - 1 on success, else 0. */
  int found;    /**< Whether a route exists. */
} datamunge_algorithms_DStarRoute;

/** @brief Capture of one repair (C++ DStarTrace without occupancy and route). Release with
 *         datamunge_algorithms_DStarTrace_free(). */
typedef struct datamunge_algorithms_DStarTrace {
  uint64_t key_modifier;                     /**< Modifier at capture. */
  uint64_t* initial_g;                       /**< count labels before. */
  uint64_t* initial_rhs;                     /**< count labels before. */
  uint64_t* final_g;                         /**< count labels after. */
  uint64_t* final_rhs;                       /**< count labels after. */
  size_t* open_vertex;                       /**< Initial heap vertices. */
  datamunge_algorithms_DStarKey* open_key;   /**< Their stored keys. */
  size_t nopen;                              /**< Initial heap size. */
  datamunge_algorithms_DStarStep* steps;     /**< Pops. */
  size_t nsteps;                             /**< Number of pops. */
  datamunge_algorithms_DStarKey final_top;   /**< Minimum key at the end (infinity pair if empty). */
  datamunge_algorithms_DStarWork work_before; /**< Pending work before the pops. */
  size_t captured_entries;                   /**< 5 count + nopen + nsteps. */
} datamunge_algorithms_DStarTrace;

/** @brief Validates dimensions and the optional cell cap.
 *  @param limit Zero disables the cap.  @param count Receives rows * columns.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("D* Lite grid dimensions must be
 *          positive"); DATAMUNGE_LENGTH_ERROR ("D* Lite cell count exceeds INT_MAX", "D* Lite grid
 *          cell cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_d_star_dimensions(int rows, int columns, size_t limit,
                                                                        size_t* count);

/** @brief Checks a coordinate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("D* Lite coordinate outside grid"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_d_star_coordinate(int row, int column, int rows, int columns);

/** @brief Initialises the labels, queue and counters and seeds the goal.
 *  @param s State with dimensions, callbacks, start, goal and arrays set.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_DStarLite_init(datamunge_algorithms_DStarLite* s);

/** @brief Applies occupancy changes, repairing labels of each changed cell and its neighbours.
 *  @param cells Interleaved row, column pairs.  @param blocked One flag per change.
 *  @return DATAMUNGE_OK; coordinate or work-counter errors (nothing changed); DATAMUNGE_LOGIC_ERROR
 *          ("D* Lite duplicate indexed entry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_DStarLite_update_cells(datamunge_algorithms_DStarLite* s,
                                                                             const int* cells,
                                                                             const unsigned char* blocked, size_t n);

/** @brief Moves the start, accumulating the key modifier.
 *  @return DATAMUNGE_OK; coordinate or work-counter errors; DATAMUNGE_OVERFLOW ("D* Lite
 *          movement key headroom exhausted"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_DStarLite_move_start(datamunge_algorithms_DStarLite* s, int row,
                                                                           int column);

/** @brief Repairs labels until the start is consistent, then extracts the route.
 *  @param trace Optional capture (zeroed first; released on failure).
 *  @param limit Trace entry cap (zero disables).
 *  @param route Receives the route (cells go to route_push when it is set).
 *  @param work Receives the interval work (pending counters reset on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR (work or trace caps); DATAMUNGE_LOGIC_ERROR
 *          ("D* Lite inconsistent start without queue entry", "D* Lite route descent invariant
 *          failed", "D* Lite duplicate indexed entry"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_DStarLite_repair(datamunge_algorithms_DStarLite* s,
                                                                       datamunge_algorithms_DStarTrace* trace,
                                                                       size_t limit,
                                                                       datamunge_algorithms_DStarRoute* route,
                                                                       datamunge_algorithms_DStarWork* work);

/** @brief Releases a route and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_DStarRoute_free(datamunge_algorithms_DStarRoute* r);

/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_DStarTrace_free(datamunge_algorithms_DStarTrace* t);

/** @brief Draws the grid, the route and its endpoints after validating the route.
 *  @param blocked rows * columns row-major flags.
 *  @param cells,length,cost,found The route (interleaved row, column pairs).
 *  @return DATAMUNGE_OK; dimension or coordinate errors; DATAMUNGE_INVALID_ARGUMENT ("grid route
 *          failure record must be empty/zero", "grid route endpoints/cost malformed", "grid route
 *          crosses blocked/nonadjacent cell"); DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_grid_route(
    datamunge_plot_PlotBuilder* p, const unsigned char* blocked, int rows, int columns, size_t max_cells,
    const int* cells, size_t length, double cost, int found, int start_row, int start_column, int goal_row,
    int goal_column);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_D_STAR_H */
