/** @file jump_and_walk.h
 *  @brief Jump-and-walk point location in a counterclockwise triangulation: checked edge
 *         incidence, xorshift64-sampled start ("jump") and an exact-orientation visibility walk
 *         with work counters and an optional sample/step/test trace.
 *
 *  The walk asks for the face across an edge through a callback, so a caller may keep its own
 *  incidence table; datamunge_geometry_locator_table_neighbor() serves the table built by
 *  datamunge_geometry_locator_build().
 *
 *  C++: datamunge/geometry/jump_and_walk.hpp (TriangulationLocator, locate_triangle) wraps this API.
 *
 *  Reference: E. P. Mucke, I. Saias and B. Zhu (1999), Fast randomized point location without
 *  preprocessing in two- and three-dimensional Delaunay triangulations, Computational Geometry
 *  12(1-2), 63-83.
 */
#ifndef DATAMUNGE_GEOMETRY_JUMP_AND_WALK_H
#define DATAMUNGE_GEOMETRY_JUMP_AND_WALK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Walk bound and trace-record cap (C++ LocateOptions; defaults 0 and 1000000). */
typedef struct datamunge_geometry_LocateOptions {
  size_t max_steps;  /**< Positive explicit walk bound; zero uses 4 T + 16. */
  size_t max_events; /**< Sample/step/test record cap in trace mode; zero disables. */
} datamunge_geometry_LocateOptions;

/** @brief Termination category (values match C++ LocateStop). */
typedef enum datamunge_geometry_LocateStop {
  DATAMUNGE_GEOMETRY_LOCATE_LOCATED = 0,   /**< All three edge signs nonnegative. */
  DATAMUNGE_GEOMETRY_LOCATE_BOUNDARY = 1,  /**< A negative edge has no neighbour. */
  DATAMUNGE_GEOMETRY_LOCATE_EMPTY = 2,     /**< No triangle exists. */
  DATAMUNGE_GEOMETRY_LOCATE_STEP_LIMIT = 3 /**< Walk bound exhausted. */
} datamunge_geometry_LocateStop;

/** @brief Work counters (C++ LocateWork). */
typedef struct datamunge_geometry_LocateWork {
  size_t samples;          /**< Sampled triangles. */
  size_t steps;            /**< Entered triangles. */
  size_t edge_tests;       /**< Exact orientation signs. */
  size_t neighbor_lookups; /**< Lookups after a negative sign. */
  size_t crossings;        /**< Moves to an adjacent face. */
  size_t random_draws;     /**< xorshift64 outputs used. */
} datamunge_geometry_LocateWork;

/** @brief Scalar result (C++ LocateAnalysis). */
typedef struct datamunge_geometry_LocateAnalysis {
  datamunge_geometry_Point2D query;   /**< Query. */
  uint64_t seed;                      /**< Caller seed. */
  int start_triangle;                 /**< Best sampled face, -1 for an empty mesh. */
  int triangle;                       /**< Containing face when located, else -1. */
  datamunge_geometry_LocateStop stop; /**< Termination category. */
  datamunge_geometry_LocateWork work; /**< Counters. */
} datamunge_geometry_LocateAnalysis;

/** @brief One sampled start (C++ LocateSample). */
typedef struct datamunge_geometry_LocateSample {
  int triangle;           /**< Sampled face. */
  long double score;      /**< Normalised squared centroid distance. */
  int best_triangle;      /**< Winner after this sample. */
  long double best_score; /**< Winning score after this sample. */
} datamunge_geometry_LocateSample;

/** @brief One entered face (C++ LocateStep). */
typedef struct datamunge_geometry_LocateStep {
  int triangle;   /**< Entered face. */
  int first_edge; /**< Cyclic start edge (xorshift output mod 3). */
} datamunge_geometry_LocateStep;

/** @brief One directed edge inspection (C++ LocateTest). */
typedef struct datamunge_geometry_LocateTest {
  size_t step;  /**< Index into the steps. */
  int triangle; /**< Inspected face. */
  int edge;     /**< 0: a->b, 1: b->c, 2: c->a. */
  size_t u;     /**< Origin point id. */
  size_t v;     /**< Target point id. */
  int sign;     /**< Exact orientation sign. */
  int neighbor; /**< -2 unqueried, -1 boundary, else the adjacent face. */
} datamunge_geometry_LocateTest;

/** @brief Analysis plus (trace mode) records. Release with datamunge_geometry_LocateTrace_free(). */
typedef struct datamunge_geometry_LocateTrace {
  datamunge_geometry_LocateAnalysis analysis; /**< Scalar result. */
  datamunge_geometry_LocateSample* samples;   /**< Samples (trace mode). */
  size_t sample_count;                        /**< Their number. */
  datamunge_geometry_LocateStep* steps;       /**< Steps (trace mode). */
  size_t step_count;                          /**< Their number. */
  datamunge_geometry_LocateTest* tests;       /**< Tests (trace mode). */
  size_t test_count;                          /**< Their number. */
} datamunge_geometry_LocateTrace;

/** @brief One undirected edge and its incident faces (second -1 for a boundary edge). */
typedef struct datamunge_geometry_LocatorEdge {
  uint64_t key; /**< datamunge_geometry_locator_edge_key() of the endpoints. */
  int faces[2]; /**< First and second incident face. */
} datamunge_geometry_LocatorEdge;

/** @brief Incidence table built by datamunge_geometry_locator_build(); release with
 *  datamunge_geometry_LocatorTable_free(). */
typedef struct datamunge_geometry_LocatorTable {
  datamunge_geometry_LocatorEdge* edges; /**< Edges in first-seen order. */
  size_t edge_count;                     /**< Their number. */
  uint64_t* sorted_keys;                 /**< Keys in ascending order (for lookups). */
  size_t* sorted_index;                  /**< Edge index of each sorted key. */
  size_t triangle_count;                 /**< Faces of the mesh. */
  double max_abs;                        /**< max(1, |coordinate|) over all points. */
} datamunge_geometry_LocatorTable;

/** @brief Face across directed edge (u, v) from face @p from; -1 when none.
 *  @return DATAMUNGE_OK or an error status (stops the walk). */
typedef datamunge_status (*datamunge_geometry_LocatorNeighbor)(void* user, size_t u, size_t v, int from, int* out);

/** @brief Packed undirected key (min << 32 | max).
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR ("locator packed endpoint") above UINT32_MAX. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locator_edge_key(size_t u, size_t v, uint64_t* out);

/** @brief The face of @p faces other than @p from.
 *  @param faces An edge's two faces.  @param triangle_count Faces of the mesh.  @param from Current face.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("locator from face", "locator edge not incident
 *          to from"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locator_other_face(const int faces[2], size_t triangle_count,
                                                                       int from, int* out);

/** @brief Validates a mesh and builds its incidence table.
 *  @param points Points.  @param n Their number.  @param tris Faces.  @param m Their number.
 *  @param max_records Cap on n + m (zero disables; C++ default 1000000).  @param out Receives the table.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("locator nonfinite point", "locator face index",
 *          "locator requires strict CCW faces", "locator nonmanifold edge", "locator shared edge
 *          direction"); DATAMUNGE_LENGTH_ERROR ("locator triangle ids", "locator packed point id",
 *          "locator complete shape overflow", "locator complete mesh ceiling"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locator_build(const datamunge_geometry_Point2D* points, size_t n,
                                                                  const datamunge_geometry_Triangle* tris, size_t m,
                                                                  size_t max_records,
                                                                  datamunge_geometry_LocatorTable* out);

/** @brief Releases a table and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_LocatorTable_free(datamunge_geometry_LocatorTable* table);

/** @brief Neighbour callback over a datamunge_geometry_LocatorTable passed as @p user
 *         (errors of datamunge_geometry_locator_edge_key() and _other_face()). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locator_table_neighbor(void* user, size_t u, size_t v, int from,
                                                                           int* out);

/** @brief Releases the arrays of a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_LocateTrace_free(datamunge_geometry_LocateTrace* trace);

/** @brief Samples ceil(cbrt(m)) faces (xorshift64, seed 0 replaced by 0x9E3779B97F4A7C15) for the
 *         nearest normalised centroid, then walks across negative edges.
 *  @param points Points of a validated mesh.  @param tris Its faces.  @param m Their number.
 *  @param max_abs The table's max_abs.  @param q Query.  @param seed Seed.  @param options Bounds.
 *  @param record Nonzero to keep samples, steps and tests.  @param neighbor Edge lookup.
 *  @param user Passed to @p neighbor.  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("locator nonfinite query");
 *          DATAMUNGE_LENGTH_ERROR ("locator default step overflow", "locator actual record ceiling",
 *          "locator counter overflow"); a neighbor error; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locator_execute(
    const datamunge_geometry_Point2D* points, const datamunge_geometry_Triangle* tris, size_t m, double max_abs,
    datamunge_geometry_Point2D q, uint64_t seed, datamunge_geometry_LocateOptions options, int record,
    datamunge_geometry_LocatorNeighbor neighbor, void* user, datamunge_geometry_LocateTrace* out);

/** @brief Builds a table (max_records 1000000), locates @p q and fails on a step limit.
 *  @param out Receives the containing face or -1.
 *  @return As build() and execute(), plus DATAMUNGE_RUNTIME_ERROR ("locator walk step limit"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_locate_triangle(const datamunge_geometry_Point2D* points,
                                                                    size_t n,
                                                                    const datamunge_geometry_Triangle* tris, size_t m,
                                                                    datamunge_geometry_Point2D q, uint64_t seed,
                                                                    int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_JUMP_AND_WALK_H */
