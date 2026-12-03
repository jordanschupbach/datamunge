/** @file delaunay.h
 *  @brief Exact-sign Bowyer-Watson Delaunay triangulation with symbolic hull (ghost) faces,
 *         optional cavity traces, mesh analysis and a seeded uniform test cloud.
 *
 *  Equal coordinates (including -0.0 and +0.0) collapse to their earliest input index. Ghost
 *  faces use the index n (the number of input points) as the vertex at infinity. Final faces
 *  are rotated to start at their smallest index and sorted lexicographically.
 *
 *  C++: datamunge/geometry/delaunay.hpp wraps this API (delaunay_triangulation, delaunay_trace,
 *  delaunay_analyze, delaunay_uniform_cloud).
 *
 *  References: A. Bowyer (1981), Computing Dirichlet tessellations, The Computer Journal 24(2),
 *  162-166; D. F. Watson (1981), Computing the n-dimensional Delaunay tessellation, ibid. 167-172.
 */
#ifndef DATAMUNGE_GEOMETRY_DELAUNAY_H
#define DATAMUNGE_GEOMETRY_DELAUNAY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Three original point indices (counterclockwise for finite faces). */
typedef struct datamunge_geometry_Triangle {
  size_t a; /**< First index. */
  size_t b; /**< Second index. */
  size_t c; /**< Third index (n for a ghost face). */
} datamunge_geometry_Triangle;

/** @brief A directed edge between two indices. */
typedef struct datamunge_geometry_DelaunayEdge {
  size_t first;  /**< Start index. */
  size_t second; /**< End index. */
} datamunge_geometry_DelaunayEdge;

/** @brief Seed and cavity work counters (C++ DelaunayWork). */
typedef struct datamunge_geometry_DelaunayWork {
  size_t seed_orientation_tests; /**< Tests finding a noncollinear seed. */
  size_t insertions;             /**< Non-seed sites inserted. */
  size_t incircle_tests;         /**< Finite faces tested. */
  size_t hull_side_tests;        /**< Ghost faces tested. */
  size_t removed_faces;          /**< Conflicting faces removed. */
  size_t boundary_edges;         /**< Directed cavity boundary edges. */
  size_t created_faces;          /**< New faces. */
} datamunge_geometry_DelaunayWork;

/** @brief One site insertion; arrays point into the owning trace. */
typedef struct datamunge_geometry_DelaunayInsertion {
  size_t input_index;                        /**< Inserted site. */
  size_t faces_before;                       /**< Live faces before. */
  size_t faces_after;                        /**< Live faces after. */
  datamunge_geometry_Triangle* removed;      /**< Conflicting faces in scan order. */
  size_t removed_count;                      /**< Their number. */
  datamunge_geometry_DelaunayEdge* boundary; /**< Cavity boundary in key order. */
  size_t boundary_count;                     /**< Their number. */
  datamunge_geometry_Triangle* added;        /**< Replacement faces. */
  size_t added_count;                        /**< Their number. */
} datamunge_geometry_DelaunayInsertion;

/** @brief Sites, mesh and (record mode) input copy and insertions.
 *  Release with datamunge_geometry_DelaunayTrace_free(). */
typedef struct datamunge_geometry_DelaunayTrace {
  datamunge_geometry_Point2D* points;      /**< Copy of the input (record mode, else NULL). */
  size_t point_count;                      /**< Input size (record mode, else 0). */
  size_t* representatives;                 /**< Earliest unique ids in input order. */
  size_t representative_count;             /**< Their number. */
  size_t* representative_for_input;        /**< Earliest equal id for each input record. */
  size_t input_count;                      /**< Input size. */
  bool has_seed;                           /**< Whether a noncollinear seed exists. */
  datamunge_geometry_Triangle seed;        /**< Counterclockwise seed (when has_seed). */
  datamunge_geometry_Triangle* triangles;  /**< Final finite faces. */
  size_t triangle_count;                   /**< Their number. */
  datamunge_geometry_DelaunayInsertion* steps; /**< Insertions (record mode). */
  size_t step_count;                       /**< Their number. */
  datamunge_geometry_DelaunayWork work;    /**< Work counters. */
  datamunge_geometry_Triangle* face_pool;  /**< Storage behind removed/added. */
  datamunge_geometry_DelaunayEdge* edge_pool; /**< Storage behind boundary. */
} datamunge_geometry_DelaunayTrace;

/** @brief Topology counts and empty-circle checks of a supplied mesh. */
typedef struct datamunge_geometry_DelaunayAnalysis {
  size_t distinct_points;       /**< Unique coordinates. */
  size_t used_points;           /**< Unique sites used by a face. */
  size_t triangles;             /**< Faces supplied. */
  size_t edges;                 /**< Distinct undirected edges. */
  size_t boundary_edges;        /**< Edges with one face. */
  size_t circle_tests;          /**< Non-vertex site queries. */
  size_t interior_violations;   /**< Strictly positive incircle queries. */
  double minimum_angle_degrees; /**< Smallest interior angle (NaN without faces). */
} datamunge_geometry_DelaunayAnalysis;

/** @brief Releases a trace and zeroes it (NULL is ignored). @param t The trace. */
DATAMUNGE_C_API void datamunge_geometry_DelaunayTrace_free(datamunge_geometry_DelaunayTrace* t);

/** @brief Runs the triangulation.
 *  @param points Points.  @param n Their number.  @param record Whether to keep the input and insertions.
 *  @param max_points Input cap.  @param max_tests Cumulative conflict-test cap.
 *  @param max_entries Retained insertion-entry cap (record mode). Zero disables each cap
 *         (C++ trace defaults 1000000, 10000000, 1000000; the plain triangulation uses none).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT "Delaunay requires finite coordinates"; DATAMUNGE_LENGTH_ERROR
 *          ("Delaunay resource limit exceeded", "Delaunay count overflow"); DATAMUNGE_LOGIC_ERROR
 *          ("Delaunay nonmanifold cavity", "Delaunay distinct point has no cavity", "Delaunay
 *          non-CCW new finite face"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_delaunay_run(const datamunge_geometry_Point2D* points, size_t n,
                                                                 bool record, size_t max_points, size_t max_tests,
                                                                 size_t max_entries,
                                                                 datamunge_geometry_DelaunayTrace* out);

/** @brief Measures a supplied mesh.
 *  @param points Points.  @param n Their number.  @param triangles Faces.  @param count Their number.
 *  @param max_tests Circle-test cap (zero disables; C++ default 1000000).  @param out Receives the analysis.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Delaunay requires finite coordinates", "Delaunay analysis
 *          index out of bounds", "Delaunay analysis requires nondegenerate CCW faces", "Delaunay
 *          analysis duplicate face", "Delaunay analysis nonmanifold edge"); DATAMUNGE_LENGTH_ERROR;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_delaunay_analyze(const datamunge_geometry_Point2D* points,
                                                                     size_t n,
                                                                     const datamunge_geometry_Triangle* triangles,
                                                                     size_t count, size_t max_tests,
                                                                     datamunge_geometry_DelaunayAnalysis* out);

/** @brief @p count points uniform on [0, extent)^2 from MersenneTwister32(seed), x then y per
 *         point, each drawn as the C++ standard specifies std::uniform_real_distribution<double>
 *         over std::mt19937 (two 32-bit words per coordinate).
 *  @param count Points.  @param seed Seed (C++ default 20250728).  @param extent Positive side.
 *  @param max_points Cap (zero disables).  @param out Receives the points (datamunge_free; NULL when empty).
 *  @return DATAMUNGE_INVALID_ARGUMENT "Delaunay cloud extent must be finite and positive";
 *          DATAMUNGE_LENGTH_ERROR "Delaunay resource limit exceeded"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_delaunay_uniform_cloud(size_t count, uint32_t seed, double extent,
                                                                           size_t max_points,
                                                                           datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_DELAUNAY_H */
