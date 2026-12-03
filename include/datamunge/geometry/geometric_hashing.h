/** @file geometric_hashing.h
 *  @brief Similarity-invariant geometric hashing (Lamdan and Wolfson 1988) for planar point sets.
 *
 *  Building quantizes every model point's coordinates in every ordered model basis frame into a
 *  table of bins holding (i, j) basis pairs; recognition votes over every ordered scene basis,
 *  keeps the first strictly best (scene basis, model basis) tally, recovers the similarity and
 *  counts model points that land within the tolerance of a scene point. Tallies are visited in
 *  first-vote order (the C++ original used std::unordered_map order).
 *
 *  C++: datamunge/geometry/geometric_hashing.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_GEOMETRIC_HASHING_H
#define DATAMUNGE_GEOMETRY_GEOMETRIC_HASHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Ordered model basis (i, j). */
typedef struct datamunge_geometry_GeoHashBasis {
  int first;  /**< Model index i. */
  int second; /**< Model index j. */
} datamunge_geometry_GeoHashBasis;

/** @brief Hash table: bin b holds entries[offsets[b], offsets[b+1]). Keys must be distinct.
 *  Tables returned by the library are released with datamunge_geometry_GeoHashTable_free(). */
typedef struct datamunge_geometry_GeoHashTable {
  double quant;                             /**< Positive bin width. */
  uint64_t* keys;                           /**< Packed bin keys (bin_count entries). */
  size_t* offsets;                          /**< bin_count + 1 entry offsets. */
  datamunge_geometry_GeoHashBasis* entries; /**< Basis records, grouped by bin. */
  size_t bin_count;                         /**< Number of bins. */
} datamunge_geometry_GeoHashTable;

/** @brief Recognition result. */
typedef struct datamunge_geometry_GeoMatch {
  bool found;                             /**< A candidate transform was recovered. */
  int votes;                              /**< Highest tally. */
  int model_i;                            /**< Selected model basis, or -1. */
  int model_j;                            /**< Selected model basis, or -1. */
  int scene_a;                            /**< Selected scene basis, or -1. */
  int scene_b;                            /**< Selected scene basis, or -1. */
  double scale;                           /**< Recovered scale. */
  double angle;                           /**< Recovered rotation. */
  datamunge_geometry_Point2D translation; /**< Recovered translation. */
  int inliers;                            /**< Model points within the tolerance of a scene point. */
} datamunge_geometry_GeoMatch;

/** @brief Basis frame coordinates. */
typedef struct datamunge_geometry_GeoHashFrame {
  bool valid;            /**< Squared basis length >= 1e-18. */
  double u;              /**< Invariant coordinate along the basis. */
  double v;              /**< Invariant coordinate across the basis. */
  double length_squared; /**< Squared basis length. */
} datamunge_geometry_GeoHashFrame;

/** @brief Quantized bin. */
typedef struct datamunge_geometry_GeoHashBin {
  int32_t u;    /**< Floor cell coordinate. */
  int32_t v;    /**< Floor cell coordinate. */
  uint64_t key; /**< (uint32 u << 32) | uint32 v. */
} datamunge_geometry_GeoHashBin;

/** @brief Work counters. */
typedef struct datamunge_geometry_GeoHashWork {
  size_t frame_attempts;        /**< Frame computations. */
  size_t degenerate_frames;     /**< Degenerate bases. */
  size_t insertions;            /**< Table appends. */
  size_t bin_lookups;           /**< Scene lookups. */
  size_t bin_hits;              /**< Lookups whose bin exists. */
  size_t vote_updates;          /**< Tally increments. */
  size_t candidate_comparisons; /**< Tally comparisons. */
  size_t best_updates;          /**< Strict improvements. */
  size_t recoveries;            /**< Transform recoveries. */
  size_t model_points_checked;  /**< Verified model points. */
  size_t distance_checks;       /**< Verification distances. */
} datamunge_geometry_GeoHashWork;

/** @brief Event kind. */
typedef enum datamunge_geometry_GeoHashEventKind {
  DATAMUNGE_GEOMETRY_GEO_HASH_BUILD_FRAME = 0, /**< Model frame attempt. */
  DATAMUNGE_GEOMETRY_GEO_HASH_INSERT = 1,      /**< Table append. */
  DATAMUNGE_GEOMETRY_GEO_HASH_SCENE_FRAME = 2, /**< Scene frame attempt. */
  DATAMUNGE_GEOMETRY_GEO_HASH_LOOKUP = 3,      /**< Table lookup. */
  DATAMUNGE_GEOMETRY_GEO_HASH_VOTE = 4,        /**< Tally increment. */
  DATAMUNGE_GEOMETRY_GEO_HASH_CANDIDATE = 5,   /**< Tally comparison. */
  DATAMUNGE_GEOMETRY_GEO_HASH_RECOVER = 6,     /**< Transform recovery. */
  DATAMUNGE_GEOMETRY_GEO_HASH_DISTANCE = 7     /**< Verification distance. */
} datamunge_geometry_GeoHashEventKind;

/** @brief One recorded operation (field meanings depend on the kind; see the C++ GeoHashEvent). */
typedef struct datamunge_geometry_GeoHashEvent {
  datamunge_geometry_GeoHashEventKind kind; /**< Operation. */
  int first;                                /**< Basis/query or model id. */
  int second;                               /**< Basis/query or scene id. */
  int point;                                /**< Point id. */
  int model_i;                              /**< Model basis. */
  int model_j;                              /**< Model basis. */
  uint64_t key;                             /**< Bin or packed basis. */
  size_t count;                             /**< Bucket length or tally. */
  bool accepted;                            /**< Kind-specific acceptance. */
  double u;                                 /**< Frame coordinate. */
  double v;                                 /**< Frame coordinate. */
  double x;                                 /**< Transformed model point. */
  double y;                                 /**< Transformed model point. */
  double squared_distance;                  /**< Distance or squared basis length. */
  double cs;                                /**< scale * cos(angle). */
  double sn;                                /**< scale * sin(angle). */
  double scale;                             /**< Recovered scale. */
  double angle;                             /**< Recovered angle. */
  datamunge_geometry_Point2D translation;   /**< Recovered translation. */
} datamunge_geometry_GeoHashEvent;

/** @brief Event list. Release with datamunge_geometry_GeoHashEvents_free(). */
typedef struct datamunge_geometry_GeoHashEvents {
  datamunge_geometry_GeoHashEvent* events; /**< Events in execution order. */
  size_t count;                            /**< Number of events. */
} datamunge_geometry_GeoHashEvents;

/** @brief Builds the table of @p model.
 *  @param events Receives the events when non-NULL (capped by @p max_records, zero disables).
 *  @param table Receives the table (bins in first-insertion order).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("geometric hashing: positive finite quant
 *          required", "geometric hashing: finite points required"); DATAMUNGE_LENGTH_ERROR
 *          ("geometric hashing: point id capacity", "geometric hashing: work capacity", "geometric
 *          hashing: complete event quota/capacity"); DATAMUNGE_OVERFLOW ("geometric hashing:
 *          nonfinite intermediate", "geometric hashing: signed bin capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_build_geometric_hash(
    const datamunge_geometry_Point2D* model, size_t n, double quant, size_t max_records,
    datamunge_geometry_GeoHashTable* table, datamunge_geometry_GeoHashWork* work,
    datamunge_geometry_GeoHashEvents* events);

/** @brief Releases the arrays of @p table (NULL allowed) and zeroes them (quant is kept). */
DATAMUNGE_C_API void datamunge_geometry_GeoHashTable_free(datamunge_geometry_GeoHashTable* table);

/** @brief Releases @p events (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_GeoHashEvents_free(datamunge_geometry_GeoHashEvents* events);

/** @brief Recognizes @p model in @p scene using @p table.
 *  @param events Receives the events when non-NULL (capped by @p max_records, zero disables).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (quant/points as above, "geometric hashing:
 *          finite nonnegative squared tolerance and positive votes required", "geometric hashing:
 *          invalid table model basis"); DATAMUNGE_LENGTH_ERROR (as above, "geometric hashing: vote
 *          count capacity", "geometric hashing: inlier capacity"); DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_recognize(
    const datamunge_geometry_GeoHashTable* table, const datamunge_geometry_Point2D* model, size_t n,
    const datamunge_geometry_Point2D* scene, size_t m, double tol, int min_votes, size_t max_records,
    datamunge_geometry_GeoMatch* match, datamunge_geometry_GeoHashWork* work,
    datamunge_geometry_GeoHashEvents* events);

/** @brief Frame coordinates of @p p in the basis (b0, b1).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("geometric hashing: finite points required");
 *          DATAMUNGE_OVERFLOW ("geometric hashing: nonfinite intermediate"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_geometric_hash_frame(datamunge_geometry_Point2D p,
                                                                         datamunge_geometry_Point2D b0,
                                                                         datamunge_geometry_Point2D b1,
                                                                         datamunge_geometry_GeoHashFrame* out);

/** @brief Quantized bin of (u, v).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("geometric hashing: positive finite quant
 *          required", "geometric hashing: finite invariant coordinates required"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_geometric_hash_bin(double u, double v, double quant,
                                                                       datamunge_geometry_GeoHashBin* out);

/** @brief Applies x -> scale * R(angle) x + translation.
 *  @param out Receives n points (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("geometric hashing: finite points required",
 *          "geometric hashing: positive finite scale and finite angle required");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_geometric_transform(const datamunge_geometry_Point2D* points,
                                                                        size_t n, double scale, double angle,
                                                                        datamunge_geometry_Point2D translation,
                                                                        datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_GEOMETRIC_HASHING_H */
