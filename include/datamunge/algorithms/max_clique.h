/** @file max_clique.h
 *  @brief Exact maximum clique by depth-first search with greedy-colouring bounds (MCQ/MCS
 *         style), on the symmetric union of possibly asymmetric adjacency lists, with an optional
 *         node cap, capture of every frame, colour check and decision, and a density study.
 *
 *  C++: datamunge/algorithms/max_clique.hpp wraps this API (datamunge::algorithms::max_clique_dyn,
 *  max_clique_analyze, max_clique_trace, max_clique_normalize, max_clique_demo_graph,
 *  max_clique_density_study). Adjacency lists are passed in compressed form: row u holds
 *  neighbours[offsets[u] .. offsets[u+1]).
 */
#ifndef DATAMUNGE_ALGORITHMS_MAX_CLIQUE_H
#define DATAMUNGE_ALGORITHMS_MAX_CLIQUE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Adjacency lists in compressed form. Release with datamunge_algorithms_MaxCliqueGraph_free(). */
typedef struct datamunge_algorithms_MaxCliqueGraph {
  size_t rows;            /**< Number of lists. */
  size_t* offsets;        /**< rows + 1 offsets into neighbours (library-allocated). */
  int* neighbours;        /**< Concatenated lists (library-allocated). */
  size_t neighbour_count; /**< offsets[rows]. */
} datamunge_algorithms_MaxCliqueGraph;

/** @brief Work counters (C++: MaxCliqueWork). */
typedef struct datamunge_algorithms_MaxCliqueWork {
  size_t nodes;            /**< Entered frames. */
  size_t colour_checks;    /**< Colour-class adjacency tests. */
  size_t candidate_checks; /**< Child-intersection adjacency tests. */
  size_t branches;         /**< Child frames scheduled. */
  size_t prunes;           /**< Bound cutoffs. */
  size_t improvements;     /**< Best-clique replacements. */
  size_t max_depth;        /**< Deepest frame (root 1). */
} datamunge_algorithms_MaxCliqueWork;

/** @brief Result. Release with datamunge_algorithms_MaxCliqueAnalysis_free(). */
typedef struct datamunge_algorithms_MaxCliqueAnalysis {
  int* clique;                            /**< Best clique, ascending (library-allocated). */
  size_t clique_size;                     /**< Its size. */
  bool complete;                          /**< Search finished (no node cap hit). */
  size_t upper_bound;                     /**< Exact size if complete, else root colour count. */
  size_t edges;                           /**< Distinct undirected edges. */
  datamunge_algorithms_MaxCliqueWork work; /**< Work. */
} datamunge_algorithms_MaxCliqueAnalysis;

/** @brief One entered frame (C++: MaxCliqueNode). Arrays are library-allocated. */
typedef struct datamunge_algorithms_MaxCliqueNode {
  size_t id;              /**< Frame id. */
  int* clique;            /**< Active clique in DFS order. */
  size_t clique_size;     /**< Its size. */
  int* candidates;        /**< Candidates at entry. */
  size_t candidate_count; /**< Number of candidates. */
  int* order;             /**< Vertices grouped by colour. */
  int* colours;           /**< One-based colour of each order entry. */
  size_t order_size;      /**< Length of order and colours. */
  size_t best_before;     /**< Best size before entry. */
} datamunge_algorithms_MaxCliqueNode;

/** @brief One colour-class member test (C++: MaxCliqueColourCheck). */
typedef struct datamunge_algorithms_MaxCliqueColourCheck {
  size_t node;   /**< Frame id. */
  int vertex;    /**< Vertex being placed. */
  int against;   /**< Class member tested. */
  size_t colour; /**< One-based class. */
  bool conflict; /**< Adjacent. */
} datamunge_algorithms_MaxCliqueColourCheck;

/** @brief One search event (C++: MaxCliqueDecision). */
typedef struct datamunge_algorithms_MaxCliqueDecision {
  unsigned kind;      /**< 0 leaf, 1 branch, 2 prune. */
  size_t node;        /**< Frame id. */
  int vertex;         /**< Vertex, -1 at a leaf. */
  size_t active_size; /**< Active clique size. */
  size_t bound;       /**< Local bound (leaf: active size). */
  size_t best_before; /**< Best size before. */
  size_t best_after;  /**< Best size after. */
} datamunge_algorithms_MaxCliqueDecision;

/** @brief Complete record. Release with datamunge_algorithms_MaxCliqueTrace_free(). */
typedef struct datamunge_algorithms_MaxCliqueTrace {
  int n;                                                  /**< Vertex count. */
  datamunge_algorithms_MaxCliqueGraph input;              /**< Copy of the original lists. */
  datamunge_algorithms_MaxCliqueAnalysis analysis;        /**< Result. */
  datamunge_algorithms_MaxCliqueNode* nodes;              /**< Frames. */
  size_t node_count;                                      /**< Number of frames. */
  datamunge_algorithms_MaxCliqueColourCheck* colour_checks; /**< Colour checks. */
  size_t colour_check_count;                              /**< Number of colour checks. */
  datamunge_algorithms_MaxCliqueDecision* decisions;      /**< Events. */
  size_t decision_count;                                  /**< Number of events. */
  size_t captured_entries;                                /**< Logical capture count. */
} datamunge_algorithms_MaxCliqueTrace;

/** @brief One density-study row (C++: MaxCliqueDensityRow). */
typedef struct datamunge_algorithms_MaxCliqueDensityRow {
  int percent;                                     /**< Edge threshold 10..90. */
  datamunge_algorithms_MaxCliqueGraph graph;       /**< Generated 40-vertex graph. */
  datamunge_algorithms_MaxCliqueAnalysis analysis; /**< Exact search. */
} datamunge_algorithms_MaxCliqueDensityRow;

/** @brief Density study. Release with datamunge_algorithms_MaxCliqueDensityStudy_free(). */
typedef struct datamunge_algorithms_MaxCliqueDensityStudy {
  datamunge_algorithms_MaxCliqueDensityRow* rows; /**< Rows (library-allocated). */
  size_t row_count;                               /**< Number of rows (9). */
} datamunge_algorithms_MaxCliqueDensityStudy;

/** @brief Exact (or node-capped) maximum clique.
 *  @param n Vertex count.
 *  @param rows Number of lists (must equal n).
 *  @param offsets rows + 1 offsets (may be NULL when rows is 0).
 *  @param neighbours Concatenated lists.
 *  @param max_nodes Entered-frame cap, 0 for none.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("maximum-clique row count",
 *          "maximum-clique neighbour"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_clique_analyze(int n, size_t rows, const size_t* offsets,
                                                                         const int* neighbours, size_t max_nodes,
                                                                         datamunge_algorithms_MaxCliqueAnalysis* out);

/** @brief Maximum clique with capture.
 *  @param n Vertex count.
 *  @param rows Number of lists.
 *  @param offsets rows + 1 offsets.
 *  @param neighbours Concatenated lists.
 *  @param max_nodes Entered-frame cap, 0 for none.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("maximum-clique complete capture"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_clique_trace(int n, size_t rows, const size_t* offsets,
                                                                       const int* neighbours, size_t max_nodes,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_MaxCliqueTrace* out);

/** @brief Sorted simple symmetric lists of the validated graph.
 *  @param n Vertex count.
 *  @param rows Number of lists.
 *  @param offsets rows + 1 offsets.
 *  @param neighbours Concatenated lists.
 *  @param out Receives the graph (zeroed on failure).
 *  @return As analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_clique_normalize(int n, size_t rows, const size_t* offsets,
                                                                           const int* neighbours,
                                                                           datamunge_algorithms_MaxCliqueGraph* out);

/** @brief The eight-vertex demonstration graph.
 *  @param out Receives the graph (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_clique_demo_graph(datamunge_algorithms_MaxCliqueGraph* out);

/** @brief Exact searches on 40-vertex random graphs at densities 10..90% (MT19937-64 seed 31, word % 100).
 *  @param out Receives the study (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_max_clique_density_study(
    datamunge_algorithms_MaxCliqueDensityStudy* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The graph. */
DATAMUNGE_C_API void datamunge_algorithms_MaxCliqueGraph_free(datamunge_algorithms_MaxCliqueGraph* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MaxCliqueAnalysis_free(datamunge_algorithms_MaxCliqueAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MaxCliqueTrace_free(datamunge_algorithms_MaxCliqueTrace* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The study. */
DATAMUNGE_C_API void datamunge_algorithms_MaxCliqueDensityStudy_free(datamunge_algorithms_MaxCliqueDensityStudy* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MAX_CLIQUE_H */
