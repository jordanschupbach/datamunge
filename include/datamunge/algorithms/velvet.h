/** @file velvet.h
 *  @brief Toy Velvet-style assembly: de Bruijn multigraph of read k-mers and one Eulerian walk.
 *
 *  Every k-mer occurrence is a separate edge between its (k-1)-mer prefix and suffix vertices.
 *  Successors and the start vertex follow byte-lexicographic order. No error correction,
 *  coverage handling or contig decomposition.
 *
 *  C++: datamunge/algorithms/velvet.hpp wraps this API.
 *
 *  Reference: Zerbino and Birney, Velvet: algorithms for de novo short read assembly using de
 *  Bruijn graphs, Genome Research 18 (2008), 821-829.
 */
#ifndef DATAMUNGE_ALGORITHMS_VELVET_H
#define DATAMUNGE_ALGORITHMS_VELVET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Graph and walk. Release with datamunge_algorithms_VelvetWork_free(). */
typedef struct datamunge_algorithms_VelvetWork {
  char* sequence;        /**< NUL-terminated spelling when eulerian with edges, else "" (may hold NUL bytes; see sequence_size). */
  size_t sequence_size;  /**< Spelling length in bytes. */
  size_t* walk;          /**< Vertex ids of the Euler walk in order (NULL when unresolved). */
  size_t walk_size;      /**< Walk length (edges + 1 when resolved). */
  char* vertices;        /**< vertex_count packed (k-1)-byte vertex strings in first-seen id order. */
  size_t vertex_count;   /**< Number of vertices. */
  size_t vertex_size;    /**< Bytes per vertex, k - 1. */
  size_t* edges;         /**< edge_count interleaved (u, v) vertex-id pairs, duplicates kept. */
  size_t edge_count;     /**< Number of edges. */
  int eulerian;          /**< Nonzero when degree checks passed and every edge was consumed (or no edges). */
  size_t consumed;       /**< Traversed edges. */
} datamunge_algorithms_VelvetWork;

/** @brief Builds the multigraph and, when Eulerian, the Hierholzer walk and its spelling.
 *  @param reads Reads (may be NULL when @p read_count is 0).  @param read_count Number of reads.
 *  @param k k-mer length, 2..1000.
 *  @param out Receives the work; release with datamunge_algorithms_VelvetWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("velvet k"); DATAMUNGE_LENGTH_ERROR
 *          ("velvet bytes" over 10000000 input bytes, "velvet edges" over 1000000 edges);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_velvet_work(const datamunge_text* reads, size_t read_count, int k,
                                                                  datamunge_algorithms_VelvetWork* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_VelvetWork_free(datamunge_algorithms_VelvetWork* work);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VELVET_H */
