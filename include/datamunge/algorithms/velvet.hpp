#pragma once
/// @file velvet.hpp
/// @brief Checked native velvet and actual producing diagnostics.
#include <algorithm>
#include <cstddef>
#include <datamunge/algorithms/velvet.h>
#include <datamunge/base/bridge.hpp>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief Actual de Bruijn multigraph and its Euler walk.
/// @par Example
/// @code
/// auto r=dm::algorithms::velvet_work({"AT","TC"},2);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct VelvetWork {
  std::string              sequence; ///< Actual spelling when complete; empty if unresolved.
  std::vector<std::string> walk;     ///< Actual reversed Hierholzer circuit/walk.
  std::vector<std::string> vertices; ///< Actual (k-1)-mer vertices in insertion-ID order.
  std::vector<std::pair<std::size_t, std::size_t>>
              edges;           ///< Actual k-mer multiedges, duplicates retained.
  bool        eulerian{false}; ///< Degree checks and complete edge consumption passed.
  std::size_t consumed{0};     ///< Actual traversed edges.
};
/// @brief Assemble one exact Eulerian contig from the read k-mer multiset.
/// At most10000000 input bytes and1000000 edges. Every observed k-mer occurrence is a separate edge. Successors and start use byte-lexicographic ordering for deterministic output. This toy lacks Velvet error correction, coverage handling and contig decomposition; no biological uniqueness claim. O(input*k+edges log edges) construction and O(edges) traversal; no shared state.
/// @param reads Borrowed byte strings; reads shorter than k add no edges.
/// @param k At least2, at most1000 bytes per k-mer.
/// @return Owned actual graph/walk; eulerian=false on degree/connectivity failure.
/// @throws std::invalid_argument k outside[2,1000].
/// @throws std::length_error Input or edge budget exceeded.
/// @par Example
/// @code
/// auto r=dm::algorithms::velvet_work({"AT","TC"},2); //ATC
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline VelvetWork velvet_work(const std::vector<std::string>& reads, int k) {
  std::vector<datamunge_text> views;
  views.reserve(reads.size());
  for (const auto& read : reads)
    views.push_back(base::text(read));
  datamunge_algorithms_VelvetWork c{};
  base::check(datamunge_algorithms_velvet_work(views.data(), views.size(), k, &c));
  struct Free {
    datamunge_algorithms_VelvetWork* p;
    ~Free() { datamunge_algorithms_VelvetWork_free(p); }
  } guard{&c};
  VelvetWork r;
  r.sequence.assign(c.sequence, c.sequence_size);
  r.vertices.reserve(c.vertex_count);
  for (std::size_t i = 0; i < c.vertex_count; ++i)
    r.vertices.emplace_back(c.vertices + i * c.vertex_size, c.vertex_size);
  r.walk.reserve(c.walk_size);
  for (std::size_t i = 0; i < c.walk_size; ++i)
    r.walk.push_back(r.vertices[c.walk[i]]);
  r.edges.reserve(c.edge_count);
  for (std::size_t i = 0; i < c.edge_count; ++i)
    r.edges.emplace_back(c.edges[2 * i], c.edges[2 * i + 1]);
  r.eulerian = c.eulerian != 0;
  r.consumed = c.consumed;
  return r;
}
/// @brief Return a complete Eulerian toy contig, or empty on failure.
/// @param reads Read k-mer multiset.
/// @param k Bytes per k-mer, in[2,1000].
/// @return Actual complete sequence or empty.
/// @throws std::invalid_argument Invalid k.
/// @throws std::length_error Input budget exceeded.
/// @par Example
/// @code
/// auto seq=dm::algorithms::velvet_assemble({"AT","TC"},2);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline std::string velvet_assemble(const std::vector<std::string>& reads, int k) {
  return velvet_work(reads, k).sequence;
}

} // namespace datamunge::algorithms
