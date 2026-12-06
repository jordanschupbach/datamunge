/// @file network_data.cpp
/// @brief C++ graph ownership and verified archive acquisition for the native reader.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/download.hpp>
#include <datamunge/datasets/network_data.hpp>

#include "network_data_impl.h"
#include "download_impl.h"
#include "staging.hpp"

namespace datamunge::datasets {

/// @brief Graph conversion and cache verification for the C++ adapter.
namespace {

/// @brief Copy a native result to the owning C++ representation.
/// @param native Ownership of the GML result transfers here.
/// @return An independent graph.
GMLGraph adopt(datamunge_datasets_GMLGraph* native) {
  const base::Handle<datamunge_datasets_GMLGraph, datamunge_datasets_GMLGraph_free> owned(native);
  const auto view = datamunge_datasets_GMLGraph_view(owned.get());
  GMLGraph out;
  out.directed = view.directed;
  if (view.vertex_count) out.node_ids.assign(view.node_ids, view.node_ids + view.vertex_count);
  out.edges.reserve(view.edge_count);
  for (std::size_t i = 0; i < view.edge_count; ++i)
    out.edges.emplace_back(view.edges[i].source, view.edges[i].target);
  return out;
}

} // namespace

GMLGraph read_gml_graph(const std::string& path, std::size_t max_bytes,
                        std::size_t max_vertices, std::size_t max_edges) {
  datamunge_datasets_GMLGraph* graph = nullptr;
  base::check(datamunge_datasets_GMLGraph_read(path.c_str(), {max_bytes, max_vertices, max_edges}, &graph));
  return adopt(graph);
}

/// @brief Internal verified original-source acquisition.
namespace detail {
std::string fetch_karate_source(const std::string& directory) {
  char* path = nullptr;
  base::check(datamunge_datasets_fetch_karate_cache(directory.c_str(), &path, filesystem_error));
  return base::take_string(path);
}
} // namespace detail

GMLGraph karate_club(const std::string& directory) {
  const auto path = fetch("karate_club", directory) + "/" + datamunge_datasets_karate_source()->graph_name;
  datamunge_datasets_GMLGraph* graph = nullptr;
  base::check(datamunge_datasets_read_karate_gml(path.c_str(), &graph));
  return adopt(graph);
}

} // namespace datamunge::datasets
