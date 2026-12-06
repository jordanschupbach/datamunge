/// @file citation_graph.cpp
/// @brief Verified Cora acquisition and Tensor adapters for the native graph.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/assets.hpp>
#include <datamunge/datasets/citation_graph.hpp>
#include <datamunge/datasets/download.hpp>

#include "citation_graph_impl.h"

#include <algorithm>
#include <random>

namespace datamunge::datasets {

/// @brief Copies a native array into the C++ tensor representation.
namespace {

/// @brief Copy a contiguous Cora array into an owning CPU tensor.
/// @tparam T Array element type.
/// @param values Borrowed native elements.
/// @param shape Tensor shape containing the same number of elements.
/// @return Owning tensor with the original representation.
template<class T>
nn::Tensor tensor_from(const T* values, const nn::Shape& shape) {
  nn::Tensor tensor = nn::empty(shape, nn::dtype_of<T>::value);
  std::copy_n(values, tensor.numel(), tensor.data_ptr<T>());
  return tensor;
}

/// @brief Keep the historical standard-library ordering for C++ callers.
/// @param rows Class row indices to permute.
/// @param count Size of this class.
/// @param context Shared C++ MT19937 engine seeded by the adapter.
/// @return DATAMUNGE_OK or the callback error status.
datamunge_status shuffle_class(int32_t* rows, std::size_t count, void* context) {
  return base::guard([&] {
    auto& rng = *static_cast<std::mt19937*>(context);
    std::shuffle(rows, rows + count, rng);
  });
}

} // namespace

CoraCitationGraph load_cora(const std::filesystem::path& directory) {
  const auto root = directory.empty() ? std::filesystem::path(data_home()) / "cora" : directory;
  const auto* sources = datamunge_datasets_cora_sources();
  const auto content = root / sources[0].filename;
  const auto citations = root / sources[1].filename;
  fetch_file(sources[0].url, content.string(), sources[0].sha256, sources[0].bytes, "cora");
  fetch_file(sources[1].url, citations.string(), sources[1].sha256, sources[1].bytes, "cora");

  std::mt19937 rng(DATAMUNGE_DATASETS_CORA_SEED);
  datamunge_datasets_CoraGraph* graph = nullptr;
  base::check(datamunge_datasets_cora_read(content.c_str(), citations.c_str(), shuffle_class, &rng, &graph));
  const base::Handle<datamunge_datasets_CoraGraph, datamunge_datasets_CoraGraph_free> owned(graph);
  const auto view = datamunge_datasets_CoraGraph_view(owned.get());
  const auto nodes = static_cast<std::int64_t>(view.nodes);
  const auto edges = static_cast<std::int64_t>(view.edges);
  return {tensor_from(view.features, {nodes, static_cast<std::int64_t>(view.words)}),
          tensor_from(view.labels, {nodes}), tensor_from(view.coordinates, {edges, 2}),
          tensor_from(view.weights, {edges}),
          tensor_from(view.training, {static_cast<std::int64_t>(view.training_count)}),
          tensor_from(view.test, {static_cast<std::int64_t>(view.test_count)})};
}

} // namespace datamunge::datasets
