/// @file graph_walks.cpp
/// @brief Preserve caller-owned MT19937 and copy the native corpus into Tensors.

#include "datamunge/nn/graph_walks.hpp"

#include <datamunge/nn/graph_walks.h>

#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private bridge for the corpus and caller's random stream.
namespace {

/// @brief Advance the original MT19937 exactly once.
datamunge_status next_word(void* user, std::uint32_t* word) {
  return base::guard(
      [&] { *word = static_cast<std::uint32_t>((*static_cast<std::mt19937*>(user))()); });
}

/// @brief Materialize a packed native buffer as an owning Tensor.
template<class T>
Tensor to_tensor(const T* values, const Shape& shape) {
  auto tensor = empty(shape, dtype_of<T>::value);
  std::copy_n(values, tensor.numel(), tensor.template data_ptr<T>());
  return tensor;
}

/// @brief Release the native result even if constructing a Tensor fails.
struct OwnedCorpus {
  datamunge_nn_NodeWalkCorpus native{}; ///< Native packed corpus buffers.

  /// @brief Release buffers still owned by this bridge.
  ~OwnedCorpus() { datamunge_nn_node_walk_corpus_clear(&native); }
};

} // namespace

NodeWalkCorpus node_walk_corpus(
    const Tensor& adjacency,
    int           per_node,
    int           length,
    int           window,
    std::mt19937& rng,
    double        p,
    double        q) {
  datamunge_nn_TensorLayout layout{};
  const void*               storage = nullptr;
  bool                      host    = false;
  if (adjacency.defined()) {
    const auto& buffer = *adjacency.impl()->storage;
    layout             = {
        adjacency.shape().data(),
        adjacency.strides().data(),
        adjacency.shape().size(),
        adjacency.offset(),
        buffer.nbytes,
        static_cast<datamunge_nn_DType>(adjacency.dtype())};
    host = adjacency.device().backend == compute::Backend::CPU;
    if (host)
      storage = buffer.bytes.host_data();
  } else {
    layout.rank = SIZE_MAX;
  }
  OwnedCorpus result;
  base::check(datamunge_nn_node_walk_corpus(
      storage, layout, host, {per_node, length, window, p, q}, next_word, &rng, &result.native));
  const auto& values = result.native;
  return {
      to_tensor(values.walks, {values.walk_rows, length}),
      to_tensor(values.draws, {values.walk_rows, length - 1}),
      to_tensor(values.pairs, {values.pair_rows, 2})};
}

} // namespace datamunge::nn
