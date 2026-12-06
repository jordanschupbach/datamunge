// CIFAR-10/CIFAR-100 binary records to NHWC nn tensors (port of tflow's
// common/data/cifar.h). CIFAR-10 records have one label byte followed by 1024
// red, green and blue values. CIFAR-100 records begin with coarse then fine
// labels. Keep both, exposing the fine label as labels. File order determines
// example order. Reject incomplete/empty records and out-of-range labels
// before allocating.
//
// Unlike nn::load_cifar10/100 (float32 in [0, 1], fixed file names), this
// keeps the raw bytes: nn has no uint8 dtype, so pixels are int32 holding
// 0..255 and labels int32, as tflow's uint8/int32 tensors.
#pragma once

/// @file cifar.hpp
/// @brief Strict CIFAR binary decoding into raw NHWC tensors.

#include <datamunge/nn/cifar.h>
#include <datamunge/nn/ops.hpp>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>

#include "datamunge/nn/binary.hpp"

namespace datamunge::nn::data {

/// @brief Binary CIFAR record layout (not the Python pickle format).
enum class Cifar {
  k10, ///< One fine label byte then three 1024-byte channel planes.
  k100 ///< Coarse then fine label bytes, then the same image planes.
};

/// @brief Raw CIFAR image/label tensors with optional coarse labels.
///
/// Images are Int32 [N,32,32,3] in 0..255, labels Int32 [N].
/// coarse_labels is undefined for CIFAR-10 and Int32 [N] for CIFAR-100.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const d::CifarDataset empty;
/// const auto count = empty.size(); // 0
/// @endcode
/// @see ParseCifar()
struct CifarDataset {
  datamunge::nn::Tensor images;        ///< Int32 [N,32,32,3], raw values 0..255.
  datamunge::nn::Tensor labels;        ///< Int32 [N], fine labels for CIFAR-100.
  datamunge::nn::Tensor coarse_labels; ///< Int32 [N] for CIFAR-100; undefined for CIFAR-10.

  /// @brief Number of decoded records.
  /// @return Label count, or zero for an undefined label tensor.
  std::int64_t size() const { return labels.defined() ? labels.numel() : 0; }
};

namespace detail {

/// @brief Allocate the final C++ tensor buffers for the validated native record count.
inline datamunge_status cifar_tensors(
    void* context, size_t count, datamunge_nn_Cifar kind, datamunge_nn_CifarDataset* out) noexcept {
  return base::guard([&] {
    auto& result = *static_cast<CifarDataset*>(context);
    const auto rows = static_cast<std::int64_t>(count);
    result.images = empty({rows, 32, 32, 3}, DType::Int32);
    result.labels = empty({rows}, DType::Int32);
    if (kind == DATAMUNGE_NN_CIFAR_100) result.coarse_labels = empty({rows}, DType::Int32);
    *out = {result.images.data_ptr<std::int32_t>(), result.labels.data_ptr<std::int32_t>(),
            result.coarse_labels.defined() ? result.coarse_labels.data_ptr<std::int32_t>() : nullptr};
  });
}

} // namespace detail

/// @brief Decode validated CIFAR records in caller-supplied file order.
///
/// Checks labels and sizes before allocating output. No normalisation or autograd history.
/// @param files Nonempty list of nonempty byte buffers; each has whole records.
/// @param kind CIFAR-10 or CIFAR-100 binary layout.
/// @return Owned NHWC Int32 images, fine labels and optional coarse labels.
/// @throws std::invalid_argument On invalid format, lengths, labels or dimension overflow.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::Bytes record(3073, 0); record[0] = 7;
/// const auto batch = d::ParseCifar({record}, d::Cifar::k10);
/// @endcode
///
/// @par References
/// - Krizhevsky, Nair and Hinton, https://www.cs.toronto.edu/~kriz/cifar.html
/// @see LoadCifar()
inline CifarDataset ParseCifar(const std::vector<Bytes>& files, Cifar kind) {
  std::vector<datamunge_nn_CifarFile> batches;
  batches.reserve(files.size());
  for (const auto& file : files) batches.push_back({file.data(), file.size()});
  CifarDataset result;
  base::check(datamunge_nn_cifar_parse(batches.data(), batches.size(), static_cast<int>(kind),
                                       detail::cifar_tensors, &result));
  return result;
}

/// @brief Read binary batch files and decode their records.
/// @param paths Files in desired concatenation order; bounded reads of 512 MiB each.
/// @param kind CIFAR binary format.
/// @return Same raw tensors as ParseCifar.
/// @throws std::runtime_error On file errors; std::invalid_argument on invalid records.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto batch = d::LoadCifar({"test_batch.bin"}, d::Cifar::k10);
/// @endcode
/// @see ParseCifar()
inline CifarDataset LoadCifar(const std::vector<std::filesystem::path>& paths, Cifar kind) {
  std::vector<const datamunge_nn_PathChar*> names;
  names.reserve(paths.size());
  for (const auto& path : paths) names.push_back(path.c_str());
  CifarDataset result;
  size_t failed_path = SIZE_MAX;
  const auto status = datamunge_nn_cifar_load(names.data(), names.size(), static_cast<int>(kind),
                                             detail::cifar_tensors, &result, &failed_path);
  if (status == DATAMUNGE_IO_ERROR && failed_path < paths.size())
    throw std::runtime_error(std::string(datamunge_last_error()) + " " + paths[failed_path].string());
  base::check(status);
  return result;
}

} // namespace datamunge::nn::data
