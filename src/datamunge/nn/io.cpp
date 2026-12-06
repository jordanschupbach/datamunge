/// @file io.cpp
/// @brief C++ tensor and path adapters for NumPy serialization.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/array_io.h>
#include <datamunge/nn/array_io.hpp>
#include <datamunge/nn/io.hpp>

#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace datamunge::nn {
namespace {

using Bytes = std::vector<unsigned char>;

/// @brief Allocate encoded output or file input in the caller's byte vector.
datamunge_status bytes_destination(void* user, std::size_t size, uint8_t** out) noexcept {
  return base::guard([&] {
    auto& bytes = *static_cast<Bytes*>(user);
    bytes.resize(size);
    *out = bytes.data();
  });
}

/// @brief Borrow tensor storage and strides for the duration of the encoder call.
datamunge_nn_NpyArray borrow(const Tensor& tensor, datamunge_text name) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error("encode_npy: transfer GPU tensors to an explicit CPU context first");
  const auto& storage = *tensor.impl()->storage;
  return {name, storage.bytes.host_data(),
          {tensor.shape().data(), tensor.strides().data(), tensor.shape().size(),
           tensor.offset(), storage.nbytes, static_cast<datamunge_nn_DType>(tensor.dtype())}};
}

/// @brief Allocate a standalone decoded tensor and borrow its writable storage.
datamunge_status tensor_destination(void* user, datamunge_text, const std::int64_t* shape, std::size_t rank,
                                    datamunge_nn_DType dtype, std::size_t, uint8_t** out) noexcept {
  return base::guard([&] {
    auto& result = *static_cast<Tensor*>(user);
    result = empty(Shape(shape, shape + rank), static_cast<DType>(dtype));
    *out = result.impl()->storage->bytes.host_data();
  });
}

/// @brief Allocate one member of the ordered decoded archive.
datamunge_status named_destination(void* user, datamunge_text name, const std::int64_t* shape, std::size_t rank,
                                   datamunge_nn_DType dtype, std::size_t, uint8_t** out) noexcept {
  return base::guard([&] {
    auto& result = *static_cast<NamedTensors*>(user);
    Tensor value = empty(Shape(shape, shape + rank), static_cast<DType>(dtype));
    auto* storage = value.impl()->storage->bytes.host_data();
    result.emplace_back(std::string(name.data, name.size), std::move(value));
    *out = storage;
  });
}

/// @brief Read a file through native binary I/O with the existing path diagnostics.
Bytes read_file(const std::string& path) {
  Bytes bytes;
  const std::filesystem::path native(path);
  const auto status = datamunge_nn_binary_read_into(native.c_str(), SIZE_MAX, bytes_destination, &bytes);
  if (status == DATAMUNGE_IO_ERROR) {
    if (std::string_view(datamunge_last_error()) == "cannot open")
      throw std::runtime_error("cannot open '" + path + "' for reading");
    throw std::runtime_error("failed reading '" + path + "'");
  }
  if (status != DATAMUNGE_OK) base::check(status);
  return bytes;
}

/// @brief Write a complete document through native binary I/O.
void write_file(const std::string& path, const Bytes& bytes, bool array_diagnostics = false) {
  const std::filesystem::path native(path);
  const auto status = datamunge_nn_binary_write(native.c_str(), bytes.data(), bytes.size());
  if (status == DATAMUNGE_IO_ERROR) {
    const bool opening = std::string_view(datamunge_last_error()) == "cannot write";
    if (array_diagnostics)
      throw std::runtime_error((opening ? "cannot write " : "write failed: ") + path);
    if (opening) throw std::runtime_error("cannot open '" + path + "' for writing");
    throw std::runtime_error("failed writing '" + path + "'");
  }
  if (status != DATAMUNGE_OK) base::check(status);
}

}  // namespace

std::vector<unsigned char> encode_npy(const Tensor& tensor) {
  const auto input = borrow(tensor, {});
  Bytes result;
  const auto status = datamunge_nn_encode_npy(input.storage, input.layout, bytes_destination, &result);
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

Tensor decode_npy(const std::vector<unsigned char>& bytes) {
  Tensor result;
  const auto status = datamunge_nn_decode_npy(bytes.data(), bytes.size(), tensor_destination, &result);
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

void save_npy(const std::string& path, const Tensor& tensor) { write_file(path, encode_npy(tensor)); }

Tensor load_npy(const std::string& path) {
  try {
    return decode_npy(read_file(path));
  } catch (const std::runtime_error& e) {
    throw std::runtime_error(std::string(e.what()) + " (in '" + path + "')");
  }
}

std::vector<unsigned char> encode_npz(const NamedTensors& arrays) {
  std::vector<datamunge_nn_NpyArray> inputs;
  inputs.reserve(arrays.size());
  for (const auto& [name, tensor] : arrays) {
    if (name.empty()) throw std::invalid_argument("save_npz: empty array name");
    inputs.push_back(borrow(tensor, datamunge_text_n(name.data(), name.size())));
  }
  Bytes result;
  const auto status = datamunge_nn_encode_npz(inputs.data(), inputs.size(), bytes_destination, &result);
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

void save_npz(const std::string& path, const NamedTensors& arrays) { write_file(path, encode_npz(arrays)); }

NamedTensors decode_npz(const std::vector<unsigned char>& bytes) {
  NamedTensors result;
  const auto status = datamunge_nn_decode_npz(bytes.data(), bytes.size(), {}, named_destination, &result);
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

NamedTensors load_npz(const std::string& path) {
  const auto bytes = read_file(path);
  NamedTensors result;
  const auto status = datamunge_nn_decode_npz(bytes.data(), bytes.size(),
                                            datamunge_text_n(path.data(), path.size()), named_destination, &result);
  if (status != DATAMUNGE_OK) base::check(status);
  return result;
}

std::vector<unsigned char> encode_npy(const Tensor& tensor, bool fortran_order, bool big_endian) {
  const auto input = borrow(tensor, {});
  Bytes result;
  base::check(datamunge_nn_encode_npy_ordered(
      input.storage, input.layout, fortran_order, big_endian, bytes_destination, &result));
  return result;
}

void save_npy(const std::string& path, const Tensor& tensor, bool fortran_order, bool big_endian) {
  write_file(path, encode_npy(tensor, fortran_order, big_endian), true);
}

std::vector<unsigned char> encode_npz(const NamedTensors& arrays, bool compressed) {
  std::vector<datamunge_nn_NpyArray> inputs;
  inputs.reserve(arrays.size());
  const Tensor* first_unborrowable = nullptr;
  for (const auto& [name, tensor] : arrays) {
    const auto member_name = base::text(name);
    if (first_unborrowable || !tensor.defined() || tensor.device().backend != compute::Backend::CPU) {
      if (!first_unborrowable) first_unborrowable = &tensor;
      inputs.push_back({member_name, nullptr, {}});
    } else {
      inputs.push_back(borrow(tensor, member_name));
    }
  }
  if (first_unborrowable) {
    // Keep name errors ahead of tensor errors, including names later in the archive.
    base::check(datamunge_nn_validate_npz_names(inputs.data(), inputs.size()));
    (void)borrow(*first_unborrowable, {});
  }
  Bytes result;
  base::check(datamunge_nn_encode_npz_with_compression(
      inputs.data(), inputs.size(), compressed, bytes_destination, &result));
  return result;
}

void save_npz(const std::string& path, const NamedTensors& arrays, bool compressed) {
  write_file(path, encode_npz(arrays, compressed), true);
}

void write_idx(const std::string& path, const Tensor& tensor, bool unsigned_byte) {
  if (tensor.device().backend != compute::Backend::CPU)
    throw std::logic_error("write_idx requires explicit CPU storage");
  const auto input = borrow(tensor, {});
  Bytes result;
  base::check(datamunge_nn_encode_idx(input.storage, input.layout, unsigned_byte, bytes_destination, &result));
  write_file(path, result, true);
}

}  // namespace datamunge::nn
