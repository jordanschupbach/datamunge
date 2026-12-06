// TFRecord streaming I/O and a minimal tf.Example codec (port of tflow's
// common/data/tfrecord.h, which wraps TensorFlow's RecordReader/RecordWriter
// and the generated Example protobuf; nn links neither, so both are written
// out here from the published formats).
//
// TFRecord framing: uint64 little-endian payload length, masked CRC-32C of
// those 8 bytes, the payload, masked CRC-32C of the payload. Compression is
// explicit: "", "GZIP" (one gzip member around the whole stream) or "ZLIB"
// (one zlib stream). The record payload may be any bytes, including empty
// strings or serialized tf.Example protos. EOF is distinct from an empty
// record; checksum and truncation failures throw std::runtime_error, an
// unknown compression name std::invalid_argument.
//
// Both GZIP and ZLIB readers accept stored, fixed and dynamic DEFLATE blocks;
// the shared codec bounds unknown-size output with its default InflateLimit.
//
// tf.Example: Example{features=1: Features{feature=1: map<string, Feature>}},
// Feature oneof {bytes_list=1, float_list=2, int64_list=3}, each a repeated
// field 1 (floats and int64s packed, as proto3 writes them). Map entries are
// written in key order. The parser accepts packed and unpacked numbers and
// skips unknown fields.
#pragma once

/// @file tfrecord.hpp
/// @brief TFRecord framing, compression and a minimal tf.Example codec.

#include <array>
#include <cstdint>
#include <cstring>
#include <datamunge/image/detail/crc32.hpp>
#include <datamunge/image/detail/zlib_codec.hpp>
#include <datamunge/image/zlib_codec.h>
#include <datamunge/nn/tfrecord.h>
#include <datamunge/nn/ops.hpp>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "datamunge/nn/binary.hpp"

namespace datamunge::nn::data {

// ---- CRC-32C (Castagnoli), masked as TensorFlow's crc32c::Mask ----------------

/// @brief Compute reflected CRC-32C (Castagnoli), including initial/final complements.
/// @param data Readable byte span; may be null only at zero length.
/// @param size Number of bytes.
/// @return CRC-32C; empty span gives zero.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const std::string s="123456789";
/// const auto crc=d::Crc32c(reinterpret_cast<const uint8_t*>(s.data()),s.size()); // 0xe3069283
/// @endcode
///
/// @par References
/// - TensorFlow TFRecord framing, https://www.tensorflow.org/tutorials/load_data/tfrecord
/// @see MaskedCrc()
inline std::uint32_t Crc32c(const std::uint8_t* data, std::size_t size) {
  return datamunge_nn_crc32c(data, size);
}
/// @brief Apply TFRecord rotate-and-offset masking to CRC-32C.
/// @param data Readable bytes, unchanged.
/// @param size Byte count.
/// @return Masked checksum modulo 2^32.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto crc=d::MaskedCrc(nullptr,0); // 0xa282ead8
/// @endcode
/// @see Crc32c()
inline std::uint32_t MaskedCrc(const std::uint8_t* data, std::size_t size) {
  return datamunge_nn_tfrecord_masked_crc(data, size);
}

/// @brief Reject unsupported TFRecord compression names.
/// @param compression Exactly empty, GZIP or ZLIB; case-sensitive.
/// @throws std::invalid_argument On any other name.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::ValidateCompression("GZIP");
/// @endcode
/// @see ReadTFRecords()
inline void ValidateCompression(const std::string& compression) {
  base::check(datamunge_nn_tfrecord_validate_compression(base::text(compression)));
}

/// @brief Byte-order and compression internals of the TFRecord codec.
namespace detail {

/// @brief Append the low bytes of an unsigned integer.
/// @param out Destination byte buffer.
/// @param value Unsigned integer.
/// @param bytes Byte count from 0 through 8; internal precondition.
inline void PutLE(Bytes& out, std::uint64_t value, int bytes) {
  if (bytes <= 0) return;
  std::uint8_t encoded[8];
  datamunge_nn_tfrecord_put_le(encoded, value, static_cast<size_t>(bytes));
  out.insert(out.end(), encoded, encoded + bytes);
}
/// @brief Read an unchecked little-endian integer after caller bounds checks.
/// @param in Input bytes.
/// @param at First byte index.
/// @param bytes Count from 0 through 8, within input bounds.
/// @return Decoded value.
inline std::uint64_t GetLE(const Bytes& in, std::size_t at, int bytes) {
  return bytes > 0 ? datamunge_nn_tfrecord_get_le(in.data() + at, static_cast<size_t>(bytes)) : 0;
}

/// @brief Adopt bytes returned by the native compressor and convert them to the public vector.
inline Bytes tf_owned_bytes(std::uint8_t* bytes, size_t size) {
  const base::CBuffer<std::uint8_t> owned(bytes);
  return size ? Bytes(bytes, bytes + size) : Bytes{};
}

/// @brief Preserve path context for an I/O error from the native file adapter.
inline void tf_file_status(datamunge_status status, const std::filesystem::path& path) {
  if (status == DATAMUNGE_IO_ERROR)
    throw std::runtime_error(std::string(datamunge_last_error()) + " " + path.string());
  base::check(status);
}

/// @brief Copy size-delimited bytes, including embedded NULs, into C++ storage.
inline std::string tf_copy_text(datamunge_text value) {
  return value.size ? std::string(value.data, value.size) : std::string{};
}

/// The raw DEFLATE stream inside a zlib stream (2-byte header, 4-byte trailer).
/// @brief Remove the wrapper from a freshly compressed zlib stream.
/// @param raw Uncompressed bytes.
/// @return Raw DEFLATE bytes.
inline Bytes Deflate(const Bytes& raw) {
  std::uint8_t* bytes = nullptr;
  size_t size = 0;
  base::check(datamunge_image_deflate_compress(raw.data(), raw.size(), 6, &bytes, &size));
  return tf_owned_bytes(bytes, size);
}

/// @brief Wrap a DEFLATE stream with a deterministic gzip header and trailer.
/// @param raw Uncompressed bytes.
/// @return One gzip member with CRC-32 and size trailer.
inline Bytes Gzip(const Bytes& raw) {
  std::uint8_t* bytes = nullptr;
  size_t size = 0;
  base::check(datamunge_nn_tfrecord_gzip(raw.data(), raw.size(), &bytes, &size));
  return tf_owned_bytes(bytes, size);
}

/// @brief Decode one gzip member with bounds and trailer checks.
/// @param b Complete gzip member.
/// @return Uncompressed bytes; runtime_error on bad format or trailer.
inline Bytes Gunzip(const Bytes& b) {
  std::uint8_t* bytes = nullptr;
  size_t size = 0;
  base::check(datamunge_nn_tfrecord_gunzip(b.data(), b.size(), &bytes, &size));
  return tf_owned_bytes(bytes, size);
}

} // namespace detail

/// @brief Replace a file with framed records and optional whole-stream compression.
///
/// Materialises the framed stream in memory; not a lazy streaming writer. CRCs
/// protect framing and payload against accidental corruption, not malicious changes.
/// @param path Output path; parent must exist.
/// @param records Ordered arbitrary payloads, including empty and NUL-containing strings.
/// @param compression Empty for plain, GZIP or ZLIB.
/// @throws std::runtime_error On I/O failure; std::invalid_argument on unknown compression.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::WriteTFRecords("records.bin", {"", "abc"}, "GZIP");
/// @endcode
///
/// @par References
/// - TensorFlow TFRecord format, https://www.tensorflow.org/tutorials/load_data/tfrecord
/// @see ReadTFRecords()
inline void WriteTFRecords(
    const std::filesystem::path&    path,
    const std::vector<std::string>& records,
    const std::string&              compression = "") {
  std::vector<datamunge_text> payloads;
  payloads.reserve(records.size());
  for (const auto& record : records) payloads.push_back(base::text(record));
  detail::tf_file_status(
      datamunge_nn_tfrecord_write(path.c_str(), payloads.data(), payloads.size(), base::text(compression)), path);
}

/// @brief Read a complete file and validate every frame checksum before returning payloads.
///
/// The complete input and output records reside in memory. An empty payload
/// is distinct from EOF. Decompression uses the shared codec output limit.
/// @param path File bounded to 512 MiB compressed/plain input.
/// @param compression Explicit empty, GZIP or ZLIB; not autodetected.
/// @return Ordered owned payloads; an empty file gives no records.
/// @throws std::runtime_error On I/O, truncation, decompression or checksum errors;
/// std::invalid_argument on compression name.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::WriteTFRecords("records.bin", {"", "abc"});
/// const auto records=d::ReadTFRecords("records.bin"); // two records
/// @endcode
/// @see WriteTFRecords()
inline std::vector<std::string> ReadTFRecords(
    const std::filesystem::path& path,
    const std::string&           compression = "") {
  std::vector<std::string> records;
  const auto emit = [](void* context, datamunge_text record) noexcept {
    return base::guard([&] {
      static_cast<std::vector<std::string>*>(context)->push_back(detail::tf_copy_text(record));
    });
  };
  detail::tf_file_status(datamunge_nn_tfrecord_read(path.c_str(), base::text(compression), emit, &records), path);
  return records;
}

// ---- tf.Example ---------------------------------------------------------------

/// One tf.train.Feature: exactly one of the three lists is used.
/// @brief One typed tf.Example feature list.
///
/// Only the vector selected by kind is serialized; other vector fields are ignored.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto f=d::Feature::Floats({1,.5f});
/// @endcode
/// @see SerializeExample()
struct Feature {
  /// @brief Feature oneof tags from the published protobuf.
  enum class Kind {
    kBytes = 1, ///< List of arbitrary byte strings.
    kFloat = 2, ///< List of IEEE binary32 values.
    kInt64 = 3  ///< List of signed 64-bit integers.
  };
  Kind                      kind{Kind::kFloat}; ///< Active list kind, Float32 by default.
  std::vector<std::string>  bytes;              ///< Active byte strings when kind is kBytes.
  std::vector<float>        floats;             ///< Active values when kind is kFloat.
  std::vector<std::int64_t> ints;               ///< Active values when kind is kInt64.

                                                /// @brief Construct a byte-string feature list.
                                                /// @param v Owned values, moved into the feature.
                                                /// @return Typed feature value.
                                                ///
                                                /// @par Example
                                                /// @code
                                                /// namespace d = dm::nn::data;
                                                /// const auto f=d::Feature::Bytes({"id"});
                                                /// @endcode
                                                /// @see Feature
  static Feature Bytes(std::vector<std::string> v) {
    Feature f;
    f.kind  = Kind::kBytes;
    f.bytes = std::move(v);
    return f;
  }
  /// @brief Construct a Float32 feature list.
  /// @param v Owned values, moved into the feature.
  /// @return Typed feature value.
  ///
  /// @par Example
  /// @code
  /// namespace d = dm::nn::data;
  /// const auto f=d::Feature::Floats({1,.5f});
  /// @endcode
  /// @see Feature
  static Feature Floats(std::vector<float> v) {
    Feature f;
    f.kind   = Kind::kFloat;
    f.floats = std::move(v);
    return f;
  }
  /// @brief Construct a Int64 feature list.
  /// @param v Owned values, moved into the feature.
  /// @return Typed feature value.
  ///
  /// @par Example
  /// @code
  /// namespace d = dm::nn::data;
  /// const auto f=d::Feature::Int64s({7});
  /// @endcode
  /// @see Feature
  static Feature Int64s(std::vector<std::int64_t> v) {
    Feature f;
    f.kind = Kind::kInt64;
    f.ints = std::move(v);
    return f;
  }
};
/// @brief Name-sorted map of feature lists; keys are serialized deterministically.
using Example = std::map<std::string, Feature>;

/// @brief Minimal protobuf wire-format internals, not a general protobuf runtime.
namespace pb {

/// @brief Append one unsigned protobuf varint.
/// @param out Destination bytes.
/// @param v Value; signed int64 is encoded via unsigned conversion.
inline void Varint(std::string& out, std::uint64_t v) {
  std::uint8_t buffer[10];
  const auto size = datamunge_nn_protobuf_write_varint(buffer, v);
  out.append(reinterpret_cast<const char*>(buffer), size);
}
/// @brief Append a protobuf field/wire tag.
/// @param out Destination bytes.
/// @param field Positive field number (internal precondition).
/// @param wire Supported wire type.
inline void Tag(std::string& out, int field, int wire) {
  Varint(out, (std::uint64_t(field) << 3) | wire);
}
/// @brief Append a length-delimited protobuf field.
/// @param out Destination bytes.
/// @param field Positive field number.
/// @param payload Raw field bytes.
inline void Delimited(std::string& out, int field, const std::string& payload) {
  Tag(out, field, 2);
  Varint(out, payload.size());
  out += payload;
}

/// @brief Borrowed protobuf byte reader with checked field lengths.
struct Reader {
  const std::string& s;     ///< Borrowed bytes, outliving this reader.
  std::size_t        at{0}; ///< First unread byte position.

                            /// @brief Check whether the input cursor is at its end.
                            /// @return True when no unread bytes remain.
  bool done() const { return at >= s.size(); }
  /// @brief Consume one bounded unsigned varint.
  /// @return Decoded value.
  /// @throws std::invalid_argument On truncation or an overlong varint.
  std::uint64_t varint() {
    std::uint64_t value = 0;
    base::check(datamunge_nn_protobuf_read_varint(base::text(s), &at, &value));
    return value;
  }
  /// @brief Consume a length-delimited field.
  /// @return Owned field contents.
  /// @throws std::invalid_argument On bad length or truncation.
  std::string bytes() {
    datamunge_text text{};
    base::check(datamunge_nn_protobuf_read_bytes(base::text(s), &at, &text));
    return detail::tf_copy_text(text);
  }
  /// @brief Skip one unknown supported field.
  /// @param wire Wire type 0, 1, 2 or 5.
  /// @throws std::invalid_argument On unsupported wire type or truncated data.
  void skip(int wire) {
    base::check(datamunge_nn_protobuf_skip(base::text(s), &at, wire));
  }
};

} // namespace pb

namespace detail {

/// @brief Copy an active native list into the public C++ value.
inline Feature copy_feature(const datamunge_nn_FeatureView& input) {
  Feature output;
  output.kind = static_cast<Feature::Kind>(input.kind);
  if (!input.count) return output;
  switch (output.kind) {
    case Feature::Kind::kBytes: {
      const auto* values = static_cast<const datamunge_text*>(input.values);
      output.bytes.reserve(input.count);
      for (size_t i = 0; i < input.count; ++i) output.bytes.push_back(tf_copy_text(values[i]));
      break;
    }
    case Feature::Kind::kFloat: {
      const auto* values = static_cast<const float*>(input.values);
      output.floats.assign(values, values + input.count);
      break;
    }
    case Feature::Kind::kInt64: {
      const auto* values = static_cast<const std::int64_t*>(input.values);
      output.ints.assign(values, values + input.count);
      break;
    }
  }
  return output;
}

} // namespace detail

/// @brief Encode name-sorted typed lists as a tf.Example protobuf.
/// @param example Feature map; only the vector selected by each kind is used.
/// @return Owned protobuf bytes; arbitrary byte-string feature contents are retained.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto s=d::SerializeExample({{"label",d::Feature::Int64s({7})}});
/// @endcode
///
/// @par References
/// - Protocol Buffers encoding, https://protobuf.dev/programming-guides/encoding/
/// @see ParseExample()
inline std::string SerializeExample(const Example& example) {
  size_t byte_count = 0;
  for (const auto& [key, feature] : example)
    if (feature.kind == Feature::Kind::kBytes) byte_count += feature.bytes.size();
  std::vector<datamunge_text> strings;
  strings.reserve(byte_count);
  std::vector<datamunge_nn_ExampleEntry> entries;
  entries.reserve(example.size());
  for (const auto& [key, feature] : example) {
    datamunge_nn_FeatureView view{static_cast<int>(feature.kind), feature.ints.size(), feature.ints.data()};
    if (feature.kind == Feature::Kind::kBytes) {
      const auto at = strings.size();
      for (const auto& value : feature.bytes) strings.push_back(base::text(value));
      view.count = feature.bytes.size();
      view.values = view.count ? strings.data() + at : nullptr;
    } else if (feature.kind == Feature::Kind::kFloat) {
      view.count = feature.floats.size();
      view.values = feature.floats.data();
    }
    entries.push_back({base::text(key), view});
  }
  std::string result;
  const auto buffer = [](void* context, size_t size, std::uint8_t** out) noexcept {
    return base::guard([&] {
      auto& str = *static_cast<std::string*>(context);
      str.resize(size);
      *out = reinterpret_cast<std::uint8_t*>(str.data());
    });
  };
  base::check(datamunge_nn_serialize_example(entries.data(), entries.size(), buffer, &result));
  return result;
}

/// @brief Decode one Feature protobuf, accepting packed or unpacked numeric fields.
/// @param s Complete Feature payload bytes.
/// @return Typed feature list.
/// @throws std::invalid_argument On unsupported/malformed wire data.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto e=d::ParseExample(d::SerializeExample({{"x",d::Feature::Floats({1})}}));
/// @endcode
/// @see ParseExample()
inline Feature ParseFeature(const std::string& s) {
  Feature result;
  const auto emit = [](void* context, datamunge_text, const datamunge_nn_FeatureView* feature) noexcept {
    return base::guard([&] { *static_cast<Feature*>(context) = detail::copy_feature(*feature); });
  };
  base::check(datamunge_nn_parse_feature(base::text(s), emit, &result));
  return result;
}

/// Parses a serialized tf.Example; throws std::invalid_argument when malformed.
/// @brief Decode a tf.Example map and skip supported unknown fields.
/// @param serialized Complete Example bytes; empty bytes form an empty Example.
/// @return Owned name-to-feature map.
/// @throws std::invalid_argument On malformed protobuf.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto e=d::ParseExample(d::SerializeExample({{"x",d::Feature::Floats({1})}}));
/// @endcode
/// @see SerializeExample()
inline Example ParseExample(const std::string& serialized) {
  Example example;
  const auto emit = [](void* context, datamunge_text key, const datamunge_nn_FeatureView* feature) noexcept {
    return base::guard([&] {
      auto& result = *static_cast<Example*>(context);
      result.emplace_hint(result.end(), detail::tf_copy_text(key), detail::copy_feature(*feature));
    });
  };
  base::check(datamunge_nn_parse_example(base::text(serialized), emit, &example));
  return example;
}

/// A fixed-length (dense) feature for ParseSingleExample: `size` values of
/// `kind`, or `default_value` when the key is absent (none = required).
/// @brief Required or defaulted fixed-length feature schema entry.
///
/// A default must have the declared kind and length; defaults are used verbatim
/// for absent keys. Present values are checked for exact kind and count.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::DenseSpec s{"x",d::Feature::Kind::kFloat,2,std::nullopt};
/// @endcode
/// @see ParseSingleExample()
struct DenseSpec {
  std::string            key;           ///< Exact Example map key.
  Feature::Kind          kind;          ///< Expected active list type.
  std::int64_t           size;          ///< Exact expected present-value count.
  std::optional<Feature> default_value; ///< Absent-key replacement; none means required.
};

/// TF ParseSingleExample for dense features: one Feature per spec, in spec
/// order. A missing required key, a type mismatch or a wrong value count
/// throws std::invalid_argument.
/// @brief Decode dense feature values in schema order.
/// @param serialized Complete tf.Example protobuf.
/// @param specs Ordered feature requirements; defaults must match their declared kind and size.
/// @return One owned feature per spec, including defaults for absent optional keys.
/// @throws std::invalid_argument On malformed protobuf, missing required keys or wrong present
/// type/count.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto s=d::SerializeExample({{"x",d::Feature::Floats({1,2})}});
/// const auto x=d::ParseSingleExample(s,{{"x",d::Feature::Kind::kFloat,2,std::nullopt}});
/// @endcode
/// @see DenseSpec
inline std::vector<Feature> ParseSingleExample(
    const std::string&            serialized,
    const std::vector<DenseSpec>& specs) {
  std::vector<datamunge_nn_DenseSpec> requirements;
  requirements.reserve(specs.size());
  for (const auto& spec : specs)
    requirements.push_back({base::text(spec.key), static_cast<int>(spec.kind), spec.size, spec.default_value.has_value()});
  struct Output {
    std::vector<Feature> features;
    const std::vector<DenseSpec>& specs;
  } result{{}, specs};
  result.features.reserve(specs.size());
  const auto emit = [](void* context, datamunge_text, const datamunge_nn_FeatureView* feature) noexcept {
    return base::guard([&] {
      auto& out = *static_cast<Output*>(context);
      if (feature) out.features.push_back(detail::copy_feature(*feature));
      else out.features.push_back(*out.specs[out.features.size()].default_value);
    });
  };
  base::check(datamunge_nn_parse_single_example(
      base::text(serialized), requirements.data(), requirements.size(), emit, &result));
  return std::move(result.features);
}

} // namespace datamunge::nn::data
