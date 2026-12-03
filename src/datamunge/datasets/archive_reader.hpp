#pragma once
/// @file archive_reader.hpp
/// @brief Private streaming reader for ZIP, tar and gzip-compressed tar archives.
///
/// Replaces libarchive for the dataset adapters. Supported containers:
/// - ZIP: stored and DEFLATE members, ZIP64, CRC-32 verified (central directory driven, so
///   data descriptors need no special handling). Encrypted members and other compression
///   methods are reported as unsupported when their data is read.
/// - tar: POSIX ustar (with prefix), GNU long names, pax extended headers (path, size),
///   base-256 sizes; header checksums are verified.
/// - gzip (single or concatenated members, CRC-32 and size verified) wrapping a tar archive.
///
/// Memory use is bounded (a 64 KiB read buffer and a 96 KiB inflate window) regardless of
/// archive or member size. Member names are returned exactly as stored, except that ZIP
/// backslash separators are normalized to '/'; callers validate paths themselves.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace datamunge::datasets::detail {

/// @brief Kind of archive member.
enum class ArchiveEntryType { Regular, Directory, Symlink, Hardlink, Other };

/// @brief Metadata of the current archive member.
struct ArchiveEntry {
  std::string      name;                            ///< Stored member path.
  ArchiveEntryType type{ArchiveEntryType::Regular}; ///< Member kind.
  std::uint64_t    size{0};                         ///< Uncompressed data size in bytes.
};

/// @brief Sequential reader over the members of one archive file.
///
/// Call next() to advance to each member (unread data of the previous member is skipped),
/// then read() to stream the current member's bytes until it returns 0.
class ArchiveReader {
public:
  /// @brief Open @p path and detect its format from its contents.
  /// @throws std::runtime_error If the file cannot be opened or is not a supported archive.
  explicit ArchiveReader(const std::string& path);
  ~ArchiveReader();
  ArchiveReader(const ArchiveReader&)            = delete;
  ArchiveReader& operator=(const ArchiveReader&) = delete;

  /// @brief Advance to the next member.
  /// @param entry Receives the member's metadata.
  /// @return false at the end of the archive.
  /// @throws std::runtime_error For corrupt or truncated archives.
  bool next(ArchiveEntry& entry);

  /// @brief Read up to @p size bytes of the current member's data.
  /// @return Bytes read; 0 once the member is complete (its checksum has then been verified).
  /// @throws std::runtime_error For corrupt, truncated, encrypted or unsupported member data.
  std::size_t read(char* buffer, std::size_t size);

  /// @brief Detected container, e.g. "zip", "tar" or "tar.gz".
  const char* format() const;

  struct Impl;

private:
  std::unique_ptr<Impl> impl_;
  std::string           path_;
};

} // namespace datamunge::datasets::detail
