/// @file archive_reader.cpp
/// @brief C++ file and exception adapter for the native archive reader.

#include "archive_reader.hpp"
#include "archive_reader_impl.h"

#include <datamunge/base/bridge.hpp>

#include <fstream>
#include <stdexcept>

namespace datamunge::datasets::detail {

/// @brief Seekable file ownership and native decoder for a C++ archive reader.
struct ArchiveReader::Impl {
  std::ifstream file; ///< Borrowed by the native reader through its exact-read callback.
  base::Handle<datamunge_datasets_ArchiveReader, datamunge_datasets_ArchiveReader_free> reader; ///< Owned native state.
};

/// @brief The C++ kind enumeration keeps the original ordering.
static_assert(static_cast<int>(ArchiveEntryType::Regular) == DATAMUNGE_DATASETS_ARCHIVE_REGULAR &&
              static_cast<int>(ArchiveEntryType::Directory) == DATAMUNGE_DATASETS_ARCHIVE_DIRECTORY &&
              static_cast<int>(ArchiveEntryType::Symlink) == DATAMUNGE_DATASETS_ARCHIVE_SYMLINK &&
              static_cast<int>(ArchiveEntryType::Hardlink) == DATAMUNGE_DATASETS_ARCHIVE_HARDLINK &&
              static_cast<int>(ArchiveEntryType::Other) == DATAMUNGE_DATASETS_ARCHIVE_OTHER);

ArchiveReader::ArchiveReader(const std::string& path) : impl_(std::make_unique<Impl>()), path_(path) {
  impl_->file.open(path, std::ios::binary | std::ios::ate);
  const auto size = impl_->file.tellg();
  if (!impl_->file || size < 0) throw std::runtime_error("cannot open archive: " + path);
  const auto read = [](void* context, std::uint64_t at, unsigned char* out, std::size_t count) {
    return base::guard([&] {
      auto& file = *static_cast<std::ifstream*>(context);
      file.clear();
      file.seekg(static_cast<std::streamoff>(at));
      file.read(reinterpret_cast<char*>(out), static_cast<std::streamsize>(count));
      if (static_cast<std::size_t>(file.gcount()) != count) throw std::runtime_error("unexpected end of file");
    });
  };
  try {
    datamunge_datasets_ArchiveReader* reader = nullptr;
    base::check(datamunge_datasets_ArchiveReader_open(read, &impl_->file, static_cast<std::uint64_t>(size),
                                                       path.c_str(), &reader));
    impl_->reader.reset(reader);
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    if (what.find(path) != std::string::npos) throw;
    throw std::runtime_error("cannot open archive " + path + ": " + what);
  }
}

ArchiveReader::~ArchiveReader() = default;

bool ArchiveReader::next(ArchiveEntry& entry) {
  try {
    datamunge_datasets_ArchiveEntry native{};
    bool found = false;
    base::check(datamunge_datasets_ArchiveReader_next(impl_->reader.get(), &native, &found));
    if (found) {
      entry.name.assign(native.name.data, native.name.size);
      entry.type = static_cast<ArchiveEntryType>(native.kind);
      entry.size = native.size;
    }
    return found;
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("invalid archive " + path_ + ": " + e.what());
  }
}

std::size_t ArchiveReader::read(char* buffer, std::size_t size) {
  try {
    std::size_t got = 0;
    base::check(datamunge_datasets_ArchiveReader_read(
        impl_->reader.get(), reinterpret_cast<unsigned char*>(buffer), size, &got));
    return got;
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("archive decode/checksum failed in " + path_ + ": " + e.what());
  }
}

const char* ArchiveReader::format() const {
  return datamunge_datasets_ArchiveReader_format(impl_->reader.get());
}

} // namespace datamunge::datasets::detail
