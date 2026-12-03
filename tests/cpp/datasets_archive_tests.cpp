/// @file datasets_archive_tests.cpp
/// @brief In-house hashing and ZIP/tar/tar.gz extraction, available without the optional data assets.
#include <gtest/gtest.h>

#include <datamunge/algorithms/md5.hpp>
#include <datamunge/algorithms/sha256.hpp>
#include <datamunge/datasets/assets.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "../../src/datamunge/cad/detail/deflate.hpp"

namespace {
namespace fs = std::filesystem;
namespace d  = datamunge::datasets;
namespace z  = datamunge::cad::detail::deflate;

/// zlib -9 raw DEFLATE (one dynamic-Huffman block) of kDynamicText().
constexpr std::array<unsigned char, 175> kDynamicDeflate{
    0xed, 0x95, 0x4b, 0x0e, 0xc2, 0x30, 0x0c, 0x44, 0xf7, 0x9c, 0xc2, 0x47, 0xb0, 0xc3, 0x1f, 0x4e, 0x13, 0x5a,
    0xd3, 0x06, 0xd2, 0x06, 0xd2, 0xa4, 0x7c, 0x4e, 0x8f, 0x04, 0x17, 0x60, 0x31, 0x4b, 0xaf, 0x2d, 0x8d, 0x3c,
    0xd2, 0xd3, 0xbc, 0x18, 0x46, 0x25, 0x66, 0x3e, 0x50, 0xe9, 0x95, 0xee, 0x35, 0x34, 0x57, 0x3a, 0xe5, 0xf4,
    0x18, 0xe9, 0x9c, 0x9e, 0x74, 0xa9, 0xc3, 0x6d, 0xa2, 0x34, 0x6b, 0xfe, 0x9e, 0xa3, 0x7f, 0xbf, 0xa8, 0x4d,
    0xdd, 0x91, 0x5a, 0x5f, 0xfc, 0x50, 0xc7, 0x4e, 0xc9, 0xe7, 0xa6, 0x0f, 0xb3, 0x52, 0xd1, 0xa9, 0x2c, 0xe2,
    0x2f, 0x6d, 0x8b, 0x4c, 0x93, 0x15, 0x32, 0xcd, 0x09, 0xb4, 0xe9, 0x1a, 0xda, 0xd4, 0x41, 0xd3, 0xf6, 0xd0,
    0xa6, 0x4b, 0xe8, 0x6f, 0x50, 0xde, 0x04, 0xca, 0x1b, 0x63, 0x09, 0xd9, 0x41, 0x9b, 0x42, 0x79, 0x73, 0x50,
    0xde, 0x78, 0x03, 0x6d, 0x0a, 0xe5, 0xcd, 0x61, 0xf7, 0x0d, 0xba, 0x48, 0x02, 0xe5, 0x4d, 0xa0, 0xbc, 0x31,
    0x96, 0x10, 0xe8, 0x22, 0x09, 0x94, 0x37, 0x33, 0xa0, 0x19, 0xd0, 0x0c, 0x68, 0x06, 0x34, 0x03, 0x9a, 0x01,
    0xcd, 0x80, 0x66, 0x40, 0x33, 0xa0, 0x19, 0xd0, 0x0c, 0xf8, 0x7f, 0xda, 0x07};

std::string kDynamicText() {
  std::string text;
  char        line[128];
  for (int i = 0; i < 60; ++i) {
    std::snprintf(line, sizeof line, "line %03d: the quick brown fox jumps over the lazy dog; datamunge archive test\n",
                  i * 7 % 23);
    text += line;
  }
  return text;
}

std::uint32_t crc(const std::string& s) {
  return z::Crc32(0, reinterpret_cast<const unsigned char*>(s.data()), s.size());
}

void le(std::string& out, std::uint64_t v, int bytes) {
  for (int i = 0; i < bytes; ++i) out += char((v >> (8 * i)) & 255);
}

/// @brief One-member ZIP with explicit method and (compressed) payload.
std::string zip(const std::string& name, std::uint16_t method, const std::string& payload, const std::string& data) {
  std::string out;
  const auto  header = [&](std::uint32_t sig, bool central) {
    le(out, sig, 4);
    if (central) le(out, 20, 2);
    le(out, 20, 2);
    le(out, 0, 2);
    le(out, method, 2);
    le(out, 0, 4);
    le(out, crc(data), 4);
    le(out, payload.size(), 4);
    le(out, data.size(), 4);
    le(out, name.size(), 2);
    le(out, 0, 2);
  };
  header(0x04034b50, false);
  out += name + payload;
  const auto cd = out.size();
  header(0x02014b50, true);
  le(out, 0, 2);   // comment
  le(out, 0, 2);   // disk
  le(out, 0, 2);   // internal attributes
  le(out, 0, 4);   // external attributes
  le(out, 0, 4);   // local header offset
  out += name;
  const auto cd_size = out.size() - cd;
  le(out, 0x06054b50, 4);
  le(out, 0, 4);
  le(out, 1, 2);
  le(out, 1, 2);
  le(out, cd_size, 4);
  le(out, cd, 4);
  le(out, 0, 2);
  return out;
}

/// @brief One 512-byte ustar header block.
std::string tar_header(const std::string& name, char type, std::size_t size) {
  std::string h(512, '\0');
  h.replace(0, std::min<std::size_t>(name.size(), 100), name.substr(0, 100));
  std::snprintf(&h[100], 8, "%07o", 0644);
  std::snprintf(&h[108], 8, "%07o", 0);
  std::snprintf(&h[116], 8, "%07o", 0);
  std::snprintf(&h[124], 12, "%011llo", static_cast<unsigned long long>(size & 077777777777ULL));
  std::snprintf(&h[136], 12, "%011o", 0);
  h[156] = type;
  std::memcpy(&h[257], "ustar\0" "00", 8);
  std::fill(h.begin() + 148, h.begin() + 156, ' ');
  unsigned sum = 0;
  for (unsigned char c : h) sum += c;
  std::snprintf(&h[148], 8, "%06o", sum);
  return h;
}

std::string tar_member(const std::string& name, char type, const std::string& data) {
  std::string out = tar_header(name, type, data.size()) + data;
  out.append((512 - data.size() % 512) % 512, '\0');
  return out;
}

/// @brief One pax record "<len> key=value\n", whose length counts its own digits.
std::string pax_record(const std::string& key, const std::string& value) {
  const std::size_t body = 1 + key.size() + 1 + value.size() + 1;
  std::size_t       len  = body + 1;
  while (std::to_string(len).size() + body != len) len = std::to_string(len).size() + body;
  return std::to_string(len) + " " + key + "=" + value + "\n";
}

std::string gzip(const std::string& data) {
  std::string out("\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\x03", 10);
  out += z::DeflateRaw(reinterpret_cast<const unsigned char*>(data.data()), data.size());
  le(out, crc(data), 4);
  le(out, data.size(), 4);
  return out;
}

struct Archives : testing::Test {
  fs::path root;
  void     SetUp() override {
    root = fs::temp_directory_path() /
           ("dm-archive-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root);
  }
  void TearDown() override {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
  std::string put(const std::string& name, const std::string& bytes) {
    std::ofstream(root / name, std::ios::binary) << bytes;
    return (root / name).string();
  }
  std::string read(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), {}};
  }
};

TEST(Md5Stream, MatchesWholeMessageAcrossPaddingAndBufferBoundaries) {
  std::string message;
  for (std::size_t n : {0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 128, 65535, 65536, 65537, 131133}) {
    message.resize(n);
    for (std::size_t i = 0; i < n; ++i) message[i] = char((i * 131 + 7) & 255);
    std::istringstream in(message);
    EXPECT_EQ(datamunge::algorithms::md5_stream_hex(in, n), datamunge::algorithms::md5_hex(message)) << n;
  }
  std::istringstream shorter("ab");
  EXPECT_THROW(datamunge::algorithms::md5_stream_hex(shorter, 3), std::runtime_error);
}

TEST_F(Archives, FileDigestUsesBuiltInHashes) {
  const auto path = put("abc.txt", "abc");
  EXPECT_EQ(d::file_digest(path), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(d::file_digest(path, "md5"), "900150983cd24fb0d6963f7d28e17f72");
  EXPECT_EQ(d::file_digest(put("empty", ""), "md5"), "d41d8cd98f00b204e9800998ecf8427e");
  EXPECT_THROW(d::file_digest(path, "sha1"), std::invalid_argument);
  EXPECT_THROW(d::file_digest((root / "missing").string()), std::runtime_error);
}

TEST_F(Archives, ExtractsDeflatedZipMembersWithFixedAndDynamicHuffman) {
  const std::string text = kDynamicText();
  const std::string dynamic(kDynamicDeflate.begin(), kDynamicDeflate.end());
  d::extract_archive(put("dynamic.zip", zip("a/dynamic.txt", 8, dynamic, text)), (root / "out").string());
  EXPECT_EQ(read(root / "out/a/dynamic.txt"), text);
  const std::string fixed = z::DeflateRaw(reinterpret_cast<const unsigned char*>(text.data()), text.size());
  d::extract_archive(put("fixed.zip", zip("fixed.txt", 8, fixed, text)), (root / "out").string());
  EXPECT_EQ(read(root / "out/fixed.txt"), text);
  auto damaged = dynamic;
  damaged[40] ^= 0x10;
  EXPECT_THROW(d::extract_archive(put("damaged.zip", zip("x.txt", 8, damaged, text)), (root / "bad").string()),
               std::runtime_error);
  EXPECT_FALSE(fs::exists(root / "bad/x.txt"));
  EXPECT_THROW(d::extract_archive(put("method.zip", zip("x.txt", 12, text, text)), (root / "bad").string()),
               std::runtime_error);  // bzip2-compressed ZIP member
}

TEST_F(Archives, ExtractsTarAndGzipTarWithLongNamesAndVerifiesChecksums) {
  const std::string long_name = "deep/" + std::string(150, 'n') + ".txt";
  std::string       tar = tar_member("pkg/", '5', "") + tar_member("pkg/data.bin", '0', std::string(1000, 'x'));
  tar += tar_member("PaxHeader", 'x', pax_record("path", long_name));
  tar += tar_member("ignored-short-name", '0', "pax");
  tar += std::string(1024, '\0');

  d::extract_archive(put("plain.tar", tar), (root / "plain").string());
  EXPECT_EQ(read(root / "plain/pkg/data.bin"), std::string(1000, 'x'));
  EXPECT_EQ(read(root / "plain" / long_name), "pax");

  const auto gz = gzip(tar);
  d::extract_archive(put("packed.tar.gz", gz), (root / "gz").string(), {"pkg/data.bin"});
  EXPECT_EQ(read(root / "gz/pkg/data.bin"), std::string(1000, 'x'));
  EXPECT_FALSE(fs::exists(root / "gz" / long_name));

  auto bad_crc = gz;
  bad_crc[bad_crc.size() - 8] ^= 1;
  EXPECT_THROW(d::extract_archive(put("crc.tar.gz", bad_crc), (root / "crc").string(), {"pkg/data.bin"}),
               std::runtime_error);

  const std::string linked = tar_member("link", '2', "") + std::string(1024, '\0');
  EXPECT_THROW(d::extract_archive(put("link.tar", linked), (root / "link").string()), std::invalid_argument);
}

TEST_F(Archives, RejectsUnsupportedFormatsByName) {
  try {
    d::extract_archive(put("data.tar.bz2", "BZh91AY&SY..."), (root / "out").string());
    FAIL() << "bzip2 accepted";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("bzip2"), std::string::npos) << e.what();
  }
  EXPECT_THROW(d::extract_archive(put("text.txt", std::string(600, 'a')), (root / "out").string()),
               std::runtime_error);
}

} // namespace
