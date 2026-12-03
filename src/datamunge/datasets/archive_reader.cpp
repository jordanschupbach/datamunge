/// @file archive_reader.cpp
/// @brief Streaming ZIP / tar / tar.gz reader with an in-house RFC 1951 inflater.
///
/// References: RFC 1951 (DEFLATE), RFC 1952 (gzip), PKWARE APPNOTE.TXT 6.3 (ZIP, ZIP64),
/// POSIX.1-2017 pax/ustar interchange format, GNU tar manual (long-name extensions).

#include "archive_reader.hpp"

#include "../cad/detail/deflate.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace datamunge::datasets::detail {
namespace {

using u8 = unsigned char;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

std::uint32_t crc32(std::uint32_t crc, const u8* data, std::size_t size) {
  return cad::detail::deflate::Crc32(crc, data, size);
}

// ---- buffered byte range of a file ------------------------------------------------------------

/// @brief Buffered sequential reads of the byte range [offset, offset + length) of a file.
///        A small push-back stack lets the inflater return look-ahead bytes it did not use.
class Input {
public:
  Input(std::ifstream& file, std::uint64_t offset, std::uint64_t length)
      : file_(file), next_(offset), left_(length) {}

  /// @return The next byte, or -1 at the end of the range.
  int byte() {
    if (!pushback_.empty()) {
      const int c = pushback_.back();
      pushback_.pop_back();
      return c;
    }
    if (pos_ == len_ && !refill()) return -1;
    return buf_[pos_++];
  }

  /// @return Bytes copied; fewer than @p n only at the end of the range.
  std::size_t read(u8* out, std::size_t n) {
    std::size_t got = 0;
    while (got < n && !pushback_.empty()) {
      out[got++] = static_cast<u8>(pushback_.back());
      pushback_.pop_back();
    }
    while (got < n) {
      if (pos_ == len_ && !refill()) break;
      const std::size_t take = std::min(n - got, len_ - pos_);
      std::memcpy(out + got, buf_.data() + pos_, take);
      pos_ += take;
      got += take;
    }
    return got;
  }

  /// @brief Push a byte back; bytes come back out in reverse order of unget().
  void unget(int c) { pushback_.push_back(c); }

private:
  bool refill() {
    if (left_ == 0) return false;
    const auto want = static_cast<std::size_t>(std::min<std::uint64_t>(buf_.size(), left_));
    file_.clear();
    file_.seekg(static_cast<std::streamoff>(next_));
    file_.read(reinterpret_cast<char*>(buf_.data()), static_cast<std::streamsize>(want));
    if (static_cast<std::size_t>(file_.gcount()) != want) fail("unexpected end of file");
    next_ += want;
    left_ -= want;
    pos_ = 0;
    len_ = want;
    return true;
  }

  std::ifstream&            file_;
  std::uint64_t             next_;
  std::uint64_t             left_;
  std::array<u8, 1u << 16> buf_{};
  std::size_t               pos_ = 0;
  std::size_t               len_ = 0;
  std::vector<int>          pushback_;
};

// ---- RFC 1951 inflate ---------------------------------------------------------------------------

/// @brief Canonical Huffman decoding tables: a 9-bit direct lookup plus the counts/symbols
///        needed for the bit-serial path of longer codes.
struct Huffman {
  static constexpr int kFast = 9;
  std::array<std::uint16_t, 16>          count{};
  std::array<std::uint16_t, 320>         symbol{};
  std::array<std::int16_t, 1u << kFast> fast{};

  void build(const u8* lengths, int n) {
    count.fill(0);
    for (int i = 0; i < n; ++i) ++count[lengths[i]];
    count[0] = 0;
    int left = 1;
    for (int len = 1; len < 16; ++len) {
      left = (left << 1) - count[len];
      if (left < 0) fail("invalid DEFLATE Huffman code (oversubscribed)");
    }
    std::array<std::uint16_t, 16> offset{};
    for (int len = 1; len < 15; ++len) offset[len + 1] = static_cast<std::uint16_t>(offset[len] + count[len]);
    for (int s = 0; s < n; ++s)
      if (lengths[s]) symbol[offset[lengths[s]]++] = static_cast<std::uint16_t>(s);
    fast.fill(-1);
    unsigned code  = 0;
    unsigned index = 0;
    for (int len = 1; len <= kFast; ++len) {
      for (unsigned k = 0; k < count[len]; ++k) {
        unsigned reversed = 0;
        for (int b = 0; b < len; ++b) reversed |= (((code + k) >> b) & 1u) << (len - 1 - b);
        const auto entry = static_cast<std::int16_t>((len << 9) | symbol[index + k]);
        for (unsigned r = reversed; r < (1u << kFast); r += 1u << len) fast[r] = entry;
      }
      index += count[len];
      code = (code + count[len]) << 1;
    }
  }
};

constexpr std::array<std::uint16_t, 29> kLenBase{3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                                 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr std::array<std::uint8_t, 29>  kLenExtra{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                                  2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr std::array<std::uint16_t, 30> kDistBase{1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                                  33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                                  1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr std::array<std::uint8_t, 30>  kDistExtra{0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                                   6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

const Huffman& fixed_literals() {
  static const Huffman table = [] {
    std::array<u8, 288> lengths{};
    std::fill(lengths.begin(), lengths.begin() + 144, 8);
    std::fill(lengths.begin() + 144, lengths.begin() + 256, 9);
    std::fill(lengths.begin() + 256, lengths.begin() + 280, 7);
    std::fill(lengths.begin() + 280, lengths.end(), 8);
    Huffman h;
    h.build(lengths.data(), 288);
    return h;
  }();
  return table;
}

const Huffman& fixed_distances() {
  static const Huffman table = [] {
    std::array<u8, 30> lengths{};
    lengths.fill(5);
    Huffman h;
    h.build(lengths.data(), 30);
    return h;
  }();
  return table;
}

/// @brief Pull-based raw DEFLATE decoder over an Input. Bytes read past the end of the
///        stream are pushed back, so a gzip trailer or the next member follows intact.
class Inflater {
public:
  explicit Inflater(Input& in) : in_(in), win_(3 * kWindow) {}

  /// @return Bytes produced; fewer than @p n (possibly 0) only at the end of the stream.
  std::size_t read(u8* out, std::size_t n) {
    std::size_t got = 0;
    while (got < n) {
      if (rpos_ == wpos_) {
        if (done_) break;
        fill();
        continue;
      }
      const std::size_t take = std::min(n - got, wpos_ - rpos_);
      std::memcpy(out + got, win_.data() + rpos_, take);
      rpos_ += take;
      got += take;
    }
    return got;
  }

private:
  static constexpr std::size_t kWindow = 32768;
  enum class State { Header, Stored, Codes };

  void need(int n) {
    while (bitcnt_ < n) {
      const int c = in_.byte();
      if (c < 0) fail("truncated DEFLATE stream");
      bitbuf_ |= static_cast<std::uint64_t>(c) << bitcnt_;
      bitcnt_ += 8;
    }
  }

  unsigned bits(int n) {
    need(n);
    const auto v = static_cast<unsigned>(bitbuf_ & ((std::uint64_t{1} << n) - 1));
    bitbuf_ >>= n;
    bitcnt_ -= n;
    return v;
  }

  int decode(const Huffman& h) {
    while (bitcnt_ < Huffman::kFast) {  // opportunistic look-ahead; may stop at end of input
      const int c = in_.byte();
      if (c < 0) break;
      bitbuf_ |= static_cast<std::uint64_t>(c) << bitcnt_;
      bitcnt_ += 8;
    }
    if (bitcnt_ >= Huffman::kFast) {
      const int e = h.fast[bitbuf_ & ((1u << Huffman::kFast) - 1)];
      if (e >= 0) {
        const int len = e >> 9;
        bitbuf_ >>= len;
        bitcnt_ -= len;
        return e & 511;
      }
    }
    int code = 0, first = 0, index = 0;
    for (int len = 1; len < 16; ++len) {
      code |= static_cast<int>(bits(1));
      const int cnt = h.count[len];
      if (code - cnt < first) return h.symbol[index + (code - first)];
      index += cnt;
      first = (first + cnt) << 1;
      code <<= 1;
    }
    fail("invalid DEFLATE Huffman code");
  }

  void dynamic() {
    const int nlen  = static_cast<int>(bits(5)) + 257;
    const int ndist = static_cast<int>(bits(5)) + 1;
    const int ncode = static_cast<int>(bits(4)) + 4;
    if (nlen > 286 || ndist > 30) fail("invalid DEFLATE block header");
    static constexpr std::array<u8, 19> order{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    std::array<u8, 19> code_lengths{};
    for (int i = 0; i < ncode; ++i) code_lengths[order[i]] = static_cast<u8>(bits(3));
    Huffman lencode;
    lencode.build(code_lengths.data(), 19);
    std::array<u8, 320> lengths{};
    int                 index = 0;
    while (index < nlen + ndist) {
      const int sym = decode(lencode);
      if (sym < 16) {
        lengths[index++] = static_cast<u8>(sym);
        continue;
      }
      u8  value  = 0;
      int repeat = 0;
      if (sym == 16) {
        if (index == 0) fail("invalid DEFLATE length repeat");
        value  = lengths[index - 1];
        repeat = 3 + static_cast<int>(bits(2));
      } else if (sym == 17) {
        repeat = 3 + static_cast<int>(bits(3));
      } else {
        repeat = 11 + static_cast<int>(bits(7));
      }
      if (index + repeat > nlen + ndist) fail("invalid DEFLATE length repeat");
      while (repeat--) lengths[index++] = value;
    }
    if (lengths[256] == 0) fail("DEFLATE block has no end-of-block code");
    lit_dyn_.build(lengths.data(), nlen);
    dist_dyn_.build(lengths.data() + nlen, ndist);
    lit_  = &lit_dyn_;
    dist_ = &dist_dyn_;
  }

  void slide() {
    std::size_t start = std::min(rpos_, wpos_ >= kWindow ? wpos_ - kWindow : 0);
    if (start == 0) fail("DEFLATE window overflow");  // unreachable with a 3*32K buffer
    std::memmove(win_.data(), win_.data() + start, wpos_ - start);
    rpos_ -= start;
    wpos_ -= start;
  }

  void end_block() {
    if (!final_) {
      state_ = State::Header;
      return;
    }
    done_ = true;
    const int partial = bitcnt_ % 8;  // padding bits of the last byte
    bitbuf_ >>= partial;
    bitcnt_ -= partial;
    for (int i = bitcnt_ / 8 - 1; i >= 0; --i) in_.unget(static_cast<int>((bitbuf_ >> (8 * i)) & 0xff));
    bitbuf_ = 0;
    bitcnt_ = 0;
  }

  void fill() {
    while (!done_ && wpos_ - rpos_ < kWindow) {
      if (wpos_ + 258 > win_.size()) slide();
      switch (state_) {
        case State::Header: {
          final_          = bits(1) != 0;
          const auto type = bits(2);
          if (type == 0) {
            const int partial = bitcnt_ % 8;
            bitbuf_ >>= partial;
            bitcnt_ -= partial;
            const auto len  = bits(16);
            const auto nlen = bits(16);
            if (len != (~nlen & 0xffffu)) fail("invalid DEFLATE stored block length");
            stored_left_ = len;
            state_       = State::Stored;
          } else if (type == 1) {
            lit_   = &fixed_literals();
            dist_  = &fixed_distances();
            state_ = State::Codes;
          } else if (type == 2) {
            dynamic();
            state_ = State::Codes;
          } else {
            fail("invalid DEFLATE block type");
          }
          break;
        }
        case State::Stored: {
          if (stored_left_ == 0) {
            end_block();
            break;
          }
          std::size_t take = std::min<std::size_t>(stored_left_, win_.size() - wpos_);
          stored_left_ -= static_cast<unsigned>(take);
          while (take && bitcnt_ >= 8) {
            win_[wpos_++] = static_cast<u8>(bits(8));
            --take;
          }
          if (take) {
            if (in_.read(win_.data() + wpos_, take) != take) fail("truncated DEFLATE stream");
            wpos_ += take;
          }
          break;
        }
        case State::Codes: {
          int sym = decode(*lit_);
          if (sym < 256) {
            win_[wpos_++] = static_cast<u8>(sym);
          } else if (sym == 256) {
            end_block();
          } else {
            sym -= 257;
            if (sym >= 29) fail("invalid DEFLATE length code");
            const std::size_t len = kLenBase[sym] + bits(kLenExtra[sym]);
            const int         ds  = decode(*dist_);
            if (ds >= 30) fail("invalid DEFLATE distance code");
            const std::size_t dist = kDistBase[ds] + bits(kDistExtra[ds]);
            if (dist > wpos_) fail("invalid DEFLATE distance (too far back)");
            u8*       to   = win_.data() + wpos_;
            const u8* from = to - dist;
            for (std::size_t i = 0; i < len; ++i) to[i] = from[i];
            wpos_ += len;
          }
          break;
        }
      }
    }
  }

  Input&          in_;
  std::vector<u8> win_;
  std::size_t     rpos_ = 0;
  std::size_t     wpos_ = 0;
  std::uint64_t   bitbuf_ = 0;
  int             bitcnt_ = 0;
  bool            final_  = false;
  bool            done_   = false;
  State           state_  = State::Header;
  unsigned        stored_left_ = 0;
  const Huffman*  lit_  = nullptr;
  const Huffman*  dist_ = nullptr;
  Huffman         lit_dyn_;
  Huffman         dist_dyn_;
};

// ---- byte streams for tar -------------------------------------------------------------------------

class Stream {
public:
  virtual ~Stream()                                  = default;
  virtual std::size_t read(u8* out, std::size_t n)   = 0;
};

class RawStream final : public Stream {
public:
  explicit RawStream(Input& in) : in_(in) {}
  std::size_t read(u8* out, std::size_t n) override { return in_.read(out, n); }

private:
  Input& in_;
};

/// @brief RFC 1952 gzip decoding, including concatenated members.
class GzipStream final : public Stream {
public:
  explicit GzipStream(Input& in) : in_(in) { header(); }

  std::size_t read(u8* out, std::size_t n) override {
    std::size_t got = 0;
    while (got < n && !end_) {
      const std::size_t k = inflater_->read(out + got, n - got);
      crc_ = crc32(crc_, out + got, k);
      size_ += k;
      got += k;
      if (got < n) {  // the member's DEFLATE stream ended
        trailer();
        if (another())
          header();
        else
          end_ = true;
      }
    }
    return got;
  }

private:
  int must() {
    const int c = in_.byte();
    if (c < 0) fail("truncated gzip stream");
    return c;
  }

  void header() {
    if (must() != 0x1f || must() != 0x8b || must() != 8) fail("invalid gzip header");
    const int flags = must();
    if (flags & 0xe0) fail("invalid gzip header flags");
    for (int i = 0; i < 6; ++i) must();  // MTIME, XFL, OS
    if (flags & 4) {
      const int lo = must();
      const int hi = must();
      for (int i = 0, n = lo | (hi << 8); i < n; ++i) must();
    }
    if (flags & 8)
      while (must() != 0) {}
    if (flags & 16)
      while (must() != 0) {}
    if (flags & 2) {
      must();
      must();
    }
    inflater_ = std::make_unique<Inflater>(in_);
    crc_      = 0;
    size_     = 0;
  }

  void trailer() {
    std::uint32_t crc = 0, isize = 0;
    for (int i = 0; i < 4; ++i) crc |= static_cast<std::uint32_t>(must()) << (8 * i);
    for (int i = 0; i < 4; ++i) isize |= static_cast<std::uint32_t>(must()) << (8 * i);
    if (crc != crc_) fail("gzip CRC-32 mismatch");
    if (isize != static_cast<std::uint32_t>(size_)) fail("gzip size mismatch");
  }

  bool another() {
    const int a = in_.byte();
    if (a < 0) return false;
    const int b = in_.byte();
    if (a == 0x1f && b == 0x8b) {
      in_.unget(b);
      in_.unget(a);
      return true;
    }
    return false;  // trailing padding after the last member is ignored, as gzip(1) does
  }

  Input&                    in_;
  std::unique_ptr<Inflater> inflater_;
  std::uint32_t             crc_  = 0;
  std::uint64_t             size_ = 0;
  bool                      end_  = false;
};

std::uint16_t get16(const u8* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
std::uint32_t get32(const u8* p) {
  return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
std::uint64_t get64(const u8* p) { return std::uint64_t(get32(p)) | (std::uint64_t(get32(p + 4)) << 32); }

bool tar_checksum_ok(const u8* h);

} // namespace

// ---- format implementations ------------------------------------------------------------------------

struct ArchiveReader::Impl {
  std::ifstream file;
  std::uint64_t size = 0;
  virtual ~Impl()                                       = default;
  virtual bool        next(ArchiveEntry& entry)         = 0;
  virtual std::size_t read(char* buffer, std::size_t n) = 0;
  virtual const char* format() const                    = 0;
};

namespace {

std::uint64_t tar_number(const u8* p, std::size_t n) {
  if (p[0] & 0x80) {  // GNU base-256
    std::uint64_t v = p[0] & 0x7f;
    for (std::size_t i = 1; i < n; ++i) {
      if (v >> 56) fail("tar size field out of range");
      v = (v << 8) | p[i];
    }
    return v;
  }
  std::size_t i = 0;
  while (i < n && (p[i] == ' ' || p[i] == 0)) ++i;
  std::uint64_t v = 0;
  for (; i < n && p[i] >= '0' && p[i] <= '7'; ++i) {
    if (v >> 60) fail("tar numeric field out of range");
    v = v * 8 + (p[i] - '0');
  }
  for (; i < n; ++i)
    if (p[i] != ' ' && p[i] != 0) fail("invalid tar numeric field");
  return v;
}

bool tar_checksum_ok(const u8* h) {
  std::uint64_t stored;
  try {
    stored = tar_number(h + 148, 8);
  } catch (const std::runtime_error&) {
    return false;
  }
  long long unsigned_sum = 0, signed_sum = 0;
  for (int i = 0; i < 512; ++i) {
    const u8 c = (i >= 148 && i < 156) ? u8(' ') : h[i];
    unsigned_sum += c;
    signed_sum += static_cast<signed char>(c);
  }
  return static_cast<long long>(stored) == unsigned_sum || static_cast<long long>(stored) == signed_sum;
}

std::string cstring(const u8* p, std::size_t n) {
  const auto* end = std::find(p, p + n, u8{0});
  return std::string(reinterpret_cast<const char*>(p), static_cast<std::size_t>(end - p));
}

class TarReader final : public ArchiveReader::Impl {
public:
  explicit TarReader(bool gzip) : gzip_(gzip) {}

  void open() {
    input_ = std::make_unique<Input>(file, 0, size);
    if (gzip_)
      stream_ = std::make_unique<GzipStream>(*input_);
    else
      stream_ = std::make_unique<RawStream>(*input_);
  }

  const char* format() const override { return gzip_ ? "tar.gz" : "tar"; }

  bool next(ArchiveEntry& entry) override {
    discard(left_ + pad_);
    left_ = pad_ = 0;
    if (end_) return false;
    std::string long_name, pax_path;
    bool        pax_has_size = false;
    std::uint64_t pax_size   = 0;
    for (;;) {
      std::array<u8, 512> h;
      const std::size_t   got = stream_->read(h.data(), h.size());
      if (got == 0) {  // end of data without the end-of-archive blocks; accept it
        end_ = true;
        return false;
      }
      if (got != h.size()) fail("truncated tar header");
      if (std::all_of(h.begin(), h.end(), [](u8 c) { return c == 0; })) {
        end_ = true;  // end-of-archive marker; any padding after it is ignored, but it is
        drain();      // still decoded so that a gzip wrapper's CRC-32 and size are verified
        return false;
      }
      if (!tar_checksum_ok(h.data())) fail("tar header checksum mismatch");
      std::uint64_t member = tar_number(h.data() + 124, 12);
      const char    type   = static_cast<char>(h[156]);
      if (type == 'x' || type == 'g' || type == 'L' || type == 'K') {
        if (member > (64u << 20)) fail("oversized tar extended header");
        std::string data(static_cast<std::size_t>(member), '\0');
        exact(reinterpret_cast<u8*>(data.data()), data.size());
        discard(padding(member));
        if (type == 'x')
          pax(data, pax_path, pax_size, pax_has_size);
        else if (type == 'L')
          long_name = data.substr(0, data.find('\0'));
        continue;
      }
      std::string name = cstring(h.data(), 100);
      if (std::memcmp(h.data() + 257, "ustar\0", 6) == 0) {  // POSIX: prefix field is valid
        const std::string prefix = cstring(h.data() + 345, 155);
        if (!prefix.empty()) name = prefix + "/" + name;
      }
      if (!long_name.empty()) name = long_name;
      if (!pax_path.empty()) name = pax_path;
      if (pax_has_size) member = pax_size;
      entry.name = name;
      entry.size = member;
      switch (type) {
        case '0':
        case '\0':
        case '7':
          entry.type = (!name.empty() && name.back() == '/') ? ArchiveEntryType::Directory : ArchiveEntryType::Regular;
          break;
        case '5': entry.type = ArchiveEntryType::Directory; break;
        case '1': entry.type = ArchiveEntryType::Hardlink; break;
        case '2': entry.type = ArchiveEntryType::Symlink; break;
        default: entry.type = ArchiveEntryType::Other; break;
      }
      left_ = member;
      pad_  = padding(member);
      return true;
    }
  }

  std::size_t read(char* buffer, std::size_t n) override {
    const auto want = static_cast<std::size_t>(std::min<std::uint64_t>(n, left_));
    if (want == 0) return 0;
    exact(reinterpret_cast<u8*>(buffer), want);
    left_ -= want;
    return want;
  }

private:
  static std::uint64_t padding(std::uint64_t n) { return (512 - n % 512) % 512; }

  void exact(u8* out, std::size_t n) {
    if (stream_->read(out, n) != n) fail("truncated tar archive");
  }

  void drain() {
    std::array<u8, 1u << 15> scratch;
    while (stream_->read(scratch.data(), scratch.size()) == scratch.size()) {}
  }

  void discard(std::uint64_t n) {
    std::array<u8, 1u << 15> scratch;
    while (n > 0) {
      const auto take = static_cast<std::size_t>(std::min<std::uint64_t>(n, scratch.size()));
      exact(scratch.data(), take);
      n -= take;
    }
  }

  /// @brief Parse pax records "<len> <key>=<value>\n" for path and size.
  static void pax(const std::string& data, std::string& path, std::uint64_t& size, bool& has_size) {
    std::size_t at = 0;
    while (at < data.size()) {
      const auto space = data.find(' ', at);
      if (space == std::string::npos) fail("invalid pax header");
      std::size_t len = 0;
      for (std::size_t i = at; i < space; ++i) {
        if (data[i] < '0' || data[i] > '9' || len > data.size()) fail("invalid pax header");
        len = len * 10 + static_cast<std::size_t>(data[i] - '0');
      }
      if (len == 0 || at + len > data.size() || space + 1 >= at + len || data[at + len - 1] != '\n')
        fail("invalid pax header");
      const std::string record = data.substr(space + 1, at + len - 1 - (space + 1));
      const auto        eq     = record.find('=');
      if (eq == std::string::npos) fail("invalid pax header");
      const std::string key = record.substr(0, eq), value = record.substr(eq + 1);
      if (key == "path") {
        path = value;
      } else if (key == "size") {
        std::uint64_t v = 0;
        for (char c : value) {
          if (c < '0' || c > '9' || v > (UINT64_MAX - 9) / 10) fail("invalid pax size");
          v = v * 10 + static_cast<std::uint64_t>(c - '0');
        }
        size     = v;
        has_size = true;
      }
      at += len;
    }
  }

  bool                    gzip_;
  std::unique_ptr<Input>  input_;
  std::unique_ptr<Stream> stream_;
  std::uint64_t           left_ = 0;
  std::uint64_t           pad_  = 0;
  bool                    end_  = false;
};

class ZipReader final : public ArchiveReader::Impl {
public:
  const char* format() const override { return "zip"; }

  void open() {
    // End of central directory: 22 bytes plus a comment of at most 65535 bytes.
    const std::uint64_t tail_size = std::min<std::uint64_t>(size, 22 + 65535);
    const auto          tail      = bytes(size - tail_size, static_cast<std::size_t>(tail_size));
    std::size_t         eocd      = std::string::npos;
    for (std::size_t i = tail.size() >= 22 ? tail.size() - 22 + 1 : 0; i-- > 0;) {
      if (get32(&tail[i]) == 0x06054b50 && i + 22 + get16(&tail[i + 20]) <= tail.size()) {
        eocd = i;
        break;
      }
    }
    if (eocd == std::string::npos) fail("no ZIP end-of-central-directory record");
    const u8* e = &tail[eocd];
    if ((get16(e + 4) != 0 && get16(e + 4) != 0xffff) || (get16(e + 6) != 0 && get16(e + 6) != 0xffff))
      fail("multi-volume ZIP archives are not supported");
    std::uint64_t count  = get16(e + 10);
    std::uint64_t length = get32(e + 12);
    std::uint64_t offset = get32(e + 16);
    if (count == 0xffff || length == 0xffffffff || offset == 0xffffffff) {
      const std::uint64_t eocd_at = size - tail_size + eocd;
      if (eocd_at < 20) fail("missing ZIP64 end-of-central-directory locator");
      const auto locator = bytes(eocd_at - 20, 20);
      if (get32(locator.data()) != 0x07064b50) fail("missing ZIP64 end-of-central-directory locator");
      const auto record = bytes(get64(locator.data() + 8), 56);
      if (get32(record.data()) != 0x06064b50) fail("invalid ZIP64 end-of-central-directory record");
      count  = get64(record.data() + 32);
      length = get64(record.data() + 40);
      offset = get64(record.data() + 48);
    }
    if (offset > size || length > size - offset || length > (1ULL << 30)) fail("invalid ZIP central directory");
    const auto      cd = bytes(offset, static_cast<std::size_t>(length));
    std::size_t     at = 0;
    for (std::uint64_t i = 0; i < count; ++i) {
      if (at + 46 > cd.size() || get32(&cd[at]) != 0x02014b50) fail("invalid ZIP central directory entry");
      const u8* p = &cd[at];
      Item      item;
      const std::uint16_t made_by = get16(p + 4);
      item.flags                  = get16(p + 8);
      item.method                 = get16(p + 10);
      item.crc                    = get32(p + 16);
      item.csize                  = get32(p + 20);
      item.usize                  = get32(p + 24);
      const std::size_t nlen = get16(p + 28), xlen = get16(p + 30), clen = get16(p + 32);
      const std::uint32_t external = get32(p + 38);
      item.offset                  = get32(p + 42);
      if (at + 46 + nlen + xlen + clen > cd.size()) fail("invalid ZIP central directory entry");
      item.name.assign(reinterpret_cast<const char*>(p + 46), nlen);
      std::replace(item.name.begin(), item.name.end(), '\\', '/');
      for (std::size_t x = 0; x + 4 <= xlen;) {  // ZIP64 extended information
        const u8*         field = p + 46 + nlen + x;
        const std::size_t fsize = get16(field + 2);
        if (x + 4 + fsize > xlen) break;
        if (get16(field) == 0x0001) {
          std::size_t k     = 0;
          auto        take  = [&](std::uint64_t& v) {
            if (v != 0xffffffff) return;
            if (k + 8 > fsize) fail("invalid ZIP64 extra field");
            v = get64(field + 4 + k);
            k += 8;
          };
          take(item.usize);
          take(item.csize);
          take(item.offset);
        }
        x += 4 + fsize;
      }
      const unsigned host = made_by >> 8;
      const unsigned mode = (external >> 16) & 0170000;
      if (host == 3 && mode == 0120000)
        item.type = ArchiveEntryType::Symlink;
      else if ((host == 3 && mode == 0040000) || (!item.name.empty() && item.name.back() == '/') ||
               (host != 3 && (external & 0x10)))
        item.type = ArchiveEntryType::Directory;
      else if (host == 3 && mode != 0 && mode != 0100000)
        item.type = ArchiveEntryType::Other;
      else
        item.type = ArchiveEntryType::Regular;
      items_.push_back(std::move(item));
      at += 46 + nlen + xlen + clen;
    }
  }

  bool next(ArchiveEntry& entry) override {
    inflater_.reset();
    input_.reset();
    if (index_ >= items_.size()) return false;
    current_ = &items_[index_++];
    entry    = ArchiveEntry{current_->name, current_->type, current_->usize};
    opened_  = false;
    checked_ = false;
    left_    = current_->usize;
    return true;
  }

  std::size_t read(char* buffer, std::size_t n) override {
    if (current_ == nullptr) return 0;
    if (!opened_) start();
    if (left_ == 0) {
      finish();
      return 0;
    }
    const auto want = static_cast<std::size_t>(std::min<std::uint64_t>(n, left_));
    auto*      out  = reinterpret_cast<u8*>(buffer);
    const auto got  = inflater_ ? inflater_->read(out, want) : input_->read(out, want);
    if (got != want) fail("truncated or corrupt ZIP member: " + current_->name);
    crc_ = crc32(crc_, out, got);
    left_ -= got;
    if (left_ == 0) finish();
    return got;
  }

private:
  struct Item {
    std::string      name;
    ArchiveEntryType type = ArchiveEntryType::Regular;
    std::uint16_t    flags = 0, method = 0;
    std::uint32_t    crc   = 0;
    std::uint64_t    csize = 0, usize = 0, offset = 0;
  };

  std::vector<u8> bytes(std::uint64_t offset, std::size_t n) {
    std::vector<u8> out(n);
    if (offset > size || n > size - offset) fail("ZIP structure points outside the file");
    file.clear();
    file.seekg(static_cast<std::streamoff>(offset));
    file.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(n));
    if (static_cast<std::size_t>(file.gcount()) != n) fail("unexpected end of file");
    return out;
  }

  void start() {
    opened_ = true;
    if (current_->type == ArchiveEntryType::Directory) {
      left_ = 0;
      return;
    }
    if (current_->flags & 1) fail("encrypted ZIP members are not supported: " + current_->name);
    if (current_->method != 0 && current_->method != 8)
      fail("unsupported ZIP compression method " + std::to_string(current_->method) + ": " + current_->name);
    const auto local = bytes(current_->offset, 30);
    if (get32(local.data()) != 0x04034b50) fail("invalid ZIP local header: " + current_->name);
    const std::uint64_t data = current_->offset + 30 + get16(local.data() + 26) + get16(local.data() + 28);
    if (data > size || current_->csize > size - data) fail("ZIP member extends past the end of the file");
    if (current_->method == 0 && current_->csize != current_->usize) fail("invalid stored ZIP member size");
    input_ = std::make_unique<Input>(file, data, current_->csize);
    if (current_->method == 8) inflater_ = std::make_unique<Inflater>(*input_);
    crc_ = 0;
  }

  void finish() {
    if (checked_ || current_->type == ArchiveEntryType::Directory) return;
    checked_ = true;
    if (inflater_) {
      u8 extra;
      if (inflater_->read(&extra, 1) != 0) fail("ZIP member is longer than recorded: " + current_->name);
    }
    if (crc_ != current_->crc) fail("ZIP member CRC-32 mismatch: " + current_->name);
  }

  std::vector<Item>         items_;
  std::size_t               index_   = 0;
  const Item*               current_ = nullptr;
  std::unique_ptr<Input>    input_;
  std::unique_ptr<Inflater> inflater_;
  std::uint64_t             left_    = 0;
  std::uint32_t             crc_     = 0;
  bool                      opened_  = false;
  bool                      checked_ = false;
};

} // namespace

// ---- public wrapper --------------------------------------------------------------------------------

ArchiveReader::ArchiveReader(const std::string& path) : path_(path) {
  std::ifstream probe(path, std::ios::binary | std::ios::ate);
  if (!probe) throw std::runtime_error("cannot open archive: " + path);
  const auto size = static_cast<std::uint64_t>(probe.tellg());
  std::array<u8, 512> head{};
  probe.seekg(0);
  probe.read(reinterpret_cast<char*>(head.data()), static_cast<std::streamsize>(std::min<std::uint64_t>(size, 512)));
  const auto starts = [&](std::initializer_list<int> magic) {
    if (size < magic.size()) return false;
    std::size_t i = 0;
    for (int m : magic)
      if (head[i++] != m) return false;
    return true;
  };
  const auto unsupported = [&](const char* kind) {
    throw std::runtime_error("unsupported archive format (" + std::string(kind) + "): " + path +
                             "; supported formats are ZIP, tar and gzip-compressed tar");
  };
  try {
    if (starts({'P', 'K', 3, 4}) || starts({'P', 'K', 5, 6})) {
      auto zip = std::make_unique<ZipReader>();
      zip->file.open(path, std::ios::binary);
      zip->size = size;
      zip->open();
      impl_ = std::move(zip);
    } else if (starts({0x1f, 0x8b})) {
      auto tar = std::make_unique<TarReader>(true);
      tar->file.open(path, std::ios::binary);
      tar->size = size;
      tar->open();
      impl_ = std::move(tar);
    } else if (starts({'B', 'Z', 'h'})) {
      unsupported("bzip2");
    } else if (starts({0xfd, '7', 'z', 'X', 'Z', 0})) {
      unsupported("xz");
    } else if (starts({0x28, 0xb5, 0x2f, 0xfd})) {
      unsupported("zstd");
    } else if (starts({'7', 'z', 0xbc, 0xaf, 0x27, 0x1c})) {
      unsupported("7-Zip");
    } else if (starts({'R', 'a', 'r', '!'})) {
      unsupported("RAR");
    } else if (size >= 512 && (std::all_of(head.begin(), head.end(), [](u8 c) { return c == 0; }) ||
                               tar_checksum_ok(head.data()))) {
      auto tar = std::make_unique<TarReader>(false);
      tar->file.open(path, std::ios::binary);
      tar->size = size;
      tar->open();
      impl_ = std::move(tar);
    } else {
      throw std::runtime_error("not a ZIP or tar archive: " + path);
    }
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    if (what.find(path) != std::string::npos) throw;
    throw std::runtime_error("cannot open archive " + path + ": " + what);
  }
}

ArchiveReader::~ArchiveReader() = default;

bool ArchiveReader::next(ArchiveEntry& entry) {
  try {
    return impl_->next(entry);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("invalid archive " + path_ + ": " + e.what());
  }
}

std::size_t ArchiveReader::read(char* buffer, std::size_t size) {
  try {
    return impl_->read(buffer, size);
  } catch (const std::runtime_error& e) {
    throw std::runtime_error("archive decode/checksum failed in " + path_ + ": " + e.what());
  }
}

const char* ArchiveReader::format() const { return impl_->format(); }

} // namespace datamunge::datasets::detail
