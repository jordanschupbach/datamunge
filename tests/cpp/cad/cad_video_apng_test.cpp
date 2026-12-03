/// @file cad_video_apng_test.cpp
/// @brief Built-in animated PNG output: no ffmpeg needed, structure, frame count and atomic publication.
#include <datamunge/cad/video.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace datamunge::cad;
namespace fs = std::filesystem;
namespace {
void check(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("APNG invariant failed: ") + what);
}
std::string read(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), {}};
}
std::uint32_t be32(const std::string& s, std::size_t at) {
  return (std::uint32_t(std::uint8_t(s[at])) << 24) | (std::uint32_t(std::uint8_t(s[at + 1])) << 16) |
         (std::uint32_t(std::uint8_t(s[at + 2])) << 8) | std::uint32_t(std::uint8_t(s[at + 3]));
}
RenderResult frame(int shift) {
  RenderResult f;
  f.width  = 32;
  f.height = 24;
  f.rgba.assign(32 * 24 * 4, 0);
  for (int y = 0; y < 24; ++y)
    for (int x = 0; x < 32; ++x) {
      auto* p = &f.rgba[(y * 32 + x) * 4];
      p[0]    = std::uint8_t(x * 8);
      p[1]    = std::uint8_t(y * 10);
      p[2]    = (x >= shift && x < shift + 6 && y >= 8 && y < 14) ? 255 : 40;
      p[3]    = 255;
    }
  return f;
}
} // namespace
int main() {
  auto dir = fs::temp_directory_path() /
             ("datamunge-apng-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::create_directories(dir);
  // No external program is involved: run with an empty PATH.
#ifndef _WIN32
  setenv("PATH", "", 1);
#endif
  const auto path = dir / "anim.APNG";
  {
    std::ofstream old(path);
    old << "original";
  }
  {
    VideoWriter video(path.string(), 32, 24, 12);
    for (int i = 0; i < 5; ++i) video.append(frame(i * 4));
    video.append(frame(16));  // identical to the previous frame
    check(read(path) == "original", "destination untouched before finish");
    video.finish();
    check(video.frames_written() == 6, "frame count");
  }
  const auto png = read(path);
  check(png.compare(0, 8, "\x89PNG\r\n\x1a\n") == 0, "PNG signature");
  std::size_t at = 8, fctl = 0, fdat = 0, idat = 0;
  std::uint32_t frames = 0;
  bool ended = false;
  while (at + 12 <= png.size()) {
    const auto len  = be32(png, at);
    const auto type = png.substr(at + 4, 4);
    if (type == "acTL") frames = be32(png, at + 8);
    fctl += type == "fcTL";
    fdat += type == "fdAT";
    idat += type == "IDAT";
    ended = type == "IEND";
    at += 12 + len;
  }
  check(ended && at == png.size(), "chunk layout ends with IEND");
  check(frames == 6 && fctl == 6 && idat == 1 && fdat == 5, "acTL/fcTL/IDAT/fdAT counts");
  {
    VideoWriter abandoned(path.string(), 32, 24, 12);
    abandoned.append(frame(0));
  }
  check(read(path) == png, "abandoned writer keeps the published file");
  for (const auto& file : fs::directory_iterator(dir))
    check(file.path().filename().string().find(".part.") == std::string::npos, "no temporary left");
  fs::remove_all(dir);
  std::cout << "APNG: built-in encoding without ffmpeg, chunk structure and atomic publication passed\n";
}
