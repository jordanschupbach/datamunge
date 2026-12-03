/// @file read_image.cpp
/// @brief read_image wrapper over the C implementation (read_image.h).
#include <datamunge/image/read_image.h>
#include <datamunge/image/read_image.hpp>

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <ios>
#include <system_error>

namespace datamunge::image {

Image read_image(const std::string& path) {
  std::uint8_t* data = nullptr;
  int width = 0, height = 0, mode = 0;
  const auto status = datamunge_image_read_image(path.c_str(), &data, &width, &height, &mode);
  if (status == DATAMUNGE_IO_ERROR) // as read_jpeg reports an unreadable file (std::ifstream underflow)
    throw std::ios_base::failure("basic_filebuf::underflow error reading the file",
                                 std::error_code(errno, std::system_category()));
  base::check(status);
  base::CBuffer<std::uint8_t> owned(data);
  Image img(width, height, static_cast<ImageMode>(mode));
  std::copy_n(data, img.data().size(), img.data().data());
  return img;
}

}  // namespace datamunge::image
