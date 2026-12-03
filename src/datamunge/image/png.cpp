/// @file png.cpp
/// @brief read_png / write_png wrappers over the C implementation (png.h).
#include <datamunge/image/png.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/png.hpp>

#include <algorithm>
#include <cstdint>

namespace datamunge::image {

Image read_png(const std::string& path) {
    std::uint8_t* data = nullptr;
    int width = 0, height = 0, mode = 0;
    base::check(datamunge_image_read_png(path.c_str(), &data, &width, &height, &mode));
    base::CBuffer<std::uint8_t> owned(data);
    Image img(width, height, static_cast<ImageMode>(mode));
    std::copy_n(data, img.data().size(), img.data().data());
    return img;
}

void write_png(const Image& img, const std::string& path) {
    base::check(datamunge_image_write_png(detail::image_ref(img), path.c_str()));
}

} // namespace datamunge::image
