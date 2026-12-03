/// @file bmp.cpp
/// @brief read_bmp / write_bmp wrappers over the C implementation (bmp.h).
#include <datamunge/image/bmp.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/bmp.hpp>
#include <datamunge/image/color.hpp>

#include <algorithm>
#include <cstdint>

namespace datamunge::image {

Image read_bmp(const std::string& path) {
    std::uint8_t* data = nullptr;
    int width = 0, height = 0;
    base::check(datamunge_image_read_bmp(path.c_str(), &data, &width, &height));
    base::CBuffer<std::uint8_t> owned(data);
    Image img(width, height, ImageMode::RGB);
    std::copy_n(data, img.data().size(), img.data().data());
    return img;
}

void write_bmp(const Image& img, const std::string& path) {
    base::check(datamunge_image_write_bmp(detail::image_ref(img), path.c_str()));
}

} // namespace datamunge::image
