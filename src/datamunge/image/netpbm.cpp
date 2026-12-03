/// @file netpbm.cpp
/// @brief Netpbm (P4/P5/P6) wrappers over the C implementation (netpbm.h).
#include <datamunge/image/netpbm.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/color.hpp>
#include <datamunge/image/netpbm.hpp>

#include <algorithm>

namespace datamunge::image {

namespace {

/// @brief Calls a C reader and copies its library-allocated buffer into an Image of @p mode.
Image read_with(datamunge_status (*reader)(const char*, std::uint8_t**, int*, int*), const std::string& path,
                ImageMode mode) {
    std::uint8_t* data = nullptr;
    int width = 0, height = 0;
    base::check(reader(path.c_str(), &data, &width, &height));
    base::CBuffer<std::uint8_t> owned(data);
    Image img(width, height, mode);
    std::copy_n(data, img.data().size(), img.data().data());
    return img;
}

} // namespace

Image read_ppm(const std::string& path) { return read_with(datamunge_image_read_ppm, path, ImageMode::RGB); }

void write_ppm(const Image& img, const std::string& path) {
    base::check(datamunge_image_write_ppm(detail::image_ref(img), path.c_str()));
}

Image read_pgm(const std::string& path) { return read_with(datamunge_image_read_pgm, path, ImageMode::Grayscale); }

void write_pgm(const Image& img, const std::string& path) {
    base::check(datamunge_image_write_pgm(detail::image_ref(img), path.c_str()));
}

Image read_pbm(const std::string& path) { return read_with(datamunge_image_read_pbm, path, ImageMode::Grayscale); }

void write_pbm(const Image& img, const std::string& path, std::uint8_t threshold) {
    base::check(datamunge_image_write_pbm(detail::image_ref(img), path.c_str(), threshold));
}

} // namespace datamunge::image
