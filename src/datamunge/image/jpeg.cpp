/// @file jpeg.cpp
/// @brief JPEG decoding (wrapper over datamunge/image/jpeg.h).
#include <datamunge/image/jpeg.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/image/jpeg.h>

#include <algorithm>
#include <cerrno>
#include <ios>
#include <stdexcept>
#include <system_error>
#include <string>
#include <vector>

namespace datamunge::image {

static_assert(static_cast<int>(JpegDctMethod::IntegerFast) == DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_FAST);
static_assert(static_cast<int>(JpegDctMethod::IntegerAccurate) == DATAMUNGE_IMAGE_JPEGDCTMETHOD_INTEGER_ACCURATE);
static_assert(static_cast<int>(JpegColorSpace::Grayscale) == DATAMUNGE_IMAGE_JPEGCOLORSPACE_GRAYSCALE);
static_assert(static_cast<int>(JpegColorSpace::YCbCr) == DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCBCR);
static_assert(static_cast<int>(JpegColorSpace::RGB) == DATAMUNGE_IMAGE_JPEGCOLORSPACE_RGB);
static_assert(static_cast<int>(JpegColorSpace::CMYK) == DATAMUNGE_IMAGE_JPEGCOLORSPACE_CMYK);
static_assert(static_cast<int>(JpegColorSpace::YCCK) == DATAMUNGE_IMAGE_JPEGCOLORSPACE_YCCK);

namespace {

/// @brief Library-allocated bytes released on scope exit.
struct Owned {
  std::uint8_t* p{nullptr}; ///< Owned buffer.
  ~Owned() { datamunge_free(p); }
};

/// @brief C++ copy of the C header facts.
JpegInfo convert(const datamunge_image_JpegInfo& c) {
  JpegInfo out;
  out.width       = c.width;
  out.height      = c.height;
  out.components  = c.components;
  out.progressive = c.progressive;
  out.color_space = static_cast<JpegColorSpace>(c.color_space);
  out.h_sampling.assign(c.h_sampling, c.h_sampling + c.components);
  out.v_sampling.assign(c.v_sampling, c.v_sampling + c.components);
  out.restart_interval = c.restart_interval;
  out.jfif             = c.jfif;
  out.adobe            = c.adobe;
  out.adobe_transform  = c.adobe_transform;
  out.orientation      = c.orientation;
  return out;
}

/// @brief Whole file contents; "<who>: cannot open <path>" when it cannot be opened.
std::vector<std::uint8_t> read_file(const std::string& path, const char* who) {
  Owned       bytes;
  std::size_t size   = 0;
  const auto  status = datamunge_image_jpeg_read_file(path.c_str(), who, &bytes.p, &size);
  if (status == DATAMUNGE_RUNTIME_ERROR)
    throw std::runtime_error(std::string(who) + ": cannot open " + path);
  if (status == DATAMUNGE_IO_ERROR) // as std::ifstream reading through istreambuf_iterator reports it
    throw std::ios_base::failure("basic_filebuf::underflow error reading the file",
                                 std::error_code(errno, std::system_category()));
  base::check(status);
  return std::vector<std::uint8_t>(bytes.p, bytes.p + size);
}

} // namespace

bool is_jpeg(const std::uint8_t* data, std::size_t size) { return datamunge_image_is_jpeg(data, size); }

JpegInfo jpeg_info(const std::uint8_t* data, std::size_t size) {
  datamunge_image_JpegInfo c{};
  base::check(datamunge_image_jpeg_info(data, size, &c));
  return convert(c);
}

JpegInfo read_jpeg_info(const std::string& path) {
  const auto bytes = read_file(path, "read_jpeg_info");
  return jpeg_info(bytes.data(), bytes.size());
}

Image decode_jpeg(const std::uint8_t* data, std::size_t size, const JpegDecodeOptions& options, JpegInfo* info) {
  const datamunge_image_JpegDecodeOptions o{options.channels,
                                            static_cast<datamunge_image_JpegDctMethod>(options.dct_method),
                                            options.fancy_upsampling};
  datamunge_image_JpegInfo c{};
  Owned                    pixels;
  int                      width = 0, height = 0, channels = 0;
  const auto status = datamunge_image_decode_jpeg(data, size, &o, info ? &c : nullptr, &pixels.p, &width, &height,
                                                  &channels);
  // The header is reported once the stream decoded, even when rendering then fails.
  if (info && c.width != 0)
    *info = convert(c);
  base::check(status);
  Image img(width, height, channels == 1 ? ImageMode::Grayscale : ImageMode::RGB);
  std::copy_n(pixels.p, img.data().size(), img.data().data());
  return img;
}

Image decode_jpeg(const std::vector<std::uint8_t>& bytes, const JpegDecodeOptions& options, JpegInfo* info) {
  return decode_jpeg(bytes.data(), bytes.size(), options, info);
}

Image read_jpeg(const std::string& path, const JpegDecodeOptions& options, JpegInfo* info) {
  const auto bytes = read_file(path, "read_jpeg");
  return decode_jpeg(bytes.data(), bytes.size(), options, info);
}

Image apply_exif_orientation(const Image& img, int orientation) {
  if (orientation < 1 || orientation > 8)
    throw std::invalid_argument("apply_exif_orientation: orientation must be 1..8");
  const int  w = img.width(), h = img.height();
  const bool swap = orientation >= 5;
  Image      out(swap ? h : w, swap ? w : h, img.mode());
  base::check(datamunge_image_apply_exif_orientation(img.data().data(), w, h, img.channels(), orientation,
                                                     out.data().data()));
  return out;
}

} // namespace datamunge::image
