#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/image/image.h>

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace datamunge::image {

/// @brief The number of stored bytes per pixel doubles as the mode's own value (1/2/3/4), so
///        `channels()` never needs a separate lookup table.
enum class ImageMode : int { Grayscale = 1, GrayscaleAlpha = 2, RGB = 3, RGBA = 4 };

/// @brief A pixel value in fully-expanded RGBA form, regardless of the owning Image's actual
///        mode -- always 4 plain uint8 fields (rather than a variable-length per-mode vector)
///        so this stays trivially bindable across languages, matching this codebase's
///        established preference for fixed-shape structs. get_pixel()/set_pixel() handle the
///        expansion/truncation to and from the Image's real stored channel count.
struct Pixel {
    std::uint8_t r{0};
    std::uint8_t g{0};
    std::uint8_t b{0};
    std::uint8_t a{255};
};

[[nodiscard]] inline bool operator==(const Pixel& lhs, const Pixel& rhs) {
    return lhs.r == rhs.r && lhs.g == rhs.g && lhs.b == rhs.b && lhs.a == rhs.a;
}

/// @brief A 2D raster image: row-major, top-left origin, interleaved channel bytes (matching
///        the layout every common image codec uses on disk, so I/O needs no reshuffling).
///        Pixel data is always stored as the mode's exact channel count (1/2/3/4 bytes per
///        pixel) -- get_pixel()/set_pixel() are the only place mode-specific expansion happens.
class Image {
  public:
    Image() = default;

    Image(int width, int height, ImageMode mode = ImageMode::RGB) : Image(width, height, mode, Pixel{}) {}

    Image(int width, int height, ImageMode mode, const Pixel& fill_color) : width_(width), height_(height), mode_(mode) {
        std::size_t size = 0;
        base::check(datamunge_image_buffer_size(width, height, static_cast<int>(mode), &size));
        data_.resize(size);
        fill(fill_color);
    }

    [[nodiscard]] int width() const { return width_; }
    [[nodiscard]] int height() const { return height_; }
    [[nodiscard]] ImageMode mode() const { return mode_; }
    [[nodiscard]] int channels() const { return channel_count(mode_); }

    [[nodiscard]] const std::vector<std::uint8_t>& data() const { return data_; }
    [[nodiscard]] std::vector<std::uint8_t>& data() { return data_; }

    [[nodiscard]] Pixel get_pixel(int x, int y) const {
        datamunge_image_Pixel p{};
        base::check(datamunge_image_get_pixel(data_.data(), width_, height_, static_cast<int>(mode_), x, y, &p));
        return Pixel{p.r, p.g, p.b, p.a};
    }

    void set_pixel(int x, int y, const Pixel& p) {
        base::check(datamunge_image_set_pixel(data_.data(), width_, height_, static_cast<int>(mode_), x, y, {p.r, p.g, p.b, p.a}));
    }

    void fill(const Pixel& p) {
        base::check(datamunge_image_fill(data_.data(), width_, height_, static_cast<int>(mode_), {p.r, p.g, p.b, p.a}));
    }

    [[nodiscard]] static int channel_count(ImageMode mode) { return datamunge_image_channel_count(static_cast<int>(mode)); }

  private:
    [[nodiscard]] std::size_t pixel_offset(int x, int y) const {
        std::size_t offset = 0;
        base::check(datamunge_image_pixel_offset(width_, height_, static_cast<int>(mode_), x, y, &offset));
        return offset;
    }

    int width_{0};
    int height_{0};
    ImageMode mode_{ImageMode::RGB};
    std::vector<std::uint8_t> data_;
};

} // namespace datamunge::image
