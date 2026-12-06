/// @file confusion_plot.cpp
/// @brief C++ borrowing adapters for native confusion-matrix SVG rendering.
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/confusion_plot.h>
#include <datamunge/nn/metrics.hpp>

#include <filesystem>
#include <stdexcept>
#include <string_view>

namespace datamunge::nn {
namespace {

/// @brief Borrow the matrix's existing count rows for the native renderer.
datamunge_nn_ConfusionMatrixView count_view(const ConfusionMatrix& matrix) {
  return {&matrix, matrix.classes(), [](const void* data, std::size_t row) noexcept {
    return static_cast<const ConfusionMatrix*>(data)->cells()[row].data();
  }};
}

/// @brief Borrow the title, labels, and colors for the duration of one render.
struct BorrowedPlotOptions {
  std::vector<datamunge_text> labels;
  datamunge_nn_ConfusionMatrixPlotOptions native;

  explicit BorrowedPlotOptions(const ConfusionMatrixPlotOptions& options) {
    labels.reserve(options.labels.size());
    for (const auto& label : options.labels) labels.push_back(base::text(label));
    native = {base::text(options.title), labels.data(), labels.size(), static_cast<int>(options.normalization),
              options.cell_size, options.font_size, options.show_values,
              base::text(options.low_color), base::text(options.high_color)};
  }
};

}  // namespace

std::string ConfusionMatrix::to_svg(const ConfusionMatrixPlotOptions& options) const {
  const BorrowedPlotOptions borrowed(options);
  char* svg = nullptr;
  base::check(datamunge_nn_ConfusionMatrix_to_svg(count_view(*this), &borrowed.native, &svg));
  return base::take_string(svg);
}

void ConfusionMatrix::save_svg(const std::string& path, const ConfusionMatrixPlotOptions& options) const {
  const BorrowedPlotOptions borrowed(options);
  const std::filesystem::path native(path);
  const auto status = datamunge_nn_ConfusionMatrix_save_svg(count_view(*this), &borrowed.native, native.c_str());
  if (status == DATAMUNGE_IO_ERROR) {
    const std::string_view message(datamunge_last_error());
    throw std::runtime_error(std::string(message) + " " + path);
  }
  base::check(status);
}

}  // namespace datamunge::nn
