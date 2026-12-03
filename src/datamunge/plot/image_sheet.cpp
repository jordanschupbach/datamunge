/// @file image_sheet.cpp
/// @brief Labelled image sheets: thin wrappers over the C API (image_sheet.h).

#include <datamunge/plot/image_sheet.hpp>
#include <datamunge/plot/image_sheet.h>

#include "detail/diagram.hpp"

#include <cstddef>
#include <vector>

namespace datamunge::graphics {

namespace {
/// @brief C view of a C++ image (borrowed).
datamunge_plot_SheetImage c_image(const SheetImage& im) noexcept {
  return {im.height, im.width, im.channels, im.values.data(), im.values.size(), base::text(im.label)};
}
} // namespace

static_assert(static_cast<int>(SheetScale::Grey) == DATAMUNGE_PLOT_SHEET_SCALE_GREY);
static_assert(static_cast<int>(SheetScale::Signed) == DATAMUNGE_PLOT_SHEET_SCALE_SIGNED);
static_assert(static_cast<int>(SheetScale::Heat) == DATAMUNGE_PLOT_SHEET_SCALE_HEAT);

SheetImage pool_image(const SheetImage& im, std::size_t max_side) {
  const auto  view   = c_image(im);
  std::size_t height = 0, width = 0;
  double*     values = nullptr;
  base::check(datamunge_plot_pool_image(&view, max_side, &height, &width, &values));
  base::CBuffer<double> owned(values);
  return SheetImage{height, width, im.channels, std::vector<double>(values, values + height * width * im.channels),
                    im.label};
}

Diagram image_sheet(const std::vector<SheetRow>& rows, const ImageSheetOptions& o) {
  std::size_t total = 0;
  for (const auto& r : rows) total += r.images.size();
  std::vector<datamunge_plot_SheetImage> images;
  images.reserve(total);
  std::vector<datamunge_plot_SheetRow> c(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    const auto& r = rows[i];
    c[i].label    = base::text(r.label);
    c[i].note     = base::text(r.note);
    c[i].images   = images.data() + images.size();
    c[i].n_images = r.images.size();
    for (const auto& im : r.images) images.push_back(c_image(im));
    c[i].low   = r.low;
    c[i].high  = r.high;
    c[i].scale = static_cast<datamunge_plot_SheetScale>(r.scale);
  }
  datamunge_plot_ImageSheetOptions co = datamunge_plot_ImageSheetOptions_default();
  co.title       = base::text(o.title);
  co.columns     = o.columns;
  co.tile        = o.tile;
  co.max_side    = o.max_side;
  co.label_width = o.label_width;
  co.levels      = o.levels;
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_image_sheet(c.data(), c.size(), &co, &d));
  return DiagramAccess::adopt(d);
}

} // namespace datamunge::graphics
