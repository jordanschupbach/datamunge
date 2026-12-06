/// @file vision_overlays.cpp
/// @brief C++ adapters for native object detection and segmentation overlays.
#include <datamunge/plot/vision_overlays.hpp>
#include <datamunge/plot/vision_overlays.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <memory>
#include <stdexcept>

namespace datamunge::graphics {

/// @brief Borrowed views and value conversions for the C overlay APIs.
namespace {

/// @brief Converts a C++ box to its native representation.
datamunge_plot_DetectionBox native_box(const DetectionBox& box) {
  return {box.image, box.label, box.score, box.x0, box.y0, box.x1, box.y1};
}

/// @brief Converts a list of boxes while keeping their input order.
std::vector<datamunge_plot_DetectionBox> native_boxes(const std::vector<DetectionBox>& boxes) {
  std::vector<datamunge_plot_DetectionBox> result;
  result.reserve(boxes.size());
  for (const auto& box : boxes) result.push_back(native_box(box));
  return result;
}

/// @brief Produces borrowed C views of the image pixels and labels.
std::vector<datamunge_plot_SheetImage> native_images(const std::vector<SheetImage>& images) {
  std::vector<datamunge_plot_SheetImage> result;
  result.reserve(images.size());
  for (const auto& image : images) result.push_back({image.height, image.width, image.channels,
      image.values.data(), image.values.size(), base::text(image.label)});
  return result;
}

/// @brief Produces borrowed views of the flattened mask cells.
std::vector<datamunge_plot_ClassMask> native_masks(const std::vector<std::vector<int>>& masks) {
  std::vector<datamunge_plot_ClassMask> result;
  result.reserve(masks.size());
  for (const auto& mask : masks) result.push_back({mask.data(), mask.size()});
  return result;
}

} // namespace

double box_iou(const DetectionBox& a, const DetectionBox& b) {
  return datamunge_plot_box_iou(native_box(a), native_box(b));
}

DetectionMatch match_detections(const std::vector<DetectionBox>& pred, const std::vector<DetectionBox>& truth,
    double iou_t, double score_t) {
  const auto predictions = native_boxes(pred);
  const auto targets = native_boxes(truth);
  DetectionMatch result;
  result.prediction_truth.resize(pred.size());
  const auto found = truth.empty() ? nullptr : std::make_unique_for_overwrite<bool[]>(truth.size());
  datamunge_plot_DetectionCounts counts;
  base::check(datamunge_plot_match_detections(predictions.data(), predictions.size(), targets.data(), targets.size(),
      iou_t, score_t, result.prediction_truth.data(), found.get(), &counts));
  if (found) result.truth_found.assign(found.get(), found.get() + truth.size());
  result.true_positives = counts.true_positives;
  result.false_positives = counts.false_positives;
  result.missed = counts.missed;
  return result;
}

Diagram plot_detections(const std::vector<SheetImage>& images, const std::vector<DetectionBox>& pred,
    const std::vector<DetectionBox>& truth, const DetectionOverlayOptions& options) {
  const auto frames = native_images(images);
  const auto predictions = native_boxes(pred);
  const auto targets = native_boxes(truth);
  const detail::TextArray classes(options.class_names);
  const datamunge_plot_DetectionOverlayOptions settings{classes.data(), classes.size(), options.score_threshold,
      options.iou_threshold, options.columns, options.tile, base::text(options.title), options.low, options.high};
  datamunge_plot_Diagram* out = nullptr;
  base::check(datamunge_plot_detections(frames.data(), frames.size(), predictions.data(), predictions.size(),
      targets.data(), targets.size(), &settings, &out));
  return DiagramAccess::adopt(out);
}

std::vector<double> class_iou(const std::vector<int>& truth, const std::vector<int>& pred, std::size_t classes) {
  if (truth.empty() || truth.size() != pred.size() || !classes)
    base::check(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_iou: need equal nonempty masks"));
  std::vector<double> result(classes);
  base::check(datamunge_plot_class_iou({truth.data(), truth.size()}, {pred.data(), pred.size()}, classes, result.data()));
  return result;
}

RPlot plot_class_iou(const std::vector<double>& iou, const std::vector<std::string>& names, const std::string& title) {
  const detail::TextArray classes(names);
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_class_iou_chart(builder.c(), iou.data(), iou.size(), classes.data(), classes.size(), base::text(title)));
  return plot;
}

Diagram plot_segmentation_overlays(const std::vector<SheetImage>& images, const std::vector<std::vector<int>>& truth,
    const std::vector<std::vector<int>>& pred, const SegmentationOverlayOptions& options) {
  if (images.size() != truth.size() || images.size() != pred.size())
    throw std::invalid_argument("plot_segmentation_overlays: one truth and prediction mask per image");
  const auto frames = native_images(images);
  const auto targets = native_masks(truth);
  const auto predictions = native_masks(pred);
  const detail::TextArray classes(options.class_names);
  const datamunge_plot_SegmentationOverlayOptions settings{classes.data(), classes.size(), detail::c(options.colours),
      options.colours.size(), options.opacity, options.tile, options.max_side, base::text(options.title), options.low, options.high};
  datamunge_plot_Diagram* out = nullptr;
  base::check(datamunge_plot_segmentation_overlays(frames.data(), frames.size(), targets.data(), predictions.data(), &settings, &out));
  return DiagramAccess::adopt(out);
}

} // namespace datamunge::graphics
