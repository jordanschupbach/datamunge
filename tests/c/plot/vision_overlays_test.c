/** @file vision_overlays_test.c
 *  @brief Checks stable detection matching, caption output, mask pooling and IoU.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/vision_overlays.h>
#include "../check.h"

#include <math.h>

int main(void) {
  const datamunge_plot_DetectionBox truth[] = {{0,1,1,0,0,2,2},{0,1,1,0,0,2,2}};
  const datamunge_plot_DetectionBox pred[] = {{0,1,.9,0,0,2,2},{0,1,.9,0,0,2,2},
      {0,1,.8,0,0,2,2},{0,1,.1,0,0,2,2}};
  long match[4];
  bool found[2];
  datamunge_plot_DetectionCounts counts;
  CHECK_OK(datamunge_plot_match_detections(pred, 4, truth, 2, .5, .5, match, found, &counts));
  CHECK(match[0] == 1 && match[1] == 0 && match[2] == -1 && match[3] == -2);
  CHECK(found[0] && found[1] && counts.true_positives == 2 && counts.false_positives == 1 && counts.missed == 0);
  CHECK_NEAR(datamunge_plot_box_iou(truth[0], (datamunge_plot_DetectionBox){0,1,1,0,0,2,1}), .5, 0);
  const datamunge_plot_DetectionBox with_nan[] = {{0,1,NAN,0,0,2,2}, pred[0]};
  CHECK_OK(datamunge_plot_match_detections(with_nan, 2, truth, 1, .5, .5, match, found, &counts));
  CHECK(match[0] == -1 && match[1] == 0);

  const double pixels[16] = {0};
  const datamunge_plot_SheetImage image = {4,4,1,pixels,16,{0}};
  datamunge_plot_Diagram* diagram;
  char* svg;
  CHECK_OK(datamunge_plot_detections(&image, 1, pred, 4, truth, 2, NULL, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK(strstr(svg, "precision 66.7%, recall 100% (2 matched, 1 false, 0 missed)") != NULL);
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);

  const int a[] = {0,0,1,1}, b[] = {0,1,1,1};
  double iou[3];
  CHECK_OK(datamunge_plot_class_iou((datamunge_plot_ClassMask){a,4}, (datamunge_plot_ClassMask){b,4}, 3, iou));
  CHECK_NEAR(iou[0], .5, 0);
  CHECK_NEAR(iou[1], 2.0/3.0, 1e-15);
  CHECK(isnan(iou[2]) && !signbit(iou[2]));
  const datamunge_text names[] = {datamunge_text_of("background"),datamunge_text_of("object"),datamunge_text_of("absent")};
  datamunge_plot_RPlot* plot;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_plot_class_iou_chart(&builder, iou, 3, names, 3, datamunge_text_of("IoU")));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 2);
  CHECK_STR(view.subtitle.data, "mean IoU 0.583 over 2 classes; lowest background 0.5");
  datamunge_plot_RPlot_free(plot);

  int t[16], p[16];
  for (size_t i = 0; i < 16; ++i) t[i] = p[i] = 1;
  p[0] = 0;
  const datamunge_plot_ClassMask target = {t,16}, prediction = {p,16};
  const datamunge_plot_SegmentationOverlayOptions options = {names,2,NULL,0,.55,1.6,2,{0},0,1};
  CHECK_OK(datamunge_plot_segmentation_overlays(&image, 1, &target, &prediction, &options, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK(strstr(svg, "pixels right 93.8%") != NULL);
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  p[0] = 2;
  CHECK_STATUS(datamunge_plot_segmentation_overlays(&image, 1, &target, &prediction, &options, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_segmentation_overlays: class index without a name");
  return check_finish();
}
