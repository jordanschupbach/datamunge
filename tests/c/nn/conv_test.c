/** @file conv_test.c
 *  @brief Native convolution and pooling geometry tests. */

#include <math.h>

#include <datamunge/nn/conv.h>
#include <datamunge/nn/parallel.h>

#include "../check.h"

/** @brief Exercise the spatial formulas at empty, padded and dilated sizes. */
static void axes(void) {
  datamunge_nn_ConvAxis axis;
  CHECK_OK(datamunge_nn_conv_axis(7, 3, 2, 1, DATAMUNGE_NN_CONV_SAME, 0, 0, &axis));
  CHECK(axis.out == 4 && axis.pad_before == 1);
  CHECK_OK(datamunge_nn_conv_axis(8, 3, 2, 1, DATAMUNGE_NN_CONV_SAME, 0, 0, &axis));
  CHECK(axis.out == 4 && axis.pad_before == 0);
  CHECK_OK(datamunge_nn_conv_axis(0, 5, 2, 2, DATAMUNGE_NN_CONV_SAME, 0, 0, &axis));
  CHECK(axis.out == 0 && axis.pad_before == 3);
  CHECK_OK(datamunge_nn_conv_axis(INT64_MAX, 3, 2, 1, DATAMUNGE_NN_CONV_SAME, 0, 0, &axis));
  CHECK(axis.out == INT64_MAX / 2 + 1 && axis.pad_before == 1);
  CHECK_OK(datamunge_nn_conv_axis(7, 3, 2, 2, DATAMUNGE_NN_CONV_VALID, 0, 0, &axis));
  CHECK(axis.out == 2 && axis.pad_before == 0);
  CHECK_OK(datamunge_nn_conv_axis(2, 3, 1, 1, DATAMUNGE_NN_CONV_VALID, 0, 0, &axis));
  CHECK(axis.out == 0);
  CHECK_OK(datamunge_nn_conv_axis(7, 3, 2, 2, DATAMUNGE_NN_CONV_EXPLICIT, -1, 2, &axis));
  CHECK(axis.out == 2 && axis.pad_before == -1);
  CHECK_STATUS(
      datamunge_nn_conv_axis(INT64_MAX, 1, 1, 1, DATAMUNGE_NN_CONV_EXPLICIT, 1, 0, &axis),
      DATAMUNGE_OVERFLOW);
  CHECK(axis.out == 2 && axis.pad_before == -1);
  CHECK_STATUS(
      datamunge_nn_conv_axis(2, INT64_MAX, 1, 2, DATAMUNGE_NN_CONV_VALID, 0, 0, &axis),
      DATAMUNGE_OVERFLOW);
  CHECK_STATUS(
      datamunge_nn_conv_axis(2, 2, 0, 1, DATAMUNGE_NN_CONV_VALID, 0, 0, &axis),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Exercise rank, option ordering, channel validation and derived geometry. */
static void convolution(void) {
  const int64_t                  x[] = {2, 7, 8, 4}, f[] = {3, 2, 2, 6};
  const int64_t                  strides[] = {2, 1, 1}, dilation[] = {1, 2, 1};
  const int64_t                  pads[]  = {-1, 2, 1, 0};
  const datamunge_nn_ConvOptions options = {strides, dilation, pads, 2, DATAMUNGE_NN_CONV_EXPLICIT};
  const datamunge_nn_ShapeSpan   input = {x, 4}, filter = {f, 4};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(input, filter, 2, options, "conv2d", &g));
  CHECK(g.n == 2 && g.d == 1 && g.h == 7 && g.w == 8 && g.c == 4);
  CHECK(g.od == 1 && g.oh == 3 && g.ow == 7 && g.o == 6);
  CHECK(g.pf == 0 && g.pt == -1 && g.pl == 1 && g.groups == 2 && g.cg == 2 && g.og == 3);
  CHECK(g.columns == 12 && g.planes == 2 && g.rows == 21 && g.pixels == 56 && !g.pointwise);
  datamunge_nn_ConvOptions bad = options;
  bad.dilations                = (int64_t[]){1, 0};
  bad.strides                  = (int64_t[]){1, 0};
  CHECK_STATUS(
      datamunge_nn_conv_geometry((datamunge_nn_ShapeSpan){x, 3}, filter, 2, bad, "conv2d", &g),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conv2d: strides must be >= 1");
  CHECK_STATUS(
      datamunge_nn_conv_geometry((datamunge_nn_ShapeSpan){x, 3}, filter, 2, options, "conv2d", &g),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conv2d: input must be [N, H, W, C], got [2, 7, 8]");
  CHECK_STATUS(
      datamunge_nn_conv_geometry(input, (datamunge_nn_ShapeSpan){f, 3}, 2, options, "conv2d", &g),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conv2d: filter must be [KH, KW, C_in, C_out], got [3, 2, 2]");
  bad        = options;
  bad.groups = 3;
  CHECK_STATUS(
      datamunge_nn_conv_geometry(input, filter, 2, bad, "conv2d", &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(),
      "conv2d: filter [3, 2, 2, 6] does not fit input [2, 7, 8, 4] with groups=3");
  CHECK(g.oh == 3 && g.ow == 7);
  const int64_t                  v[] = {2, 5, 6, 7, 4}, k[] = {1, 1, 1, 4, 8}, ones[] = {1, 1, 1};
  const datamunge_nn_ConvOptions same = {ones, ones, NULL, 1, DATAMUNGE_NN_CONV_SAME};
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){v, 5}, (datamunge_nn_ShapeSpan){k, 5}, 3, same, "conv3d", &g));
  CHECK(g.pointwise && g.columns == 4 && g.planes == 10 && g.rows == 42 && g.pixels == 210);
  CHECK(g.o == 8 && g.pf == 0 && g.pt == 0 && g.pl == 0);
}

/** @brief Verify the transposed extents used to invoke backward-input convolution. */
static void transpose(void) {
  const int64_t                x[] = {1, 4, 5, 6}, f[] = {3, 2, 2, 6}, st[] = {2, 3}, dl[] = {1, 2};
  const int64_t                padding[] = {2, 1, 1, 0};
  datamunge_nn_ConvOptions     options   = {st, dl, padding, 2, DATAMUNGE_NN_CONV_EXPLICIT};
  const datamunge_nn_ShapeSpan input = {x, 4}, filter = {f, 4};
  int64_t                      out[4];
  CHECK_OK(datamunge_nn_conv_transposed_shape(input, filter, 2, options, out));
  CHECK(out[0] == 1 && out[1] == 6 && out[2] == 14 && out[3] == 4);
  options.mode = DATAMUNGE_NN_CONV_VALID;
  CHECK_OK(datamunge_nn_conv_transposed_shape(input, filter, 2, options, out));
  CHECK(out[1] == 9 && out[2] == 15);
  options.mode = DATAMUNGE_NN_CONV_SAME;
  CHECK_OK(datamunge_nn_conv_transposed_shape(input, filter, 2, options, out));
  CHECK(out[1] == 8 && out[2] == 15);
  CHECK_STATUS(
      datamunge_nn_conv_transposed_shape((datamunge_nn_ShapeSpan){x, 3}, filter, 2, options, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(
      datamunge_last_error(), "conv2d_transpose: need x [N, H, W, C] and filter [KH, KW, O, C]");
}

/** @brief Verify empty windows, padding and option errors for pooling. */
static void pooling(void) {
  const int64_t                in[] = {1, 3, 6, 8, 2}, window[] = {2, 2, 2};
  const datamunge_nn_ShapeSpan input = {in, 5};
  datamunge_nn_ConvGeometry    g;
  CHECK_OK(datamunge_nn_pool_geometry(
      input, window, window, 3, DATAMUNGE_NN_CONV_VALID, "avg_pool3d", &g));
  CHECK(g.od == 1 && g.oh == 3 && g.ow == 4 && g.o == 2);
  CHECK_OK(datamunge_nn_pool_geometry(
      input, window, window, 3, DATAMUNGE_NN_CONV_SAME, "avg_pool3d", &g));
  CHECK(g.od == 2 && g.oh == 3 && g.ow == 4 && g.o == 2);
  CHECK_STATUS(
      datamunge_nn_pool_geometry(
          input, window, window, 3, DATAMUNGE_NN_CONV_EXPLICIT, "avg_pool3d", &g),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "avg_pool3d: use SAME or VALID padding");
  CHECK_OK(datamunge_nn_pool_geometry(
      (datamunge_nn_ShapeSpan){in, 4},
      (int64_t[]){8, 8},
      window,
      2,
      DATAMUNGE_NN_CONV_VALID,
      "avg_pool2d",
      &g));
  CHECK(g.oh == 0 && g.ow == 0 && g.o == 8);
}

/** @brief Check a contiguous input span and its overlapping adjoint patches. */
static void patch_dense_line(void) {
  const int64_t                  dims[] = {1, 1, 3, 1}, filter[] = {1, 2, 1, 1}, unit[] = {1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
  datamunge_nn_ConvGeometry      plan;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){dims, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv2d",
      &plan));
  const float input[] = {1, 2, 3};
  float       patches[4], gradient[3] = {0};
  CHECK_OK(datamunge_nn_conv_pack_rows(&plan, DATAMUNGE_NN_FLOAT32, input, 0, 0, 1, 0, patches));
  CHECK(patches[0] == 1 && patches[1] == 2 && patches[2] == 2 && patches[3] == 3);
  CHECK_OK(datamunge_nn_conv_fold_rows(&plan, DATAMUNGE_NN_FLOAT32, patches, 0, 0, 1, 0, gradient));
  CHECK(gradient[0] == 1 && gradient[1] == 4 && gradient[2] == 3);
}

/** @brief Check a row tile with cropping and a nonzero channel group. */
static void patch_tile(void) {
  const int64_t                  shape[] = {1, 2, 4, 2}, filter[] = {1, 2, 1, 4};
  const int64_t                  d[] = {1, 2}, stride[] = {1, 1}, pads[] = {0, 0, -1, 1};
  const datamunge_nn_ConvOptions options = {stride, d, pads, 2, DATAMUNGE_NN_CONV_EXPLICIT};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){shape, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv2d",
      &g));
  const float input[]    = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
  float       patches[4] = {-1, -1, -1, -1};
  CHECK_OK(datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_FLOAT32, input, 0, 1, 2, 1, patches));
  CHECK(patches[0] == 12 && patches[1] == 16 && patches[2] == 14 && patches[3] == 0);
  float gradient[16] = {0};
  gradient[11]       = 8.0f;
  CHECK_OK(datamunge_nn_conv_fold_rows(&g, DATAMUNGE_NN_FLOAT32, patches, 0, 1, 2, 1, gradient));
  for (int i = 0; i < 16; ++i)
    CHECK(gradient[i] == (i == 11 ? 20.0f : i == 13 ? 14.0f : i == 15 ? 16.0f : 0.0f));
  CHECK_STATUS(
      datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_FLOAT32, input, 0, 1, 2, 2, patches),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_FLOAT32, input, 0, 1, 3, 1, patches),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_INT64, input, 0, 1, 2, 1, patches),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_FLOAT32, input, 0, 1, 2, 1, NULL),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_conv_pack_rows(&g, DATAMUNGE_NN_FLOAT32, NULL, 0, 2, 2, 1, NULL));
  CHECK_OK(datamunge_nn_conv_pack_planes(&g, DATAMUNGE_NN_FLOAT32, NULL, 1, 1, 1, NULL));
}

/** @brief Compute the original image index or the out-of-bounds sentinel for each patch value. */
static int64_t image_index(const datamunge_nn_ConvGeometry* g, int64_t plane, int64_t entry) {
  const int64_t site = entry / g->columns, column = entry % g->columns;
  const int64_t n = plane / g->od, oz = plane % g->od;
  const int64_t oz_input = oz * g->sd - g->pf + (column / (g->kh * g->kw * g->cg)) * g->dd;
  const int64_t oy_input =
      (site / g->ow) * g->sh - g->pt + ((column / (g->kw * g->cg)) % g->kh) * g->dh;
  const int64_t ox_input = (site % g->ow) * g->sw - g->pl + ((column / g->cg) % g->kw) * g->dw;
  if (oz_input < 0 || oz_input >= g->d || oy_input < 0 || oy_input >= g->h || ox_input < 0 ||
      ox_input >= g->w)
    return -1;
  return (((n * g->d + oz_input) * g->h + oy_input) * g->w + ox_input) * g->c + g->cg +
         column % g->cg;
}

/** @brief Check a partial cross-batch range with overlapping and dilated depth windows. */
static void patch_volume(void) {
  const int64_t                  shape[] = {2, 7, 5, 5, 4}, filter[] = {3, 2, 2, 2, 4};
  const int64_t                  strides[] = {1, 1, 2}, dilations[] = {2, 1, 1};
  const datamunge_nn_ConvOptions options = {strides, dilations, NULL, 2, DATAMUNGE_NN_CONV_SAME};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){shape, 5},
      (datamunge_nn_ShapeSpan){filter, 5},
      3,
      options,
      "conv3d",
      &g));
  enum { IMAGE = 1400, PATCH = 4320 };
  double input[IMAGE], patches[PATCH], grad[IMAGE] = {0}, parallel[IMAGE] = {0},
                                       expected[IMAGE] = {0};
  for (int i = 0; i < IMAGE; ++i)
    input[i] = 10 * i + 0.25;
  const int64_t first = 1, last = 13, per_plane = g.rows * g.columns;
  CHECK((last - first) * per_plane == PATCH);
  CHECK_OK(datamunge_nn_set_num_threads(3));
  CHECK_OK(datamunge_nn_conv_pack_planes(&g, DATAMUNGE_NN_FLOAT64, input, first, last, 1, patches));
  for (int64_t i = 0; i < PATCH; ++i) {
    const int64_t index = image_index(&g, first + i / per_plane, i % per_plane);
    CHECK(patches[i] == (index < 0 ? 0.0 : input[index]));
  }
  for (int i = 0; i < PATCH; ++i) {
    const double probes[] = {1e16, -1e16, 1.0, 0.5, -0.125};
    patches[i]            = probes[i % 5];
  }
  for (int64_t phase = 0; phase < 5; ++phase)
    for (int64_t p = first; p < last; ++p)
      if ((p % g.od) % 5 == phase)
        for (int64_t i = 0; i < per_plane; ++i) {
          const int64_t index = image_index(&g, p, i);
          if (index >= 0)
            expected[index] += patches[(p - first) * per_plane + i];
        }
  CHECK_OK(
      datamunge_nn_conv_fold_planes(&g, DATAMUNGE_NN_FLOAT64, patches, first, last, 1, parallel));
  CHECK_OK(datamunge_nn_set_num_threads(1));
  CHECK_OK(datamunge_nn_conv_fold_planes(&g, DATAMUNGE_NN_FLOAT64, patches, first, last, 1, grad));
  CHECK(memcmp(grad, expected, sizeof grad) == 0);
  CHECK(memcmp(grad, parallel, sizeof grad) == 0);
}

/** @brief Empty spatial input still produces zero-filled patches after padding. */
static void patch_empty(void) {
  const int64_t                  shape[] = {1, 0, 2, 1}, filter[] = {1, 1, 1, 1}, unit[] = {1, 1};
  const int64_t                  pads[]  = {1, 1, 0, 0};
  const datamunge_nn_ConvOptions options = {unit, unit, pads, 1, DATAMUNGE_NN_CONV_EXPLICIT};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){shape, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv2d",
      &g));
  double patches[] = {1.0, 2.0, 3.0, 4.0};
  CHECK_OK(datamunge_nn_conv_pack_planes(&g, DATAMUNGE_NN_FLOAT64, NULL, 0, 1, 0, patches));
  CHECK(patches[0] == 0.0 && patches[1] == 0.0 && patches[2] == 0.0 && patches[3] == 0.0);
  CHECK_OK(datamunge_nn_conv_fold_planes(&g, DATAMUNGE_NN_FLOAT64, patches, 0, 1, 0, NULL));
}

/** @brief Verify grouped channel multipliers and both depthwise adjoints. */
static void depthwise(void) {
  const int64_t shape[] = {2, 1, 2, 2}, filter_shape[] = {1, 1, 1, 4}, unit[] = {1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 2, DATAMUNGE_NN_CONV_VALID};
  datamunge_nn_ConvGeometry      plan;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){shape, 4},
      (datamunge_nn_ShapeSpan){filter_shape, 4},
      2,
      options,
      "depthwise",
      &plan));
  const float input[] = {1, 2, 3, 4, 5, 6, 7, 8}, filter[] = {2, 3, 4, 5};
  float       dy[16], result[16];
  for (int i = 0; i < 16; ++i)
    dy[i] = 1.0f;
  CHECK_OK(datamunge_nn_set_num_threads(3));
  CHECK_OK(datamunge_nn_depthwise_2d(
      &plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_FORWARD, input, filter, result));
  for (int i = 0; i < 16; ++i)
    CHECK(result[i] == input[i / 2] * filter[i % 4]);
  CHECK_OK(datamunge_nn_depthwise_2d(
      &plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_INPUT_GRADIENT, filter, dy, result));
  for (int i = 0; i < 8; ++i)
    CHECK(result[i] == (i % 2 ? 9.0f : 5.0f));
  float gradient[4];
  CHECK_OK(datamunge_nn_depthwise_2d(
      &plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT, input, dy, gradient));
  CHECK(gradient[0] == 16 && gradient[1] == 16 && gradient[2] == 20 && gradient[3] == 20);
  CHECK_OK(datamunge_nn_set_num_threads(1));
  CHECK_OK(datamunge_nn_depthwise_2d(
      &plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_FILTER_GRADIENT, input, dy, result));
  CHECK(memcmp(gradient, result, sizeof gradient) == 0);
  CHECK_STATUS(
      datamunge_nn_depthwise_2d(
          &plan, DATAMUNGE_NN_INT32, DATAMUNGE_NN_DEPTHWISE_FORWARD, input, filter, result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_depthwise_2d(
          &plan, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_DEPTHWISE_FORWARD, input, filter, NULL),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Compare both ranks of the ordinary driver with independently computed adjoints. */
static void cpu_drivers(void) {
  const int64_t                  unit[]   = {1, 1, 1};
  const int64_t                  image2[] = {1, 1, 3, 1}, filter2[] = {1, 2, 1, 1};
  const int64_t                  image3[] = {1, 3, 1, 1, 1}, filter3[] = {2, 1, 1, 1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
  const double                   x[] = {1, -2, 3}, f[] = {2, -1}, dy[] = {2, 3};
  double                         y[2], dx[3], df[2];
  CHECK_OK(datamunge_nn_set_num_threads(2));
  for (size_t axes = 2; axes <= 3; ++axes) {
    const datamunge_nn_ShapeSpan image  = {axes == 2 ? image2 : image3, axes + 2};
    const datamunge_nn_ShapeSpan filter = {axes == 2 ? filter2 : filter3, axes + 2};
    datamunge_nn_ConvGeometry    g;
    CHECK_OK(datamunge_nn_conv_geometry(image, filter, axes, options, "conv", &g));
    CHECK_OK(
        datamunge_nn_conv_cpu(&g, axes, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_CONV_FORWARD, x, f, y));
    CHECK(y[0] == 4 && y[1] == -7);
    CHECK_OK(datamunge_nn_conv_cpu(
        &g, axes, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_CONV_INPUT_GRADIENT, f, dy, dx));
    CHECK(dx[0] == 4 && dx[1] == 4 && dx[2] == -3);
    CHECK_OK(datamunge_nn_conv_cpu(
        &g, axes, DATAMUNGE_NN_FLOAT64, DATAMUNGE_NN_CONV_FILTER_GRADIENT, x, dy, df));
    CHECK(df[0] == -4 && df[1] == 5);
  }
  CHECK_OK(datamunge_nn_set_num_threads(1));
}

/** @brief Exercise optional fused adjoints, accumulation and interleaved channel bands. */
static void cpu_fused(void) {
  const int64_t                  dims[] = {1, 1, 3, 1}, filter[] = {1, 2, 1, 1}, unit[] = {1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){dims, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv",
      &g));
  const float x[] = {1, -2, 3}, f[] = {2, -1}, bias = 1;
  float       y[] = {99, 0, 98, 0, 97}, dy[] = {2, 99, 98, 3, 98, 97};
  CHECK_OK(datamunge_nn_conv_bias_relu_cpu(&g, DATAMUNGE_NN_FLOAT32, x, f, &bias, y + 1, 2));
  CHECK(y[0] == 99 && y[1] == 5 && y[2] == 98 && y[3] == 0 && y[4] == 97);
  float dx[] = {10, 20, 30}, df[2], db;
  CHECK_OK(datamunge_nn_conv_bias_relu_grad_cpu(
      &g, DATAMUNGE_NN_FLOAT32, x, f, y + 1, 2, dy, 3, dx, true, df, &db));
  CHECK(dx[0] == 14 && dx[1] == 18 && dx[2] == 30);
  CHECK(df[0] == 2 && df[1] == -4 && db == 2);
  CHECK_OK(datamunge_nn_conv_bias_relu_grad_cpu(
      &g, DATAMUNGE_NN_FLOAT32, NULL, NULL, y + 1, 2, dy, 3, NULL, false, NULL, &db));
  CHECK(db == 2);
  CHECK_STATUS(
      datamunge_nn_conv_bias_relu_cpu(&g, DATAMUNGE_NN_FLOAT32, x, f, &bias, y, 0),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief An empty activation gradient contributes zero to a nonempty filter. */
static void empty_filter_gradient(void) {
  const int64_t                  dims[] = {1, 1, 2, 1}, filter[] = {1, 3, 1, 1}, unit[] = {1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, NULL, 1, DATAMUNGE_NN_CONV_VALID};
  datamunge_nn_ConvGeometry      g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){dims, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv",
      &g));
  float x[] = {1, 2}, df[] = {3, 4, 5};
  CHECK_OK(datamunge_nn_conv_cpu(
      &g, 2, DATAMUNGE_NN_FLOAT32, DATAMUNGE_NN_CONV_FILTER_GRADIENT, x, NULL, df));
  CHECK(df[0] == 0 && df[1] == 0 && df[2] == 0);
}

/** @brief Padding can produce a fused activation and bias gradient from an empty image. */
static void padded_empty_image(void) {
  const int64_t dims[] = {1, 1, 0, 1}, filter[] = {1, 2, 1, 1}, unit[] = {1, 1};
  const int64_t padding[] = {0, 0, 1, 1};
  const datamunge_nn_ConvOptions options = {unit, unit, padding, 1, DATAMUNGE_NN_CONV_EXPLICIT};
  datamunge_nn_ConvGeometry g;
  CHECK_OK(datamunge_nn_conv_geometry(
      (datamunge_nn_ShapeSpan){dims, 4},
      (datamunge_nn_ShapeSpan){filter, 4},
      2,
      options,
      "conv",
      &g));
  CHECK(g.oh == 1 && g.ow == 1);
  const float f[] = {1, 2}, bias = 3, dy = 7;
  float y, df[2], db;
  CHECK_OK(datamunge_nn_conv_bias_relu_cpu(&g, DATAMUNGE_NN_FLOAT32, NULL, f, &bias, &y, 1));
  CHECK(y == 3);
  CHECK_OK(datamunge_nn_conv_bias_relu_grad_cpu(
      &g, DATAMUNGE_NN_FLOAT32, NULL, NULL, &y, 1, &dy, 1, NULL, false, df, &db));
  CHECK(df[0] == 0 && df[1] == 0 && db == 7);
}

/** @brief Average only in-bounds cells and accumulate overlapping gradients. */
static void average_pool_cpu(void) {
  const int64_t input2[] = {1, 1, 3, 1}, window2[] = {1, 3}, stride2[] = {1, 2};
  const int64_t input3[] = {1, 3, 1, 1, 1}, window3[] = {2, 1, 1}, stride3[] = {1, 1, 1};
  const double input[] = {2, 4, 9}, gradient[] = {2, 6};
  double output[2], adjoint[3];
  datamunge_nn_ConvGeometry g;
  CHECK_OK(datamunge_nn_set_num_threads(2));
  for (size_t axes = 2; axes <= 3; ++axes) {
    const bool volume = axes == 3;
    CHECK_OK(datamunge_nn_pool_geometry(
        (datamunge_nn_ShapeSpan){volume ? input3 : input2, axes + 2},
        volume ? window3 : window2, volume ? stride3 : stride2, axes,
        volume ? DATAMUNGE_NN_CONV_VALID : DATAMUNGE_NN_CONV_SAME, "average pooling", &g));
    CHECK_OK(datamunge_nn_avg_pool_cpu(&g, axes, DATAMUNGE_NN_FLOAT64, false, input, output));
    CHECK(output[0] == 3 && output[1] == 6.5);
    CHECK_OK(datamunge_nn_avg_pool_cpu(&g, axes, DATAMUNGE_NN_FLOAT64, true, gradient, adjoint));
    CHECK(adjoint[0] == 1 && adjoint[1] == 4 && adjoint[2] == 3);
  }
  CHECK_OK(datamunge_nn_set_num_threads(1));
  CHECK_OK(datamunge_nn_pool_geometry(
      (datamunge_nn_ShapeSpan){input2, 4}, (const int64_t[]){1, 4}, stride2, 2,
      DATAMUNGE_NN_CONV_VALID, "average pooling", &g));
  CHECK_OK(datamunge_nn_avg_pool_cpu(&g, 2, DATAMUNGE_NN_FLOAT64, false, input, NULL));
  CHECK_OK(datamunge_nn_avg_pool_cpu(&g, 2, DATAMUNGE_NN_FLOAT64, true, NULL, adjoint));
  CHECK(adjoint[0] == 0 && adjoint[1] == 0 && adjoint[2] == 0);
}

/** @brief Exercise both switch formats, duplicate gradients and first-tap ties. */
static void maximum_pool_cpu(void) {
  const int64_t input2[] = {2, 1, 3, 1}, window2[] = {1, 2}, stride2[] = {1, 1};
  const int64_t input3[] = {2, 3, 1, 1, 1}, window3[] = {2, 1, 1}, stride3[] = {1, 1, 1};
  const float   values[] = {1, 4, 1, -2, -2, -2}, seed[] = {2, 3, 5, 7};
  float         maximum[4], gradient[6], gathered[4];
  int64_t       index[4];
  uint8_t       taps[4];
  datamunge_nn_ConvGeometry g;
  CHECK_OK(datamunge_nn_set_num_threads(2));
  for (size_t axes = 2; axes <= 3; ++axes) {
    const bool volume = axes == 3;
    CHECK_OK(datamunge_nn_pool_geometry(
        (datamunge_nn_ShapeSpan){volume ? input3 : input2, axes + 2},
        volume ? window3 : window2,
        volume ? stride3 : stride2,
        axes,
        DATAMUNGE_NN_CONV_VALID,
        "max pooling",
        &g));
    CHECK_OK(
        datamunge_nn_max_pool_cpu(&g, axes, DATAMUNGE_NN_FLOAT32, values, maximum, index, NULL));
    CHECK(maximum[0] == 4 && maximum[1] == 4 && maximum[2] == -2 && maximum[3] == -2);
    CHECK(index[0] == 1 && index[1] == 1 && index[2] == 3 && index[3] == 4);
    CHECK_OK(datamunge_nn_max_pool_route_cpu(
        2, 3, 2, DATAMUNGE_NN_FLOAT32, false, index, seed, gradient));
    CHECK(gradient[0] == 0 && gradient[1] == 5 && gradient[2] == 0);
    CHECK(gradient[3] == 5 && gradient[4] == 7 && gradient[5] == 0);
    CHECK_OK(datamunge_nn_max_pool_route_cpu(
        2, 3, 2, DATAMUNGE_NN_FLOAT32, true, index, gradient, gathered));
    CHECK(gathered[0] == 5 && gathered[1] == 5 && gathered[2] == 5 && gathered[3] == 7);
    if (!volume) {
      CHECK_OK(
          datamunge_nn_max_pool_cpu(&g, axes, DATAMUNGE_NN_FLOAT32, values, maximum, NULL, taps));
      CHECK(taps[0] == 1 && taps[1] == 0 && taps[2] == 0 && taps[3] == 0);
      CHECK_OK(datamunge_nn_max_pool_tap_grad_cpu(&g, DATAMUNGE_NN_FLOAT32, taps, seed, gradient));
      CHECK(gradient[0] == 0 && gradient[1] == 5 && gradient[2] == 0);
      CHECK(gradient[3] == 5 && gradient[4] == 7 && gradient[5] == 0);
    }
  }
  CHECK_OK(datamunge_nn_set_num_threads(1));
  index[1] = -1;
  CHECK_OK(datamunge_nn_max_pool_route_cpu(
      2, 3, 2, DATAMUNGE_NN_FLOAT32, true, index, gradient, gathered));
  CHECK(gathered[1] == 0);
  index[1] = 4;
  CHECK_STATUS(
      datamunge_nn_max_pool_route_cpu(2, 3, 2, DATAMUNGE_NN_FLOAT32, false, index, seed, gradient),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(gradient[1] == 5 && gradient[4] == 7);
  const datamunge_nn_ShapeSpan shape   = {input2, 4};
  int64_t                      local[] = {1, 1, 0, 1};
  CHECK_OK(datamunge_nn_max_unpool_indices(shape, 4, false, local));
  CHECK(local[0] == 1 && local[1] == 1 && local[2] == 3 && local[3] == 4);
  CHECK_OK(datamunge_nn_max_unpool_indices(shape, 4, true, local));
  CHECK_OK(
      datamunge_nn_max_pool_route_cpu(2, 3, 2, DATAMUNGE_NN_FLOAT32, false, local, seed, gradient));
  CHECK(gradient[1] == 5 && gradient[3] == 5 && gradient[4] == 7);
  int64_t invalid[] = {0, 1, 2, INT64_MAX};
  CHECK_STATUS(
      datamunge_nn_max_unpool_indices(shape, 4, false, invalid), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(invalid[2] == 2 && invalid[3] == INT64_MAX);

  const int64_t tiled[] = {1, 2, 4, 2}, pair[] = {2, 2};
  const float   special[] = {NAN, -0.0f, 6, 0, 1, -9, 8, -3, 4, -1, 7, -1, 8, -3, 2, -4};
  CHECK_OK(datamunge_nn_pool_geometry(
      (datamunge_nn_ShapeSpan){tiled, 4},
      pair,
      pair,
      2,
      DATAMUNGE_NN_CONV_VALID,
      "max pooling",
      &g));
  CHECK_OK(datamunge_nn_max_pool_cpu(&g, 2, DATAMUNGE_NN_FLOAT32, special, maximum, NULL, taps));
  CHECK(isnan(maximum[0]) && maximum[1] == 0 && signbit(maximum[1]));
  CHECK(maximum[2] == 8 && maximum[3] == -3);
  CHECK(taps[0] == 0 && taps[1] == 0 && taps[2] == 1 && taps[3] == 1);
}

/** @brief Check saved sample variance, population normalization and empty rows. */
static void batch_norm_cpu(void) {
  const double x[] = {1, 2, 3, 6}, gamma[] = {2, 1}, beta[] = {1, -3}, seed[] = {1, 2, 3, 4};
  double       y[4], mean[2], variance[2], inv[2], dx[4], dg[2], db[2];
  CHECK_OK(datamunge_nn_batch_norm_train_cpu(
      2, 2, DATAMUNGE_NN_FLOAT64, 0, x, gamma, beta, y, mean, variance, inv));
  CHECK(y[0] == -1 && y[1] == -4 && y[2] == 3 && y[3] == -2);
  CHECK(mean[0] == 2 && mean[1] == 4 && variance[0] == 2 && variance[1] == 8);
  CHECK(inv[0] == 1 && inv[1] == 0.5);
  CHECK_OK(datamunge_nn_batch_norm_grad_cpu(
      2, 2, DATAMUNGE_NN_FLOAT64, x, gamma, mean, inv, seed, dx, dg, db));
  CHECK(dx[0] == 0 && dx[1] == 0 && dx[2] == 0 && dx[3] == 0);
  CHECK(dg[0] == 2 && dg[1] == 2 && db[0] == 4 && db[1] == 6);
  CHECK_OK(datamunge_nn_batch_norm_train_cpu(
      0, 2, DATAMUNGE_NN_FLOAT64, 4, NULL, gamma, beta, NULL, mean, variance, inv));
  CHECK(mean[0] == 0 && mean[1] == 0 && variance[0] == 0 && variance[1] == 0);
  CHECK(inv[0] == 0.5 && inv[1] == 0.5);
  CHECK_OK(datamunge_nn_batch_norm_grad_cpu(
      0, 2, DATAMUNGE_NN_FLOAT64, NULL, gamma, mean, inv, NULL, NULL, dg, db));
  CHECK(dg[0] == 0 && dg[1] == 0 && db[0] == 0 && db[1] == 0);
  CHECK_STATUS(
      datamunge_nn_batch_norm_train_cpu(
          2, 2, DATAMUNGE_NN_FLOAT64, 1, NULL, gamma, beta, y, mean, variance, inv),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Exercise padded chunk storage and the deterministic ordered merge. */
static void batch_norm_parallel(void) {
  enum { rows = 128, channels = 130 };
  float x[rows * channels], y[rows * channels], dx[rows * channels];
  float gamma[channels], beta[channels], mean[channels], variance[channels], inv[channels];
  float dg[channels], db[channels];
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < channels; ++c)
      x[r * channels + c] = r % 2 ? 3 : 1;
  for (int c = 0; c < channels; ++c) {
    gamma[c] = 2;
    beta[c]  = 1;
  }
  CHECK_OK(datamunge_nn_set_num_threads(3));
  CHECK_OK(datamunge_nn_batch_norm_train_cpu(
      rows, channels, DATAMUNGE_NN_FLOAT32, 0, x, gamma, beta, y, mean, variance, inv));
  CHECK_OK(datamunge_nn_batch_norm_grad_cpu(
      rows, channels, DATAMUNGE_NN_FLOAT32, x, gamma, mean, inv, x, dx, dg, db));
  CHECK_OK(datamunge_nn_set_num_threads(1));
  for (int c = 0; c < channels; ++c) {
    CHECK(mean[c] == 2 && variance[c] == (float)(128.0 / 127.0) && inv[c] == 1);
    CHECK(dg[c] == 128 && db[c] == 256);
  }
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < channels; ++c)
      CHECK(y[r * channels + c] == (r % 2 ? 3 : -1) && dx[r * channels + c] == 0);
}

int main(void) {
  axes();
  convolution();
  transpose();
  pooling();
  patch_dense_line();
  patch_tile();
  patch_volume();
  patch_empty();
  depthwise();
  cpu_drivers();
  cpu_fused();
  empty_filter_gradient();
  padded_empty_image();
  average_pool_cpu();
  maximum_pool_cpu();
  batch_norm_cpu();
  batch_norm_parallel();
  return check_finish();
}
