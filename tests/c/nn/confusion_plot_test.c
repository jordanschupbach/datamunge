/** @file confusion_plot_test.c
 *  @brief Native confusion SVG geometry, escaping, normalization and file output. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include <datamunge/base/alloc.h>
#include <datamunge/nn/confusion_plot.h>
#include <stdlib.h>
#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "../check.h"

/** @brief A simple two-row count table. */
static const uint64_t* read_row(const void* data, size_t row) {
  return (const uint64_t*)data + row * 2;
}

/** @brief Borrow the same row for a larger matrix, used to test workspace cleanup. */
static const uint64_t* same_row(const void* data, size_t row) {
  (void)row;
  return data;
}

/** @brief Allocation failure injection and live-allocation tracking. */
typedef struct Fail {
  size_t attempts, fail_at, live;
} Fail;

static void* maybe_alloc(size_t size, void* userdata) {
  Fail* f = userdata;
  if (++f->attempts == f->fail_at)
    return NULL;
  void* p = malloc(size);
  if (p)
    ++f->live;
  return p;
}

static void* maybe_realloc(void* p, size_t size, void* userdata) {
  if (!p)
    return maybe_alloc(size, userdata);
  Fail* f = userdata;
  if (++f->attempts == f->fail_at)
    return NULL;
  return realloc(p, size);
}

static void maybe_release(void* p, void* userdata) {
  Fail* f = userdata;
  --f->live;
  free(p);
}

static void test_svg(datamunge_nn_ConfusionMatrixView view) {
  char*                                   svg;
  datamunge_nn_ConfusionMatrixPlotOptions options = datamunge_nn_confusion_plot_defaults();
  CHECK(options.cell_size == 48 && options.font_size == 12 && options.show_values);
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, NULL, &svg));
  CHECK_CONTAINS(svg, "<title id=\"cm-title\">Confusion matrix</title>");
  CHECK_CONTAINS(svg, "data-true=\"0\" data-predicted=\"1\" data-count=\"1\" data-value=\"1\"");
  CHECK_CONTAINS(svg, "data-true=\"1\" data-predicted=\"0\" data-count=\"2\" data-value=\"2\"");
  datamunge_free(svg);

  const char           label[]  = {'c', '&', '<', '\0', '>'};
  const datamunge_text labels[] = {
      datamunge_text_n(label, sizeof label), datamunge_text_of("dog's \"name\"")};
  options.labels        = labels;
  options.label_count   = 2;
  options.title         = datamunge_text_of(" \\one-two three four five six seven eight\n<last>");
  options.normalization = DATAMUNGE_NN_CONFUSION_TRUE;
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg));
  CHECK_CONTAINS(svg, "data-count=\"1\" data-value=\"0.25\"");
  CHECK_CONTAINS(svg, "c&amp;&lt;?&gt;");
  CHECK_CONTAINS(svg, "dog&apos;s &quot;name&quot;");
  CHECK_CONTAINS(svg, ">&lt;last&gt;</text>");
  CHECK_CONTAINS(svg, ">25.0%</text>");
  datamunge_free(svg);

  options.normalization = DATAMUNGE_NN_CONFUSION_PREDICTED;
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg));
  CHECK_CONTAINS(svg, "data-count=\"1\" data-value=\"0.2\"");
  datamunge_free(svg);
  options.normalization = DATAMUNGE_NN_CONFUSION_ALL;
  options.show_values   = false;
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg));
  CHECK_CONTAINS(svg, "data-count=\"1\" data-value=\"0.1\"");
  CHECK(strstr(svg, "10.0%") == NULL);
  datamunge_free(svg);

  options.high_color = datamunge_text_of("red\"<script>");
  CHECK_STATUS(
      datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(svg == NULL);
  CHECK_STR(datamunge_last_error(), "ConfusionMatrix SVG: colors must be #RRGGBB");
  options               = datamunge_nn_confusion_plot_defaults();
  options.normalization = 10;
  CHECK_STATUS(
      datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ConfusionMatrix SVG: unknown normalization");
  options.font_size = NAN;
  CHECK_STATUS(
      datamunge_nn_ConfusionMatrix_to_svg(view, &options, &svg), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ConfusionMatrix SVG: invalid size or class labels");

  const datamunge_nn_ConfusionMatrixView empty = {0};
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(empty, NULL, &svg));
  CHECK(strstr(svg, "data-count=") == NULL);
  CHECK_CONTAINS(svg, "Predicted class");
  datamunge_free(svg);

  const uint64_t full[] = {UINT64_MAX, 0, 0, 0};
  const datamunge_nn_ConfusionMatrixView exact = {full, 2, read_row};
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(exact, NULL, &svg));
  CHECK_CONTAINS(svg, "data-count=\"18446744073709551615\"");
  CHECK_CONTAINS(svg, "text-anchor=\"end\">18446744073709551615</text>");
  datamunge_free(svg);
}

static void test_file(datamunge_nn_ConfusionMatrixView view) {
#if defined(_WIN32)
  wchar_t     directory[MAX_PATH], path[MAX_PATH];
  const DWORD dir_length = GetTempPathW(MAX_PATH, directory);
  if (!dir_length || dir_length >= MAX_PATH || !GetTempFileNameW(directory, L"dmc", 0, path)) {
    CHECK(0);
    return;
  }
#else
  char      path[] = "datamunge-confusion-XXXXXX";
  const int fd     = mkstemp(path);
  CHECK(fd >= 0);
  if (fd < 0)
    return;
  close(fd);
#endif
  CHECK_OK(datamunge_nn_ConfusionMatrix_save_svg(view, NULL, path));
  uint8_t* bytes;
  size_t   size;
  CHECK_OK(datamunge_nn_binary_read(path, SIZE_MAX, &bytes, &size));
  char* svg;
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, NULL, &svg));
  CHECK(size == strlen(svg) && memcmp(bytes, svg, size) == 0);
  datamunge_free(svg);
  datamunge_free(bytes);
#if defined(_WIN32)
  CHECK(DeleteFileW(path));
#else
  CHECK(remove(path) == 0);
#endif
}

static void test_allocation_failures(void) {
  const uint64_t                          zeros[65] = {0};
  const datamunge_nn_ConfusionMatrixView  view      = {zeros, 65, same_row};
  datamunge_nn_ConfusionMatrixPlotOptions opts      = datamunge_nn_confusion_plot_defaults();
  opts.normalization                                = DATAMUNGE_NN_CONFUSION_PREDICTED;
  Fail                      fail                    = {0};
  const datamunge_allocator alloc = {maybe_alloc, maybe_realloc, maybe_release, &fail};
  datamunge_set_allocator(&alloc);
  char* svg = NULL;
  CHECK_OK(datamunge_nn_ConfusionMatrix_to_svg(view, &opts, &svg));
  CHECK_CONTAINS(svg, "data-count=\"0\" data-value=\"0\"");
  datamunge_free(svg);
  const size_t attempts = fail.attempts;
  CHECK(attempts >= 8 && fail.live == 0);
  for (size_t i = 1; i <= attempts; ++i) {
    fail = (Fail){.fail_at = i};
    CHECK_STATUS(datamunge_nn_ConfusionMatrix_to_svg(view, &opts, &svg), DATAMUNGE_NO_MEMORY);
    CHECK(svg == NULL && fail.live == 0);
  }
  datamunge_set_allocator(NULL);
}

int main(void) {
  const uint64_t                         counts[] = {3, 1, 2, 4};
  const datamunge_nn_ConfusionMatrixView view     = {counts, 2, read_row};
  test_svg(view);
  test_file(view);
  test_allocation_failures();
  return check_finish();
}
