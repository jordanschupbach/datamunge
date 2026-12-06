/** @file citation_graph_test.c
 *  @brief Test native Cora parsing, graph weights, and stratified splits. */
#include <datamunge/datasets/citation_graph.h>
#include "../check.h"

/** @brief Make valid Cora-shaped input with predictable labels and two features per row. */
static void make_content(datamunge_text_buffer* out) {
  char indicators[2 * 1433];
  for (size_t i = 0; i < sizeof indicators; i += 2) {
    indicators[i] = '0';
    indicators[i + 1] = ' ';
  }
  indicators[0] = indicators[2] = '1';
  for (int row = 0; row < 2708; ++row) {
    datamunge_text_appendf(out, "r%d ", row);
    datamunge_text_append(out, datamunge_text_n(indicators, sizeof indicators));
    datamunge_text_appendf(out, "class%d\n", row % 7);
  }
}

/** @brief Verify that all original rows appear once in the correct class block. */
static void check_split(datamunge_datasets_CoraView view) {
  CHECK(view.training_count == 140 && view.test_count == 2568);
  if (view.training_count != 140 || view.test_count != 2568 || view.nodes != 2708) return;
  unsigned char seen[2708] = {0};
  size_t class_sizes[7] = {0};
  for (size_t i = 0; i < view.nodes; ++i) {
    CHECK(view.labels[i] >= 0 && view.labels[i] < 7);
    if (view.labels[i] < 0 || view.labels[i] >= 7) return;
    ++class_sizes[view.labels[i]];
  }
  for (size_t i = 0; i < view.training_count; ++i) {
    const int32_t row = view.training[i];
    CHECK(row >= 0 && (size_t)row < view.nodes);
    if (row < 0 || (size_t)row >= view.nodes) return;
    CHECK(seen[row]++ == 0 && view.labels[row] == (int32_t)(i / 20));
  }
  size_t offset = 0;
  for (size_t group = 0; group < 7; ++group) {
    CHECK(class_sizes[group] > 20);
    if (class_sizes[group] <= 20) return;
    for (size_t i = 20; i < class_sizes[group]; ++i) {
      const int32_t row = view.test[offset++];
      CHECK(row >= 0 && (size_t)row < view.nodes);
      if (row < 0 || (size_t)row >= view.nodes) return;
      CHECK(seen[row]++ == 0 && view.labels[row] == (int32_t)group);
    }
  }
  CHECK(offset == view.test_count);
}

/** @brief Check symmetrization, deduplication, and known nontrivial diagonal weights. */
static void check_small_topology(datamunge_datasets_CoraView view) {
  CHECK(view.nodes == 2708 && view.words == 1433 && view.edges == 2712);
  if (view.nodes != 2708 || view.words != 1433 || view.edges != 2712) return;
  CHECK(view.features[0] == 0.5f && view.features[1] == 0.5f && view.features[2] == 0.0f);
  const int64_t expected[] = {0, 0, 0, 1, 0, 2, 1, 0, 1, 1, 2, 0, 2, 2};
  CHECK(memcmp(view.coordinates, expected, sizeof expected) == 0);
  CHECK_NEAR(view.weights[0], 1.0 / 3.0, 1e-7);
  CHECK_NEAR(view.weights[1], 1.0 / sqrt(6.0), 1e-7);
  CHECK(view.weights[1] == view.weights[2] && view.weights[1] == view.weights[3]);
  CHECK(view.weights[4] == 0.5f && view.weights[6] == 0.5f);
  CHECK(view.coordinates[2 * view.edges - 2] == 2707 && view.coordinates[2 * view.edges - 1] == 2707);
}

int main(void) {
  datamunge_text_buffer content = {0};
  make_content(&content);
  CHECK(!content.failed);
  if (content.failed) {
    datamunge_text_buffer_free(&content);
    return check_finish();
  }
  const datamunge_text table = datamunge_text_n(content.data, content.size);
  const datamunge_text cites = datamunge_text_of("r0 r1\nr1 r0\nr0 r0\nr0 r2\n");
  datamunge_datasets_CoraGraph* graph = NULL;
  CHECK_OK(datamunge_datasets_CoraGraph_parse(table, cites, &graph));
  const datamunge_datasets_CoraView view = datamunge_datasets_CoraGraph_view(graph);
  check_small_topology(view);
  check_split(view);
  datamunge_datasets_CoraGraph_free(graph);

  CHECK_STATUS(datamunge_datasets_CoraGraph_parse(table, datamunge_text_of("r0 missing"), &graph),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "invalid Cora citation");
  CHECK(graph == NULL);
  CHECK_STATUS(datamunge_datasets_CoraGraph_parse(datamunge_text_of("r0 2"), cites, &graph),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "invalid Cora word indicator");
  CHECK(graph == NULL);
  datamunge_datasets_CoraGraph_free(graph);
  datamunge_text_buffer_free(&content);
  return check_finish();
}
