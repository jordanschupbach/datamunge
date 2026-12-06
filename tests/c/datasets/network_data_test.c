/** @file network_data_test.c
 *  @brief Native GML topology mapping and bounded ingress. */
#include <datamunge/datasets/network_data.h>
#include "../../../src/datamunge/datasets/network_data_impl.h"
#include "../check.h"

/** @brief Observable effects of the cache services. */
typedef struct Cache {
  char events[8];
  size_t used;
  bool present;
  bool corrupt;
  bool extract_missing;
} Cache;

/** @brief Keep a bounded trace of service calls. */
static void log_event(Cache* cache, char event) {
  CHECK(cache->used < sizeof cache->events - 1);
  if (cache->used < sizeof cache->events - 1) cache->events[cache->used++] = event;
}

/** @brief Verify the archive fingerprint passed to acquisition. */
static datamunge_status acquire(void* context, const datamunge_datasets_KarateSource* source) {
  log_event((Cache*)context, 'F');
  CHECK_STR(source->archive_name, "karate.zip");
  CHECK(source->archive_bytes == 970 && strlen(source->archive_sha) == 64);
  return DATAMUNGE_OK;
}

/** @brief Report a healthy, missing or corrupt member. */
static datamunge_status member(void* context, const char* name, const char* sha, bool* present) {
  Cache* cache = (Cache*)context;
  const bool graph = strcmp(name, "karate.gml") == 0;
  log_event(cache, graph ? 'G' : 'R');
  CHECK(strlen(sha) == 64);
  if (!graph) CHECK_STR(name, "karate.txt");
  if (graph && cache->corrupt) return datamunge_error(DATAMUNGE_IO_ERROR, "changed cached member");
  *present = cache->present;
  return DATAMUNGE_OK;
}

/** @brief Populate the cache unless simulating an incomplete extraction. */
static datamunge_status extract(void* context, const datamunge_datasets_KarateSource* source) {
  Cache* cache = (Cache*)context;
  log_event(cache, 'X');
  CHECK(source->unpacked_limit == 16384);
  cache->present = !cache->extract_missing;
  return DATAMUNGE_OK;
}

/** @brief Check all acquisition branches, including the corrupt cache stop. */
static void cache_check(void) {
  const datamunge_datasets_KarateCacheOps ops = {acquire, member, extract};
  Cache cache = {0};
  CHECK_OK(datamunge_datasets_karate_prepare(&ops, &cache));
  CHECK_STR(cache.events, "FGRXGR");
  cache = (Cache){.present = true};
  CHECK_OK(datamunge_datasets_karate_prepare(&ops, &cache));
  CHECK_STR(cache.events, "FGRGR");
  cache = (Cache){.present = true, .corrupt = true};
  CHECK_STATUS(datamunge_datasets_karate_prepare(&ops, &cache), DATAMUNGE_IO_ERROR);
  CHECK_STR(cache.events, "FG");
  cache = (Cache){.extract_missing = true};
  CHECK_STATUS(datamunge_datasets_karate_prepare(&ops, &cache), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(cache.events, "FGRXG");
}

/** @brief Ensure a malformed document is rejected without publishing a graph. */
static void rejects(const char* text, datamunge_status status, const char* message) {
  datamunge_datasets_GMLGraph* graph = NULL;
  CHECK_STATUS(datamunge_datasets_GMLGraph_parse(datamunge_text_of(text), (datamunge_datasets_GMLLimits){0},
                                                 &graph), status);
  CHECK_STR(datamunge_last_error(), message);
  CHECK(graph == NULL);
  datamunge_datasets_GMLGraph_free(graph);
}

/** @brief Test optional integration against the already verified original cache. */
static void cached_karate(const char* root) {
  if (!root) return;
  char path[4096];
  const int length = snprintf(path, sizeof path, "%s/karate.gml", root);
  CHECK(length > 0 && (size_t)length < sizeof path);
  if (length <= 0 || (size_t)length >= sizeof path) return;
  datamunge_datasets_GMLGraph* graph = NULL;
  CHECK_OK(datamunge_datasets_read_karate_gml(path, &graph));
  const datamunge_datasets_GMLView view = datamunge_datasets_GMLGraph_view(graph);
  CHECK(!view.directed && view.vertex_count == 34 && view.edge_count == 78);
  for (size_t i = 0; i < view.vertex_count; ++i) CHECK(view.node_ids[i] == (int64_t)(i + 1));
  size_t degree[34] = {0};
  for (size_t i = 0; i < view.edge_count; ++i) {
    const datamunge_datasets_GMLEdge edge = view.edges[i];
    CHECK(edge.source < 34 && edge.target < 34);
    if (edge.source < 34 && edge.target < 34) {
      ++degree[edge.source];
      ++degree[edge.target];
    }
  }
  CHECK(degree[0] == 16 && degree[33] == 17);
  datamunge_datasets_GMLGraph_free(graph);
  graph = NULL;
  CHECK_STATUS(datamunge_datasets_GMLGraph_read(path, (datamunge_datasets_GMLLimits){64, 0, 0},
                                                &graph), DATAMUNGE_LENGTH_ERROR);
  CHECK(graph == NULL);
  datamunge_datasets_GMLGraph_free(graph);
}

int main(int argc, char** argv) {
  const datamunge_text input = datamunge_text_of(
      "title \"quoted \\\" [ ]\" # comment\ngraph [directed 1 "
      "node [id 9 graphics [ x 2 ]] node [id -9223372036854775808] "
      "node [id 9223372036854775807] edge [source 9 target -9223372036854775808] "
      "edge [source 9 target -9223372036854775808] edge [source 9 target 9] ]");
  datamunge_datasets_GMLGraph* graph = NULL;
  CHECK_OK(datamunge_datasets_GMLGraph_parse(input, (datamunge_datasets_GMLLimits){input.size, 3, 3}, &graph));
  const datamunge_datasets_GMLView view = datamunge_datasets_GMLGraph_view(graph);
  CHECK(view.directed && view.vertex_count == 3 && view.edge_count == 3);
  if (view.vertex_count == 3 && view.edge_count == 3) {
    CHECK(view.node_ids[0] == INT64_MIN && view.node_ids[1] == 9 && view.node_ids[2] == INT64_MAX);
    CHECK(view.edges[0].source == 1 && view.edges[0].target == 0);
    CHECK(view.edges[1].source == 1 && view.edges[1].target == 0);
    CHECK(view.edges[2].source == 1 && view.edges[2].target == 1);
  }
  datamunge_datasets_GMLGraph_free(graph);
  CHECK_STATUS(datamunge_datasets_GMLGraph_parse(input, (datamunge_datasets_GMLLimits){input.size - 1, 0, 0},
                                                 &graph), DATAMUNGE_LENGTH_ERROR);
  CHECK(graph == NULL);
  CHECK_STATUS(datamunge_datasets_GMLGraph_parse(input, (datamunge_datasets_GMLLimits){0, 2, 0},
                                                 &graph), DATAMUNGE_LENGTH_ERROR);
  CHECK(graph == NULL);
  CHECK_STATUS(datamunge_datasets_GMLGraph_parse(input, (datamunge_datasets_GMLLimits){0, 0, 2},
                                                 &graph), DATAMUNGE_LENGTH_ERROR);
  CHECK(graph == NULL);
  rejects("graph [ node [ id 1 ] node [ id 1 ] ]", DATAMUNGE_INVALID_ARGUMENT, "GML: duplicate node ids");
  rejects("graph [ node [ id +1 ] ]", DATAMUNGE_INVALID_ARGUMENT, "GML: invalid integer");
  rejects("graph [ node [ id 9223372036854775808 ] ]", DATAMUNGE_LENGTH_ERROR, "GML: int64 capacity");
  rejects("graph [ node [ id -9223372036854775809 ] ]", DATAMUNGE_LENGTH_ERROR, "GML: int64 capacity");
  rejects("graph [ node [ id 1.5 ] ]", DATAMUNGE_INVALID_ARGUMENT, "GML: invalid integer");
  rejects("graph [ edge [source 1 target 2] ]", DATAMUNGE_INVALID_ARGUMENT, "GML: edge references unknown node");
  rejects("graph [ ignored [a [ b 1 ]", DATAMUNGE_INVALID_ARGUMENT, "GML: unclosed list");
  rejects("graph [ ignored \"text\\", DATAMUNGE_INVALID_ARGUMENT, "GML: unterminated string");

  char deep[20032] = "graph [ extra ";
  size_t len = strlen(deep);
  memset(deep + len, '[', 10000);
  len += 10000;
  memset(deep + len, ']', 10000);
  len += 10000;
  deep[len++] = ']';
  CHECK_OK(datamunge_datasets_GMLGraph_parse(datamunge_text_n(deep, len), (datamunge_datasets_GMLLimits){0}, &graph));
  CHECK(datamunge_datasets_GMLGraph_view(graph).vertex_count == 0);
  datamunge_datasets_GMLGraph_free(graph);
  cache_check();
  if (argc > 1) cached_karate(argv[1]);
  return check_finish();
}
