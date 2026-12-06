#include "../check.h"
#include "../../../src/datamunge/cad/detail/json.h"

#include <datamunge/base/alloc.h>
#include <stdlib.h>
#include <string.h>

static void check_document(const char* input, const char* expected) {
  datamunge_cad_Json root = {0};
  CHECK(datamunge_cad_json_parse(datamunge_text_of(input), &root) == DATAMUNGE_OK);
  char* out = NULL;
  CHECK(datamunge_cad_json_dump(&root, NULL, NULL, &out) == DATAMUNGE_OK);
  CHECK_STR(out, expected);
  datamunge_free(out);
  datamunge_cad_json_free(&root);
  CHECK(root.value.kind == DATAMUNGE_CAD_JSON_NULL && !root.items);
}

typedef struct allocator_state {
  size_t remaining;
  size_t live;
} allocator_state;

static void* limited_allocate(size_t size, void* context) {
  allocator_state* state = context;
  if (!state->remaining) return NULL;
  --state->remaining;
  void* result = malloc(size);
  if (result) ++state->live;
  return result;
}

static void* limited_reallocate(void* pointer, size_t size, void* context) {
  if (!pointer) return limited_allocate(size, context);
  allocator_state* state = context;
  if (!state->remaining) return NULL;
  --state->remaining;
  return realloc(pointer, size);
}

static void limited_release(void* pointer, void* context) {
  allocator_state* state = context;
  --state->live;
  free(pointer);
}

int main(void) {
  check_document("  [null, true, false, 1e+, -0, 003, 1.]\nextra",
                 "[null,true,false,1,0,3,1]");
  check_document("{\"x\":1,\"x\":2,\"nul\\u0000\":\"raw\x01\"}",
                 "{\"x\":1,\"x\":2,\"nul\\u0000\":\"raw\\u0001\"}");
  check_document("\"\\uD83D\\uDE0A\\uDC00\\b\\f\\n\\r\\t\\/\\\\\\\"\"",
                 "\"\xf0\x9f\x98\x8a\xed\xb0\x80\\u0008\\u000c\\n\\r\\t/\\\\\\\"\"");
  check_document("[1e9999,7.120236347223045e-307,1e15,1e-5,5e-324,1.7976931348623157e308]",
                 "[null,7.120236347223045e-307,1e+15,1e-05,5e-324,1.7976931348623157e+308]");
  check_document("[1.0000000000000001e19,1.2345678901234569e20]",
                 "[1e+19,123456789012345683968]");

  const char raw[] = {'"', 'a', '\0', 'b', '"'};
  datamunge_cad_Json root = {0};
  CHECK(datamunge_cad_json_parse(datamunge_text_n(raw, sizeof(raw)), &root) == DATAMUNGE_OK);
  CHECK(root.value.kind == DATAMUNGE_CAD_JSON_STRING && root.value.text.size == 3);
  CHECK(memcmp(root.value.text.data, raw + 1, 3) == 0);
  datamunge_cad_json_free(&root);

  root.value.number = -37.0;
  const char* malformed[] = {"", "{", "[1,]", "{\"x\" 1}", "{\"x\": \"\\invalid\"}", "[truex]"};
  for (size_t i = 0; i < sizeof(malformed) / sizeof(malformed[0]); ++i) {
    CHECK(datamunge_cad_json_parse(datamunge_text_of(malformed[i]), &root) == DATAMUNGE_INVALID_ARGUMENT);
    CHECK(root.value.number == -37.0);
  }

  const datamunge_text input = datamunge_text_of("{\"array\":[1,\"\\uD83D\\uDE0A\"],\"dup\":5,\"dup\":6}");
  allocator_state state = {0};
  const datamunge_allocator limited = {limited_allocate, limited_reallocate, limited_release, &state};
  datamunge_set_allocator(&limited);
  for (size_t limit = 0; limit <= 32; ++limit) {
    state.remaining = limit;
    const datamunge_status status = datamunge_cad_json_parse(input, &root);
    if (status == DATAMUNGE_OK) {
      char* out = NULL;
      CHECK(root.value.count == 3 && root.items[0].node.value.count == 2);
      CHECK(root.items[1].node.value.number == 5 && root.items[2].node.value.number == 6);
      const datamunge_status written = datamunge_cad_json_dump(&root, NULL, NULL, &out);
      CHECK(written == DATAMUNGE_OK || written == DATAMUNGE_NO_MEMORY);
      datamunge_free(out);
      datamunge_cad_json_free(&root);
    } else {
      CHECK(status == DATAMUNGE_NO_MEMORY);
    }
    CHECK(state.live == 0);
  }
  datamunge_set_allocator(NULL);
  return check_finish();
}
