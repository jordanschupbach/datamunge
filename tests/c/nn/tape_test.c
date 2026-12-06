#include <datamunge/base/alloc.h>
#include <datamunge/nn/tape.h>

#include "../check.h"

typedef struct Node {
  uint64_t              sequence;
  datamunge_nn_TapeInfo info;
  struct Node*          inputs[3];
  size_t                count;
} Node;

static void* root(void* user, size_t index) {
  return ((Node**)user)[index];
}

static size_t input_count(void* user, const void* identity) {
  (void)user;
  return ((const Node*)identity)->count;
}

static void* input(void* user, const void* identity, size_t index) {
  (void)user;
  return ((const Node*)identity)->inputs[index];
}

static uint64_t sequence(void* user, const void* identity) {
  (void)user;
  return ((const Node*)identity)->sequence;
}

static datamunge_status describe(void* user, const void* identity, datamunge_nn_TapeInfo* out) {
  (void)user;
  *out = ((const Node*)identity)->info;
  return DATAMUNGE_OK;
}

static void assert_text(datamunge_text actual, datamunge_text expected) {
  CHECK(actual.size == expected.size);
  CHECK(memcmp(actual.data, expected.data, actual.size) == 0);
}

static void
assert_format(const datamunge_nn_Tape* tape, datamunge_nn_TapeFormat format, const char* expected) {
  datamunge_text text = {0};
  CHECK_OK(datamunge_nn_tape_format(tape->nodes, tape->count, format, &text));
  assert_text(text, datamunge_text_of(expected));
  CHECK(text.data[text.size] == '\0');
  datamunge_free((void*)text.data);
}

int main(void) {
  int64_t dims[] = {2, 3};
  Node    leaf_a = {
         .info = {.leaf = true, .named = true, .leaf_name = {"α|\t", 4}, .shape = dims, .rank = 2}};
  Node leaf_b = {.info = {.leaf = true}};
  Node add    = {
         .sequence = 10,
         .info     = {.op = {"Add", 3}},
         .inputs   = {&leaf_a, &leaf_b, &leaf_a},
         .count    = 3};
  Node  mul    = {.sequence = 9, .info = {.op = {"Mul", 3}}, .inputs = {&leaf_b, NULL}, .count = 2};
  Node  output = {.sequence = 11, .info = {.op = {"Sum", 3}}, .inputs = {&add, &mul}, .count = 2};
  Node* roots[]                        = {&add, NULL, &output};
  const datamunge_nn_TapeReader reader = {roots, root, input_count, input, sequence, describe};
  datamunge_nn_Tape             tape   = {0};
  CHECK_OK(datamunge_nn_tape_collect(&reader, 3, &tape));
  CHECK(tape.count == 5);
  const datamunge_nn_TapeNode* nodes = tape.nodes;
  CHECK(nodes[0].sequence_nr == 11 && nodes[4].sequence_nr == 0);
  CHECK(nodes[0].depth == 0 && nodes[1].depth == 1 && nodes[2].depth == 1);
  CHECK(nodes[3].depth == 2 && nodes[4].depth == 2);
  CHECK(
      nodes[1].input_count == 3 && nodes[1].inputs[0] == 4 && nodes[1].inputs[1] == 3 &&
      nodes[1].inputs[2] == 4);
  CHECK(nodes[2].inputs[0] == 3 && nodes[2].inputs[1] == SIZE_MAX);
  assert_text(nodes[3].label, datamunge_text_of("leaf_0"));
  assert_text(nodes[4].label, leaf_a.info.leaf_name);
  dims[0] = 99;
  CHECK(nodes[4].shape[0] == 2 && nodes[4].shape[1] == 3);
  assert_format(
      &tape,
      DATAMUNGE_NN_TAPE_TEXT,
      "Sum_11 [Sum] [] <- Add_10 Mul_9\n"
      "Add_10 [Add] [] <- α|\t leaf_0 α|\t\n"
      "Mul_9 [Mul] [] <- leaf_0 const\n"
      "leaf_0 [Leaf] []\nα|\t [Leaf] [2, 3]\n");
  assert_format(
      &tape,
      DATAMUNGE_NN_TAPE_MARKDOWN,
      "| Node | Operation | Shape | Inputs |\n| :--- | :--- | :--- | :--- |\n"
      "| Sum&#95;11 | Sum | &#91;&#93; | Add&#95;10, Mul&#95;9 |\n"
      "| Add&#95;10 | Add | &#91;&#93; | α&#124;&#9;, leaf&#95;0, α&#124;&#9; |\n"
      "| Mul&#95;9 | Mul | &#91;&#93; | leaf&#95;0, const |\n"
      "| leaf&#95;0 | Leaf | &#91;&#93; |  |\n"
      "| α&#124;&#9; | Leaf | &#91;2, 3&#93; |  |\n");
  assert_format(
      &tape,
      DATAMUNGE_NN_TAPE_DOT,
      "digraph tape {\n  rankdir=BT;\n"
      "  n0 [label=\"Sum_11\\n[]\"];\n  n1 [label=\"Add_10\\n[]\"];\n"
      "  n2 [label=\"Mul_9\\n[]\"];\n  n3 [label=\"leaf_0\\n[]\", shape=box];\n"
      "  n4 [label=\"α|\t\\n[2, 3]\", shape=box];\n"
      "  n1 -> n0;\n  n2 -> n0;\n  n4 -> n1;\n  n3 -> n1;\n  n4 -> n1;\n  n3 -> n2;\n}\n");

  datamunge_nn_TapeLayout layout = {0};
  CHECK_OK(datamunge_nn_tape_layout(nodes, tape.count, &layout));
  CHECK(layout.depth == 2 && layout.width == 2);
  CHECK(layout.x[0] == 1.0 && layout.y[0] == 0.0);
  CHECK(layout.x[1] == 0.5 && layout.x[2] == 1.5 && layout.y[1] == -1.0 && layout.y[2] == -1.0);
  CHECK(layout.x[3] == 1.5 && layout.x[4] == 0.5 && layout.y[3] == -2.0 && layout.y[4] == -2.0);
  datamunge_nn_TapeLayout_free(&layout);
  CHECK(!layout.x && !layout.y);
  datamunge_nn_Tape_free(&tape);
  CHECK(!tape.nodes && !tape.count);

  leaf_a.info.shape = NULL;
  CHECK_STATUS(datamunge_nn_tape_collect(&reader, 3, &tape), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!tape.nodes && !tape.count);
  leaf_a.info.shape = dims;
  leaf_a.inputs[0]  = &output;
  leaf_a.count      = 1;
  CHECK_STATUS(datamunge_nn_tape_collect(&reader, 3, &tape), DATAMUNGE_LOGIC_ERROR);
  CHECK(!tape.nodes && !tape.count);

  CHECK_OK(datamunge_nn_tape_collect(&reader, 0, &tape));
  assert_format(&tape, DATAMUNGE_NN_TAPE_TEXT, "");
  assert_format(
      &tape,
      DATAMUNGE_NN_TAPE_MARKDOWN,
      "| Node | Operation | Shape | Inputs |\n| :--- | :--- | :--- | :--- |\n");
  CHECK(datamunge_nn_tape_layout(NULL, 0, &layout) == DATAMUNGE_INVALID_ARGUMENT);
  const size_t                bad_index = 8;
  const datamunge_nn_TapeNode invalid   = {.inputs = &bad_index, .input_count = 1};
  datamunge_text              text      = {0};
  CHECK(
      datamunge_nn_tape_format(&invalid, 1, DATAMUNGE_NN_TAPE_MARKDOWN, &text) ==
      DATAMUNGE_OUT_OF_RANGE);
  CHECK(datamunge_nn_tape_layout(&invalid, 1, &layout) == DATAMUNGE_OUT_OF_RANGE);
  CHECK(!text.data && !layout.x);

  const datamunge_nn_TapeNode binary = {.leaf = true, .label = {"a\0b", 3}, .op = {"Leaf", 4}};
  CHECK_OK(datamunge_nn_tape_format(&binary, 1, DATAMUNGE_NN_TAPE_TEXT, &text));
  assert_text(text, datamunge_text_n("a\0b [Leaf] []\n", sizeof("a\0b [Leaf] []\n") - 1));
  datamunge_free((void*)text.data);
  return check_finish();
}
