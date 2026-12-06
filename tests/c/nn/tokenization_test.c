#include <datamunge/base/alloc.h>
#include <datamunge/nn/tokenization.h>

#include "../check.h"

/** @brief Compare successive tokens with a length-delimited fixture. */
typedef struct Tokens {
  const datamunge_text* expected;
  size_t count, seen;
} Tokens;

static datamunge_status expect_token(void* context, datamunge_text token) {
  Tokens* tokens = context;
  if (tokens->seen >= tokens->count) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "extra token");
  const datamunge_text expected = tokens->expected[tokens->seen++];
  CHECK(token.size == expected.size);
  if (expected.size == token.size) CHECK(!memcmp(token.data, expected.data, token.size));
  return DATAMUNGE_OK;
}

static datamunge_status stop_token(void* context, datamunge_text token) {
  (void)context;
  (void)token;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "stop splitting");
}

static void splitting(void) {
  const datamunge_text input = datamunge_text_n("a\0\xc3\xa9", 4);
  const datamunge_text scalars[] = {{"a", 1}, {"\0", 1}, {"\xc3\xa9", 2}};
  Tokens tokens = {scalars, 3, 0};
  CHECK_OK(datamunge_nn_tokenize_text(input, false, expect_token, &tokens));
  CHECK(tokens.seen == 3);

  const datamunge_text words[] = {{"Hi!", 3}, {"x\xc2\xa0y", 4}, {"end", 3}};
  tokens = (Tokens){words, 3, 0};
  CHECK_OK(datamunge_nn_tokenize_text(datamunge_text_of("\tHi!\r\nx\xc2\xa0y\v\f end "), true, expect_token, &tokens));
  CHECK(tokens.seen == 3);
  CHECK_STATUS(datamunge_nn_tokenize_text(input, false, stop_token, NULL), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "stop splitting");

  tokens.seen = 0;
  CHECK_STATUS(datamunge_nn_tokenize_text(datamunge_text_of("Hi! \xed\xa0\x80"), true, expect_token, &tokens),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid Unicode scalar");
  CHECK(tokens.seen == 0);
  CHECK_STATUS(datamunge_nn_tokenize_text(datamunge_text_of("\xf0x"), false, expect_token, &tokens),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated UTF-8");
}

static void bpe(void) {
  const datamunge_nn_WeightedWord corpus[] = {{{"aaa", 3}, 3}, {{"ab", 2}, 1}, {{"\"", 1}, 1}, {{"\\", 1}, 1}};
  const char serialized[] = "TFLOW_BPE_V1 4 1\n\"\\\"\"\n\"\\\\\"\n\"a\"\n\"b\"\n\"a\" \"a\"\n";
  datamunge_nn_Bpe* model = NULL;
  CHECK_OK(datamunge_nn_Bpe_train(corpus, 4, 1, 2, &model));
  size_t count = 0;
  const datamunge_nn_BpePair* pairs = datamunge_nn_Bpe_merges(model, &count);
  CHECK(count == 1 && pairs && pairs[0].left.size == 1 && pairs[0].right.size == 1);
  if (count && pairs) CHECK(pairs[0].left.data[0] == 'a' && pairs[0].right.data[0] == 'a');

  char* text = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_nn_Bpe_save(model, &text, &size));
  CHECK(size == sizeof(serialized) - 1);
  CHECK_STR(text, serialized);
  datamunge_nn_Bpe_free(model);
  CHECK_OK(datamunge_nn_Bpe_load(datamunge_text_n(text, size), &model));
  datamunge_free(text);

  const datamunge_text expected[] = {{"aa", 2}, {"a", 1}, {"[UNK]", 5}, {"</w>", 4}};
  Tokens tokens = {expected, 4, 0};
  CHECK_OK(datamunge_nn_Bpe_encode_word(model, datamunge_text_of("aaa?"), expect_token, &tokens));
  CHECK(tokens.seen == 4);
  CHECK_OK(datamunge_nn_Bpe_encode_word(model, datamunge_text_n(NULL, 0), expect_token, &tokens));
  datamunge_nn_Bpe_free(model);

  const datamunge_nn_WeightedWord binary = {{"\0", 1}, 1};
  CHECK_OK(datamunge_nn_Bpe_train(&binary, 1, 0, 1, &model));
  CHECK_OK(datamunge_nn_Bpe_save(model, &text, &size));
  CHECK(text && memchr(text, 0, size));
  datamunge_nn_Bpe_free(model);
  CHECK_OK(datamunge_nn_Bpe_load(datamunge_text_n(text, size), &model));
  datamunge_nn_Bpe_free(model);
  datamunge_free(text);

  const datamunge_nn_WeightedWord overflow = {{"aaa", 3}, UINT64_MAX};
  CHECK_STATUS(datamunge_nn_Bpe_train(&overflow, 1, 1, 1, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BPE pair frequency overflow");
  CHECK(model == NULL);
  CHECK_STATUS(datamunge_nn_Bpe_load(datamunge_text_of("TFLOW_BPE_V1 1 1\na\nx a"), &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid BPE merge dependency");
  CHECK_STATUS(datamunge_nn_Bpe_load(datamunge_text_of("TFLOW_BPE_V1 1 0\na\nextra"), &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trailing BPE model data");
}

typedef struct Ids {
  int32_t ids[12];
  size_t count;
} Ids;

static datamunge_status collect_id(void* context, int32_t id) {
  Ids* output = context;
  if (output->count == sizeof(output->ids) / sizeof(output->ids[0])) return DATAMUNGE_LENGTH_ERROR;
  output->ids[output->count++] = id;
  return DATAMUNGE_OK;
}

static void wordpiece(void) {
  const datamunge_text vocab[] = {
      {"[PAD]", 5}, {"[UNK]", 5}, {"a", 1}, {"ab", 2}, {"##b", 3}, {"##\xc3\xa9", 4}, {"##a", 3}};
  datamunge_nn_WordPiece* model = NULL;
  CHECK_OK(datamunge_nn_WordPiece_create(vocab, 7, 4, &model));
  size_t count = 0;
  const datamunge_text* owned = datamunge_nn_WordPiece_vocabulary(model, &count);
  CHECK(count == 7 && owned && owned[5].data != vocab[5].data);
  if (owned && count == 7) CHECK_STR(owned[5].data, vocab[5].data);
  Ids output = {0};
  const int32_t expected[] = {3, 5, 2, 6, 4, 1, 1, 1};
  CHECK_OK(datamunge_nn_WordPiece_encode(
      model, datamunge_text_of("ab\xc3\xa9  aab abad aaaaa A"), true, collect_id, &output));
  CHECK(output.count == sizeof(expected) / sizeof(expected[0]));
  CHECK(!memcmp(output.ids, expected, sizeof(expected)));
  output.count = 0;
  CHECK_OK(datamunge_nn_WordPiece_encode(model, datamunge_text_of("a b"), false, collect_id, &output));
  CHECK(output.count == 1 && output.ids[0] == 1);
  output.count = 0;
  CHECK_STATUS(datamunge_nn_WordPiece_encode(model, datamunge_text_of("ab \xff"), true, collect_id, &output),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(output.count == 0);
  datamunge_nn_WordPiece_free(model);

  const datamunge_text duplicate[] = {vocab[0], vocab[1], vocab[0]};
  CHECK_STATUS(datamunge_nn_WordPiece_create(duplicate, 3, 4, &model), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empty/duplicate WordPiece token");
  CHECK(model == NULL);
}

static void padding(void) {
  const int32_t long_row[] = {2, 0, 9, -1};
  const int32_t short_row[] = {7};
  const datamunge_nn_TokenSequence rows[] = {{long_row, 4}, {NULL, 0}, {short_row, 1}};
  const int32_t expected_ids[] = {2, 0, 9, 0, 0, 0, 7, 0, 0};
  const float expected_mask[] = {1, 1, 1, 0, 0, 0, 1, 0, 0};
  int32_t ids[9];
  float mask[9];
  CHECK_OK(datamunge_nn_pad_tokens(rows, 3, 3, ids, mask));
  CHECK(!memcmp(ids, expected_ids, sizeof(ids)));
  CHECK(!memcmp(mask, expected_mask, sizeof(mask)));
  CHECK_STATUS(datamunge_nn_pad_tokens(rows, 1, 4, ids, mask), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative token ID");
  CHECK_STATUS(datamunge_nn_pad_tokens(rows, 3, SIZE_MAX, ids, mask), DATAMUNGE_LENGTH_ERROR);
}

int main(void) {
  splitting();
  bpe();
  wordpiece();
  padding();
  return check_finish();
}
