/** @file game_json_test.c
 *  @brief C tests for the private src/datamunge/game/json.h. */
#include "../../../src/datamunge/game/json.h"

#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

/** @brief Parses a string literal. */
#define PARSE(s, out) datamunge_game_detail_json_parse((s), sizeof(s) - 1, (out))

int main(void) {
  datamunge_game_detail_Json j;
  double d = 0.0;
  uint64_t u = 0;
  char* q = NULL;
  size_t qn = 0;

  CHECK_OK(PARSE(" {\"b\": [1, -2.5e3, true, null], \"a\": \"x\\u00e9\\ud83d\\ude00\", \"c\": {}} ", &j));
  CHECK(j.kind == DATAMUNGE_GAME_JSON_OBJECT && j.count == 3);
  CHECK(j.key_sizes[0] == 1 && j.keys[0][0] == 'b' && j.keys[1][0] == 'a');
  CHECK(j.items[0].kind == DATAMUNGE_GAME_JSON_ARRAY && j.items[0].count == 4);
  CHECK_STR(j.items[0].items[1].text, "-2.5e3");
  CHECK(j.items[0].items[2].kind == DATAMUNGE_GAME_JSON_BOOLEAN && j.items[0].items[2].boolean == 1);
  CHECK(j.items[0].items[3].kind == DATAMUNGE_GAME_JSON_NULL);
  CHECK(j.items[1].kind == DATAMUNGE_GAME_JSON_STRING && j.items[1].text_size == 7);
  CHECK(memcmp(j.items[1].text, "x\xc3\xa9\xf0\x9f\x98\x80", 7) == 0);
  CHECK(j.items[2].kind == DATAMUNGE_GAME_JSON_OBJECT && j.items[2].count == 0);
  datamunge_game_detail_Json_free(&j);
  CHECK(j.items == NULL);
  datamunge_game_detail_Json_free(NULL);

  CHECK_OK(PARSE("\"a\\u0000b\"", &j));
  CHECK(j.text_size == 3 && j.text[1] == '\0');
  datamunge_game_detail_Json_free(&j);

  CHECK_STATUS(PARSE("[1,]", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid scene JSON at byte 3");
  CHECK_STATUS(PARSE("01", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid scene JSON at byte 1");
  CHECK_STATUS(PARSE("", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid scene JSON at byte 0");
  CHECK_STATUS(PARSE("\"\\ud800x\"", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(PARSE("{\"a\":1,\"a\":2}", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "duplicate scene JSON key");
  CHECK_STATUS(PARSE("\"\xc3\"", &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated UTF-8 in scene string");
  {
    char deep[200];
    memset(deep, '[', 65);
    memset(deep + 65, ']', 65);
    CHECK_OK(datamunge_game_detail_json_parse(deep, 130, &j));
    datamunge_game_detail_Json_free(&j);
    memset(deep, '[', 66);
    memset(deep + 66, ']', 66);
    CHECK_STATUS(datamunge_game_detail_json_parse(deep, 132, &j), DATAMUNGE_LENGTH_ERROR);
    CHECK_STR(datamunge_last_error(), "scene JSON nesting or value limit exceeded");
  }
  CHECK_OK(datamunge_game_detail_json_check_size(DATAMUNGE_GAME_JSON_MAX_BYTES));
  CHECK_STATUS(datamunge_game_detail_json_check_size(DATAMUNGE_GAME_JSON_MAX_BYTES + 1), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "scene JSON exceeds 16 MiB");

  CHECK_OK(datamunge_game_detail_json_number("-2.5e3", 6, &d));
  CHECK(d == -2500.0);
  CHECK_OK(datamunge_game_detail_json_number("4.9e-324", 8, &d));
  CHECK(d > 0.0);
  CHECK_STATUS(datamunge_game_detail_json_number("1e400", 5, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scene number outside finite range");
  CHECK_STATUS(datamunge_game_detail_json_number("1e-400", 6, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_detail_json_number("inf", 3, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_detail_json_number("+1", 2, &d), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_game_detail_json_integer("18446744073709551615", 20, &u));
  CHECK(u == UINT64_MAX);
  CHECK_STATUS(datamunge_game_detail_json_integer("18446744073709551616", 20, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scene ID must be an exact nonnegative integer token");
  CHECK_STATUS(datamunge_game_detail_json_integer("-1", 2, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_detail_json_integer("1.0", 3, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_game_detail_json_integer("", 0, &u), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_game_detail_json_quote("a\"b\\c\n\x01\xc3\xa9", 9, &q, &qn));
  CHECK_STR(q, "\"a\\\"b\\\\c\\u000a\\u0001\xc3\xa9\"");
  CHECK(qn == strlen(q));
  datamunge_free(q);
  CHECK_STATUS(datamunge_game_detail_json_quote("\xff", 1, &q, &qn), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
