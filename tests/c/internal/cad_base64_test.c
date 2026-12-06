/** @file cad_base64_test.c
 *  @brief Tests standard base64 encoding of CAD data payloads.
 */
#include "../check.h"
#include "../../../src/datamunge/cad/detail/base64.h"

#include <datamunge/base/alloc.h>
#include <stdint.h>

int main(void) {
  const struct {
    const char* bytes;
    const char* encoded;
  } examples[] = {
      {"", ""}, {"f", "Zg=="}, {"fo", "Zm8="}, {"foo", "Zm9v"},
      {"foob", "Zm9vYg=="}, {"fooba", "Zm9vYmE="}, {"foobar", "Zm9vYmFy"},
  };
  for (size_t i = 0; i < sizeof(examples) / sizeof(*examples); ++i) {
    char* out = NULL;
    const char* bytes = examples[i].bytes;
    CHECK_OK(datamunge_cad_base64_encode((const unsigned char*)bytes, strlen(bytes), &out));
    CHECK_STR(out, examples[i].encoded);
    datamunge_free(out);
  }
  char* out = NULL;
  const unsigned char binary[] = {0xfb, 0xff, 0xff, 0, 0xff};
  CHECK_OK(datamunge_cad_base64_encode(binary, sizeof(binary), &out));
  CHECK_STR(out, "+///AP8=");
  datamunge_free(out);
  out = NULL;
  CHECK_OK(datamunge_cad_base64_encode(NULL, 0, &out));
  CHECK_STR(out, "");
  datamunge_free(out);
  out = NULL;
  CHECK_STATUS(datamunge_cad_base64_encode(NULL, 1, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_base64_encode(binary, 1, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_base64_encode(binary, SIZE_MAX, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK(out == NULL);
  return check_finish();
}
