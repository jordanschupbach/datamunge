#include <datamunge/nn/detail/chunked_attention_ptx.h>

#include "../check.h"

int main(void) {
  const char* ptx = datamunge_nn_chunked_attention_ptx;
  CHECK(strlen(ptx) == sizeof(datamunge_nn_chunked_attention_ptx) - 1);
  CHECK(strncmp(ptx, ".version ", sizeof(".version ") - 1) == 0);
  CHECK_CONTAINS(ptx, ".entry chunked_forward(");
  CHECK_CONTAINS(ptx, ".entry chunked_query_gradient(");
  CHECK_CONTAINS(ptx, ".entry chunked_key_value_gradient(");
  return check_finish();
}
