#include "../../../src/datamunge/datasets/rebot_sources.h"
#include "../check.h"

#include <inttypes.h>

int main(int argc, char** argv) {
  const datamunge_datasets_RebotManifest* manifest = datamunge_datasets_rebot_manifest();
  if (argc == 2 && strcmp(argv[1], "--dump") == 0) {
    printf("%s\n", manifest->revision);
    for (size_t i = 0; i < manifest->count; ++i) {
      const datamunge_datasets_RebotSource* file = &manifest->files[i];
      printf("%s\t%" PRIu64 "\t%s\n", file->path, file->size, file->sha256);
    }
    return ferror(stdout) ? 1 : 0;
  }
  CHECK_STR(manifest->revision, "922c5fa3d8c8919db1847b49166f02fc26c8fdad");
  CHECK(manifest->count == 48);
  CHECK_STR(manifest->files[0].path, "LICENSE");
  CHECK(manifest->files[0].size == 14392);
  CHECK_STR(manifest->files[0].sha256, "e258a9c6833bfd17fb90252df8c33e29d13fabc2768508248927824c17878db7");
  for (size_t i = 0; i < manifest->count; ++i) {
    const datamunge_datasets_RebotSource* file = &manifest->files[i];
    CHECK(file->path[0] && file->size > 0);
    CHECK(strlen(file->sha256) == 64);
    CHECK(strspn(file->sha256, "0123456789abcdef") == 64);
  }
  return check_finish();
}
