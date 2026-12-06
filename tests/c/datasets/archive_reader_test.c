/** @file archive_reader_test.c
 *  @brief Native bounded archive streams and compressed format checks. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include <datamunge/algorithms/crc32.h>
#include <datamunge/base/alloc.h>
#include <datamunge/datasets/assets.h>
#include <datamunge/image/zlib_codec.h>
#include "../../../src/datamunge/datasets/archive_reader_impl.h"
#include "../../../src/datamunge/datasets/staging.h"
#include "../check.h"
#ifndef _WIN32
#include <unistd.h>
#endif

/** @brief A file backed by test bytes with observable refill limits. */
typedef struct Memory {
  const unsigned char* bytes;
  size_t size;
  size_t largest_request;
} Memory;

/** @brief Supply a bounded byte range and record the maximum requested size. */
static datamunge_status read_at(void* context, uint64_t offset, unsigned char* out, size_t size) {
  Memory* file = (Memory*)context;
  if (offset > file->size || size > file->size - (size_t)offset)
    return datamunge_error(DATAMUNGE_IO_ERROR, "fixture range exceeded");
  if (size > file->largest_request) file->largest_request = size;
  memcpy(out, file->bytes + (size_t)offset, size);
  return DATAMUNGE_OK;
}

/** @brief Read a compressed file in uneven chunks, up to and including its EOF. */
static void compare(Memory* input, datamunge_datasets_ArchiveCodec codec,
                    const unsigned char* expected, size_t size) {
  datamunge_datasets_ArchiveStream* stream = NULL;
  CHECK_OK(datamunge_datasets_ArchiveStream_open(read_at, input, 0, input->size, codec, &stream));
  if (!stream) return;
  unsigned char buffer[997];
  size_t offset = 0, count = 0;
  CHECK_OK(datamunge_datasets_ArchiveStream_read(stream, NULL, 0, &count));
  CHECK(count == 0);
  while (offset < size) {
    const datamunge_status status = datamunge_datasets_ArchiveStream_read(stream, buffer, sizeof buffer, &count);
    CHECK(status == DATAMUNGE_OK && count != 0 && count <= size - offset);
    if (status != DATAMUNGE_OK || !count || count > size - offset) break;
    CHECK(memcmp(buffer, expected + offset, count) == 0);
    offset += count;
  }
  CHECK(offset == size);
  CHECK_OK(datamunge_datasets_ArchiveStream_read(stream, buffer, 1, &count));
  CHECK(count == 0);
  CHECK(input->largest_request <= 65536);
  datamunge_datasets_ArchiveStream_free(stream);
}

/** @brief Append one little-endian trailer word. */
static void append32(datamunge_text_buffer* output, uint32_t word) {
  char bytes[4];
  for (int i = 0; i < 4; ++i) bytes[i] = (char)(word >> (8 * i));
  datamunge_text_append(output, datamunge_text_n(bytes, sizeof bytes));
}

/** @brief Wrap raw DEFLATE in gzip with a name, extra field and comment. */
static void gzip_member(datamunge_text_buffer* output, const unsigned char* compressed, size_t count,
                        const unsigned char* plain, size_t size) {
  const char header[] = "\x1f\x8b\x08\x1e\0\0\0\0\0\xff\x02\0xyfile\0comment\0\0\0";
  datamunge_text_append(output, datamunge_text_n(header, sizeof header - 1));
  datamunge_text_append(output, datamunge_text_n((const char*)compressed, count));
  append32(output, datamunge_algorithms_crc32(datamunge_text_n((const char*)plain, size)));
  append32(output, (uint32_t)size);
}

/** @brief Exercise window slides, buffered reads, concatenated members and the CRC check. */
static void compressed_checks(void) {
  const size_t size = 400003, first = 210321;
  unsigned char* plain = datamunge_alloc(size);
  CHECK(plain != NULL);
  if (!plain) return;
  for (size_t i = 0; i < size; ++i)
    plain[i] = (unsigned char)((i * 11u + i / 1711u) % 251u);
  unsigned char *a = NULL, *b = NULL;
  size_t a_size = 0, b_size = 0;
  CHECK_OK(datamunge_image_deflate_compress(plain, first, 0, &a, &a_size));
  CHECK_OK(datamunge_image_deflate_compress(plain + first, size - first, 6, &b, &b_size));
  if (a && b) {
    Memory stored = {a, a_size, 0}, coded = {b, b_size, 0};
    compare(&stored, DATAMUNGE_DATASETS_ARCHIVE_DEFLATE, plain, first);
    compare(&coded, DATAMUNGE_DATASETS_ARCHIVE_DEFLATE, plain + first, size - first);
    datamunge_text_buffer gzip = {0};
    gzip_member(&gzip, a, a_size, plain, first);
    gzip_member(&gzip, b, b_size, plain + first, size - first);
    CHECK(!gzip.failed);
    if (!gzip.failed) {
      Memory file = {(const unsigned char*)gzip.data, gzip.size, 0};
      compare(&file, DATAMUNGE_DATASETS_ARCHIVE_GZIP, plain, size);
      gzip.data[gzip.size - 8] ^= 1;
      datamunge_datasets_ArchiveStream* stream = NULL;
      CHECK_OK(datamunge_datasets_ArchiveStream_open(read_at, &file, 0, file.size, DATAMUNGE_DATASETS_ARCHIVE_GZIP,
                                                     &stream));
      if (stream) {
        size_t count = 0;
        unsigned char tail;
        CHECK_OK(datamunge_datasets_ArchiveStream_read(stream, plain, size, &count));
        CHECK(count == size);
        CHECK_STATUS(datamunge_datasets_ArchiveStream_read(stream, &tail, 1, &count), DATAMUNGE_RUNTIME_ERROR);
        CHECK(count == 0);
        CHECK_STR(datamunge_last_error(), "gzip CRC-32 mismatch");
        datamunge_datasets_ArchiveStream_free(stream);
      }
    }
    datamunge_text_buffer_free(&gzip);
  }
  datamunge_free(a);
  datamunge_free(b);
  datamunge_free(plain);
}

/** @brief Append an octal tar header, its body and its block padding. */
static void tar_member(datamunge_text_buffer* tar, const char* name, char type, const char* text, size_t size) {
  char header[512] = {0};
  memcpy(header, name, strlen(name));
  memcpy(header + 257, "ustar\0" "00", 8);
  datamunge_text_snprintf(header + 124, 12, "%011zo", size);
  header[156] = type;
  memset(header + 148, ' ', 8);
  unsigned sum = 0;
  for (size_t i = 0; i < sizeof header; ++i) sum += (unsigned char)header[i];
  datamunge_text_snprintf(header + 148, 8, "%06o", sum);
  header[155] = ' ';
  datamunge_text_append(tar, datamunge_text_n(header, sizeof header));
  datamunge_text_append(tar, datamunge_text_n(text, size));
  memset(header, 0, sizeof header);
  datamunge_text_append(tar, datamunge_text_n(header, (512 - size % 512) % 512));
}

/** @brief Verify GNU/pax precedence and skip the unread tail of a member. */
static void tar_checks(void) {
  datamunge_text_buffer tar = {0};
  const char long_name[] = "long/other-name";
  const char pax[] = "23 path=pax/actual.txt\n9 size=3\n";
  tar_member(&tar, "././@LongLink", 'L', long_name, sizeof long_name);
  tar_member(&tar, "metadata", 'x', pax, sizeof pax - 1);
  tar_member(&tar, "original", '0', "abc", 3);
  tar_member(&tar, "link", '2', "", 0);
  CHECK(!tar.failed);
  if (!tar.failed) {
    Memory bytes = {(const unsigned char*)tar.data, tar.size, 0};
    datamunge_datasets_ArchiveReader* reader = NULL;
    CHECK_OK(datamunge_datasets_ArchiveReader_open(read_at, &bytes, bytes.size, "memory.tar", &reader));
    if (reader) {
      CHECK_STR(datamunge_datasets_ArchiveReader_format(reader), "tar");
      datamunge_datasets_ArchiveEntry entry;
      bool found = false;
      CHECK_OK(datamunge_datasets_ArchiveReader_next(reader, &entry, &found));
      CHECK(found && entry.kind == DATAMUNGE_DATASETS_ARCHIVE_REGULAR && entry.size == 3);
      if (found) CHECK_STR(entry.name.data, "pax/actual.txt");
      unsigned char buffer[2];
      size_t count = 0;
      CHECK_OK(datamunge_datasets_ArchiveReader_read(reader, buffer, sizeof buffer, &count));
      CHECK(count == 2 && memcmp(buffer, "ab", 2) == 0);
      CHECK_OK(datamunge_datasets_ArchiveReader_next(reader, &entry, &found));
      CHECK(found && entry.kind == DATAMUNGE_DATASETS_ARCHIVE_SYMLINK);
      if (found) CHECK_STR(entry.name.data, "link");
      CHECK_OK(datamunge_datasets_ArchiveReader_next(reader, &entry, &found));
      CHECK(!found);
      datamunge_datasets_ArchiveReader_free(reader);
    }
  }
  datamunge_text_buffer_free(&tar);
}

/** @brief Save a tar fixture plus its terminating records. */
static bool save_tar(const char* path, const datamunge_text_buffer* tar) {
  const char ending[1024] = {0};
  FILE* file = fopen(path, "wb");
  if (!file) return false;
  const bool wrote = fwrite(tar->data, 1, tar->size, file) == tar->size &&
                     fwrite(ending, 1, sizeof ending, file) == sizeof ending;
  return fclose(file) == 0 && wrote;
}

/** @brief Check exact extracted data, including the file length. */
static bool has_contents(const char* path, const char* contents) {
  FILE* file = fopen(path, "rb");
  if (!file) return false;
  char bytes[8];
  const size_t size = fread(bytes, 1, sizeof bytes, file);
  const bool matches = size == strlen(contents) && memcmp(bytes, contents, size) == 0;
  return fclose(file) == 0 && matches;
}

/** @brief Verify publication, selection, expansion limits and unsafe path rejection. */
static void extraction_checks(void) {
  datamunge_datasets_Staging* stage = NULL;
#ifdef _WIN32
  CHECK_OK(datamunge_datasets_Staging_create(L"", DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &stage));
#else
  CHECK_OK(datamunge_datasets_Staging_create("", DATAMUNGE_DATASETS_STAGE_NATIVE, NULL, &stage));
#endif
  if (!stage) return;
  char stage_path[128];
#ifdef _WIN32
  snprintf(stage_path, sizeof stage_path, "%ls", datamunge_datasets_Staging_path(stage));
#else
  snprintf(stage_path, sizeof stage_path, "%s", datamunge_datasets_Staging_path(stage));
#endif
  char input[160], root[160], first[180], second[180], limited[180];
  snprintf(input, sizeof input, "%s/input.tar", stage_path);
  snprintf(root, sizeof root, "%s/out", stage_path);
  snprintf(first, sizeof first, "%s/pkg/a", root);
  snprintf(second, sizeof second, "%s/b", root);
  snprintf(limited, sizeof limited, "%s/limited", stage_path);

  datamunge_text_buffer tar = {0};
  tar_member(&tar, "pkg/", '5', "", 0);
  tar_member(&tar, "pkg/a", '0', "abc", 3);
  tar_member(&tar, "b", '0', "wxyz", 4);
  CHECK(!tar.failed && save_tar(input, &tar));
  CHECK_OK(datamunge_datasets_extract_archive(input, root, NULL, 0, 7));
  CHECK(has_contents(first, "abc"));
  CHECK(has_contents(second, "wxyz"));
  const datamunge_text wanted[] = {datamunge_text_of("b"), datamunge_text_of("pkg/a")};
  CHECK_OK(datamunge_datasets_extract_archive(input, root, wanted, 2, 7));
  const datamunge_text duplicate[] = {wanted[0], wanted[0]};
  CHECK_STATUS(datamunge_datasets_extract_archive(input, root, duplicate, 2, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "duplicate requested member");
  const datamunge_text missing = datamunge_text_of("missing");
  CHECK_STATUS(datamunge_datasets_extract_archive(input, root, &missing, 1, 0), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "missing archive member: missing");
  CHECK_STATUS(datamunge_datasets_extract_archive(input, limited, NULL, 0, 4), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "archive expansion limit exceeded");
  char partial[200];
  snprintf(partial, sizeof partial, "%s/pkg/a", limited);
  CHECK(has_contents(partial, "abc"));
  snprintf(partial, sizeof partial, "%s/b", limited);
  FILE* incomplete = fopen(partial, "rb");
  CHECK(incomplete == NULL);
  if (incomplete) fclose(incomplete);
#ifndef _WIN32
  char redirected[180];
  snprintf(redirected, sizeof redirected, "%s/redirected", stage_path);
  CHECK(symlink("out", redirected) == 0);
  CHECK_STATUS(datamunge_datasets_extract_archive(input, redirected, NULL, 0, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "symlink in extraction path");
  CHECK(remove(second) == 0 && symlink("pkg/a", second) == 0);
  CHECK_STATUS(datamunge_datasets_extract_archive(input, root, wanted, 1, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(has_contents(first, "abc"));
#endif
  tar_member(&tar, "../escape", '0', "bad", 3);
  CHECK(!tar.failed && save_tar(input, &tar));
  CHECK_STATUS(datamunge_datasets_extract_archive(input, limited, &wanted[1], 1, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "archive traversal: ../escape");
  datamunge_text_buffer_free(&tar);
  tar_member(&tar, "repeat", '0', "first", 5);
  tar_member(&tar, "repeat", '0', "again", 5);
  CHECK(!tar.failed && save_tar(input, &tar));
  CHECK_STATUS(datamunge_datasets_extract_archive(input, root, NULL, 0, 10), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "duplicate or nonregular archive member: repeat");
  datamunge_text_buffer_free(&tar);
  datamunge_datasets_Staging_free(stage);
}

/** @brief Set one little-endian ZIP field. */
static void put_le(char* bytes, uint64_t value, size_t size) {
  for (size_t i = 0; i < size; ++i) bytes[i] = (char)(value >> (8 * i));
}

/** @brief Check a stored ZIP64 member and its normalized path. */
static void zip64_checks(void) {
  const datamunge_text name = datamunge_text_of("pkg\\item");
  const datamunge_text content = datamunge_text_of("zip64");
  const uint32_t crc = datamunge_algorithms_crc32(content);
  datamunge_text_buffer zip = {0};
  char local[30] = {0};
  put_le(local, 0x04034b50, 4);
  put_le(local + 26, name.size, 2);
  datamunge_text_append(&zip, datamunge_text_n(local, sizeof local));
  datamunge_text_append(&zip, name);
  datamunge_text_append(&zip, content);
  const size_t directory = zip.size;
  char central[46] = {0}, extra[28] = {0};
  put_le(central, 0x02014b50, 4);
  put_le(central + 16, crc, 4);
  put_le(central + 20, UINT32_MAX, 4);
  put_le(central + 24, UINT32_MAX, 4);
  put_le(central + 28, name.size, 2);
  put_le(central + 30, sizeof extra, 2);
  put_le(central + 42, UINT32_MAX, 4);
  put_le(extra, 1, 2);
  put_le(extra + 2, 24, 2);
  put_le(extra + 4, content.size, 8);
  put_le(extra + 12, content.size, 8);
  datamunge_text_append(&zip, datamunge_text_n(central, sizeof central));
  datamunge_text_append(&zip, name);
  datamunge_text_append(&zip, datamunge_text_n(extra, sizeof extra));
  const size_t zip64_offset = zip.size;
  char zip64[56] = {0}, locator[20] = {0}, eocd[22] = {0};
  put_le(zip64, 0x06064b50, 4);
  put_le(zip64 + 32, 1, 8);
  put_le(zip64 + 40, zip.size - directory, 8);
  put_le(zip64 + 48, directory, 8);
  put_le(locator, 0x07064b50, 4);
  put_le(locator + 8, zip64_offset, 8);
  put_le(eocd, 0x06054b50, 4);
  put_le(eocd + 10, UINT16_MAX, 2);
  datamunge_text_append(&zip, datamunge_text_n(zip64, sizeof zip64));
  datamunge_text_append(&zip, datamunge_text_n(locator, sizeof locator));
  datamunge_text_append(&zip, datamunge_text_n(eocd, sizeof eocd));
  CHECK(!zip.failed);
  if (!zip.failed) {
    Memory bytes = {(const unsigned char*)zip.data, zip.size, 0};
    datamunge_datasets_ArchiveReader* reader = NULL;
    CHECK_OK(datamunge_datasets_ArchiveReader_open(read_at, &bytes, bytes.size, "memory.zip", &reader));
    if (reader) {
      CHECK_STR(datamunge_datasets_ArchiveReader_format(reader), "zip");
      datamunge_datasets_ArchiveEntry entry;
      bool found = false;
      CHECK_OK(datamunge_datasets_ArchiveReader_next(reader, &entry, &found));
      CHECK(found && entry.kind == DATAMUNGE_DATASETS_ARCHIVE_REGULAR && entry.size == content.size);
      if (found) CHECK_STR(entry.name.data, "pkg/item");
      unsigned char buffer[16];
      size_t count = 0;
      CHECK_OK(datamunge_datasets_ArchiveReader_read(reader, buffer, sizeof buffer, &count));
      CHECK(count == content.size && memcmp(buffer, content.data, count) == 0);
      CHECK_OK(datamunge_datasets_ArchiveReader_next(reader, &entry, &found));
      CHECK(!found);
      datamunge_datasets_ArchiveReader_free(reader);
    }
  }
  datamunge_text_buffer_free(&zip);
}

int main(void) {
  const unsigned char bytes[] = {'x', 1, 3, 0, 252, 255, 'a', 'b', 'c', 'y'};
  Memory input = {bytes, sizeof bytes, 0};
  datamunge_datasets_ArchiveStream* stream = NULL;
  CHECK_OK(datamunge_datasets_ArchiveStream_open(read_at, &input, 6, 3, DATAMUNGE_DATASETS_ARCHIVE_RAW, &stream));
  if (stream) {
    unsigned char out[4];
    size_t count = 0;
    CHECK_OK(datamunge_datasets_ArchiveStream_read(stream, out, sizeof out, &count));
    CHECK(count == 3 && memcmp(out, "abc", 3) == 0);
    datamunge_datasets_ArchiveStream_free(stream);
    stream = NULL;
  }
  CHECK_OK(datamunge_datasets_ArchiveStream_open(read_at, &input, 1, 7, DATAMUNGE_DATASETS_ARCHIVE_DEFLATE, &stream));
  if (stream) {
    unsigned char out[3];
    size_t count = 0;
    CHECK_STATUS(datamunge_datasets_ArchiveStream_read(stream, out, sizeof out, &count), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "truncated DEFLATE stream");
    datamunge_datasets_ArchiveStream_free(stream);
  }
  compressed_checks();
  tar_checks();
  zip64_checks();
  extraction_checks();
  return check_finish();
}
