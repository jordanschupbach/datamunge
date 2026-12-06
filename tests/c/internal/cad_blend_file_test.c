#include "../check.h"
#include "../../../src/datamunge/cad/detail/blend_file.h"

#include <datamunge/base/alloc.h>
#include <stdlib.h>

typedef struct fixture {
  unsigned char data[512];
  size_t size;
  int big_endian;
  size_t pointer_size;
} fixture;

static void bytes(fixture* file, const char* text, size_t size) {
  memcpy(file->data + file->size, text, size);
  file->size += size;
}

static void number(fixture* file, uint64_t value, size_t width) {
  for (size_t i = 0; i < width; ++i) {
    const size_t shift = (file->big_endian ? width - 1 - i : i) * 8;
    file->data[file->size++] = (unsigned char)(value >> shift);
  }
}

static void block(fixture* file, const char* code, size_t length, uint64_t address, size_t count) {
  bytes(file, code, 4);
  number(file, length, 4);
  number(file, address, file->pointer_size);
  number(file, 0, 4);
  number(file, count, 4);
}

static void pair(fixture* file, const char* code, uint64_t address, int first, int second, uint64_t next) {
  block(file, code, 8 + file->pointer_size, address, 1);
  number(file, (uint32_t)first, 4);
  number(file, (uint32_t)second, 4);
  number(file, next, file->pointer_size);
}

static void build(fixture* file, int big_endian, size_t pointer_size) {
  file->big_endian = big_endian;
  file->pointer_size = pointer_size;
  bytes(file, "BLENDER", 7);
  bytes(file, pointer_size == 4 ? "_" : "-", 1);
  bytes(file, big_endian ? "V300" : "v300", 4);
  pair(file, "OB\0\0", 0x100, 1, -2, 0x400);
  pair(file, "DATA", 0x400, 17, -24, 0);
  pair(file, "OB\0\0", 0x400, 45, 56, 0);
  pair(file, "DATA", 0x400, 90, 91, 0);

  fixture dna = {{0}, 0, big_endian, pointer_size};
  bytes(&dna, "SDNANAME", 8);
  number(&dna, 3, 4);
  bytes(&dna, "x\0y\0*next\0\0\0", 12);
  bytes(&dna, "TYPE", 4);
  number(&dna, 2, 4);
  bytes(&dna, "int\0Pair\0\0\0\0", 12);
  bytes(&dna, "TLEN", 4);
  number(&dna, 4, 2);
  number(&dna, 8 + pointer_size, 2);
  bytes(&dna, "STRC", 4);
  number(&dna, 1, 4);
  number(&dna, 1, 2);
  number(&dna, 3, 2);
  for (size_t i = 0; i < 3; ++i) {
    number(&dna, i == 2, 2);
    number(&dna, i, 2);
  }
  block(file, "DNA1", dna.size, 0, 1);
  bytes(file, (const char*)dna.data, dna.size);
  block(file, "ENDB", 0, 0, 0);
}

static void check_format(int big_endian, size_t pointer_size) {
  fixture input = {{0}, 0, 0, 0};
  build(&input, big_endian, pointer_size);
  datamunge_cad_BlendFile* file = NULL;
  const datamunge_text source = datamunge_text_n((const char*)input.data, input.size);
  CHECK_OK(datamunge_cad_blend_parse(source, &file));
  if (!file) return;
  const datamunge_cad_BlendInfo info = datamunge_cad_blend_info(file);
  CHECK(info.version == 300 && info.format_version == 0);
  CHECK(info.pointer_size == pointer_size && info.big_endian == big_endian);
  CHECK(info.struct_count == 1 && info.block_count == 5);
  CHECK_STR(info.compression, "");
  const datamunge_cad_BlendBlock* blocks = datamunge_cad_blend_blocks(file);
  CHECK(blocks[1].group == 0 && blocks[3].group == 2);
  size_t inner = 99;
  CHECK(datamunge_cad_blend_block_for(file, 0x401, 0, &inner, 0) == 1 && inner == 1);
  CHECK(datamunge_cad_blend_block_for(file, 0x401, 0, &inner, 1) == 2 && inner == 1);
  CHECK(datamunge_cad_blend_block_for(file, 0x400, 2, NULL, 0) == 2);
  CHECK(datamunge_cad_blend_block_for(file, 0x800, 2, NULL, 0) == SIZE_MAX);
  CHECK(datamunge_cad_blend_find_struct(file, datamunge_text_of("Pair")) == 0);
  const datamunge_cad_BlendStruct* types = datamunge_cad_blend_structs(file);
  CHECK(types[0].size == 8 + pointer_size && types[0].field_count == 3);
  CHECK(types[0].fields[2].pointer_depth == 1 && types[0].fields[2].elem_size == pointer_size);
  const datamunge_text x = datamunge_text_of("x");
  const datamunge_text y = datamunge_text_of("y");
  const datamunge_text next = datamunge_text_of("next");
  datamunge_cad_BlendView root = datamunge_cad_blend_view_block(file, 0);
  CHECK(root.file == file);
  CHECK(datamunge_cad_blend_view_has(root, x) && !datamunge_cad_blend_view_has(root, datamunge_text_of("absent")));
  CHECK(datamunge_cad_blend_view_int(root, x, 0, 0) == 1);
  CHECK(datamunge_cad_blend_view_int(root, y, 0, 0) == -2);
  CHECK(datamunge_cad_blend_view_real(root, y, 0, 0) == -2.0);
  CHECK(datamunge_cad_blend_view_int(root, next, -9, 0) == -9);
  CHECK(datamunge_cad_blend_view_pointer(root, next, 0) == 0x400);
  CHECK(datamunge_cad_blend_view_array(root, SIZE_MAX).file == NULL);
  datamunge_cad_BlendView target = datamunge_cad_blend_view_deref(root, next, 0);
  CHECK(target.file == file && target.group == 0);
  CHECK(datamunge_cad_blend_view_int(target, x, 0, 0) == 17);
  CHECK(datamunge_cad_blend_view_int(target, y, 0, 0) == -24);
  CHECK(datamunge_cad_blend_signed(file, blocks[0].offset + 4, 4) == -2);
  CHECK(datamunge_cad_blend_unsigned(file, SIZE_MAX, 8) == 0);

  datamunge_cad_BlendFile* unchanged = file;
  CHECK_STATUS(datamunge_cad_blend_parse(datamunge_text_of("BLEND"), &unchanged), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "not a .blend file (bad header)");
  CHECK(unchanged == file);
  const datamunge_text cut = datamunge_text_n(source.data, 17);
  CHECK_STATUS(datamunge_cad_blend_parse(cut, &unchanged), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "truncated .blend block header");
  CHECK(unchanged == file);
  datamunge_cad_blend_free(file);
}

typedef struct capped_memory {
  size_t remaining;
  size_t live;
} capped_memory;

static void* limited_allocate(size_t size, void* context) {
  capped_memory* memory = context;
  if (!memory->remaining) return NULL;
  --memory->remaining;
  void* data = malloc(size);
  if (data) ++memory->live;
  return data;
}

static void* limited_reallocate(void* data, size_t size, void* context) {
  if (!data) return limited_allocate(size, context);
  capped_memory* memory = context;
  if (!memory->remaining) return NULL;
  --memory->remaining;
  return realloc(data, size);
}

static void limited_free(void* data, void* context) {
  capped_memory* memory = context;
  --memory->live;
  free(data);
}

static void check_failed_allocations(void) {
  fixture input = {{0}, 0, 0, 0};
  build(&input, 0, 8);
  capped_memory memory = {0};
  const datamunge_allocator allocator = {limited_allocate, limited_reallocate, limited_free, &memory};
  const datamunge_text source = datamunge_text_n((const char*)input.data, input.size);
  datamunge_set_allocator(&allocator);
  int completed = 0;
  for (size_t budget = 0; budget < 100; ++budget) {
    memory.remaining = budget;
    datamunge_cad_BlendFile* file = NULL;
    const datamunge_status status = datamunge_cad_blend_parse(source, &file);
    if (status == DATAMUNGE_OK) {
      completed = 1;
      datamunge_cad_blend_free(file);
    } else {
      CHECK(status == DATAMUNGE_NO_MEMORY && file == NULL);
    }
    CHECK(memory.live == 0);
    if (completed) break;
  }
  datamunge_set_allocator(NULL);
  CHECK(completed);
}

int main(void) {
  check_format(0, 8);
  check_format(1, 4);
  check_failed_allocations();
  return check_finish();
}
