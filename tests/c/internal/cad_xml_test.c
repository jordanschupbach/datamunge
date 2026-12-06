#include "../check.h"
#include "../../../src/datamunge/cad/detail/xml.h"

#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdlib.h>

static datamunge_status collect(datamunge_text bytes, void* context) {
  datamunge_text_buffer* buffer = context;
  datamunge_text_append(buffer, bytes);
  return buffer->failed ? DATAMUNGE_NO_MEMORY : DATAMUNGE_OK;
}

static datamunge_status stop(datamunge_text bytes, void* context) {
  (void)bytes;
  int* calls = context;
  ++*calls;
  return DATAMUNGE_IO_ERROR;
}

typedef struct capped_memory {
  size_t remaining;
  size_t live;
} capped_memory;

static void* limited_alloc(size_t bytes, void* context) {
  capped_memory* memory = context;
  if (!memory->remaining) return NULL;
  --memory->remaining;
  void* block = malloc(bytes);
  if (block) ++memory->live;
  return block;
}

static void* limited_realloc(void* block, size_t bytes, void* context) {
  if (!block) return limited_alloc(bytes, context);
  capped_memory* memory = context;
  if (!memory->remaining) return NULL;
  --memory->remaining;
  return realloc(block, bytes);
}

static void limited_free(void* block, void* context) {
  capped_memory* memory = context;
  --memory->live;
  free(block);
}

static void check_save(datamunge_cad_XmlNode* root, const char* expected, size_t size) {
  datamunge_text_buffer out = {0};
  CHECK_OK(datamunge_cad_xml_save(root, collect, &out));
  CHECK(out.size == size);
  CHECK(out.size == size && (!size || memcmp(out.data, expected, size) == 0));
  datamunge_text_buffer_free(&out);
}

int main(void) {
  const char document[] = "  <?xml encoding='UTF-8'?><!-- before -->"
      "<ns:root x='+2post' x='3' attr='a &amp; &quot; &lt; &bogus;'>"
      "text&amp;&#x1f601;<!-- mid -->more<![CDATA[<raw>&]]><item/>trailing";
  datamunge_cad_XmlNode* root = NULL;
  CHECK_OK(datamunge_cad_xml_parse(datamunge_text_of(document), &root));
  if (!root) return check_finish();
  CHECK(datamunge_cad_xml_kind(root) == DATAMUNGE_CAD_XML_DOCUMENT);
  datamunge_cad_XmlNode* main = datamunge_cad_xml_find(datamunge_cad_xml_first_child(root), "ns:root");
  CHECK_STR(datamunge_cad_xml_name(main), "ns:root");
  CHECK(datamunge_cad_xml_kind(main) == DATAMUNGE_CAD_XML_ELEMENT);
  CHECK(datamunge_cad_xml_child_count(main) == 4);
  CHECK_STR(datamunge_cad_xml_text(main), "text&\xf0\x9f\x98\x81");
  CHECK_STR(datamunge_cad_xml_text(NULL), "");
  CHECK(datamunge_cad_xml_attr_int(datamunge_cad_xml_attribute(main, "x"), -1) == 2);
  CHECK_STR(datamunge_cad_xml_attr_string(datamunge_cad_xml_attribute(main, "attr"), NULL), "a & \" < &bogus;");
  CHECK(!datamunge_cad_xml_attr_exists(datamunge_cad_xml_attribute(main, "missing")));
  const char serialized[] = "<ns:root x=\"+2post\" x=\"3\" attr=\"a &amp; &quot; &lt; &amp;bogus;\">"
      "text&amp;\xf0\x9f\x98\x81more<![CDATA[<raw>&]]><item/></ns:root>";
  check_save(root, serialized, sizeof(serialized) - 1);

  const datamunge_cad_XmlAttribute first_attr = datamunge_cad_xml_attribute(main, "x");
  for (size_t i = 0; i < 40; ++i) {
    datamunge_cad_XmlAttribute attr;
    CHECK_OK(datamunge_cad_xml_append_attr(main, "extra", &attr));
    CHECK_OK(datamunge_cad_xml_set_attr_uint(attr, UINT_MAX));
    CHECK(datamunge_cad_xml_attr_int(attr, -1) == -1);
  }
  CHECK_OK(datamunge_cad_xml_set_attr_int(first_attr, INT_MIN));
  CHECK(datamunge_cad_xml_attr_int(first_attr, 0) == INT_MIN);
  CHECK_OK(datamunge_cad_xml_set_text(main, "short"));
  CHECK_STR(datamunge_cad_xml_text(main), "short");
  datamunge_cad_XmlNode* item = datamunge_cad_xml_find(datamunge_cad_xml_first_child(main), "item");
  datamunge_cad_XmlNode* inserted = NULL;
  CHECK_OK(datamunge_cad_xml_insert(main, DATAMUNGE_CAD_XML_ELEMENT, "inserted", item, &inserted));
  CHECK(datamunge_cad_xml_next(inserted) == item);
  CHECK(datamunge_cad_xml_remove(main, item));
  CHECK(datamunge_cad_xml_next(inserted) == NULL);
  CHECK_OK(datamunge_cad_xml_set_text(inserted, "new <&"));
  CHECK_STR(datamunge_cad_xml_text(inserted), "new <&");
  const char subtree[] = "<inserted>new &lt;&amp;</inserted>";
  check_save(inserted, subtree, sizeof(subtree) - 1);
  int stop_calls = 0;
  CHECK_STATUS(datamunge_cad_xml_save(root, stop, &stop_calls), DATAMUNGE_IO_ERROR);
  CHECK(stop_calls == 1);
  datamunge_cad_xml_free(root);

  root = NULL;
  CHECK_STATUS(datamunge_cad_xml_parse(datamunge_text_of("<?xml?><![CDATA[x]]>"), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "no element found");
  CHECK(root && datamunge_cad_xml_child_count(root) == 1);
  check_save(root, "<![CDATA[x]]>", 13);
  datamunge_cad_xml_free(root);
  CHECK_STATUS(datamunge_cad_xml_parse(datamunge_text_of(""), &root), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empty document");
  CHECK(datamunge_cad_xml_child_count(root) == 0);
  datamunge_cad_xml_free(root);

  const char binary[] = "<x>a&#0;b</x>";
  const char binary_out[] = "<x>a\0b</x>";
  CHECK_OK(datamunge_cad_xml_parse(datamunge_text_of(binary), &root));
  check_save(root, binary_out, sizeof(binary_out) - 1);
  datamunge_cad_xml_free(root);

  /* Depth does not consume the process stack while parsing, saving, or freeing. */
  const size_t depth = 15000;
  char* deep = datamunge_alloc(depth * 7 + 1);
  if (!deep) return 1;
  for (size_t i = 0; i < depth; ++i) {
    memcpy(deep + i * 3, "<e>", 3);
    memcpy(deep + depth * 3 + 1 + i * 4, "</e>", 4);
  }
  deep[depth * 3] = 'x';
  CHECK_OK(datamunge_cad_xml_parse(datamunge_text_n(deep, depth * 7 + 1), &root));
  check_save(root, deep, depth * 7 + 1);
  datamunge_cad_xml_free(root);
  datamunge_free(deep);

  capped_memory memory = {0};
  const datamunge_allocator limited = {limited_alloc, limited_realloc, limited_free, &memory};
  datamunge_set_allocator(&limited);
  int completed = 0;
  for (size_t budget = 0; budget < 100; ++budget) {
    memory.remaining = budget;
    root = NULL;
    const datamunge_status status = datamunge_cad_xml_parse(datamunge_text_of(document), &root);
    if (status == DATAMUNGE_OK) {
      completed = 1;
      datamunge_cad_xml_free(root);
    } else {
      CHECK(status == DATAMUNGE_NO_MEMORY && root == NULL);
    }
    CHECK(memory.live == 0);
    if (completed) break;
  }
  datamunge_set_allocator(NULL);
  CHECK(completed);
  return check_finish();
}
