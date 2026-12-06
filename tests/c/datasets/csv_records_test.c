/** @file csv_records_test.c
 *  @brief Checks record boundaries, quoting, and byte preservation in the C CSV parser. */
#include <datamunge/datasets/csv.h>

#include "../check.h"

static void check_field(
    datamunge_datasets_CsvRecord record,
    size_t                       index,
    datamunge_text               expected,
    bool                         quoted) {
  CHECK(index < record.count);
  if (index >= record.count)
    return;
  const datamunge_datasets_CsvField field = record.fields[index];
  CHECK(field.quoted == quoted);
  CHECK(
      field.text.size == expected.size &&
      memcmp(field.text.data, expected.data, expected.size) == 0);
}

int main(void) {
  const datamunge_text document = datamunge_text_of(
      "\xef\xbb\xbf\r\nname,label\r\n  \"two\r\nlines\",\"a\"\"b\"  \r\n"
      "\n\"quoted\" tail,end,");
  datamunge_datasets_CsvParser* parser = NULL;
  datamunge_datasets_CsvRecord  record;
  CHECK_OK(datamunge_datasets_CsvParser_from_text(document, ',', &parser));

  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.line == 2 && record.count == 2);
  check_field(record, 0, datamunge_text_of("name"), false);
  check_field(record, 1, datamunge_text_of("label"), false);

  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.line == 3 && record.count == 2);
  check_field(record, 0, datamunge_text_of("two\r\nlines"), true);
  check_field(record, 1, datamunge_text_of("a\"b"), true);

  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.line == 6 && record.count == 3);
  check_field(record, 0, datamunge_text_of("quotedtail"), true);
  check_field(record, 2, datamunge_text_of(""), false);
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.count == 0 && record.fields == NULL && record.line == 0);
  datamunge_datasets_CsvParser_free(parser);

  const char bytes[] = {'\xef', '\0', '\t', 'x', '\n'};
  CHECK_OK(
      datamunge_datasets_CsvParser_from_text(datamunge_text_n(bytes, sizeof bytes), '\t', &parser));
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.line == 1 && record.count == 2);
  check_field(record, 0, datamunge_text_n(bytes, 2), false);
  check_field(record, 1, datamunge_text_of("x"), false);
  datamunge_datasets_CsvParser_free(parser);

  CHECK_OK(datamunge_datasets_CsvParser_from_text(
      datamunge_text_of("ok\n\n\"unfinished\n"), ',', &parser));
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK_STATUS(datamunge_datasets_CsvParser_next(parser, &record), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "CSV line 3: unterminated quoted field");
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK(record.count == 0);
  datamunge_datasets_CsvParser_free(parser);

  CHECK_STATUS(datamunge_datasets_CsvParser_open("", ',', &parser), DATAMUNGE_IO_ERROR);
  CHECK_STATUS(
      datamunge_datasets_CsvParser_from_text(datamunge_text_n(NULL, 1), ',', &parser),
      DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
