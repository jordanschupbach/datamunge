#include <datamunge/datasets/csv.h>
#include <fenv.h>

#include "../check.h"

int main(void) {
  const datamunge_text               na[]           = {{"", 0}, {"NA", 2}};
  const datamunge_text               text_columns[] = {{"id", 2}};
  const datamunge_datasets_CsvTyping typing         = {na, 2, text_columns, 1};
  const datamunge_text               text           = datamunge_text_of(
      " value\t,id,empty,mixed\n"
                              " 4.9406564584124654e-324,02134, \"NA\" ,1\n"
                              "+-2.5,12345,NA,\"2\"\n"
                              "-0,-1,,1e-400\n"
                              "NaN(payload),1,,0x1p2\n"
                              "INF,2,,3\n");
  datamunge_datasets_CsvParser* parser = NULL;
  datamunge_datasets_CsvRecord  record = {0};
  datamunge_datasets_CsvSchema* schema = NULL;
  datamunge_datasets_CsvTable*  table  = NULL;
  CHECK_OK(datamunge_datasets_CsvParser_from_text(text, ',', &parser));
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK_OK(datamunge_datasets_CsvSchema_create(record, true, typing, &schema));
  CHECK_OK(datamunge_datasets_CsvTable_create(schema, &table));
  if (!table) {
    datamunge_datasets_CsvSchema_free(schema);
    datamunge_datasets_CsvParser_free(parser);
    return check_finish();
  }
  size_t                columns = 0;
  const datamunge_text* names   = datamunge_datasets_CsvSchema_names(schema, &columns);
  CHECK(columns == 4 && names[0].size == 5);
  CHECK_STR(names[0].data, "value");
  while (datamunge_datasets_CsvParser_next(parser, &record) == DATAMUNGE_OK && record.count != 0)
    CHECK_OK(datamunge_datasets_CsvTable_append(table, record));
  const datamunge_datasets_CsvTableView view = datamunge_datasets_CsvTable_view(table);
  CHECK(view.rows == 5 && view.columns == 4);
  CHECK(datamunge_datasets_CsvTable_numeric(table, 0));
  CHECK(!datamunge_datasets_CsvTable_numeric(table, 1));
  CHECK(!datamunge_datasets_CsvTable_numeric(table, 2));
  CHECK(!datamunge_datasets_CsvTable_numeric(table, 3));
  if (view.rows == 5 && view.columns == 4) {
    CHECK(view.cells[0].number == nextafter(0, 1));
    CHECK(view.cells[4].number == -2.5);
    CHECK(view.cells[8].number == 0.0 && signbit(view.cells[8].number));
    CHECK(isnan(view.cells[12].number));
    CHECK(isinf(view.cells[16].number));
    CHECK_STR(view.cells[1].text.data, "02134");
    CHECK(view.cells[2].kind == DATAMUNGE_DATASETS_CSV_MISSING);
    CHECK(view.cells[7].kind == DATAMUNGE_DATASETS_CSV_TEXT);
    CHECK(view.cells[11].kind == DATAMUNGE_DATASETS_CSV_TEXT);
    CHECK(view.cells[15].kind == DATAMUNGE_DATASETS_CSV_TEXT);
  }
  CHECK_OK(datamunge_datasets_CsvTable_check_numeric(table, 0));
  CHECK_STATUS(datamunge_datasets_CsvTable_check_numeric(table, 3), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(
      datamunge_last_error(),
      "CSV line 3: column \"mixed\" was typed numeric but holds \"2\"; list it in "
      "CsvOptions::string_columns");
  datamunge_datasets_CsvTable_free(table);
  datamunge_datasets_CsvSchema_free(schema);
  datamunge_datasets_CsvParser_free(parser);

  CHECK_OK(datamunge_datasets_CsvParser_from_text(datamunge_text_of("\n a ,a"), ',', &parser));
  CHECK_OK(datamunge_datasets_CsvParser_next(parser, &record));
  CHECK_STATUS(
      datamunge_datasets_CsvSchema_create(record, true, typing, &schema), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "CSV line 2: duplicate column name \"a\"");
  CHECK_OK(datamunge_datasets_CsvSchema_create(record, false, typing, &schema));
  names = datamunge_datasets_CsvSchema_names(schema, &columns);
  CHECK(columns == 2);
  CHECK_STR(names[0].data, "V1");
  CHECK_STR(names[1].data, "V2");
  datamunge_datasets_CsvSchema_free(schema);
  datamunge_datasets_CsvParser_free(parser);

  datamunge_text_buffer            output  = {0};
  const datamunge_datasets_CsvCell cells[] = {
      {{" a\"\n", 4}, 0, DATAMUNGE_DATASETS_CSV_TEXT},
      {{NULL, 0}, -0.0, DATAMUNGE_DATASETS_CSV_NUMBER},
      {{NULL, 0}, -INFINITY, DATAMUNGE_DATASETS_CSV_NUMBER},
      {{NULL, 0}, copysign(NAN, -1.0), DATAMUNGE_DATASETS_CSV_NUMBER},
      {{NULL, 0}, 0, DATAMUNGE_DATASETS_CSV_MISSING},
  };
  CHECK_OK(datamunge_datasets_csv_append_row(&output, cells, sizeof cells / sizeof cells[0], ';'));
  CHECK_STR(output.data, "\" a\"\"\n\";-0;-inf;-nan;NA\n");
  const datamunge_datasets_CsvCell invalid = {{NULL, 1}, 0, DATAMUNGE_DATASETS_CSV_TEXT};
  CHECK_STATUS(
      datamunge_datasets_csv_append_row(&output, &invalid, 1, ','), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(output.data, "\" a\"\"\n\";-0;-inf;-nan;NA\n");
  datamunge_text_buffer_free(&output);

  const int rounding = fegetround();
  if (rounding != -1 && fesetround(FE_DOWNWARD) == 0) {
    CHECK_OK(datamunge_datasets_CsvSchema_create(
        (datamunge_datasets_CsvRecord){NULL, 1, 1}, false, typing, &schema));
    CHECK_OK(datamunge_datasets_CsvTable_create(schema, &table));
    const datamunge_datasets_CsvField field = {{"0.1", 3}, false};
    CHECK_OK(
        datamunge_datasets_CsvTable_append(table, (datamunge_datasets_CsvRecord){&field, 1, 1}));
    CHECK(fegetround() == FE_DOWNWARD);
    const datamunge_datasets_CsvTableView parsed = datamunge_datasets_CsvTable_view(table);
    CHECK(parsed.rows == 1 && parsed.cells[0].number == 0.1);
    CHECK_OK(datamunge_datasets_csv_append_row(&output, parsed.cells, parsed.columns, ','));
    CHECK_STR(output.data, "0.1\n");
    CHECK(fegetround() == FE_DOWNWARD);
    datamunge_text_buffer_free(&output);
    datamunge_datasets_CsvTable_free(table);
    datamunge_datasets_CsvSchema_free(schema);
    CHECK(fesetround(rounding) == 0);
  }
  return check_finish();
}
