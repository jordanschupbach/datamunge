/** @file splom_test.c
 *  @brief Verifies matrix routing, native layouts, and palette precedence.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/splom.h>
#include "../check.h"

#include <math.h>
#include <string.h>

typedef struct Visit {
  datamunge_plot_RPlot* panel;
  size_t started;
  size_t finished;
} Visit;

static datamunge_status begin(size_t row, size_t col, void* user, datamunge_plot_PlotBuilder* plot) {
  Visit* v = user;
  CHECK(row == v->started / 3 && col == v->started % 3);
  CHECK(v->started == v->finished && v->panel == NULL);
  DATAMUNGE_TRY(datamunge_plot_RPlot_create(&v->panel));
  *plot = datamunge_plot_RPlot_builder(v->panel);
  ++v->started;
  return DATAMUNGE_OK;
}

static datamunge_status finish(void* user) {
  Visit* v = user;
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(v->panel,&view);
  CHECK(view.n_series > 0);
  CHECK(view.settings->width == 200 && view.settings->height == 150);
  CHECK(view.settings->margin_left == 60);
  datamunge_plot_RPlot_free(v->panel);
  v->panel = NULL;
  ++v->finished;
  return DATAMUNGE_OK;
}

static void check_input(void) {
  const double x[] = {1,2,3,4};
  const unsigned char valid[] = {1,0,1,1};
  const datamunge_text labels[] = {{"z",1},{"omit",4},{"",0},{"z\0a",3}};
  const datamunge_text all_null[] = {{0},{0},{0},{0}};
  const unsigned char none[] = {0,0,0,0};
  const datamunge_plot_SplomSourceColumn input[] = {
    {{"x",1},{0,4,x,NULL,valid}},
    {{"g",1},{1,4,NULL,labels,valid}},
    {{"empty",5},{1,4,NULL,all_null,none}}
  };
  datamunge_plot_SplomData data = {0};
  CHECK_OK(datamunge_plot_splom_prepare(input,3,4,NULL,0,&data));
  CHECK(data.n_columns == 2 && data.n_rows == 4);
  if (data.n_columns == 2) {
    CHECK(isnan(data.columns[0].values[1]));
    CHECK(data.columns[1].n_levels == 3);
    CHECK(data.columns[1].levels[0].size == 0 && data.columns[1].levels[2].size == 3);
    CHECK(data.columns[1].codes[0] == 1 && data.columns[1].codes[1] == -1);
  }
  datamunge_plot_splom_data_clear(&data);
  const datamunge_text request[] = {{"g",1},{"g",1},{"empty",5}};
  CHECK_OK(datamunge_plot_splom_prepare(input,3,4,request,3,&data));
  CHECK(data.n_columns == 3);
  if (data.n_columns == 3) {
    CHECK(data.columns[0].codes[0] == data.columns[1].codes[0]);
    CHECK(data.columns[2].n_levels == 0 && data.columns[2].codes[3] == -1);
  }
  datamunge_plot_splom_data_clear(&data);
  CHECK_STATUS(datamunge_plot_splom_prepare(input,3,4,request,1,&data),DATAMUNGE_INVALID_ARGUMENT);
  CHECK(data.columns == NULL);

  datamunge_plot_SplomEncoding groups = {0};
  CHECK_OK(datamunge_plot_splom_group(input,3,datamunge_text_of("g"),&groups));
  CHECK(groups.n_levels == 2 && groups.codes[2] == -1 && groups.codes[3] == 1);
  datamunge_plot_splom_encoding_clear(&groups);
  CHECK_STATUS(datamunge_plot_splom_group(input,3,datamunge_text_of("x"),&groups),DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),"Splom::group_by: x is not a string column of the data");

  const datamunge_text many[] = {{"m",1},{"l",1},{"k",1},{"j",1},{"i",1},{"h",1},{"g",1},
      {"f",1},{"e",1},{"d",1},{"c",1},{"b",1},{"a",1},{"a",1}};
  const datamunge_dstruct_ColumnView large = {1,14,NULL,many,NULL};
  CHECK_OK(datamunge_plot_splom_encode(&large,false,&groups));
  CHECK(groups.n_levels == 13 && groups.codes[0] == 12 && groups.codes[13] == 0);
  datamunge_plot_splom_encoding_clear(&groups);

  char keys[300][2];
  datamunge_text distinct[302];
  unsigned char present[302];
  for (size_t i = 0; i < 300; ++i) {
    const size_t number = 299 - i;
    keys[i][0] = (char)(number / 256);
    keys[i][1] = (char)(number % 256);
    distinct[i] = (datamunge_text){keys[i],2};
    present[i] = 1;
  }
  distinct[300] = (datamunge_text){"",0};
  distinct[301] = (datamunge_text){0};
  present[300] = 1;
  present[301] = 0;
  const datamunge_dstruct_ColumnView wide = {1,302,NULL,distinct,present};
  CHECK_OK(datamunge_plot_splom_encode(&wide,true,&groups));
  CHECK(groups.n_levels == 300 && groups.codes[0] == 299 && groups.codes[299] == 0);
  CHECK(groups.codes[300] == -1 && groups.codes[301] == -1);
  datamunge_plot_splom_encoding_clear(&groups);

  datamunge_plot_RGB* mapped = NULL;
  const int ids[] = {0,1,4,-3};
  const datamunge_plot_RGB palette[] = {{10,20,30,.6},{30,20,10,1}}, fallback = {60,70,80,1};
  CHECK_OK(datamunge_plot_splom_factor_colors(4,ids,4,palette,2,fallback,&mapped));
  if (mapped) {
    CHECK(mapped[0].r == 60 && mapped[3].r == 60 && mapped[1].alpha == .6 && mapped[2].r == 30);
  }
  datamunge_free(mapped);
  CHECK_STATUS(datamunge_plot_splom_factor_colors(3,ids,4,palette,2,fallback,&mapped),DATAMUNGE_INVALID_ARGUMENT);
  CHECK(mapped == NULL);
  datamunge_plot_SplomSpec options = datamunge_plot_splom_defaults();
  options.span = NAN;
  CHECK_STATUS(datamunge_plot_splom_check_options(&options),DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),"Splom::span: span must be in (0, 1]");
}

int main(void) {
  check_input();
  const double x[] = {1,2,3,4,5,6}, y[] = {2,7,3,6,5,4};
  const int codes[] = {0,0,0,1,1,1};
  const int factor[] = {1,1,1,2,2,2};
  const datamunge_text names[] = {{"short",5},{"long category name",18}};
  const datamunge_plot_RGB group[] = {{100,12,13,1},{200,11,12,1}};
  const datamunge_plot_RGB factor_colors[] = {{13,12,100,1},{12,11,200,1}};
  const datamunge_plot_SplomColumn columns[] = {
    {{"x",1},x,NULL,NULL,0,false},
    {{"y",1},y,NULL,NULL,0,false},
    {{"cat",3},NULL,codes,names,2,true}
  };
  datamunge_plot_SplomSpec spec = datamunge_plot_splom_defaults();
  spec.columns = columns;
  spec.n_columns = 3;
  spec.n_rows = 6;
  spec.width = 600;
  spec.height = 490;
  spec.title = datamunge_text_of("Native Splom");
  spec.group_name = datamunge_text_of("cat");
  spec.group_colors = group;
  spec.n_group_colors = 2;
  spec.factor = factor;
  spec.factor_colors = factor_colors;
  spec.n_factor_colors = 2;
  Visit visitor = {0};
  CHECK_OK(datamunge_plot_splom_panels(&spec,begin,finish,&visitor));
  CHECK(visitor.finished == 9);

  datamunge_plot_RPlot* owner;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(owner);
  CHECK_STATUS(datamunge_plot_splom_panel(&spec,3,0,&plot),DATAMUNGE_OUT_OF_RANGE);
  CHECK_OK(datamunge_plot_splom_panel(&spec,2,2,&plot));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owner,&view);
  CHECK(view.n_series > 2);
  if (view.n_series > 2) {
    CHECK(view.series[0].color.b == 100 && view.series[0].color.alpha == .75);
    CHECK(view.series[1].color.b == 200);
  }
  datamunge_plot_RPlot_free(owner);

  spec.factor = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&owner));
  plot = datamunge_plot_RPlot_builder(owner);
  CHECK_OK(datamunge_plot_splom_panel(&spec,2,2,&plot));
  datamunge_plot_RPlot_view(owner,&view);
  CHECK(view.n_series > 0 && view.series[0].color.r == 100);
  datamunge_plot_RPlot_free(owner);

  datamunge_plot_Rendered rendered = {0};
  CHECK_OK(datamunge_plot_splom_render(&spec,DATAMUNGE_PLOT_RENDER_SVG,&rendered));
  if (rendered.data) {
    CHECK(strstr((const char*)rendered.data,"Native Splom") != NULL);
    CHECK(strstr((const char*)rendered.data,"viewBox=\"0 0 600 490\"") != NULL);
  }
  datamunge_free(rendered.data);
  return check_finish();
}
