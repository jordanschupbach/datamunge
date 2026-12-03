/** @file gage_plots.c
 *  @brief Gage R&R six-pack display (C port of gage_plots.cpp).
 */
#include <datamunge/stats/gage_plots.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};
static const datamunge_plot_RGB kOps[6] = {{37, 99, 235, 1.0},  {220, 38, 38, 1.0},  {22, 163, 74, 1.0},
                                           {217, 119, 6, 1.0},  {124, 58, 237, 1.0}, {8, 145, 178, 1.0}};

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_gage_rr: out of memory"); }

static const datamunge_stats_GageComponent* find(const datamunge_stats_GageStudy* g, const char* name) {
  size_t i;
  for (i = 0; i < 7; ++i)
    if (g->components[i].source && strcmp(g->components[i].source, name) == 0) return &g->components[i];
  return NULL;
}

/** std::format("{}", v): shortest round trip, "inf" / "nan" for non-finite values. */
static void append_shortest(datamunge_text_buffer* b, double v) {
  char num[64];
  if (isnan(v)) {
    datamunge_text_append(b, datamunge_text_of(signbit(v) ? "-nan" : "nan"));
  } else if (isinf(v)) {
    datamunge_text_append(b, datamunge_text_of(v < 0 ? "-inf" : "inf"));
  } else {
    const size_t len = datamunge_text_format_double(v, num, sizeof num);
    datamunge_text_append(b, datamunge_text_n(num, len));
  }
}

static datamunge_status set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

#define AT(p, o, r) values[((p) * operators + (o)) * replicates + (r)]

datamunge_status datamunge_stats_plot_gage_rr(datamunge_plot_PlotBuilder* comp, datamunge_plot_PlotBuilder* bp,
                                             datamunge_plot_PlotBuilder* bo, datamunge_plot_PlotBuilder* ip,
                                             const double* values, size_t n, size_t parts, size_t operators,
                                             size_t replicates, const datamunge_stats_GageOptions* options,
                                             const datamunge_text* operator_names, size_t n_names,
                                             datamunge_text units) {
  static const char* const names[4] = {"Total Gage R&R", "Repeatability", "Reproducibility", "Part-to-Part"};
  static const char* const short_names[4] = {"Gage R&R", "Repeat", "Reprod", "Part-to-part"};
  static const char* const mlab[3] = {"% contribution", "% study variation", "% tolerance"};
  static const datamunge_plot_RGB mc[3] = {{37, 99, 235, 1.0}, {147, 179, 245, 1.0}, {107, 114, 128, 1.0}};
  static const datamunge_plot_RGB ref = {148, 163, 184, 1.0}, part_point = {100, 116, 139, 0.6};
  static const char letters[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
  const datamunge_text empty = {"", 0};
  const double nan_value = NAN;
  datamunge_stats_GageStudy g;
  datamunge_text* on = NULL;
  char* own_names = NULL;
  double *px = NULL, *pm = NULL, *ox = NULL, *om = NULL, *xs = NULL, *ys = NULL, *m = NULL;
  datamunge_text_buffer t = {0};
  datamunge_text ylab;
  size_t measures, k, o, p, r, count = 0;
  double bw, top = 0;
  int tol;
  double pos[4];
  datamunge_text lab[4];
  datamunge_status st;
  const datamunge_stats_GageComponent* grr;
  DATAMUNGE_TRY(datamunge_stats_gage_rr(values, n, parts, operators, replicates, options, &g));
  if (n_names != 0 && n_names != operators)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_gage_rr: one name per operator");
  on = (datamunge_text*)datamunge_alloc((operators ? operators : 1) * sizeof(datamunge_text));
  own_names = (char*)datamunge_alloc((operators ? operators : 1) * 10);
  px = (double*)datamunge_alloc((2 * parts + 1) * sizeof(double));
  ox = (double*)datamunge_alloc((2 * operators + 1) * sizeof(double));
  xs = (double*)datamunge_alloc((2 * parts * replicates + 1) * sizeof(double));
  m = (double*)datamunge_alloc((parts + 1) * sizeof(double));
  if (!on || !own_names || !px || !ox || !xs || !m) {
    st = no_memory();
    goto done;
  }
  pm = px + parts, om = ox + operators, ys = xs + parts * replicates;
  for (o = 0; o < operators; ++o) {
    if (n_names) {
      on[o] = operator_names[o];
    } else {
      char* s = own_names + 10 * o;
      memcpy(s, "Operator ", 9);
      s[9] = letters[o % 26];
      on[o] = datamunge_text_n(s, 10);
    }
  }
  ylab = units.size ? units : datamunge_text_of("Measurement");
  tol = isfinite(options->tolerance);
  /* 1. Components of variation. */
  measures = tol ? 3 : 2;
  bw = 0.8 / (double)measures;
  for (k = 0; k < 4; ++k) {
    const datamunge_stats_GageComponent* c = find(&g, names[k]);
    double vals[3];
    size_t mm;
    if (!c) continue;
    vals[0] = c->percent_contribution, vals[1] = c->percent_study_variation, vals[2] = c->percent_tolerance;
    for (mm = 0; mm < measures; ++mm) {
      const double x0 = (double)k - 0.4 + bw * (double)mm;
      if (isfinite(vals[mm])) {
        const double qx[4] = {x0, x0 + bw * 0.92, x0 + bw * 0.92, x0}, qy[4] = {0, 0, vals[mm], vals[mm]};
        TRY_GOTO(datamunge_plot_polygon(comp, qx, 4, qy, 4, mc[mm], true));
        top = top < vals[mm] ? vals[mm] : top;
      }
    }
    pos[count] = (double)k, lab[count] = datamunge_text_of(short_names[k]), ++count;
  }
  for (k = 0; k < measures; ++k)
    TRY_GOTO(datamunge_plot_line(comp, &nan_value, 1, &nan_value, 1, datamunge_text_of(mlab[k]), mc[k], 6.0));
  TRY_GOTO(datamunge_plot_abline(comp, 10, 0.0, ref, 1.0));
  TRY_GOTO(datamunge_plot_abline(comp, 30, 0.0, ref, 1.0));
  TRY_GOTO(datamunge_plot_x_ticks(comp, pos, count, lab, count));
  grr = find(&g, "Total Gage R&R");
  datamunge_text_appendf(&t, "Gage R&R %.1f%% of study variation", grr ? grr->percent_study_variation : NAN);
  if (tol && grr) datamunge_text_appendf(&t, ", %.1f%% of tolerance", grr->percent_tolerance);
  datamunge_text_append(&t, datamunge_text_of("; "));
  append_shortest(&t, g.distinct_categories);
  datamunge_text_append(&t, datamunge_text_of(" distinct categories"));
  TRY_GOTO(datamunge_plot_set_text(comp, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Components of variation")));
  TRY_GOTO(set_buffer(comp, DATAMUNGE_PLOT_SUBTITLE, &t));
  TRY_GOTO(datamunge_plot_set_text(comp, DATAMUNGE_PLOT_X_LABEL, empty));
  TRY_GOTO(datamunge_plot_set_text(comp, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Percent")));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(comp), -0.6, 3.6));
  {
    const double t135 = 1.35 * top;
    TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(comp), 0, 110.0 < t135 ? t135 : 110.0));
  }
  /* 2. By part. */
  for (p = 0; p < parts; ++p) {
    double s = 0;
    for (o = 0; o < operators; ++o)
      for (r = 0; r < replicates; ++r) {
        const double off = operators > 1 ? -0.2 + 0.4 * (double)o / (double)(operators - 1) : 0.0;
        const double x = (double)(p + 1) + off, y = AT(p, o, r);
        TRY_GOTO(datamunge_plot_points(bp, &x, 1, &y, 1, empty, part_point, 3));
        s += AT(p, o, r);
      }
    px[p] = (double)(p + 1), pm[p] = s / (double)(operators * replicates);
  }
  TRY_GOTO(datamunge_plot_line(bp, px, parts, pm, parts, empty, kInk, 1.6));
  TRY_GOTO(datamunge_plot_points(bp, px, parts, pm, parts, empty, kInk, 5));
  TRY_GOTO(datamunge_plot_set_text(bp, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Measurements by part")));
  TRY_GOTO(datamunge_plot_set_text(bp, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of("grey: all measurements; black: part means")));
  TRY_GOTO(datamunge_plot_set_text(bp, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Part")));
  TRY_GOTO(datamunge_plot_set_text(bp, DATAMUNGE_PLOT_Y_LABEL, ylab));
  /* 3. By operator. */
  for (o = 0; o < operators; ++o) {
    const size_t ny = parts * replicates;
    datamunge_plot_RGB col = kOps[o % 6];
    double mean = 0;
    size_t q = 0;
    for (p = 0; p < parts; ++p)
      for (r = 0; r < replicates; ++r) ys[q++] = AT(p, o, r);
    for (q = 0; q < ny; ++q) xs[q] = (double)(o + 1) - 0.18 + 0.36 * (double)(q % 7) / 6.0;
    col.alpha = 0.45;
    TRY_GOTO(datamunge_plot_points(bo, xs, ny, ys, ny, empty, col, 3.2));
    for (q = 0; q < ny; ++q) mean += ys[q] / (double)ny;
    ox[o] = (double)(o + 1), om[o] = mean;
  }
  TRY_GOTO(datamunge_plot_line(bo, ox, operators, om, operators, empty, kInk, 1.6));
  TRY_GOTO(datamunge_plot_points(bo, ox, operators, om, operators, empty, kInk, 6));
  TRY_GOTO(datamunge_plot_x_ticks(bo, ox, operators, on, operators));
  TRY_GOTO(datamunge_plot_set_text(bo, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Measurements by operator")));
  TRY_GOTO(datamunge_plot_set_text(bo, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of("black: operator means")));
  TRY_GOTO(datamunge_plot_set_text(bo, DATAMUNGE_PLOT_X_LABEL, empty));
  TRY_GOTO(datamunge_plot_set_text(bo, DATAMUNGE_PLOT_Y_LABEL, ylab));
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(bo), 0.5, (double)operators + 0.5));
  /* 4. Interaction. */
  {
    double mlo = 1e300, mhi = -1e300, ip_p = NAN;
    for (o = 0; o < operators; ++o) {
      for (p = 0; p < parts; ++p) {
        double s = 0;
        for (r = 0; r < replicates; ++r) s += AT(p, o, r);
        m[p] = s / (double)replicates;
        mlo = m[p] < mlo ? m[p] : mlo;
        mhi = mhi < m[p] ? m[p] : mhi;
      }
      TRY_GOTO(datamunge_plot_line(ip, px, parts, m, parts, on[o], kOps[o % 6], 1.8));
      TRY_GOTO(datamunge_plot_points(ip, px, parts, m, parts, empty, kOps[o % 6], 4));
    }
    for (k = 0; k < g.anova_count; ++k)
      if (g.anova[k].source && strcmp(g.anova[k].source, "Part x Operator") == 0) ip_p = g.anova[k].p_value;
    TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Operator \xc3\x97 part interaction")));
    if (g.interaction_pooled)
      datamunge_text_appendf(&t, "interaction pooled into repeatability (p > %g)", options->pool_interaction_above);
    else if (isfinite(ip_p))
      datamunge_text_appendf(&t, "interaction p = %.3g", ip_p);
    else
      datamunge_text_append(&t, datamunge_text_of("means of the replicates"));
    TRY_GOTO(set_buffer(ip, DATAMUNGE_PLOT_SUBTITLE, &t));
    TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Part")));
    TRY_GOTO(datamunge_plot_set_text(ip, DATAMUNGE_PLOT_Y_LABEL, ylab));
    TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(ip), mlo - 0.05 * (mhi - mlo),
                                                      mhi + 0.35 * (mhi - mlo)));
  }
  st = DATAMUNGE_OK;
done:
  datamunge_text_buffer_free(&t);
  datamunge_free(on);
  datamunge_free(own_names);
  datamunge_free(px);
  datamunge_free(ox);
  datamunge_free(xs);
  datamunge_free(m);
  return st;
}
