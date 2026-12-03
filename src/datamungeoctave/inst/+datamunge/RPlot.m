classdef RPlot < datamunge.Plot
  % RPlot  A single R-base-graphics-style plot, spelled `dm::Plot` in user code.
  %
  %   obj = datamunge.RPlot ()
  %   obj = datamunge.RPlot (x, y)
  %
  %   Covers R's high-level plotting calls (`plot()`, `hist()`, `barplot()`, `boxplot()`, `pie()`,
  %   `curve()`, `qqnorm()`, ...) as constructors and static factories, plus the "add to the
  %   current plot" verbs R exposes as separate functions (`points()`, `lines()`, `abline()`,
  %   `legend()`, `text()`, ...) as chainable member functions. A plot is an ordinary value: it
  %   owns copies of its data, copies cheaply enough to pass around, and draws nothing until it
  %   is rendered with to_svg(), save(), or show().
  %
  %   Two composition styles mix freely. Setters such as set_title() and verbs such as points()
  %   mutate the plot and return `RPlot&` for chaining; the pipe `plot | dm::points(...)` (see
  %   compose.hpp) appends a reusable layer to a copy. A fresh plot has the title
  %   "datamunge plot", axis labels "x" and "y", a 960x640 canvas, and a light grid.
  %
  %   Example:
  %     const auto x = dm::seql(-2.0, 2.0, 9);
  %     auto plt = dm::Plot(x, x * x)
  %                    .set_title("Parabola")
  %                    .set_xlab("x")
  %                    .set_ylab("x squared");
  %     plt.lines(x, x * x, dm::RGB{220, 38, 38}).abline_h(0.0);
  %     plt.save("parabola.svg");
  %
  %   Inherits from datamunge.Plot.
  %
  %   Methods:
  %     size_  Sets the canvas size in pixels (default 960 by 640), like the `width`/`height` of R's `png()` or `svg()` device.
  %     dpi  Sets the resolution PNG and PDF output is rasterized at, like R's `png(res = )` and ggsave()'s `dpi =` (default 96).
  %     title  Sets the main heading, like R's `main =`; an empty string removes it.
  %     subtitle  Sets the subtitle and returns this plot for chaining RPlot verbs; same as set_subtitle().
  %     x_label  Sets the horizontal-axis label; same as xlab() and set_xlab().
  %     y_label  Sets the vertical-axis label; same as ylab() and set_ylab().
  %     xlab  R-style alias for x_label(), like R's `xlab =`.
  %     ylab  R-style alias for y_label(), like R's `ylab =`.
  %     set_title  Sets the main heading drawn above the plotting area (R's `main =`).
  %     set_subtitle  Sets the smaller second heading drawn beneath the title (unlike R's `sub =`, which sits below the x axis).
  %     set_xlab  Sets the horizontal-axis label (R's `xlab =`).
  %     set_ylab  Sets the vertical-axis label (R's `ylab =`).
  %     set_col  Recolors every data series already on the plot (R's `col =` applied after the fact).
  %     background  Sets the fill color of the whole canvas, like R's `par(bg =)`.
  %     axis_color  Sets the color of the axis lines and of all plot-level text: tick labels, axis labels, title, and subtitle (R's `col.axis`, `col.lab`, and `col.main` in one).
  %     grid_color  Sets the color of the background grid lines (default light gray `{229, 231, 235}`).
  %     show_grid  Turns the light background grid on or off (on by default), like adding or omitting R's `grid()`.
  %     x_limits  Fixes the visible x range, like R's `xlim = c(min_x, max_x)`.
  %     aspect  Fixes the ratio of the length of one y unit to one x unit, like R's `asp`.
  %     y_limits  Fixes the visible y range, like R's `ylim = c(min_y, max_y)`.
  %     xlim  Short spelling of x_limits(), matching R's xlim plot argument. Fixes the horizontal plotting range without automatic padding. Data outside the range follows x_limits() rendering behavior; this does not filter layers.
  %     ylim  Short spelling of y_limits(), matching R's ylim plot argument. Fixes the vertical plotting range without automatic padding; layers are retained.
  %     hide_axes  Hides the axis lines, tick labels, grid, and axis labels, like R's `axes = FALSE, ann = FALSE` (the title and subtitle are still drawn).
  %     x_tick_labels  Replaces the numeric x ticks with `labels` at x = 0, 1, 2, ..., like R's `axis(1, at = 0:(n - 1), labels = labels)`.
  %     x_ticks  Replaces the numeric x ticks with `labels` drawn at data positions `positions`, like R's `axis(1, at = positions, labels = labels)`.
  %     y_tick_labels  Replaces the numeric y ticks with `labels` at y = 0, 1, 2, ..., like R's `axis(2, at = 0:(n - 1), labels = labels)`.
  %     y_ticks  Replaces the numeric y ticks with `labels` drawn at data positions `positions`, like R's `axis(2, at = positions, labels = labels)`.
  %     margins  Overrides the automatic outer margins around the plotting area, in pixels, like R's `par(mai =)` (which uses inches and orders bottom, left, top, right).
  %     tick_font_size  Sets the tick-label font size in pixels (default 12), like R's `cex.axis`.
  %     pretty_ticks  Places numeric ticks at round values (default on) instead of six evenly spaced ticks across the range, in the spirit of R's `pretty()`.
  %     points  Adds a scatter series to this plot, like R's `points(x, y, col = color)`.
  %     points_colored  Appends scatter points with a recycled per-point RGB(A) palette. Coordinates must have equal nonzero lengths; colors must not be empty. A partial palette cycle is allowed without a warning. Colors retain their own alpha. The series is unlabeled, so it never appears in the automatic legend.
  %     line  Adds a line joining the points in input order, like R's `lines(x, y, col = color, lwd = stroke_width)`; same as lines().
  %     lines  Adds a line joining the points in input order, like R's `lines(x, y, col = color, lwd = stroke_width)`.
  %     marker  Sets the marker shape of the most recently added scatter layer.
  %     bars  Adds vertical bars centered at arbitrary x positions, the low-level form behind barplot() and hist() (R's `rect()` from 0 to each height).
  %     box  Adds one box-and-whisker from precomputed statistics at an arbitrary x position, the low-level form behind boxplot() (R's `bxp()`).
  %     abline  Adds the reference line y = intercept + slope * x across the plotting area, like R's `abline(a = intercept, b = slope)`.
  %     abline_h  Adds a horizontal reference line at y = `y_value`, like R's `abline(h = y_value)`.
  %     abline_v  Adds a vertical reference line at x = `x_value`, like R's `abline(v = x_value)`.
  %     qqline  Adds the reference line of a normal Q-Q plot, like R's `qqline(y)`: the line through the first and third quartiles of `data` and of the standard normal.
  %     legend  Adds manual legend rows, like R's `legend(legend = labels, col = colors)`.
  %     text  Draws `label` centered on the data point (`x`, `y`), like R's `text(x, y, labels = label)`.
  %     polygon  Draws the closed polygon through the vertices (x[i], y[i]), like R's `polygon(x, y, col = color)`.
  %     image  Draws a grid of coloured rectangles, one per value of `z`, like R's `image(x, y, z)`.
  %     segments  Draws one straight segment from (x0[i], y0[i]) to (x1[i], y1[i]) for each i, like R's `segments(x0, y0, x1, y1)`.
  %     steps  Adds a right-continuous step line.
  %     stems  Adds vertical sticks from a baseline.
  %     lollipop  Adds a stem and marker per observation.
  %     area  Fills the area between a curve and a baseline.
  %     ribbon  Fills the band between lower and upper curves.
  %     error_bars  Adds vertical intervals with horizontal end caps.
  %     rectangles  Adds filled rectangles defined by data-space bounds.
  %     horizontal_bars  Adds horizontal bars anchored at x = 0.
  %     grouped_bars  Adds adjacent bars for multiple series at each category.
  %     stacked_bars  Stacks positive and negative values separately from zero.
  %     waterfall  Adds floating bars for cumulative changes.
  %     ecdf  Adds an empirical cumulative distribution step line.
  %     rug  Adds short vertical ticks at observed x values.
  %     density  Adds a Gaussian kernel density estimate.
  %     violin  Adds a vertical mirrored kernel density for one sample.
  %     bubbles  Adds markers with independently specified radii.
  %     arrows  Adds one arrow for each data-space displacement vector.
  %     contour  Adds the contour of a sampled scalar field at a given level.
  %     candlesticks  Draws open-to-close bodies with low-to-high wicks.
  %     ohlc  Draws low-to-high bars with a left opening tick and a right closing tick.
  %     dumbbell  Connects two observations along each horizontal category row.
  %     dot_stack  Stacks one dot per observation at each distinct sample value.
  %     population_pyramid  Draws two nonnegative populations on opposite sides of zero.
  %     frequency_polygon  Connects the centers of equal-width histogram bins.
  %     qqplot  Plots the empirical quantiles of two samples.
  %     bland_altman  Plots paired differences against paired means.
  %     autocorrelation  Plots sample autocorrelations as vertical stems.
  %     forest  Plots point estimates with horizontal intervals.
  %     pareto  Draws descending category shares and their cumulative share.
  %     stacked_area  Fills cumulative bands above a common zero baseline.
  %     parallel_coordinates  Connects one normalized observation across parallel axes.
  %     ternary  Plots nonnegative triples using barycentric coordinates.
  %     wireframe  Projects the rows and columns of a sampled height field.
  %     treemap  Partitions a rectangle into area-proportional tiles.
  %     arc_diagram  Connects nodes on a single horizontal baseline with semicircular arcs.
  %     choropleth  Colors region polygons on one shared numeric scale.
  %     radar  Connects normalized values on evenly spaced radial spokes.
  %
  %   Static methods:
  %     create  Returns a fresh empty plot; same as the default constructor `dm::Plot()`.
  %     plot  Builds a scatter, line, or line-plus-points plot of `y` against `x`, like R's `plot(x, y, type = "p" | "l" | "b")`.
  %     hist  Builds a frequency histogram of `data` with `bins` equal-width bins, like R's `hist(x, breaks = bins)`.
  %     barplot  Builds a bar chart with one bar per height, like R's `barplot(heights, names.arg = names)`.
  %     boxplot  Builds side-by-side box-and-whisker plots, one per group, like R's `boxplot(list(...), names = names)`.
  %     pie  Builds a pie chart with one wedge per value, like R's `pie(x, labels = names, col = colors, clockwise = TRUE)`.
  %     curve  Plots a function over [`from`, `to`] as a line, like R's `curve(expr, from, to, n)`.
  %     qqnorm  Builds a normal Q-Q plot: the sorted `data` against standard-normal quantiles, like R's `qqnorm(y)`.
  %
  %   C++: class datamunge::graphics::RPlot
  %
  %   See also: datamunge.points(), datamunge.legend(), datamunge.Histogram, datamunge.Splom, datamunge.RLayout
  methods
    function obj = RPlot (varargin)
      % RPlot  Construct a C++ datamunge::graphics::RPlot.
      %
      %   obj = datamunge.RPlot ()
      %   obj = datamunge.RPlot (x, y)
      %
      %   Example:
      %     auto plt = dm::Plot();
      %     std::print("{} | {} | {}\n", plt.title_text(), plt.x_label_text(), plt.y_label_text());
      %     // datamunge plot | x | y
      %
      %   Constructs an empty plot with default labels and styling, ready for layers.
      %
      %   C++: datamunge::graphics::RPlot::RPlot()
      %   C++: datamunge::graphics::RPlot::RPlot(std::vector<double> x, std::vector<double> y)
      obj@datamunge.Plot(struct('rosetta_skip__', true));
      if nargin == 1 && isstruct (varargin{1}) && isfield (varargin{1}, 'rosetta_skip__')
        return;
      end
      __datamunge__(-2, obj, 652, false, varargin{:});
    end
    function r = size_ (obj, width, height)
      % size_  Sets the canvas size in pixels (default 960 by 640), like the `width`/`height` of R's `png()` or `svg()` device.
      %
      %   r = obj.size_ (width, height)
      %
      %   Not validated here: rendering throws std::runtime_error when the canvas leaves no room
      %   inside the margins (by default the canvas must exceed 114 by 156 pixels).
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(1.0, 2.0)).size(400, 300);
      %     std::print("{}x{}\n", plt.width(), plt.height());  // 400x300
      %
      %   Inputs:
      %     width  integer: Canvas width in pixels.
      %     height  integer: Canvas height in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::size(std::size_t width, std::size_t height)
      %
      %   See also: datamunge.margins()
      r = __datamunge__(562, obj, width, height);
    end
    function r = dpi (obj, value_)
      % dpi  Sets the resolution PNG and PDF output is rasterized at, like R's `png(res = )` and ggsave()'s `dpi =` (default 96).
      %
      %   r = obj.dpi (value_)
      %
      %   The layout, text and line widths keep their size relative to the plot; only the pixel
      %   count changes: a plot of width(units::inch{8}) saves as a 768-pixel-wide PNG at 96 dpi
      %   and a 2400-pixel-wide one at 300 dpi. A PNG records the resolution (its pHYs chunk) so
      %   other programs show it at its physical size; a PDF keeps its page size and gains detail.
      %   SVG output is vector and is unaffected.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(1.0, 2.0)).width(dm::units::inch{2}).dpi(300);
      %     std::print("{} {}\n", plt.width(), plt.dpi());   // 192 300
      %
      %   References:
      %   - R png() `res` argument: https://stat.ethz.ch/R-manual/R-devel/library/grDevices/html/png.html
      %   - ggplot2 ggsave() `dpi` argument: https://ggplot2.tidyverse.org/reference/ggsave.html
      %
      %   Inputs:
      %     value_  double: Dots per inch; finite and positive.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `value` is not finite and positive. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::dpi(double value)
      %
      %   See also: datamunge.Length), datamunge.Length), datamunge.save()
      r = __datamunge__(563, obj, value_);
    end
    function r = title (obj, value_)
      % title  Sets the main heading, like R's `main =`; an empty string removes it.
      %
      %   r = obj.title (value_)
      %
      %   Inputs:
      %     value_  char row: Heading text (copied).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::title(std::string value)
      %
      %   See also: datamunge.set_title()
      r = __datamunge__(564, obj, value_);
    end
    function r = subtitle (obj, value_)
      % subtitle  Sets the subtitle and returns this plot for chaining RPlot verbs; same as set_subtitle().
      %
      %   r = obj.subtitle (value_)
      %
      %   Inputs:
      %     value_  char row: Subtitle text drawn under the title; empty removes it.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::subtitle(std::string value)
      %
      %   See also: datamunge.set_subtitle()
      r = __datamunge__(565, obj, value_);
    end
    function r = x_label (obj, value_)
      % x_label  Sets the horizontal-axis label; same as xlab() and set_xlab().
      %
      %   r = obj.x_label (value_)
      %
      %   Inputs:
      %     value_  char row: Label text (copied).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::x_label(std::string value)
      %
      %   See also: datamunge.set_xlab()
      r = __datamunge__(566, obj, value_);
    end
    function r = y_label (obj, value_)
      % y_label  Sets the vertical-axis label; same as ylab() and set_ylab().
      %
      %   r = obj.y_label (value_)
      %
      %   Inputs:
      %     value_  char row: Label text (copied).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::y_label(std::string value)
      %
      %   See also: datamunge.set_ylab()
      r = __datamunge__(567, obj, value_);
    end
    function r = xlab (obj, value_)
      % xlab  R-style alias for x_label(), like R's `xlab =`.
      %
      %   r = obj.xlab (value_)
      %
      %   Inputs:
      %     value_  char row: Label text (copied).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::xlab(std::string value)
      %
      %   See also: datamunge.set_xlab()
      r = __datamunge__(568, obj, value_);
    end
    function r = ylab (obj, value_)
      % ylab  R-style alias for y_label(), like R's `ylab =`.
      %
      %   r = obj.ylab (value_)
      %
      %   Inputs:
      %     value_  char row: Label text (copied).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ylab(std::string value)
      %
      %   See also: datamunge.set_ylab()
      r = __datamunge__(569, obj, value_);
    end
    function r = set_title (obj, value_)
      % set_title  Sets the main heading drawn above the plotting area (R's `main =`).
      %
      %   r = obj.set_title (value_)
      %
      %   The plot owns a copy of the text. An empty string clears the heading; a fresh plot
      %   shows "datamunge plot" until this is called. Same as title().
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0, 3.0), dm::c(2.0, 4.0, 8.0))
      %                    .set_title("Growth")
      %                    .set_subtitle("Doubling every step")
      %                    .set_xlab("Step")
      %                    .set_ylab("Count");
      %     std::print("{} / {}\n", plt.title_text(), plt.subtitle_text());
      %     // Growth / Doubling every step
      %
      %   Inputs:
      %     value_  char row: Heading text.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::set_title(std::string value)
      %
      %   See also: datamunge.set_subtitle(), datamunge.set_xlab(), datamunge.set_ylab(), datamunge.title()
      r = __datamunge__(570, obj, value_);
    end
    function r = set_subtitle (obj, value_)
      % set_subtitle  Sets the smaller second heading drawn beneath the title (unlike R's `sub =`, which sits below the x axis).
      %
      %   r = obj.set_subtitle (value_)
      %
      %   The plot owns a copy of the text. Empty (the default) draws no subtitle and reserves no
      %   extra top margin. Same as subtitle().
      %
      %   Example:
      %     auto plt = dm::Plot().set_title("Iris Dataset").set_subtitle("Sepal Width vs Length");
      %     plt.set_subtitle("");  // remove it again
      %
      %   Inputs:
      %     value_  char row: Subtitle text.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::set_subtitle(std::string value)
      %
      %   See also: datamunge.set_title(), datamunge.subtitle()
      r = __datamunge__(571, obj, value_);
    end
    function r = set_xlab (obj, value_)
      % set_xlab  Sets the horizontal-axis label (R's `xlab =`).
      %
      %   r = obj.set_xlab (value_)
      %
      %   The plot owns a copy of the text; the default is "x" and an empty string hides the
      %   label. Same as xlab() and x_label().
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(3.0, 4.0)).set_xlab("Sepal Width");
      %     std::print("{}\n", plt.x_label_text());  // Sepal Width
      %
      %   Inputs:
      %     value_  char row: Axis label text.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::set_xlab(std::string value)
      %
      %   See also: datamunge.set_ylab(), datamunge.xlab()
      r = __datamunge__(572, obj, value_);
    end
    function r = set_ylab (obj, value_)
      % set_ylab  Sets the vertical-axis label (R's `ylab =`).
      %
      %   r = obj.set_ylab (value_)
      %
      %   The plot owns a copy of the text; the default is "y" and an empty string hides the
      %   label. Same as ylab() and y_label().
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(3.0, 4.0)).set_ylab("Sepal Length");
      %     std::print("{}\n", plt.y_label_text());  // Sepal Length
      %
      %   Inputs:
      %     value_  char row: Axis label text.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::set_ylab(std::string value)
      %
      %   See also: datamunge.set_xlab(), datamunge.ylab()
      r = __datamunge__(573, obj, value_);
    end
    function r = set_col (obj, varargin)
      % set_col  Recolors every data series already on the plot (R's `col =` applied after the fact).
      %
      %   r = obj.set_col (color)
      %
      %   Every existing series (points, lines, bars, ...) takes `color`, and per-point palettes
      %   from dm::points(...).set_col() or points_colored() are cleared, so the whole plot becomes
      %   one color. Only layers present now are affected: points added later keep their own
      %   colors. Reference lines (abline) and manual legend entries keep their explicit colors.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0, 3.0), dm::c(3.0, 1.0, 2.0))
      %                    .set_col(dm::RGB{220, 100, 255});
      %     std::print("{}\n", plt.series()[0].color.r);  // 220
      %
      %   Overloads are chosen at run time from the argument types (C++):
      %   C++: RPlot & datamunge::graphics::RPlot::set_col(RGBA color)
      %   C++: RPlot & datamunge::graphics::RPlot::set_col(std::string color)
      %   C++: RPlot & datamunge::graphics::RPlot::set_col(const char * color)
      %
      %   See also: datamunge.string), datamunge.points()
      r = __datamunge__(574, obj, varargin{:});
    end
    function r = background (obj, color)
      % background  Sets the fill color of the whole canvas, like R's `par(bg =)`.
      %
      %   r = obj.background (color)
      %
      %   The default is white `{255, 255, 255}`. The color fills the margins as well as the
      %   plotting area. Its alpha is ignored: the background is always drawn opaque.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(1.0, 2.0))
      %                    .background(dm::RGB{17, 24, 39})
      %                    .axis_color(dm::RGB{229, 231, 235})
      %                    .grid_color(dm::RGB{55, 65, 81});  // a dark theme
      %     std::print("{} {}\n", plt.background_color().r, plt.axes_color().r);  // 17 229
      %
      %   References:
      %   - R `par()` (`bg`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/par.html
      %
      %   Inputs:
      %     color  datamunge.RGB: Canvas fill color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::background(RGBA color)
      %
      %   See also: datamunge.axis_color(), datamunge.grid_color()
      r = __datamunge__(575, obj, color);
    end
    function r = axis_color (obj, color)
      % axis_color  Sets the color of the axis lines and of all plot-level text: tick labels, axis labels, title, and subtitle (R's `col.axis`, `col.lab`, and `col.main` in one).
      %
      %   r = obj.axis_color (color)
      %
      %   The default is slate gray `{55, 65, 81}`. Legend text follows it too; text() labels and
      %   data layers keep their own colors.
      %
      %   Example:
      %   See background(), which builds a dark theme with all three color setters.
      %
      %   References:
      %   - R `par()` (`col.axis`, `col.lab`, `col.main`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/par.html
      %
      %   Inputs:
      %     color  datamunge.RGB: Axis and text color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::axis_color(RGBA color)
      %
      %   See also: datamunge.background(), datamunge.grid_color()
      r = __datamunge__(576, obj, color);
    end
    function r = grid_color (obj, color)
      % grid_color  Sets the color of the background grid lines (default light gray `{229, 231, 235}`).
      %
      %   r = obj.grid_color (color)
      %
      %   Has no visible effect while the grid is off (show_grid(false)) or the axes are hidden.
      %
      %   Example:
      %   See background(), which builds a dark theme with all three color setters.
      %
      %   Inputs:
      %     color  datamunge.RGB: Grid-line color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::grid_color(RGBA color)
      %
      %   See also: datamunge.show_grid(), datamunge.background()
      r = __datamunge__(577, obj, color);
    end
    function r = show_grid (obj, varargin)
      % show_grid  Turns the light background grid on or off (on by default), like adding or omitting R's `grid()`.
      %
      %   r = obj.show_grid ()
      %   r = obj.show_grid (enabled)
      %
      %   One vertical line per x tick and one horizontal line per y tick, so the grid always lines
      %   up with the tick labels (round values, evenly spaced ticks, or custom tick positions).
      %   Hidden axes hide the grid too.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(1.0, 2.0)).show_grid(false);
      %     std::print("{}\n", plt.grid_visible());  // false
      %
      %   References:
      %   - R `grid()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/grid.html
      %
      %   Inputs:
      %     enabled  logical, default true: True (the default) draws the grid; false omits it.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::show_grid(bool enabled = true)
      %
      %   See also: datamunge.grid_color(), datamunge.hide_axes()
      r = __datamunge__(578, obj, varargin{:});
    end
    function r = x_limits (obj, min_x, max_x)
      % x_limits  Fixes the visible x range, like R's `xlim = c(min_x, max_x)`.
      %
      %   r = obj.x_limits (min_x, max_x)
      %
      %   Without limits the x range is fitted to every layer (and vertical reference line), plus
      %   5% padding on each side. With limits, the plotting area spans exactly [`min_x`, `max_x`]
      %   with no padding (R pads `xlim` by 4% unless `xaxs = "i"`). Data outside the range is not
      %   clipped and may be drawn over the margins.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0, 3.0), dm::c(1.0, 4.0, 9.0))
      %                    .x_limits(0.0, 4.0)
      %                    .y_limits(0.0, 10.0);
      %     std::print("{} {} {}\n", plt.has_x_limits(), plt.x_max(), plt.y_max());  // true 4 10
      %
      %   References:
      %   - R `plot.default()` (`xlim`, `ylim`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.default.html
      %
      %   Inputs:
      %     min_x  double: Left edge of the plotting area, in data units.
      %     max_x  double: Right edge; must be greater than `min_x`.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  Unless `max_x > min_x` (NaN fails); the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::x_limits(double min_x, double max_x)
      %
      %   See also: datamunge.y_limits()
      r = __datamunge__(579, obj, min_x, max_x);
    end
    function r = aspect (obj, ratio)
      % aspect  Fixes the ratio of the length of one y unit to one x unit, like R's `asp`.
      %
      %   r = obj.aspect (ratio)
      %
      %   When the plot is drawn, the axis whose units would be too long is widened symmetrically
      %   about the centre of its range (including any limits set with x_limits() or y_limits()), so
      %   the requested ratio holds for the final plotting area. `aspect(1)` makes circles round.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(-1.0, 1.0), dm::c(-1.0, 1.0)).aspect(1.0);
      %     std::print("{}\n", plt.aspect_ratio());  // 1
      %
      %   References:
      %   - R `plot.window()` (`asp`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.window.html
      %
      %   Inputs:
      %     ratio  double: Positive ratio, or zero to scale the axes independently (the default).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `ratio` is negative or not finite; the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::aspect(double ratio)
      %
      %   See also: datamunge.x_limits(), datamunge.y_limits()
      r = __datamunge__(580, obj, ratio);
    end
    function r = y_limits (obj, min_y, max_y)
      % y_limits  Fixes the visible y range, like R's `ylim = c(min_y, max_y)`.
      %
      %   r = obj.y_limits (min_y, max_y)
      %
      %   Without limits the y range is fitted to every layer, plus 10% padding at each end (bar
      %   layers also include y = 0). With limits, the plotting area spans exactly
      %   [`min_y`, `max_y`]. Data outside the range is not clipped.
      %
      %   Example:
      %   See x_limits(), which sets both ranges.
      %
      %   References:
      %   - R `plot.default()` (`xlim`, `ylim`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.default.html
      %
      %   Inputs:
      %     min_y  double: Bottom edge of the plotting area, in data units.
      %     max_y  double: Top edge; must be greater than `min_y`.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  Unless `max_y > min_y` (NaN fails); the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::y_limits(double min_y, double max_y)
      %
      %   See also: datamunge.x_limits()
      r = __datamunge__(581, obj, min_y, max_y);
    end
    function r = xlim (obj, min_x, max_x)
      % xlim  Short spelling of x_limits(), matching R's xlim plot argument. Fixes the horizontal plotting range without automatic padding. Data outside the range follows x_limits() rendering behavior; this does not filter layers.
      %
      %   r = obj.xlim (min_x, max_x)
      %
      %   Example:
      %     auto plt = dm::plot().points(dm::c(0, 1), dm::c(1, 2)).xlim(0, 1).ylim(-4, 4);
      %     std::print("{} {}\n", plt.x_max(), plt.y_min()); // 1 -4
      %
      %   Inputs:
      %     min_x  double: Left edge in data units.
      %     max_x  double: Right edge; must be greater than min_x.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  Unless max_x > min_x (NaN fails); the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::xlim(double min_x, double max_x)
      %
      %   See also: datamunge.x_limits(), datamunge.ylim()
      r = __datamunge__(582, obj, min_x, max_x);
    end
    function r = ylim (obj, min_y, max_y)
      % ylim  Short spelling of y_limits(), matching R's ylim plot argument. Fixes the vertical plotting range without automatic padding; layers are retained.
      %
      %   r = obj.ylim (min_y, max_y)
      %
      %   Example:
      %   See xlim(), whose example uses both aliases.
      %
      %   Inputs:
      %     min_y  double: Bottom edge in data units.
      %     max_y  double: Top edge; must be greater than min_y.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  Unless max_y > min_y (NaN fails); the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ylim(double min_y, double max_y)
      %
      %   See also: datamunge.y_limits(), datamunge.xlim()
      r = __datamunge__(583, obj, min_y, max_y);
    end
    function r = hide_axes (obj, varargin)
      % hide_axes  Hides the axis lines, tick labels, grid, and axis labels, like R's `axes = FALSE, ann = FALSE` (the title and subtitle are still drawn).
      %
      %   r = obj.hide_axes ()
      %   r = obj.hide_axes (enabled)
      %
      %   pie() turns this on. Margins are unchanged, so call margins() as well to let the data use
      %   the freed space.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0), dm::c(1.0, 2.0)).hide_axes();
      %     std::print("{}\n", plt.axes_hidden());  // true
      %
      %   References:
      %   - R `plot.default()` (`axes`, `ann`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.default.html
      %
      %   Inputs:
      %     enabled  logical, default true: True (the default) hides them; false shows them again.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::hide_axes(bool enabled = true)
      %
      %   See also: datamunge.show_grid(), datamunge.margins()
      r = __datamunge__(584, obj, varargin{:});
    end
    function r = x_tick_labels (obj, labels)
      % x_tick_labels  Replaces the numeric x ticks with `labels` at x = 0, 1, 2, ..., like R's `axis(1, at = 0:(n - 1), labels = labels)`.
      %
      %   r = obj.x_tick_labels (labels)
      %
      %   Matches the bar positions of barplot() and boxplot(). Clears any positions set by
      %   x_ticks(); an empty vector restores the numeric ticks.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(0.0, 1.0, 2.0), dm::c(5.0, 3.0, 4.0))
      %                    .x_tick_labels({"low", "mid", "high"});
      %     std::print("{}\n", plt.x_tick_label_list()[2]);  // high
      %
      %   References:
      %   - R `axis()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/axis.html
      %
      %   Inputs:
      %     labels  cell array of char: Tick texts, in order.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::x_tick_labels(std::vector<std::string> labels)
      %
      %   See also: datamunge.x_ticks(), datamunge.y_tick_labels()
      r = __datamunge__(585, obj, labels);
    end
    function r = x_ticks (obj, positions, labels)
      % x_ticks  Replaces the numeric x ticks with `labels` drawn at data positions `positions`, like R's `axis(1, at = positions, labels = labels)`.
      %
      %   r = obj.x_ticks (positions, labels)
      %
      %   Positions need not be sorted or inside the visible range. Two empty vectors restore the
      %   numeric ticks.
      %
      %   Example:
      %     const auto x = dm::seql(0.0, 6.283, 50);
      %     auto plt = dm::Plot(x, dm::sin(x))
      %                    .x_ticks({0.0, 3.1416, 6.2832}, {"0", "pi", "2 pi"})
      %                    .y_ticks({-1.0, 0.0, 1.0}, {"min", "0", "max"});
      %     std::print("{}\n", plt.x_tick_position_list()[1]);  // 3.1416
      %
      %   References:
      %   - R `axis()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/axis.html
      %
      %   Inputs:
      %     positions  double vector: x data coordinates of the ticks.
      %     labels  cell array of char: Tick texts, one per position.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the two vectors differ in length; the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::x_ticks(std::vector<double> positions, std::vector<std::string> labels)
      %
      %   See also: datamunge.x_tick_labels(), datamunge.y_ticks()
      r = __datamunge__(586, obj, positions, labels);
    end
    function r = y_tick_labels (obj, labels)
      % y_tick_labels  Replaces the numeric y ticks with `labels` at y = 0, 1, 2, ..., like R's `axis(2, at = 0:(n - 1), labels = labels)`.
      %
      %   r = obj.y_tick_labels (labels)
      %
      %   Clears any positions set by y_ticks(); an empty vector restores the numeric ticks.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(3.0, 5.0), dm::c(0.0, 1.0)).y_tick_labels({"no", "yes"});
      %     std::print("{}\n", plt.y_tick_label_list().size());  // 2
      %
      %   References:
      %   - R `axis()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/axis.html
      %
      %   Inputs:
      %     labels  cell array of char: Tick texts, in order.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::y_tick_labels(std::vector<std::string> labels)
      %
      %   See also: datamunge.y_ticks(), datamunge.x_tick_labels()
      r = __datamunge__(587, obj, labels);
    end
    function r = y_ticks (obj, positions, labels)
      % y_ticks  Replaces the numeric y ticks with `labels` drawn at data positions `positions`, like R's `axis(2, at = positions, labels = labels)`.
      %
      %   r = obj.y_ticks (positions, labels)
      %
      %   Two empty vectors restore the numeric ticks.
      %
      %   Example:
      %   See x_ticks(), which sets both axes.
      %
      %   References:
      %   - R `axis()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/axis.html
      %
      %   Inputs:
      %     positions  double vector: y data coordinates of the ticks.
      %     labels  cell array of char: Tick texts, one per position.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the two vectors differ in length; the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::y_ticks(std::vector<double> positions, std::vector<std::string> labels)
      %
      %   See also: datamunge.y_tick_labels(), datamunge.x_ticks()
      r = __datamunge__(588, obj, positions, labels);
    end
    function r = margins (obj, left, right, top, bottom)
      % margins  Overrides the automatic outer margins around the plotting area, in pixels, like R's `par(mai =)` (which uses inches and orders bottom, left, top, right).
      %
      %   r = obj.margins (left, right, top, bottom)
      %
      %   The automatic margins are left 90, right 24, top 72 (96 when a subtitle is set), and
      %   bottom 84; they leave room for the title, axis labels, and ticks. Explicit margins are used
      %   as given, with no extra room for a subtitle. Tight margins suit small multi-panel tiles
      %   whose title and axis labels are empty. Rendering throws std::runtime_error if the margins
      %   leave no plotting area.
      %
      %   Example:
      %     auto tile = dm::Plot(dm::c(1.0, 2.0), dm::c(2.0, 1.0))
      %                     .set_title("").set_xlab("").set_ylab("")
      %                     .margins(30, 10, 10, 20)
      %                     .tick_font_size(9);
      %     std::print("{} {}\n", tile.has_custom_margins(), tile.margin_left());  // true 30
      %
      %   References:
      %   - R `par()` (`mai`, `mar`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/par.html
      %
      %   Inputs:
      %     left  double: Left margin in pixels.
      %     right  double: Right margin in pixels.
      %     top  double: Top margin in pixels.
      %     bottom  double: Bottom margin in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If any margin is negative or non-finite; the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::margins(double left, double right, double top, double bottom)
      %
      %   See also: datamunge.size(), datamunge.tick_font_size(), datamunge.RLayout
      r = __datamunge__(589, obj, left, right, top, bottom);
    end
    function r = tick_font_size (obj, pixels)
      % tick_font_size  Sets the tick-label font size in pixels (default 12), like R's `cex.axis`.
      %
      %   r = obj.tick_font_size (pixels)
      %
      %   In SVG output the size is used as given. The raster outputs (PNG, PDF, show()) draw tick
      %   labels with half-size glyphs when the size is below 12.
      %
      %   Example:
      %   See margins(), which shrinks the ticks for a small tile.
      %
      %   References:
      %   - R `par()` (`cex.axis`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/par.html
      %
      %   Inputs:
      %     pixels  double: Font size in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `pixels` is not positive and finite; the plot is unchanged. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::tick_font_size(double pixels)
      %
      %   See also: datamunge.margins()
      r = __datamunge__(590, obj, pixels);
    end
    function r = pretty_ticks (obj, varargin)
      % pretty_ticks  Places numeric ticks at round values (default on) instead of six evenly spaced ticks across the range, in the spirit of R's `pretty()`.
      %
      %   r = obj.pretty_ticks ()
      %   r = obj.pretty_ticks (enabled)
      %
      %   The step is 1, 2, or 5 times a power of ten, chosen as the "nice number" nearest a fifth
      %   of the visible range (Heckbert's rule), and ticks are its multiples inside the range.
      %   That gives about four to seven ticks, close to R's `pretty()`: a padded range of -0.365
      %   to 7.665 gets ticks at 0, 2, 4 and 6. Custom tick labels take precedence. The background
      %   grid follows the ticks.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(0.0, 100.0), dm::c(0.0, 1.0)).pretty_ticks();
      %     std::print("{}\n", plt.to_svg().contains(">40</text>"));  // true: ticks 0, 20, ..., 100
      %
      %   References:
      %   - R `pretty()`: https://stat.ethz.ch/R-manual/R-devel/library/base/html/pretty.html
      %   - P. S. Heckbert (1990). "Nice Numbers for Graph Labels". In Graphics Gems, 61-63.
      %     Academic Press. doi:10.1016/B978-0-08-050753-8.50020-8
      %
      %   Inputs:
      %     enabled  logical, default true: True turns round ticks on; false restores six even ticks.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::pretty_ticks(bool enabled = true)
      %
      %   See also: datamunge.x_ticks(), datamunge.show_grid()
      r = __datamunge__(591, obj, varargin{:});
    end
    function r = points (obj, varargin)
      % points  Adds a scatter series to this plot, like R's `points(x, y, col = color)`.
      %
      %   r = obj.points (x, y)
      %   r = obj.points (x, y, label)
      %   r = obj.points (x, y, label, color)
      %   r = obj.points (x, y, label, color, marker_size)
      %   r = obj.points (x, y, color)
      %   r = obj.points (x, y, color, marker_size)
      %
      %   The coordinates are copied (or moved from rvalues) into a new series drawn above the
      %   existing ones; axis ranges grow to include it. A nonempty `label` adds a row to the
      %   automatic legend (shown only while no manual legend() entries exist).
      %
      %   Example:
      %     const auto x = dm::seql(0.0, 6.0, 13);
      %     auto plt = dm::Plot().set_title("sin and cos");
      %     plt.points(x, dm::sin(x), "sin", dm::RGB{37, 99, 235})
      %        .points(x, dm::cos(x), "cos", dm::RGB{220, 38, 38}, 6.0);
      %     plt.save("trig.svg");  // automatic legend lists "sin" and "cos"
      %
      %   References:
      %   - R `points()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/points.html
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or have different lengths. (C++ std::invalid_argument)
      %
      %   Overloads are chosen at run time from the argument types (C++):
      %   C++: RPlot & datamunge::graphics::RPlot::points(std::vector<double> x, std::vector<double> y, std::string label = "", RGBA color = ..., double marker_size = 4.0)
      %   C++: RPlot & datamunge::graphics::RPlot::points(std::vector<double> x, std::vector<double> y, RGBA color, double marker_size = 4.0)
      %   C++: RPlot & datamunge::graphics::RPlot::points(std::vector<double> x, std::vector<double> y, const char * label)
      %
      %   See also: datamunge.points_colored(), datamunge.points(), datamunge.set_col()
      r = __datamunge__(599, obj, varargin{:});
    end
    function r = points_colored (obj, varargin)
      % points_colored  Appends scatter points with a recycled per-point RGB(A) palette. Coordinates must have equal nonzero lengths; colors must not be empty. A partial palette cycle is allowed without a warning. Colors retain their own alpha. The series is unlabeled, so it never appears in the automatic legend.
      %
      %   r = obj.points_colored (x, y, colors)
      %   r = obj.points_colored (x, y, colors, marker_size)
      %
      %   Example:
      %     const auto palette = dm::c(dm::RGB{255, 0, 0}, dm::RGB{0, 0, 255});
      %     auto plt = dm::Plot().points_colored(dm::c(1.0, 2.0, 3.0), dm::c(3.0, 2.0, 1.0), palette);
      %     std::print("{}\n", plt.series()[0].point_colors.size());  // 2 (red, blue, red)
      %
      %   References:
      %   - R `points()` (vector `col`): https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/points.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates, paired with `x`.
      %     colors  cell array of datamunge.RGB: Palette; point i uses `colors[i % colors.size()]`.
      %     marker_size  double, default 4.0: Marker radius in pixels (default 4).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinate lengths or palette are invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::points_colored(std::vector<double> x, std::vector<double> y, std::vector<RGBA> colors, double marker_size = 4.0)
      %
      %   See also: datamunge.set_col(), datamunge.the pipe-friendly form of this call.
      r = __datamunge__(600, obj, varargin{:});
    end
    function r = line (obj, varargin)
      % line  Adds a line joining the points in input order, like R's `lines(x, y, col = color, lwd = stroke_width)`; same as lines().
      %
      %   r = obj.line (x, y)
      %   r = obj.line (x, y, label)
      %   r = obj.line (x, y, label, color)
      %   r = obj.line (x, y, label, color, stroke_width)
      %
      %   The points are not sorted, so unsorted x draws a zigzag. The coordinates are copied (or
      %   moved from rvalues) into a new Line series drawn above existing layers; axis ranges grow
      %   to include it. A nonempty `label` adds a row to the automatic legend.
      %
      %   Example:
      %   See lines().
      %
      %   References:
      %   - R `lines()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/lines.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates, one per vertex.
      %     y  double vector: Vertical coordinates, paired with `x` by position.
      %     label  char row, default '': Legend text; empty (the default) keeps it out of the legend.
      %     color  datamunge.RGB, default the C++ default: Line color (default red `{220, 38, 38}`).
      %     stroke_width  double, default 2.0: Line width in pixels (default 2).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or have different lengths. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::line(std::vector<double> x, std::vector<double> y, std::string label = "", RGBA color = ..., double stroke_width = 2.0)
      %
      %   See also: datamunge.lines(), datamunge.plot()
      r = __datamunge__(601, obj, varargin{:});
    end
    function r = lines (obj, varargin)
      % lines  Adds a line joining the points in input order, like R's `lines(x, y, col = color, lwd = stroke_width)`.
      %
      %   r = obj.lines (x, y)
      %   r = obj.lines (x, y, label)
      %   r = obj.lines (x, y, label, color)
      %   r = obj.lines (x, y, label, color, stroke_width)
      %   r = obj.lines (x, y, color)
      %   r = obj.lines (x, y, color, stroke_width)
      %
      %   Same as line(). The points are not sorted, so unsorted x draws a zigzag. The coordinates
      %   are copied (or moved from rvalues) into a new Line series drawn above existing layers;
      %   axis ranges grow to include it. A nonempty `label` adds a row to the automatic legend.
      %
      %   Example:
      %     const auto x = dm::seql(0.0, 6.0, 25);
      %     auto plt = dm::Plot(x, dm::sin(x) + dm::rnorm(0, 0.1, 25));
      %     plt.lines(x, dm::sin(x), "sin(x)", dm::RGB{220, 38, 38}, 3.0);
      %     std::print("{}\n", plt.series()[1].stroke_width);  // 3
      %
      %   References:
      %   - R `lines()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/lines.html
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or have different lengths. (C++ std::invalid_argument)
      %
      %   Overloads are chosen at run time from the argument types (C++):
      %   C++: RPlot & datamunge::graphics::RPlot::lines(std::vector<double> x, std::vector<double> y, std::string label = "", RGBA color = ..., double stroke_width = 2.0)
      %   C++: RPlot & datamunge::graphics::RPlot::lines(std::vector<double> x, std::vector<double> y, RGBA color, double stroke_width = 2.0)
      %   C++: RPlot & datamunge::graphics::RPlot::lines(std::vector<double> x, std::vector<double> y, const char * label)
      %
      %   See also: datamunge.line(), datamunge.vector<double>, datamunge.vector<double>, datamunge.RGB, datamunge.double), datamunge.plot()
      r = __datamunge__(602, obj, varargin{:});
    end
    function r = marker (obj, shape)
      % marker  Sets the marker shape of the most recently added scatter layer.
      %
      %   r = obj.marker (shape)
      %
      %   Example:
      %   See MarkerShape.
      %
      %   Inputs:
      %     shape  datamunge.MarkerShape value: The shape to draw.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:native  If the last layer is not a scatter layer. (C++ std::logic_error)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::marker(MarkerShape shape)
      %
      %   See also: datamunge.MarkerShape, datamunge.class_marker()
      r = __datamunge__(603, obj, shape);
    end
    function r = bars (obj, varargin)
      % bars  Adds vertical bars centered at arbitrary x positions, the low-level form behind barplot() and hist() (R's `rect()` from 0 to each height).
      %
      %   r = obj.bars (x, y)
      %   r = obj.bars (x, y, label)
      %   r = obj.bars (x, y, label, color)
      %   r = obj.bars (x, y, label, color, bar_width)
      %
      %   Bar i spans x[i] +/- bar_width / 2 and rises from 0 to y[i] (negative heights point
      %   down); the y range always includes 0. Bars are drawn 85% opaque in SVG output. A nonempty
      %   `label` adds a row to the automatic legend.
      %
      %   Example:
      %     auto plt = dm::Plot().bars(dm::c(1.0, 2.5, 4.0), dm::c(3.0, -1.0, 2.0), "net",
      %                                dm::RGB{22, 163, 74}, 1.0);
      %     std::print("{}\n", plt.series()[0].bar_width);  // 1
      %
      %   References:
      %   - R `rect()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/rect.html
      %
      %   Inputs:
      %     x  double vector: Bar centers, in data units.
      %     y  double vector: Bar heights, paired with `x` by position.
      %     label  char row, default '': Legend text; empty (the default) keeps it out of the legend.
      %     color  datamunge.RGB, default the C++ default: Bar color (default green `{22, 163, 74}`).
      %     bar_width  double, default 0.8: Bar width in data units (default 0.8).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or have different lengths. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::bars(std::vector<double> x, std::vector<double> y, std::string label = "", RGBA color = ..., double bar_width = 0.80000000000000004)
      %
      %   See also: datamunge.barplot(), datamunge.hist()
      r = __datamunge__(604, obj, varargin{:});
    end
    function r = box (obj, varargin)
      % box  Adds one box-and-whisker from precomputed statistics at an arbitrary x position, the low-level form behind boxplot() (R's `bxp()`).
      %
      %   r = obj.box (position, whisker_lo, q1, median, q3, whisker_hi)
      %   r = obj.box (position, whisker_lo, q1, median, q3, whisker_hi, outliers)
      %   r = obj.box (position, whisker_lo, q1, median, q3, whisker_hi, outliers, color)
      %   r = obj.box (position, whisker_lo, q1, median, q3, whisker_hi, outliers, color, width)
      %
      %   Draws a box from `q1` to `q3` with a thicker line at `median`, whiskers out to
      %   `whisker_lo` and `whisker_hi` with end caps, and one dot per outlier. The values are
      %   not checked for order or finiteness. In SVG the box is filled at 35% opacity.
      %
      %   Example:
      %     auto plt = dm::Plot().box(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, {8.0}).box(1.0, 2.0, 3.0, 3.5, 4.0, 6.0);
      %     std::print("{} {}\n", plt.series().size(), plt.series()[0].y.size());  // 2 6
      %
      %   References:
      %   - J. W. Tukey (1977). Exploratory Data Analysis. Addison-Wesley.
      %   - R `bxp()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/bxp.html
      %
      %   Inputs:
      %     position  double: Box center, in x data units.
      %     whisker_lo  double: Lower whisker end.
      %     q1  double: Lower box edge (first quartile).
      %     median  double: Median line.
      %     q3  double: Upper box edge (third quartile).
      %     whisker_hi  double: Upper whisker end.
      %     outliers  double vector, default the C++ default: Values drawn as individual points (default none).
      %     color  datamunge.RGB, default the C++ default: Box, whisker, and outlier color (default light blue `{96, 165, 250}`).
      %     width  double, default 0.6: Box width in data units (default 0.6).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::box(double position, double whisker_lo, double q1, double median, double q3, double whisker_hi, std::vector<double> outliers = {}, RGBA color = ..., double width = 0.59999999999999998)
      %
      %   See also: datamunge.boxplot()
      r = __datamunge__(605, obj, varargin{:});
    end
    function r = abline (obj, varargin)
      % abline  Adds the reference line y = intercept + slope * x across the plotting area, like R's `abline(a = intercept, b = slope)`.
      %
      %   r = obj.abline (intercept, slope)
      %   r = obj.abline (intercept, slope, color)
      %   r = obj.abline (intercept, slope, color, stroke_width)
      %
      %   The line runs between the left and right edges of the visible x range and is drawn
      %   beneath every data layer. It does not change the axis ranges, and it is not clipped to the
      %   plotting area, so a steep line can extend into the margins. Stored as an ABLine.
      %
      %   Example:
      %     const auto x = dm::c(1.0, 2.0, 3.0, 4.0);
      %     auto plt = dm::Plot(x, dm::c(2.1, 3.9, 6.2, 7.8))
      %                    .abline(0.0, 2.0, dm::RGB{220, 38, 38})  // y = 2x
      %                    .abline_h(5.0)
      %                    .abline_v(2.5, dm::RGB{37, 99, 235}, 2.0);
      %     std::print("{}\n", plt.reference_lines().size());  // 3
      %     plt.save("ablines.svg");
      %
      %   References:
      %   - R `abline()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/abline.html
      %
      %   Inputs:
      %     intercept  double: y value at x = 0.
      %     slope  double: Change in y per unit x.
      %     color  datamunge.RGB, default the C++ default: Line color (default opaque black).
      %     stroke_width  double, default 1.0: Line width in pixels (default 1).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Warning: Only to_svg() and `.svg` saves draw reference lines. The raster outputs (`.png`, `.pdf`, and show()) currently omit them.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::abline(double intercept, double slope, RGBA color = ..., double stroke_width = 1.0)
      %
      %   See also: datamunge.abline_h(), datamunge.abline_v(), datamunge.qqline(), datamunge.ABLine
      r = __datamunge__(606, obj, varargin{:});
    end
    function r = abline_h (obj, varargin)
      % abline_h  Adds a horizontal reference line at y = `y_value`, like R's `abline(h = y_value)`.
      %
      %   r = obj.abline_h (y_value)
      %   r = obj.abline_h (y_value, color)
      %   r = obj.abline_h (y_value, color, stroke_width)
      %
      %   Same as `abline(y_value, 0.0, color, stroke_width)`: drawn beneath the data and not
      %   included in the axis ranges, so a value outside the visible y range is off the plot.
      %
      %   Example:
      %   See abline().
      %
      %   References:
      %   - R `abline()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/abline.html
      %
      %   Inputs:
      %     y_value  double: Height of the line, in data units.
      %     color  datamunge.RGB, default the C++ default: Line color (default opaque black).
      %     stroke_width  double, default 1.0: Line width in pixels (default 1).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Warning: Only to_svg() and `.svg` saves draw reference lines. The raster outputs (`.png`, `.pdf`, and show()) currently omit them.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::abline_h(double y_value, RGBA color = ..., double stroke_width = 1.0)
      %
      %   See also: datamunge.abline(), datamunge.abline_v()
      r = __datamunge__(607, obj, varargin{:});
    end
    function r = abline_v (obj, varargin)
      % abline_v  Adds a vertical reference line at x = `x_value`, like R's `abline(v = x_value)`.
      %
      %   r = obj.abline_v (x_value)
      %   r = obj.abline_v (x_value, color)
      %   r = obj.abline_v (x_value, color, stroke_width)
      %
      %   Spans the full height of the plotting area beneath the data. Unlike horizontal and
      %   sloped lines, it widens the automatic x range to include `x_value`.
      %
      %   Example:
      %   See abline().
      %
      %   References:
      %   - R `abline()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/abline.html
      %
      %   Inputs:
      %     x_value  double: Horizontal position of the line, in data units.
      %     color  datamunge.RGB, default the C++ default: Line color (default opaque black).
      %     stroke_width  double, default 1.0: Line width in pixels (default 1).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Warning: Only to_svg() and `.svg` saves draw reference lines. The raster outputs (`.png`, `.pdf`, and show()) currently omit them.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::abline_v(double x_value, RGBA color = ..., double stroke_width = 1.0)
      %
      %   See also: datamunge.abline(), datamunge.abline_h()
      r = __datamunge__(608, obj, varargin{:});
    end
    function r = qqline (obj, varargin)
      % qqline  Adds the reference line of a normal Q-Q plot, like R's `qqline(y)`: the line through the first and third quartiles of `data` and of the standard normal.
      %
      %   r = obj.qqline (data)
      %   r = obj.qqline (data, color)
      %   r = obj.qqline (data, color, stroke_width)
      %
      %   Pass the same data given to qqnorm(). The sample quartiles are R's default "type 7"
      %   quantiles, as in R's `qqline()` defaults (`probs = c(0.25, 0.75)`, `qtype = 7`). The
      %   slope is the sample IQR divided by the normal IQR (about 1.349), so for normal data it
      %   estimates the standard deviation and the intercept estimates the mean. Added through
      %   abline().
      %
      %   Example:
      %     const std::vector<double> sample{3.0, 1.0, 2.0, 5.0, 4.0};
      %     auto plt = dm::Plot::qqnorm(sample).qqline(sample);
      %     const auto& line = plt.reference_lines()[0];
      %     std::print("{:.4f} {:.4f}\n", line.value, line.slope);  // 3.0000 1.4826
      %
      %   References:
      %   - R `qqline()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/qqnorm.html
      %   - R. J. Hyndman, Y. Fan (1996). "Sample Quantiles in Statistical Packages". The American
      %     Statistician 50(4), 361-365. doi:10.1080/00031305.1996.10473566
      %
      %   Inputs:
      %     data  double vector: The sample; at least two values. Taken by value, so the caller's data is unchanged.
      %     color  datamunge.RGB, default the C++ default: Line color (default red `{220, 38, 38}`).
      %     stroke_width  double, default 1.5: Line width in pixels (default 1.5).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `data` has fewer than two values. (C++ std::invalid_argument)
      %
      %   Warning: Only to_svg() and `.svg` saves draw reference lines. The raster outputs (`.png`, `.pdf`, and show()) currently omit them.
      %
      %   C++: RPlot & datamunge::graphics::RPlot::qqline(std::vector<double> data, RGBA color = ..., double stroke_width = 1.5)
      %
      %   See also: datamunge.qqnorm(), datamunge.abline()
      r = __datamunge__(609, obj, varargin{:});
    end
    function r = legend (obj, labels, colors)
      % legend  Adds manual legend rows, like R's `legend(legend = labels, col = colors)`.
      %
      %   r = obj.legend (labels, colors)
      %
      %   Each label is paired with the color at the same position and drawn as a swatch row in
      %   the legend box. Once any manual row exists, it replaces the automatic legend built from
      %   labeled series. Calling again appends more rows. Unlike dm::legend(), colors are not
      %   recycled here: the vectors must match in length. Empty vectors add nothing.
      %
      %   Example:
      %     const auto up = dm::RGB{37, 99, 235};
      %     const auto down = dm::RGB{220, 38, 38};
      %     auto plt = dm::Plot();
      %     plt.points(dm::c(1.0, 2.0), dm::c(1.0, 2.0), up)
      %        .points(dm::c(1.0, 2.0), dm::c(2.0, 1.0), down)
      %        .legend({"rising", "falling"}, {up, down});
      %     std::print("{}\n", plt.legend_entries().size());  // 2
      %
      %   References:
      %   - R `legend()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/legend.html
      %
      %   Inputs:
      %     labels  cell array of char: Row texts, in display order.
      %     colors  cell array of datamunge.RGB: Swatch colors, one per label.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `labels` and `colors` differ in length. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::legend(std::vector<std::string> labels, std::vector<RGBA> colors)
      %
      %   See also: datamunge.legend() for the recycling, datamunge.pipe-friendly layer.
      r = __datamunge__(610, obj, labels, colors);
    end
    function r = text (obj, varargin)
      % text  Draws `label` centered on the data point (`x`, `y`), like R's `text(x, y, labels = label)`.
      %
      %   r = obj.text (x, y, label)
      %   r = obj.text (x, y, label, color)
      %   r = obj.text (x, y, label, color, font_size)
      %   r = obj.text (x, y, label, color, font_size, hjust)
      %
      %   The text is centered vertically on the point and, by default, horizontally too, like R's
      %   default `adj`; `hjust` 0 starts the text at the point and 1 ends it there (values in
      %   between round to the nearest of the three). The point counts toward the automatic axis
      %   ranges, but the text's extent does not,
      %   so long labels near the edge can overflow. Text layers never appear in the legend, and
      %   set_col() recolors them along with the data.
      %
      %   Example:
      %     auto plt = dm::Plot(dm::c(1.0, 2.0, 3.0), dm::c(1.0, 4.0, 2.0))
      %                    .text(2.0, 4.4, "peak", dm::RGB{220, 38, 38}, 16.0);
      %     std::print("{} {}\n", plt.series()[1].label, plt.series()[1].marker_size);  // peak 16
      %
      %   References:
      %   - R `text()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/text.html
      %
      %   Inputs:
      %     x  double: Horizontal position, in data units.
      %     y  double: Vertical position, in data units.
      %     label  char row: The text to draw (XML-escaped in SVG output).
      %     color  datamunge.RGB, default the C++ default: Text color (default near-black `{17, 24, 39}`).
      %     font_size  double, default 14.0: Font size in pixels (default 14).
      %     hjust  double, default 0.5: Horizontal justification: 0 left, 0.5 centred (default), 1 right.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `hjust` is outside [0, 1]. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::text(double x, double y, std::string label, RGBA color = ..., double font_size = 14.0, double hjust = 0.5)
      %
      %   See also: datamunge.pie(), datamunge.legend()
      r = __datamunge__(611, obj, varargin{:});
    end
    function r = polygon (obj, varargin)
      % polygon  Draws the closed polygon through the vertices (x[i], y[i]), like R's `polygon(x, y, col = color)`.
      %
      %   r = obj.polygon (x, y)
      %   r = obj.polygon (x, y, color)
      %   r = obj.polygon (x, y, color, filled)
      %
      %   The last vertex joins the first automatically. Filled polygons (the default) are painted
      %   with `color` (plus a 1-pixel outline in SVG; the raster fill uses the even-odd rule);
      %   unfilled ones draw a 2-pixel outline only (R's default is unfilled). Translucent colors work well
      %   for shaded regions such as confidence bands. Vertices count toward the axis ranges.
      %
      %   Example:
      %     auto plt = dm::Plot()
      %                    .polygon({0.0, 1.0, 0.5}, {0.0, 0.0, 1.0}, dm::RGBA{37, 99, 235, 0.4})
      %                    .polygon({0.2, 0.8, 0.8, 0.2}, {0.1, 0.1, 0.4, 0.4}, dm::RGB{0, 0, 0}, false);
      %     std::print("{}\n", plt.series()[1].filled);  // false
      %
      %   References:
      %   - R `polygon()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/polygon.html
      %
      %   Inputs:
      %     x  double vector: Vertex x coordinates, in order around the polygon.
      %     y  double vector: Vertex y coordinates, paired with `x`.
      %     color  datamunge.RGB, default the C++ default: Fill (and outline) color (default blue `{37, 99, 235}`).
      %     filled  logical, default true: True (the default) fills; false draws the outline only.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or have different lengths. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::polygon(std::vector<double> x, std::vector<double> y, RGBA color = ..., bool filled = true)
      %
      %   See also: datamunge.pie(), datamunge.segments()
      r = __datamunge__(612, obj, varargin{:});
    end
    function r = image (obj, varargin)
      % image  Draws a grid of coloured rectangles, one per value of `z`, like R's `image(x, y, z)`.
      %
      %   r = obj.image (x, y, z)
      %   r = obj.image (x, y, z, palette)
      %   r = obj.image (x, y, z, palette, z_min)
      %   r = obj.image (x, y, z, palette, z_min, z_max)
      %
      %   Cell (i, j) is centred on (x[i], y[j]) and reaches halfway to its neighbours (a half step
      %   beyond the outermost centres). Its colour is the palette entry for z[i][j] on a linear
      %   scale from `z_min` to `z_max`; NaN cells are left empty. Each run of vertically adjacent
      %   cells with the same palette colour in one column is added as a single filled polygon, so a
      %   short palette keeps large grids (e.g. spectrograms) small.
      %
      %   Example:
      %     auto plt = dm::graphics::RPlot::create().image({0.0, 1.0}, {0.0, 1.0, 2.0}, {{1, 2, 3}, {4, 5, 6}});
      %     std::print("{}\n", plt.series().size());  // 6
      %
      %   References:
      %   - R `image()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/image.html
      %
      %   Inputs:
      %     x  double vector: Cell centres along x, increasing (at least 2).
      %     y  double vector: Cell centres along y, increasing (at least 2).
      %     z  double matrix (rows): Values, z[i][j] at (x[i], y[j]); z.size() == x.size() and each row has y.size() entries.
      %     palette  cell array of datamunge.RGB, default the C++ default: Colours from low to high (default terrain_colors(12)).
      %     z_min  double, default the C++ default: Value mapped to the first colour; NaN (the default) uses the smallest z.
      %     z_max  double, default the C++ default: Value mapped to the last colour; NaN (the default) uses the largest z.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the sizes do not match, x or y is not increasing, or the palette is empty. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::image(const std::vector<double> & x, const std::vector<double> & y, const std::vector<std::vector<double>> & z, std::vector<RGBA> palette = {}, double z_min = ..., double z_max = ...)
      %
      %   See also: datamunge.terrain_colors(), datamunge.polygon()
      r = __datamunge__(613, obj, varargin{:});
    end
    function r = segments (obj, varargin)
      % segments  Draws one straight segment from (x0[i], y0[i]) to (x1[i], y1[i]) for each i, like R's `segments(x0, y0, x1, y1)`.
      %
      %   r = obj.segments (x0, y0, x1, y1)
      %   r = obj.segments (x0, y0, x1, y1, color)
      %   r = obj.segments (x0, y0, x1, y1, color, stroke_width)
      %
      %   All segments share `color` and `stroke_width` and form one Segment layer; their end
      %   points count toward the axis ranges. Useful for error bars, residual sticks, and
      %   dendrograms.
      %
      %   Example:
      %     const auto x = dm::c(1.0, 2.0, 3.0);
      %     const auto y = dm::c(2.0, 3.5, 3.0);
      %     auto plt = dm::Plot(x, y).segments(x, y - 0.5, x, y + 0.5);  // +/- 0.5 error bars
      %     std::print("{}\n", plt.series()[1].x.size());  // 6 (start, end, start, end, ...)
      %
      %   References:
      %   - R `segments()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/segments.html
      %
      %   Inputs:
      %     x0  double vector: Start x coordinates.
      %     y0  double vector: Start y coordinates.
      %     x1  double vector: End x coordinates.
      %     y1  double vector: End y coordinates.
      %     color  datamunge.RGB, default the C++ default: Segment color (default opaque black).
      %     stroke_width  double, default 1.0: Segment width in pixels (default 1).
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the four vectors differ in length or are empty. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::segments(std::vector<double> x0, std::vector<double> y0, std::vector<double> x1, std::vector<double> y1, RGBA color = ..., double stroke_width = 1.0)
      %
      %   See also: datamunge.abline(), datamunge.polygon()
      r = __datamunge__(614, obj, varargin{:});
    end
    function r = steps (obj, varargin)
      % steps  Adds a right-continuous step line.
      %
      %   r = obj.steps (x, y)
      %   r = obj.steps (x, y, label)
      %   r = obj.steps (x, y, label, color)
      %   r = obj.steps (x, y, label, color, stroke_width)
      %
      %   Each interval holds its left value until the next x. Requires strictly increasing x.
      %
      %   Example:
      %     auto plot = dm::Plot().steps({0, 1}, {2, 4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.default.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::steps(const std::vector<double> & x, const std::vector<double> & y, std::string label = "", RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(615, obj, varargin{:});
    end
    function r = stems (obj, varargin)
      % stems  Adds vertical sticks from a baseline.
      %
      %   r = obj.stems (x, y)
      %   r = obj.stems (x, y, baseline)
      %   r = obj.stems (x, y, baseline, color)
      %   r = obj.stems (x, y, baseline, color, stroke_width)
      %
      %   One stick per (x, y) pair. Negative excursions are drawn below the baseline.
      %
      %   Example:
      %     auto plot = dm::Plot().stems({0, 1}, {-2, 4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     baseline  double, default 0.0: Baseline in y data units.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::stems(const std::vector<double> & x, const std::vector<double> & y, double baseline = 0.0, RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(616, obj, varargin{:});
    end
    function r = lollipop (obj, varargin)
      % lollipop  Adds a stem and marker per observation.
      %
      %   r = obj.lollipop (x, y)
      %   r = obj.lollipop (x, y, baseline)
      %   r = obj.lollipop (x, y, baseline, color)
      %   r = obj.lollipop (x, y, baseline, color, marker_size)
      %
      %   Markers sit at the observations and share the stem color.
      %
      %   Example:
      %     auto plot = dm::Plot().lollipop({0, 1}, {2, 4});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     baseline  double, default 0.0: Baseline in y data units.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     marker_size  double, default 4.0: Marker radius in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::lollipop(const std::vector<double> & x, const std::vector<double> & y, double baseline = 0.0, RGBA color = ..., double marker_size = 4.0)
      r = __datamunge__(617, obj, varargin{:});
    end
    function r = area (obj, varargin)
      % area  Fills the area between a curve and a baseline.
      %
      %   r = obj.area (x, y)
      %   r = obj.area (x, y, baseline)
      %   r = obj.area (x, y, baseline, color)
      %
      %   Requires strictly increasing x and at least two samples. Supports excursions above and below the baseline.
      %
      %   Example:
      %     auto plot = dm::Plot().area({0, 1}, {2, 4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_ribbon.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     baseline  double, default 0.0: Baseline in y data units.
      %     color  datamunge.RGB, default the C++ default: Fill color, including opacity.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::area(const std::vector<double> & x, const std::vector<double> & y, double baseline = 0.0, RGBA color = ...)
      r = __datamunge__(618, obj, varargin{:});
    end
    function r = ribbon (obj, varargin)
      % ribbon  Fills the band between lower and upper curves.
      %
      %   r = obj.ribbon (x, lower, upper)
      %   r = obj.ribbon (x, lower, upper, color)
      %
      %   Requires at least two strictly increasing x coordinates and lower <= upper at each x.
      %
      %   Example:
      %     auto plot = dm::Plot().ribbon({0, 1}, {1, 2}, {3, 4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_ribbon.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     lower  double vector: Lower endpoint at each x.
      %     upper  double vector: Upper endpoint at each x.
      %     color  datamunge.RGB, default the C++ default: Fill color, including opacity.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ribbon(const std::vector<double> & x, const std::vector<double> & lower, const std::vector<double> & upper, RGBA color = ...)
      r = __datamunge__(619, obj, varargin{:});
    end
    function r = error_bars (obj, varargin)
      % error_bars  Adds vertical intervals with horizontal end caps.
      %
      %   r = obj.error_bars (x, lower, upper)
      %   r = obj.error_bars (x, lower, upper, cap_width)
      %   r = obj.error_bars (x, lower, upper, cap_width, color)
      %   r = obj.error_bars (x, lower, upper, cap_width, color, stroke_width)
      %
      %   A zero cap width draws plain intervals. Lower endpoints must be <= upper endpoints.
      %
      %   Example:
      %     auto plot = dm::Plot().error_bars({1}, {2}, {4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_linerange.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     lower  double vector: Lower endpoint at each x.
      %     upper  double vector: Upper endpoint at each x.
      %     cap_width  double, default 0.12: Full cap width in x data units.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::error_bars(const std::vector<double> & x, const std::vector<double> & lower, const std::vector<double> & upper, double cap_width = 0.12, RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(620, obj, varargin{:});
    end
    function r = rectangles (obj, varargin)
      % rectangles  Adds filled rectangles defined by data-space bounds.
      %
      %   r = obj.rectangles (left, bottom, right, top)
      %   r = obj.rectangles (left, bottom, right, top, label)
      %   r = obj.rectangles (left, bottom, right, top, label, color)
      %
      %   One rectangle per matched row. Lower bounds must be <= corresponding upper bounds.
      %
      %   Example:
      %     auto plot = dm::Plot().rectangles({0}, {1}, {2}, {3});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/rect.html
      %
      %   Inputs:
      %     left  double vector: Left x bounds.
      %     bottom  double vector: Lower y bounds.
      %     right  double vector: Right x bounds.
      %     top  double vector: Upper y bounds.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Fill color, including opacity.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::rectangles(const std::vector<double> & left, const std::vector<double> & bottom, const std::vector<double> & right, const std::vector<double> & top, std::string label = "", RGBA color = ...)
      r = __datamunge__(621, obj, varargin{:});
    end
    function r = horizontal_bars (obj, varargin)
      % horizontal_bars  Adds horizontal bars anchored at x = 0.
      %
      %   r = obj.horizontal_bars (positions, values)
      %   r = obj.horizontal_bars (positions, values, label)
      %   r = obj.horizontal_bars (positions, values, label, color)
      %   r = obj.horizontal_bars (positions, values, label, color, bar_height)
      %
      %   Positions are y centers. Negative values extend left of zero.
      %
      %   Example:
      %     auto plot = dm::Plot().horizontal_bars({0, 1}, {2, -4});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     positions  double vector: Bar centers along y.
      %     values  double vector: Bar ends along x.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     bar_height  double, default 0.8: Bar height in y data units.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::horizontal_bars(const std::vector<double> & positions, const std::vector<double> & values, std::string label = "", RGBA color = ..., double bar_height = 0.80000000000000004)
      r = __datamunge__(622, obj, varargin{:});
    end
    function r = grouped_bars (obj, varargin)
      % grouped_bars  Adds adjacent bars for multiple series at each category.
      %
      %   r = obj.grouped_bars (x, values)
      %   r = obj.grouped_bars (x, values, labels)
      %   r = obj.grouped_bars (x, values, labels, colors)
      %   r = obj.grouped_bars (x, values, labels, colors, group_width)
      %
      %   Uses equal subdivisions of the group width. All rows must match the category count.
      %   Labels, if supplied, must match the series count. An empty palette uses default colors.
      %
      %   Example:
      %     auto plot = dm::Plot().grouped_bars({0, 1}, {{1, 2}, {3, 4}});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/barplot.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     values  double matrix (rows): One row per series, one column per category.
      %     labels  cell array of char, default the C++ default: Optional series labels.
      %     colors  cell array of datamunge.RGB, default the C++ default: Optional palette, recycled across series.
      %     group_width  double, default 0.8: Total group width in x data units.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::grouped_bars(const std::vector<double> & x, const std::vector<std::vector<double>> & values, const std::vector<std::string> & labels = {}, const std::vector<RGBA> & colors = {}, double group_width = 0.80000000000000004)
      r = __datamunge__(623, obj, varargin{:});
    end
    function r = stacked_bars (obj, varargin)
      % stacked_bars  Stacks positive and negative values separately from zero.
      %
      %   r = obj.stacked_bars (x, values)
      %   r = obj.stacked_bars (x, values, labels)
      %   r = obj.stacked_bars (x, values, labels, colors)
      %   r = obj.stacked_bars (x, values, labels, colors, bar_width)
      %
      %   All rows must match the category count. Labels, if supplied, must match the series count.
      %   An empty palette uses default colors.
      %
      %   Example:
      %     auto plot = dm::Plot().stacked_bars({0}, {{2}, {-1}});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/barplot.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     values  double matrix (rows): One row per series, one column per category.
      %     labels  cell array of char, default the C++ default: Optional series labels.
      %     colors  cell array of datamunge.RGB, default the C++ default: Optional palette, recycled across series.
      %     bar_width  double, default 0.8: Stack width in x data units.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::stacked_bars(const std::vector<double> & x, const std::vector<std::vector<double>> & values, const std::vector<std::string> & labels = {}, const std::vector<RGBA> & colors = {}, double bar_width = 0.80000000000000004)
      r = __datamunge__(624, obj, varargin{:});
    end
    function r = waterfall (obj, varargin)
      % waterfall  Adds floating bars for cumulative changes.
      %
      %   r = obj.waterfall (x, changes)
      %   r = obj.waterfall (x, changes, bar_width)
      %   r = obj.waterfall (x, changes, bar_width, increase)
      %   r = obj.waterfall (x, changes, bar_width, increase, decrease)
      %
      %   Bars span the previous and next total in input order, starting at zero.
      %   Requires strictly increasing x.
      %
      %   Example:
      %     auto plot = dm::Plot().waterfall({0, 1}, {4, -2});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     changes  double vector: Signed increments, in order.
      %     bar_width  double, default 0.8: Bar width in x data units.
      %     increase  datamunge.RGB, default the C++ default: Fill for nonnegative changes.
      %     decrease  datamunge.RGB, default the C++ default: Fill for negative changes.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::waterfall(const std::vector<double> & x, const std::vector<double> & changes, double bar_width = 0.80000000000000004, RGBA increase = ..., RGBA decrease = ...)
      r = __datamunge__(625, obj, varargin{:});
    end
    function r = ecdf (obj, varargin)
      % ecdf  Adds an empirical cumulative distribution step line.
      %
      %   r = obj.ecdf (sample)
      %   r = obj.ecdf (sample, label)
      %   r = obj.ecdf (sample, label, color)
      %   r = obj.ecdf (sample, label, color, stroke_width)
      %
      %   Sorts the sample and combines ties into one jump. The curve spans the sample extrema.
      %   Its value after each jump is the fraction of observations at or below that sample value.
      %
      %   Example:
      %     auto plot = dm::Plot().ecdf({1, 1, 2});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/ecdf.html
      %
      %   Inputs:
      %     sample  double vector: Finite observations, in any order.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ecdf(std::vector<double> sample, std::string label = "", RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(626, obj, varargin{:});
    end
    function r = rug (obj, varargin)
      % rug  Adds short vertical ticks at observed x values.
      %
      %   r = obj.rug (x)
      %   r = obj.rug (x, bottom)
      %   r = obj.rug (x, bottom, top)
      %   r = obj.rug (x, bottom, top, color)
      %
      %   Tick endpoints are in data coordinates and contribute to automatic limits.
      %
      %   Example:
      %     auto plot = dm::Plot().rug({1, 2});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/rug.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     bottom  double, default 0.0: Starting y coordinate.
      %     top  double, default 0.05: Ending y coordinate, which must differ from bottom.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::rug(const std::vector<double> & x, double bottom = 0.0, double top = 0.050000000000000003, RGBA color = ...)
      r = __datamunge__(627, obj, varargin{:});
    end
    function r = density (obj, varargin)
      % density  Adds a Gaussian kernel density estimate.
      %
      %   r = obj.density (sample)
      %   r = obj.density (sample, label)
      %   r = obj.density (sample, label, color)
      %
      %   Uses the GGPlot density bandwidth rule and 200 equally spaced evaluation points.
      %   Requires at least two observations.
      %
      %   Example:
      %     auto plot = dm::Plot().density({1, 2, 3});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/density.html
      %
      %   Inputs:
      %     sample  double vector: Finite observations, in any order.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::density(const std::vector<double> & sample, std::string label = "", RGBA color = ...)
      r = __datamunge__(628, obj, varargin{:});
    end
    function r = violin (obj, varargin)
      % violin  Adds a vertical mirrored kernel density for one sample.
      %
      %   r = obj.violin (position, sample)
      %   r = obj.violin (position, sample, width)
      %   r = obj.violin (position, sample, width, color)
      %
      %   Uses the same estimator as density(). Each violin is scaled to its own peak.
      %   Requires at least two observations.
      %
      %   Example:
      %     auto plot = dm::Plot().violin(0, {1, 2, 3});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_violin.html
      %
      %   Inputs:
      %     position  double: Center in x data units.
      %     sample  double vector: Finite observations, in any order.
      %     width  double, default 0.8: Full width at peak density, in x data units.
      %     color  datamunge.RGB, default the C++ default: Fill color, including opacity.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::violin(double position, const std::vector<double> & sample, double width = 0.80000000000000004, RGBA color = ...)
      r = __datamunge__(629, obj, varargin{:});
    end
    function r = bubbles (obj, varargin)
      % bubbles  Adds markers with independently specified radii.
      %
      %   r = obj.bubbles (x, y, radii)
      %   r = obj.bubbles (x, y, radii, label)
      %   r = obj.bubbles (x, y, radii, label, color)
      %
      %   Marker areas grow with radius squared. A radius of zero omits the observation.
      %
      %   Example:
      %     auto plot = dm::Plot().bubbles({1, 2}, {3, 4}, {5, 9});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     radii  double vector: Nonnegative marker radii in pixels.
      %     label  char row, default '': Optional legend label.
      %     color  datamunge.RGB, default the C++ default: Fill color, including opacity.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::bubbles(const std::vector<double> & x, const std::vector<double> & y, const std::vector<double> & radii, std::string label = "", RGBA color = ...)
      r = __datamunge__(630, obj, varargin{:});
    end
    function r = arrows (obj, varargin)
      % arrows  Adds one arrow for each data-space displacement vector.
      %
      %   r = obj.arrows (x, y, dx, dy)
      %   r = obj.arrows (x, y, dx, dy, head_fraction)
      %   r = obj.arrows (x, y, dx, dy, head_fraction, color)
      %   r = obj.arrows (x, y, dx, dy, head_fraction, color, stroke_width)
      %
      %   The two head strokes are computed in data coordinates, so axis scaling affects their
      %   displayed angles. Zero-length arrows are omitted.
      %
      %   Example:
      %     auto plot = dm::Plot().arrows({0}, {0}, {1}, {2});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/arrows.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     dx  double vector: Horizontal displacements.
      %     dy  double vector: Vertical displacements.
      %     head_fraction  double, default 0.22: Backward head length as a fraction of the shaft, in [0, 1].
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::arrows(const std::vector<double> & x, const std::vector<double> & y, const std::vector<double> & dx, const std::vector<double> & dy, double head_fraction = 0.22, RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(631, obj, varargin{:});
    end
    function r = contour (obj, varargin)
      % contour  Adds the contour of a sampled scalar field at a given level.
      %
      %   r = obj.contour (x, y, z, level)
      %   r = obj.contour (x, y, z, level, color)
      %   r = obj.contour (x, y, z, level, color, stroke_width)
      %
      %   Uses marching squares, mapping tile intersections to the supplied coordinates.
      %   A level with no intersections adds no marks. Requires two increasing coordinates per axis.
      %
      %   Example:
      %     auto plot = dm::Plot().contour({0, 1}, {0, 1}, {{0, 1}, {0, 1}}, 0.5);
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/contour.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates.
      %     y  double vector: Vertical coordinates.
      %     z  double matrix (rows): Finite grid indexed as z[y index][x index].
      %     level  double: Scalar contour level.
      %     color  datamunge.RGB, default the C++ default: Mark color.
      %     stroke_width  double, default 2.0: Stroke width in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty, nonfinite, mismatched or invalid inputs. (C++ std::invalid_argument)
      %     datamunge:length_error  If the grid geometry is unrepresentable. (C++ std::length_error)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::contour(const std::vector<double> & x, const std::vector<double> & y, const std::vector<std::vector<double>> & z, double level, RGBA color = ..., double stroke_width = 2.0)
      r = __datamunge__(632, obj, varargin{:});
    end
    function r = candlesticks (obj, varargin)
      % candlesticks  Draws open-to-close bodies with low-to-high wicks.
      %
      %   r = obj.candlesticks (x, open, high, low, close)
      %   r = obj.candlesticks (x, open, high, low, close, width)
      %   r = obj.candlesticks (x, open, high, low, close, width, rising)
      %   r = obj.candlesticks (x, open, high, low, close, width, rising, falling)
      %
      %   Positions must strictly increase. If open equals close, draws a horizontal doji mark.
      %
      %   Example:
      %     auto plot = dm::Plot().candlesticks({0}, {2}, {4}, {1}, {3});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   References:
      %   - https://plotly.com/python/candlestick-charts/
      %
      %   Inputs:
      %     x  double vector: Positions in x data units.
      %     open  double vector: Opening values.
      %     high  double vector: Upper endpoints.
      %     low  double vector: Lower endpoints.
      %     close  double vector: Closing values.
      %     width  double, default 0.6: Full body or tick span in x data units.
      %     rising  datamunge.RGB, default the C++ default: Color when close is at or above open.
      %     falling  datamunge.RGB, default the C++ default: Color when close is below open.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If data or geometry is empty, mismatched, nonfinite or invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::candlesticks(const std::vector<double> & x, const std::vector<double> & open, const std::vector<double> & high, const std::vector<double> & low, const std::vector<double> & close, double width = 0.59999999999999998, RGBA rising = ..., RGBA falling = ...)
      r = __datamunge__(633, obj, varargin{:});
    end
    function r = ohlc (obj, varargin)
      % ohlc  Draws low-to-high bars with a left opening tick and a right closing tick.
      %
      %   r = obj.ohlc (x, open, high, low, close)
      %   r = obj.ohlc (x, open, high, low, close, width)
      %   r = obj.ohlc (x, open, high, low, close, width, rising)
      %   r = obj.ohlc (x, open, high, low, close, width, rising, falling)
      %
      %   Positions must strictly increase.
      %
      %   Example:
      %     auto plot = dm::Plot().ohlc({0}, {2}, {4}, {1}, {3});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://plotly.com/python/ohlc-charts/
      %
      %   Inputs:
      %     x  double vector: Positions in x data units.
      %     open  double vector: Opening values.
      %     high  double vector: Upper endpoints.
      %     low  double vector: Lower endpoints.
      %     close  double vector: Closing values.
      %     width  double, default 0.6: Full body or tick span in x data units.
      %     rising  datamunge.RGB, default the C++ default: Color when close is at or above open.
      %     falling  datamunge.RGB, default the C++ default: Color when close is below open.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If data or geometry is empty, mismatched, nonfinite or invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ohlc(const std::vector<double> & x, const std::vector<double> & open, const std::vector<double> & high, const std::vector<double> & low, const std::vector<double> & close, double width = 0.59999999999999998, RGBA rising = ..., RGBA falling = ...)
      r = __datamunge__(634, obj, varargin{:});
    end
    function r = dumbbell (obj, varargin)
      % dumbbell  Connects two observations along each horizontal category row.
      %
      %   r = obj.dumbbell (positions, start, end_)
      %   r = obj.dumbbell (positions, start, end_, first)
      %   r = obj.dumbbell (positions, start, end_, first, second)
      %
      %   Start and end may appear in either order. Both endpoints are retained when they coincide.
      %
      %   Example:
      %     auto plot = dm::Plot().dumbbell({0}, {2}, {4});
      %     std::print("{}\n", plot.series().size());  // 3
      %
      %   Inputs:
      %     positions  double vector: Category centers on y.
      %     start  double vector: First observations on x.
      %     end_  double vector: Second observations on x.
      %     first  datamunge.RGB, default the C++ default: First marker color.
      %     second  datamunge.RGB, default the C++ default: Second marker color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If data or geometry is empty, mismatched, nonfinite or invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::dumbbell(const std::vector<double> & positions, const std::vector<double> & start, const std::vector<double> & end, RGBA first = ..., RGBA second = ...)
      r = __datamunge__(635, obj, varargin{:});
    end
    function r = dot_stack (obj, varargin)
      % dot_stack  Stacks one dot per observation at each distinct sample value.
      %
      %   r = obj.dot_stack (sample)
      %   r = obj.dot_stack (sample, color)
      %   r = obj.dot_stack (sample, color, marker_size)
      %
      %   Exact ties stack vertically at integer heights starting at one. The sample is sorted internally.
      %
      %   Example:
      %     auto plot = dm::Plot().dot_stack({1, 1, 2});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   Inputs:
      %     sample  double vector: Finite observations.
      %     color  datamunge.RGB, default the C++ default: Marker color.
      %     marker_size  double, default 4.0: Marker radius in pixels.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If data or geometry is empty, mismatched, nonfinite or invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::dot_stack(std::vector<double> sample, RGBA color = ..., double marker_size = 4.0)
      r = __datamunge__(636, obj, varargin{:});
    end
    function r = population_pyramid (obj, varargin)
      % population_pyramid  Draws two nonnegative populations on opposite sides of zero.
      %
      %   r = obj.population_pyramid (positions, left, right)
      %   r = obj.population_pyramid (positions, left, right, left_label)
      %   r = obj.population_pyramid (positions, left, right, left_label, right_label)
      %   r = obj.population_pyramid (positions, left, right, left_label, right_label, bar_height)
      %
      %   The first group extends left and the second group extends right. Set y tick labels for age bands.
      %
      %   Example:
      %     auto plot = dm::Plot().population_pyramid({0}, {3}, {4});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     positions  double vector: Category centers on y.
      %     left  double vector: Nonnegative first group magnitudes.
      %     right  double vector: Nonnegative second group magnitudes.
      %     left_label  char row, default '': Optional first group legend label.
      %     right_label  char row, default '': Optional second group legend label.
      %     bar_height  double, default 0.8: Bar height in y data units.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  If data or geometry is empty, mismatched, nonfinite or invalid. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::population_pyramid(const std::vector<double> & positions, const std::vector<double> & left, const std::vector<double> & right, std::string left_label = "", std::string right_label = "", double bar_height = 0.80000000000000004)
      r = __datamunge__(637, obj, varargin{:});
    end
    function r = frequency_polygon (obj, varargin)
      % frequency_polygon  Connects the centers of equal-width histogram bins.
      %
      %   r = obj.frequency_polygon (sample)
      %   r = obj.frequency_polygon (sample, bins)
      %   r = obj.frequency_polygon (sample, bins, color)
      %
      %   Uses the same counts and boundary convention as hist(). Adds zero-count endpoints one bin outside the first and last centers.
      %
      %   Example:
      %     auto plot = dm::Plot().frequency_polygon({0, 1, 2}, 2);
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_histogram.html
      %
      %   Inputs:
      %     sample  double vector: Finite sample.
      %     bins  integer, default 10: Positive bin count.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::frequency_polygon(const std::vector<double> & sample, std::size_t bins = 10, RGBA color = ...)
      r = __datamunge__(638, obj, varargin{:});
    end
    function r = qqplot (obj, varargin)
      % qqplot  Plots the empirical quantiles of two samples.
      %
      %   r = obj.qqplot (x, y)
      %   r = obj.qqplot (x, y, color)
      %
      %   Uses the shorter sample size as the number of equally spaced probabilities including 0 and 1. Interpolates between ordered values. Each sample must have at least two observations.
      %
      %   Example:
      %     auto plot = dm::Plot().qqplot({1, 2, 3}, {2, 4});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/qqnorm.html
      %
      %   Inputs:
      %     x  double vector: Sample for the horizontal axis.
      %     y  double vector: Sample for the vertical axis.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::qqplot(std::vector<double> x, std::vector<double> y, RGBA color = ...)
      r = __datamunge__(639, obj, varargin{:});
    end
    function r = bland_altman (obj, varargin)
      % bland_altman  Plots paired differences against paired means.
      %
      %   r = obj.bland_altman (first, second)
      %   r = obj.bland_altman (first, second, color)
      %
      %   Adds the mean difference and limits at mean difference ± 1.96 sample standard deviations. Requires two or more pairs.
      %
      %   Example:
      %     auto plot = dm::Plot().bland_altman({1, 2}, {1, 3});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://doi.org/10.1016/S0140-6736(86)90837-8
      %
      %   Inputs:
      %     first  double vector: First measurements.
      %     second  double vector: Second measurements, subtracted from the first.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::bland_altman(const std::vector<double> & first, const std::vector<double> & second, RGBA color = ...)
      r = __datamunge__(640, obj, varargin{:});
    end
    function r = autocorrelation (obj, varargin)
      % autocorrelation  Plots sample autocorrelations as vertical stems.
      %
      %   r = obj.autocorrelation (sample, max_lag)
      %   r = obj.autocorrelation (sample, max_lag, partial)
      %   r = obj.autocorrelation (sample, max_lag, partial, color)
      %
      %   Full autocorrelation starts at lag zero. Partial autocorrelation starts at lag one. Uses the core time-series estimators.
      %
      %   Example:
      %     auto plot = dm::Plot().autocorrelation({1, 4, 2, 1}, 2);
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   References:
      %   - https://stat.ethz.ch/R-manual/R-devel/library/stats/html/acf.html
      %
      %   Inputs:
      %     sample  double vector: Finite, nonconstant series with at least two samples.
      %     max_lag  integer: Largest lag, less than the series length.
      %     partial  logical, default false: Draw the partial autocorrelation when true.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::autocorrelation(const std::vector<double> & sample, std::size_t max_lag, bool partial = false, RGBA color = ...)
      r = __datamunge__(641, obj, varargin{:});
    end
    function r = forest (obj, varargin)
      % forest  Plots point estimates with horizontal intervals.
      %
      %   r = obj.forest (positions, estimate, lower, upper)
      %   r = obj.forest (positions, estimate, lower, upper, color)
      %
      %   Requires lower <= estimate <= upper for each row. Labels can be added with y_ticks() and a reference value with abline_v().
      %
      %   Example:
      %     auto plot = dm::Plot().forest({0}, {1}, {0.5}, {2});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     positions  double vector: Row positions along y.
      %     estimate  double vector: Point estimates.
      %     lower  double vector: Lower interval ends.
      %     upper  double vector: Upper interval ends.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::forest(const std::vector<double> & positions, const std::vector<double> & estimate, const std::vector<double> & lower, const std::vector<double> & upper, RGBA color = ...)
      r = __datamunge__(642, obj, varargin{:});
    end
    function r = pareto (obj, varargin)
      % pareto  Draws descending category shares and their cumulative share.
      %
      %   r = obj.pareto (counts)
      %   r = obj.pareto (counts, labels)
      %   r = obj.pareto (counts, labels, color)
      %
      %   Bars and cumulative line share a 0–100 percent scale. Stable sorting preserves input order among ties.
      %
      %   Example:
      %     auto plot = dm::Plot().pareto({1, 2, 3});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     counts  double vector: Nonnegative finite weights, with a positive finite total.
      %     labels  cell array of char, default the C++ default: Optional category labels in input order.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::pareto(const std::vector<double> & counts, const std::vector<std::string> & labels = {}, RGBA color = ...)
      r = __datamunge__(643, obj, varargin{:});
    end
    function r = stacked_area (obj, varargin)
      % stacked_area  Fills cumulative bands above a common zero baseline.
      %
      %   r = obj.stacked_area (x, values)
      %   r = obj.stacked_area (x, values, colors)
      %
      %   Rows are series, and corresponding columns share x positions. Requires at least two strictly increasing x values and finite nonnegative heights.
      %
      %   Example:
      %     auto plot = dm::Plot().stacked_area({0, 1}, {{1, 2}, {3, 4}});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   References:
      %   - https://ggplot2.tidyverse.org/reference/geom_ribbon.html
      %
      %   Inputs:
      %     x  double vector: Ordered horizontal coordinates.
      %     values  double matrix (rows): One row of heights per series.
      %     colors  cell array of datamunge.RGB, default the C++ default: Optional palette, recycled. An empty palette uses built-in categorical colors.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::stacked_area(const std::vector<double> & x, const std::vector<std::vector<double>> & values, const std::vector<RGBA> & colors = {})
      r = __datamunge__(644, obj, varargin{:});
    end
    function r = parallel_coordinates (obj, varargin)
      % parallel_coordinates  Connects one normalized observation across parallel axes.
      %
      %   r = obj.parallel_coordinates (rows)
      %   r = obj.parallel_coordinates (rows, labels)
      %   r = obj.parallel_coordinates (rows, labels, color)
      %
      %   Draws a [0, 1] vertical scale for each column. Caller chooses the normalization (for example per-column min–max).
      %
      %   Example:
      %     auto plot = dm::Plot().parallel_coordinates({{0.1, 0.8}, {0.4, 0.9}});
      %     std::print("{}\n", plot.series().size());  // 3
      %
      %   Inputs:
      %     rows  double matrix (rows): Observation rows, each with the same two or more values in [0, 1].
      %     labels  cell array of char, default the C++ default: Optional axis labels, one per column.
      %     color  datamunge.RGB, default the C++ default: Observation-line color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::parallel_coordinates(const std::vector<std::vector<double>> & rows, const std::vector<std::string> & labels = {}, RGBA color = ...)
      r = __datamunge__(645, obj, varargin{:});
    end
    function r = ternary (obj, varargin)
      % ternary  Plots nonnegative triples using barycentric coordinates.
      %
      %   r = obj.ternary (values)
      %   r = obj.ternary (values, labels)
      %   r = obj.ternary (values, labels, color)
      %
      %   Each row is divided by its positive total. Components map to the left, right and top vertex in that order. Uses Cartesian axes hidden by the caller for a clean diagram.
      %
      %   Example:
      %     auto plot = dm::Plot().ternary({{1, 2, 3}});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     values  double matrix (rows): One triple of finite nonnegative values per point.
      %     labels  cell array of char, default the C++ default: Optional labels for the three vertices.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::ternary(const std::vector<std::vector<double>> & values, const std::vector<std::string> & labels = {}, RGBA color = ...)
      r = __datamunge__(646, obj, varargin{:});
    end
    function r = wireframe (obj, varargin)
      % wireframe  Projects the rows and columns of a sampled height field.
      %
      %   r = obj.wireframe (x, y, z)
      %   r = obj.wireframe (x, y, z, color)
      %
      %   Uses an oblique projection (x − 0.5 y, z + 0.5 y). Draws all edges without hidden-line removal. Requires at least two strictly increasing coordinates per axis.
      %
      %   Example:
      %     auto plot = dm::Plot().wireframe({0, 1}, {0, 1}, {{0, 1}, {1, 0}});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   Inputs:
      %     x  double vector: Column coordinates.
      %     y  double vector: Row coordinates.
      %     z  double matrix (rows): Finite grid indexed as z[row][column].
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::wireframe(const std::vector<double> & x, const std::vector<double> & y, const std::vector<std::vector<double>> & z, RGBA color = ...)
      r = __datamunge__(647, obj, varargin{:});
    end
    function r = treemap (obj, varargin)
      % treemap  Partitions a rectangle into area-proportional tiles.
      %
      %   r = obj.treemap (weights)
      %   r = obj.treemap (weights, labels)
      %   r = obj.treemap (weights, labels, colors)
      %
      %   Recursively splits the longer side, keeping input order and choosing the split nearest half the weight. Tiles occupy [0, 1] on both axes.
      %
      %   Example:
      %     auto plot = dm::Plot().treemap({1, 3});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     weights  double vector: Strictly positive finite weights, with a finite sum.
      %     labels  cell array of char, default the C++ default: Optional centered labels in input order.
      %     colors  cell array of datamunge.RGB, default the C++ default: Optional palette, recycled. An empty palette uses built-in categorical colors.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::treemap(const std::vector<double> & weights, const std::vector<std::string> & labels = {}, const std::vector<RGBA> & colors = {})
      r = __datamunge__(648, obj, varargin{:});
    end
    function r = arc_diagram (obj, varargin)
      % arc_diagram  Connects nodes on a single horizontal baseline with semicircular arcs.
      %
      %   r = obj.arc_diagram (positions, from, to)
      %   r = obj.arc_diagram (positions, from, to, color)
      %
      %   Positions must strictly increase. Edges are pairs of zero-based indices. Self-loops are invalid.
      %
      %   Example:
      %     auto plot = dm::Plot().arc_diagram({0, 1}, {0}, {1});
      %     std::print("{}\n", plot.series().size());  // 2
      %
      %   Inputs:
      %     positions  double vector: Node positions.
      %     from  integer vector: First endpoint index per edge.
      %     to  integer vector: Second endpoint index per edge.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::arc_diagram(const std::vector<double> & positions, const std::vector<std::size_t> & from, const std::vector<std::size_t> & to, RGBA color = ...)
      r = __datamunge__(649, obj, varargin{:});
    end
    function r = choropleth (obj, varargin)
      % choropleth  Colors region polygons on one shared numeric scale.
      %
      %   r = obj.choropleth (x, y, values)
      %   r = obj.choropleth (x, y, values, palette)
      %
      %   Coordinates are supplied in the desired projection. Each polygon is an outer ring. Provide separate rings with the same value for disconnected parts of a region.
      %
      %   Example:
      %     auto plot = dm::Plot().choropleth({{0, 1, 0}}, {{0, 0, 1}}, {2});
      %     std::print("{}\n", plot.series().size());  // 1
      %
      %   Inputs:
      %     x  double matrix (rows): One horizontal coordinate vector per ring.
      %     y  double matrix (rows): One vertical coordinate vector per ring.
      %     values  double vector: One finite numeric value per ring.
      %     palette  cell array of datamunge.RGB, default the C++ default: Optional low-to-high palette; empty uses viridis.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::choropleth(const std::vector<std::vector<double>> & x, const std::vector<std::vector<double>> & y, const std::vector<double> & values, std::vector<RGBA> palette = {})
      r = __datamunge__(650, obj, varargin{:});
    end
    function r = radar (obj, varargin)
      % radar  Connects normalized values on evenly spaced radial spokes.
      %
      %   r = obj.radar (values)
      %   r = obj.radar (values, labels)
      %   r = obj.radar (values, labels, color)
      %
      %   The first spoke points up and the remaining spokes proceed clockwise. Draws a unit frame and quarter-scale guides. Values must be in [0, 1].
      %
      %   Example:
      %     auto plot = dm::Plot().radar({0.2, 0.5, 0.8});
      %     std::print("{}\n", plot.series().size());  // 6
      %
      %   Inputs:
      %     values  double vector: At least three normalized values.
      %     labels  cell array of char, default the C++ default: Optional labels, one per spoke.
      %     color  datamunge.RGB, default the C++ default: Layer color.
      %
      %   Output:
      %     r  datamunge.RPlot: This plot, for chaining.
      %
      %   Errors:
      %     datamunge:invalid_argument  On empty, mismatched, nonfinite or invalid input. (C++ std::invalid_argument)
      %
      %   C++: RPlot & datamunge::graphics::RPlot::radar(const std::vector<double> & values, const std::vector<std::string> & labels = {}, RGBA color = ...)
      r = __datamunge__(651, obj, varargin{:});
    end
  end
  methods (Static)
    function r = create ()
      % create  Returns a fresh empty plot; same as the default constructor `dm::Plot()`.
      %
      %   r = datamunge.RPlot.create ()
      %
      %   Kept for language bindings, where a named factory reads better than a constructor.
      %
      %   Example:
      %     auto plt = dm::Plot::create();
      %     std::print("{}\n", plt.series().size());  // 0
      %
      %   Output:
      %     r  datamunge.RPlot: An empty plot with default labels and styling.
      %
      %   C++: RPlot datamunge::graphics::RPlot::create()
      %
      %   See also: datamunge.RPlot()
      r = __datamunge__(561);
    end
    function r = plot (varargin)
      % plot  Builds a scatter, line, or line-plus-points plot of `y` against `x`, like R's `plot(x, y, type = "p" | "l" | "b")`.
      %
      %   r = datamunge.RPlot.plot (x, y)
      %   r = datamunge.RPlot.plot (x, y, type)
      %   r = datamunge.RPlot.plot (x, y, type, label)
      %   r = datamunge.RPlot.plot (x, y, type, label, color)
      %
      %   `"p"` (the default) adds one scatter series with 4-pixel markers; `"l"` adds one 2-pixel
      %   line joining the points in input order; `"b"` adds the line and then unlabeled points on
      %   top (R's `"b"` leaves gaps in the line around each point; this draws it through them). The
      %   title and axis labels keep their defaults. `RPlot(x, y)` is `plot(x, y)`.
      %
      %   Example:
      %     const auto x = dm::seql(0.0, 4.0, 5);
      %     auto plt = dm::Plot::plot(x, x * x, "b", "x squared");
      %     std::print("{} series\n", plt.series().size());  // 2 series
      %
      %   References:
      %   - R `plot.default()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/plot.default.html
      %
      %   Inputs:
      %     x  double vector: Horizontal coordinates, one per point.
      %     y  double vector: Vertical coordinates, paired with `x` by position.
      %     type  char row, default 'p': `"p"` (default), `"l"`, or `"b"`; case-sensitive.
      %     label  char row, default '': Legend text; empty (the default) keeps the plot out of the automatic legend. With `"b"` only the line carries it.
      %     color  datamunge.RGB, default the C++ default: Color of the points and line (default blue `{37, 99, 235}`).
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding the series.
      %
      %   Errors:
      %     datamunge:invalid_argument  If the coordinates are empty or differ in length, or `type` is not one of the three codes. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::plot(std::vector<double> x, std::vector<double> y, std::string type = "p", std::string label = "", RGBA color = ...)
      %
      %   See also: datamunge.vector<double>, datamunge.vector<double>), datamunge.points(), datamunge.lines()
      r = __datamunge__(592, varargin{:});
    end
    function r = hist (varargin)
      % hist  Builds a frequency histogram of `data` with `bins` equal-width bins, like R's `hist(x, breaks = bins)`.
      %
      %   r = datamunge.RPlot.hist (data)
      %   r = datamunge.RPlot.hist (data, bins)
      %   r = datamunge.RPlot.hist (data, bins, label)
      %   r = datamunge.RPlot.hist (data, bins, label, color)
      %
      %   The bins split [min, max] of the data into equal widths (R instead treats `breaks` as a
      %   suggestion and uses `pretty()` boundaries). Bins include their left edge and exclude their
      %   right edge, except that the maximum goes in the final bin; R's default (`right = TRUE`) is
      %   the opposite, so a value on an inner boundary is counted one bin higher here. Constant
      %   data uses the range [value, value + 1]. Each bin is one bar of height equal to its count,
      %   centered on the bin with width equal to the bin width. The title is "Histogram", the x
      %   label "x", and the y label "Frequency". The data is consumed; the plot keeps only counts.
      %
      %   Example:
      %     auto plt = dm::Plot::hist({1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0}, 3);
      %     const auto& bars = plt.series()[0];  // bins [1,2) [2,3) [3,4]
      %     std::print("{} {} {}\n", bars.y[0], bars.y[1], bars.y[2]);  // 1 2 4
      %
      %   References:
      %   - R `hist()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/hist.html
      %
      %   Inputs:
      %     data  double vector: Observations; all must be finite.
      %     bins  integer, default 10: Number of bins (default 10).
      %     label  char row, default '': Legend text; empty (the default) shows no legend.
      %     color  datamunge.RGB, default the C++ default: Bar color (default light blue `{96, 165, 250}`).
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding one Bar series.
      %
      %   Errors:
      %     datamunge:invalid_argument  For empty/non-finite data, zero bins, or a range/bin width that cannot be represented as a finite positive double. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::hist(std::vector<double> data, std::size_t bins = 10, std::string label = "", RGBA color = ...)
      %
      %   See also: datamunge.Histogram, datamunge.bars()
      r = __datamunge__(593, varargin{:});
    end
    function r = barplot (varargin)
      % barplot  Builds a bar chart with one bar per height, like R's `barplot(heights, names.arg = names)`.
      %
      %   r = datamunge.RPlot.barplot (heights)
      %   r = datamunge.RPlot.barplot (heights, names)
      %   r = datamunge.RPlot.barplot (heights, names, label)
      %   r = datamunge.RPlot.barplot (heights, names, label, color)
      %
      %   Bar i is centered at x = i (0, 1, 2, ...) and is 0.8 units wide (R puts default bars at
      %   0.7, 1.9, 3.1, ...). Bars rise from 0, so negative heights point down, and the y range
      %   always includes 0. Nonempty `names` become x tick labels under the bars. The title and
      %   axis labels keep their defaults.
      %
      %   Example:
      %     auto plt = dm::Plot::barplot({3.0, 5.0, 2.0}, {"a", "b", "c"}).set_title("Counts");
      %     std::print("{} {}\n", plt.series()[0].x[2], plt.x_tick_label_list()[2]);  // 2 c
      %
      %   References:
      %   - R `barplot()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/barplot.html
      %
      %   Inputs:
      %     heights  double vector: Bar heights, in display order.
      %     names  cell array of char, default the C++ default: Tick labels, one per bar; empty (the default) keeps numeric ticks.
      %     label  char row, default '': Legend text; empty (the default) shows no legend.
      %     color  datamunge.RGB, default the C++ default: Bar color (default green `{22, 163, 74}`).
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding one Bar series.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `heights` is empty or `names` is nonempty with a different length. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::barplot(std::vector<double> heights, std::vector<std::string> names = {}, std::string label = "", RGBA color = ...)
      %
      %   See also: datamunge.bars(), datamunge.x_tick_labels()
      r = __datamunge__(594, varargin{:});
    end
    function r = boxplot (varargin)
      % boxplot  Builds side-by-side box-and-whisker plots, one per group, like R's `boxplot(list(...), names = names)`.
      %
      %   r = datamunge.RPlot.boxplot (groups)
      %   r = datamunge.RPlot.boxplot (groups, names)
      %   r = datamunge.RPlot.boxplot (groups, names, color)
      %   r = datamunge.RPlot.boxplot (groups, names, colors)
      %
      %   Group g is drawn at x = g (0, 1, 2, ...) as a 0.6-unit-wide box from the first to the
      %   third quartile with a line at the median. Quartiles are R's default "type 7" sample
      %   quantiles. Whiskers reach the most extreme values within 1.5 IQR of the box (Tukey's
      %   rule), and values beyond are drawn as outlier points. R's `boxplot()` instead uses
      %   Tukey's hinges (`fivenum()`), so for some sample sizes the box edges and the fences differ
      %   slightly from R: for 1, ..., 9, 40 this gives quartiles 3.25 and 7.75 where R draws
      %   hinges at 3 and 8. All boxes share `color`; the title and axis labels keep their defaults.
      %
      %   Example:
      %     auto plt = dm::Plot::boxplot({{1, 2, 3, 4, 5, 6, 7, 8, 9, 40}, {2, 4, 6}}, {"a", "b"});
      %     const auto& y = plt.series()[0].y;  // whisker_lo, q1, median, q3, whisker_hi, outliers...
      %     std::print("{} {} {} {} {} | {}\n", y[0], y[1], y[2], y[3], y[4], y[5]);
      %     // 1 3.25 5.5 7.75 9 | 40
      %     plt.save("boxes.svg");
      %
      %   References:
      %   - J. W. Tukey (1977). Exploratory Data Analysis. Addison-Wesley. (Box plot and the 1.5 IQR fences.)
      %   - R. McGill, J. W. Tukey, W. A. Larsen (1978). "Variations of Box Plots". The American
      %     Statistician 32(1), 12-16. doi:10.1080/00031305.1978.10479236
      %   - R. J. Hyndman, Y. Fan (1996). "Sample Quantiles in Statistical Packages". The American
      %     Statistician 50(4), 361-365. doi:10.1080/00031305.1996.10473566 (quantile type 7.)
      %   - R `boxplot()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/boxplot.html
      %   - R `boxplot.stats()`: https://stat.ethz.ch/R-manual/R-devel/library/grDevices/html/boxplot.stats.html
      %
      %   Errors:
      %     datamunge:invalid_argument  If `groups` or any group is empty, or `names` is nonempty with a different length. (C++ std::invalid_argument)
      %
      %   Overloads are chosen at run time from the argument types (C++):
      %   C++: RPlot datamunge::graphics::RPlot::boxplot(std::vector<std::vector<double>> groups, std::vector<std::string> names = {}, RGBA color = ...)
      %   C++: RPlot datamunge::graphics::RPlot::boxplot(std::vector<std::vector<double>> groups, std::vector<std::string> names, std::vector<RGBA> colors)
      %
      %   See also: datamunge.box(), datamunge.x_tick_labels()
      r = __datamunge__(595, varargin{:});
    end
    function r = pie (varargin)
      % pie  Builds a pie chart with one wedge per value, like R's `pie(x, labels = names, col = colors, clockwise = TRUE)`.
      %
      %   r = datamunge.RPlot.pie (values)
      %   r = datamunge.RPlot.pie (values, names)
      %   r = datamunge.RPlot.pie (values, names, colors)
      %
      %   Wedge i spans the fraction values[i] / sum(values) of the circle. Wedges start at 12
      %   o'clock and run clockwise (R's default starts at 3 o'clock and runs counter-clockwise).
      %   Each wedge is a filled unit-radius polygon with 24 arc segments. Names, when given, are
      %   drawn at radius 1.15 beside the middle of each wedge's arc and also label the wedges, so the
      %   automatic legend lists them. Colors are recycled; empty uses an 8-color built-in palette
      %   starting blue, red, green. The axes and grid are hidden and both ranges are fixed at
      %   [-1.4, 1.4]. The pie is drawn in data units, so it is round only when the plotting area is
      %   square, e.g. `.size(598, 640)` with the default margins; the default 960x640 canvas draws an
      %   ellipse.
      %
      %   Example:
      %     auto plt = dm::Plot::pie({3.0, 2.0, 1.0}, {"rent", "food", "fun"}).size(598, 640);
      %     std::print("{}\n", plt.series().size());  // 6
      %     plt.save("budget.svg");
      %
      %   References:
      %   - R `pie()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/pie.html
      %
      %   Inputs:
      %     values  double vector: Wedge sizes; nonnegative, with a positive sum.
      %     names  cell array of char, default the C++ default: Wedge labels; empty (the default) draws none.
      %     colors  cell array of datamunge.RGB, default the C++ default: Wedge colors, recycled; empty (the default) uses the built-in palette.
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding one Polygon series per wedge plus one Text series per name.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `values` is empty, has a negative entry, or sums to 0, or `names` is nonempty with a different length. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::pie(std::vector<double> values, std::vector<std::string> names = {}, std::vector<RGBA> colors = {})
      %
      %   See also: datamunge.polygon(), datamunge.text()
      r = __datamunge__(596, varargin{:});
    end
    function r = curve (varargin)
      % curve  Plots a function over [`from`, `to`] as a line, like R's `curve(expr, from, to, n)`.
      %
      %   r = datamunge.RPlot.curve (f, from, to)
      %   r = datamunge.RPlot.curve (f, from, to, n)
      %   r = datamunge.RPlot.curve (f, from, to, n, label)
      %   r = datamunge.RPlot.curve (f, from, to, n, label, color)
      %
      %   Evaluates `f.call(x)` at `n` evenly spaced points including both ends, in increasing
      %   order, and joins them with a 2-pixel line. `f` is used only during this call and is not
      %   retained. Non-finite results are stored as-is. Exceptions thrown by `f.call()` propagate.
      %
      %   Example:
      %     struct Square : dm::Callback {
      %       double call(double x) override { return x * x; }
      %     };
      %     Square square;
      %     auto plt = dm::Plot::curve(square, -1.0, 1.0, 5);
      %     std::print("{}\n", plt.series()[0].y);  // [1, 0.25, 0, 0.25, 1]
      %
      %   References:
      %   - R `curve()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/curve.html
      %
      %   Inputs:
      %     f  datamunge.Callback: The function to draw: a dm::Callback subclass overriding `call(double)`.
      %     from  double: Left end of the range.
      %     to  double: Right end; must be greater than `from`.
      %     n  integer, default 101: Number of sample points, at least 2 (default 101, as in R).
      %     label  char row, default '': Legend text; empty (the default) shows no legend.
      %     color  datamunge.RGB, default the C++ default: Line color (default red `{220, 38, 38}`).
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding one Line series.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `n` is below 2 or `to` is not greater than `from`. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::curve(datamunge::Callback & f, double from, double to, std::size_t n = 101, std::string label = "", RGBA color = ...)
      %
      %   See also: datamunge.lines()
      r = __datamunge__(597, varargin{:});
    end
    function r = qqnorm (varargin)
      % qqnorm  Builds a normal Q-Q plot: the sorted `data` against standard-normal quantiles, like R's `qqnorm(y)`.
      %
      %   r = datamunge.RPlot.qqnorm (data)
      %   r = datamunge.RPlot.qqnorm (data, label)
      %   r = datamunge.RPlot.qqnorm (data, label, color)
      %
      %   The i-th smallest value (i = 1..n) is plotted against the normal quantile of the plotting
      %   position (i - 0.5) / n. R's `ppoints()` uses that rule only for n > 10 and
      %   (i - 3/8) / (n + 1/4) for n <= 10, so the x coordinates differ from R for small samples.
      %   Points that fall on a straight line indicate normally distributed data; add the reference
      %   line with qqline(). The title is "Normal Q-Q", the axis labels "Theoretical Quantiles"
      %   and "Sample Quantiles".
      %
      %   Example:
      %     const std::vector<double> sample{3.0, 1.0, 2.0, 5.0, 4.0};
      %     auto plt = dm::Plot::qqnorm(sample).qqline(sample);
      %     std::print("{:.4f}\n", plt.series()[0].x[0]);  // -1.2816
      %
      %   References:
      %   - M. B. Wilk, R. Gnanadesikan (1968). "Probability plotting methods for the analysis of
      %     data". Biometrika 55(1), 1-17. doi:10.1093/biomet/55.1.1
      %   - R `qqnorm()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/qqnorm.html
      %   - R `ppoints()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/ppoints.html
      %
      %   Inputs:
      %     data  double vector: The sample; at least two values. Consumed (sorted in place).
      %     label  char row, default 'sample': Legend text (default "sample", so the automatic legend shows one row; pass "" to hide it).
      %     color  datamunge.RGB, default the C++ default: Point color (default blue `{37, 99, 235}`).
      %
      %   Output:
      %     r  datamunge.RPlot: A new plot holding one Scatter series.
      %
      %   Errors:
      %     datamunge:invalid_argument  If `data` has fewer than two values. (C++ std::invalid_argument)
      %
      %   C++: RPlot datamunge::graphics::RPlot::qqnorm(std::vector<double> data, std::string label = "sample", RGBA color = ...)
      %
      %   See also: datamunge.qqline()
      r = __datamunge__(598, varargin{:});
    end
  end
end
% Generated by Rosetta from datamungeoctave/rosetta/bindings.hpp: class datamunge::graphics::RPlot. Do not edit.
