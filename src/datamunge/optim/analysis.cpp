/// @file analysis.cpp
/// @brief Optimizer fixtures, callback histories and post-run diagnostics (wrapper over
///        datamunge/optim/analysis.h).
#include <datamunge/optim/analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/stats/formula.hpp>
#include <memory>
#include <typeinfo>
namespace datamunge::optim {
/// @brief Internal conversions between the C tables and DataFrames.
namespace {
/// @brief Owns a C trace table for the duration of a conversion.
struct TableGuard {
  datamunge_optim_TraceTable table{};  ///< The table.
  ~TableGuard() { datamunge_optim_TraceTable_free(&table); }
};
/// @brief Copies one table column.
/// @param p Column values (may be null when @p n is 0).
/// @param n Row count.
/// @return Owned column.
std::vector<double> column(const double* p, std::size_t n) {
  return n ? std::vector<double>(p, p + n) : std::vector<double>{};
}
/// @brief Appends x0,x1,... coordinate columns of a table with rows.
/// @param out Frame being built.
/// @param t Source table.
void add_coordinates(dstruct::DataFrame& out, const datamunge_optim_TraceTable& t) {
  if (!t.rows) return;
  for (std::size_t j = 0; j < t.dimension; ++j)
    out.add_column("x" + std::to_string(j), column(t.x + j * t.rows, t.rows));
}
/// @brief C text view of a string.
/// @param s Borrowed string.
/// @return View valid while @p s lives.
datamunge_text ctext(const std::string& s) noexcept { return {s.data(), s.size()}; }
/// @brief Fixture coordinate check (throws std::invalid_argument).
/// @param x Coordinates.
/// @param n Required positive length.
void check_point(const std::vector<double>& x, std::size_t n) {
  base::check(datamunge_optim_analysis_check_point(x.data(), x.size(), n));
}
/// @brief Compact six-significant-digit text of a value.
/// @param v Value.
/// @return Text as std::format("{:.6g}").
std::string compact(double v) {
  char buffer[64];
  datamunge_optim_analysis_format_compact(v, buffer, sizeof buffer);
  return buffer;
}
/// @brief Exposes a ResidualFunction as a C table for the post-fit diagnostics. A Jacobian
/// whose rows do not all have one entry per coordinate is published with a column count
/// different from the coordinate count, which the C checks report as a column mismatch.
class ResidualBridge {
 public:
  /// @brief Borrow @p f for one diagnostic call.
  /// @param f Residual interface.
  explicit ResidualBridge(ResidualFunction& f) noexcept : f_(f) {}
  /// @brief The C table.
  /// @return Table whose self is this bridge.
  datamunge_optim_ResidualFunction table() noexcept { return {this, &residuals, &jacobian}; }

 private:
  static datamunge_status residuals(void* p, const double* x, std::size_t n, const double** out,
                                    std::size_t* size) {
    auto& b = *static_cast<ResidualBridge*>(p);
    return base::guard([&] {
      b.point_.assign(x, x + n);
      b.residuals_ = b.f_.residuals(b.point_);
      *out = b.residuals_.data();
      *size = b.residuals_.size();
    });
  }
  static datamunge_status jacobian(void* p, const double* x, std::size_t n, const double** out,
                                   std::size_t* rows, std::size_t* cols) {
    auto& b = *static_cast<ResidualBridge*>(p);
    return base::guard([&] {
      b.point_.assign(x, x + n);
      const auto m = b.f_.jacobian(b.point_);
      std::size_t width = 0;
      bool exact = true;
      for (const auto& row : m) {
        exact = exact && row.size() == n;
        width = std::max(width, row.size());
      }
      if (!exact && width == n) ++width;
      b.matrix_.assign(m.size() * width, 0.0);
      for (std::size_t r = 0; r < m.size(); ++r)
        std::copy(m[r].begin(), m[r].end(), b.matrix_.begin() + r * width);
      *out = b.matrix_.data();
      *rows = m.size();
      *cols = width;
    });
  }
  ResidualFunction& f_;             ///< Borrowed residual interface.
  std::vector<double> point_;       ///< Reused coordinate copy.
  std::vector<double> residuals_;   ///< Last residuals.
  std::vector<double> matrix_;      ///< Last flattened Jacobian.
};
}  // namespace
namespace detail {
/// @brief Read access to a trace's C handle for the C plotting kernel.
struct TraceAccess {
  /// @brief The C trace of @p t.
  /// @param t Trace.
  /// @return Borrowed handle (null when empty).
  static const datamunge_optim_OptimizationTrace* get(const OptimizationTrace& t) noexcept { return t.trace_.get(); }
};
double analysis_norm(const std::vector<double>& x) {
  return datamunge_optim_analysis_norm(x.data(), x.size());
}
double analysis_half_sse(const std::vector<double>& x) {
  return datamunge_optim_analysis_half_sse(x.data(), x.size());
}
}  // namespace detail
OptimizationTrace::OptimizationTrace(const OptimizationTrace& other) {
  datamunge_optim_OptimizationTrace* copy = nullptr;
  base::check(datamunge_optim_OptimizationTrace_clone(other.trace_.get(), &copy));
  trace_.reset(copy);
}
OptimizationTrace& OptimizationTrace::operator=(const OptimizationTrace& other) {
  if (this != &other) {
    OptimizationTrace copy(other);
    trace_ = std::move(copy.trace_);
  }
  return *this;
}
void OptimizationTrace::record(const std::string& kind,
                               const std::vector<double>& x, double value,
                               double norm, std::size_t terms,
                               double component) {
  if (!trace_) {
    datamunge_optim_OptimizationTrace* t = nullptr;
    base::check(datamunge_optim_OptimizationTrace_create(&t));
    trace_.reset(t);
  }
  base::check(datamunge_optim_OptimizationTrace_record(trace_.get(), ctext(kind), x.data(), x.size(), value, norm,
                                                       terms, component));
}
dstruct::DataFrame OptimizationTrace::sample(ArbitraryFunction& f,
                                             const std::string& kind) const {
  TableGuard g;
  {
    detail::FunctionBridge bridge;
    base::check(datamunge_optim_OptimizationTrace_sample(trace_.get(), bridge.arbitrary(f), ctext(kind), &g.table));
  }
  const auto& t = g.table;
  dstruct::DataFrame out;
  out.add_column("event", column(t.event, t.rows));
  out.add_column("value", column(t.value, t.rows));
  out.add_column("gradient_norm", column(t.gradient_norm, t.rows));
  out.add_column("term_gradients", column(t.term_gradients, t.rows));
  out.add_column("component", column(t.component, t.rows));
  add_coordinates(out, t);
  return out;
}
dstruct::DataFrame OptimizationTrace::values() const {
  TableGuard g;
  base::check(datamunge_optim_OptimizationTrace_values(trace_.get(), &g.table));
  const auto& t = g.table;
  dstruct::DataFrame out;
  out.add_column("event", column(t.event, t.rows));
  out.add_column("value", column(t.value, t.rows));
  out.add_column("gradient_norm", column(t.gradient_norm, t.rows));
  out.add_column("term_gradients", column(t.term_gradients, t.rows));
  add_coordinates(out, t);
  return out;
}
dstruct::DataFrame OptimizationTrace::requests() const {
  TableGuard g;
  base::check(datamunge_optim_OptimizationTrace_requests(trace_.get(), &g.table));
  const auto& t = g.table;
  std::vector<std::string> kinds;
  kinds.reserve(t.rows);
  for (std::size_t i = 0; i < t.rows; ++i) {
    const auto k = datamunge_optim_OptimizationTrace_kind(trace_.get(), i);
    kinds.emplace_back(k.data, k.size);
  }
  dstruct::DataFrame out;
  out.add_column("event", column(t.event, t.rows));
  out.add_column("kind", kinds);
  out.add_column("value", column(t.value, t.rows));
  out.add_column("gradient_norm", column(t.gradient_norm, t.rows));
  out.add_column("term_gradients", column(t.term_gradients, t.rows));
  out.add_column("component", column(t.component, t.rows));
  add_coordinates(out, t);
  return out;
}
dstruct::DataFrame OptimizationTrace::counts() const {
  datamunge_text* kinds = nullptr;
  double* calls = nullptr;
  std::size_t n = 0;
  base::check(datamunge_optim_OptimizationTrace_counts(trace_.get(), &kinds, &calls, &n));
  base::CBuffer<datamunge_text> owned_kinds(kinds);
  base::CBuffer<double> owned_calls(calls);
  std::vector<std::string> names;
  names.reserve(n);
  for (std::size_t i = 0; i < n; ++i) names.emplace_back(kinds[i].data, kinds[i].size);
  dstruct::DataFrame out;
  out.add_column("kind", names);
  out.add_column("calls", column(calls, n));
  return out;
}
dstruct::DataFrame OptimizationRun::summary() const {
  dstruct::DataFrame out;
  out.add_column("value", std::vector<std::string>{compact(value)});
  out.add_column("checked_value", std::vector<std::string>{compact(checked_value)});
  out.add_column("gradient_norm", std::vector<std::string>{compact(gradient_norm)});
  out.add_column("callbacks", std::vector<double>{double(trace.calls())});
  out.add_column("exception", std::vector<std::string>{exception});
  for (std::size_t j = 0; j < coordinates.size(); ++j)
    out.add_column("x" + std::to_string(j), std::vector<std::string>{compact(coordinates[j])});
  return out;
}
QuadraticObjective::QuadraticObjective(std::vector<double> d,
                                       std::vector<double> centre,
                                       double coupling, double angle)
    : centre_(std::move(centre)) {
  std::vector<double> matrix(d.size() * d.size());
  base::check(datamunge_optim_QuadraticObjective_build(d.data(), d.size(), centre_.data(), centre_.size(), coupling,
                                                       angle, matrix.data()));
  matrix_ = std::move(matrix);
}
double QuadraticObjective::evaluate(const std::vector<double>& x) {
  if (typeid(*this) != typeid(QuadraticObjective)) {
    // A subclass may override gradient(): compose through it as before the port.
    const auto g = gradient(x);
    long double v = 0;
    for (std::size_t i = 0; i < x.size(); ++i) v += .5L * (x[i] - centre_[i]) * g[i];
    return v;
  }
  const datamunge_optim_QuadraticObjective f{centre_.size(), centre_.data(), matrix_.data()};
  double v = 0;
  base::check(datamunge_optim_QuadraticObjective_evaluate(&f, x.data(), x.size(), &v));
  return v;
}
std::vector<double> QuadraticObjective::gradient(const std::vector<double>& x) {
  const datamunge_optim_QuadraticObjective f{centre_.size(), centre_.data(), matrix_.data()};
  std::vector<double> g(centre_.size());
  base::check(datamunge_optim_QuadraticObjective_gradient(&f, x.data(), x.size(), g.data()));
  return g;
}
std::vector<std::vector<double>> QuadraticObjective::hessian(
    const std::vector<double>& x) {
  check_point(x, centre_.size());
  const auto n = centre_.size();
  std::vector<std::vector<double>> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i].assign(matrix_.begin() + i * n, matrix_.begin() + (i + 1) * n);
  return out;
}
SmoothBenchmark::SmoothBenchmark(std::string name) {
  base::check(datamunge_optim_SmoothBenchmark_parse(ctext(name), &kind_));
}
double SmoothBenchmark::evaluate(const std::vector<double>& x) {
  double v = 0;
  base::check(datamunge_optim_SmoothBenchmark_evaluate(kind_, x.data(), x.size(), &v));
  return v;
}
std::vector<double> SmoothBenchmark::gradient(const std::vector<double>& x) {
  std::vector<double> g(2);
  base::check(datamunge_optim_SmoothBenchmark_gradient(kind_, x.data(), x.size(), g.data()));
  return g;
}
std::vector<std::vector<double>> SmoothBenchmark::hessian(
    const std::vector<double>& x) {
  double h[4];
  base::check(datamunge_optim_SmoothBenchmark_hessian(kind_, x.data(), x.size(), h));
  return {{h[0], h[1]}, {h[2], h[3]}};
}
EqualityQuadratic::EqualityQuadratic(std::vector<double> target, double total)
    : target_(std::move(target)), total_(total) {
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  base::check(datamunge_optim_EqualityQuadratic_validate(&f));
}
double EqualityQuadratic::evaluate(const std::vector<double>& x) {
  if (typeid(*this) != typeid(EqualityQuadratic)) return detail::analysis_half_sse(gradient(x));  // subclass gradient()
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  double v = 0;
  base::check(datamunge_optim_EqualityQuadratic_evaluate(&f, x.data(), x.size(), &v));
  return v;
}
std::vector<double> EqualityQuadratic::gradient(const std::vector<double>& x) {
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  std::vector<double> g(target_.size());
  base::check(datamunge_optim_EqualityQuadratic_gradient(&f, x.data(), x.size(), g.data()));
  return g;
}
std::vector<double> EqualityQuadratic::constraints(
    const std::vector<double>& x) {
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  double v = 0;
  base::check(datamunge_optim_EqualityQuadratic_constraint(&f, x.data(), x.size(), &v));
  return {v};
}
std::vector<std::vector<double>> EqualityQuadratic::constraint_jacobian(
    const std::vector<double>& x) {
  check_point(x, target_.size());
  return {std::vector<double>(x.size(), 1)};
}
NonnegativeQuadratic::NonnegativeQuadratic(std::vector<double> target)
    : target_(std::move(target)) {
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  base::check(datamunge_optim_NonnegativeQuadratic_validate(&f));
}
double NonnegativeQuadratic::evaluate(const std::vector<double>& x) {
  if (typeid(*this) != typeid(NonnegativeQuadratic)) return detail::analysis_half_sse(gradient(x));  // subclass gradient()
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  double v = 0;
  base::check(datamunge_optim_NonnegativeQuadratic_evaluate(&f, x.data(), x.size(), &v));
  return v;
}
std::vector<double> NonnegativeQuadratic::gradient(
    const std::vector<double>& x) {
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  std::vector<double> g(target_.size());
  base::check(datamunge_optim_NonnegativeQuadratic_gradient(&f, x.data(), x.size(), g.data()));
  return g;
}
std::vector<double> NonnegativeQuadratic::inequalities(
    const std::vector<double>& x) {
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  std::vector<double> g(target_.size());
  base::check(datamunge_optim_NonnegativeQuadratic_inequalities(&f, x.data(), x.size(), g.data()));
  return g;
}
std::vector<std::vector<double>> NonnegativeQuadratic::inequality_jacobian(
    const std::vector<double>& x) {
  check_point(x, target_.size());
  std::vector<std::vector<double>> j(x.size(), std::vector<double>(x.size()));
  for (std::size_t i = 0; i < x.size(); ++i) j[i][i] = -1;
  return j;
}
LeastSquaresObjective::LeastSquaresObjective(
    std::vector<std::vector<double>> design, std::vector<double> response)
    : design_(std::move(design)), response_(std::move(response)) {
  std::vector<std::size_t> sizes;
  sizes.reserve(design_.size());
  rows_.reserve(design_.size());
  for (const auto& row : design_) {
    rows_.push_back(row.data());
    sizes.push_back(row.size());
  }
  base::check(datamunge_optim_LeastSquaresObjective_validate(rows_.data(), sizes.data(), design_.size(),
                                                             response_.data(), response_.size()));
}
LeastSquaresObjective::LeastSquaresObjective(const LeastSquaresObjective& other)
    : DifferentiableSeparableFunction(other), design_(other.design_), response_(other.response_) {
  rows_.reserve(design_.size());
  for (const auto& row : design_) rows_.push_back(row.data());
}
LeastSquaresObjective::LeastSquaresObjective(LeastSquaresObjective&& other) noexcept
    : DifferentiableSeparableFunction(std::move(other)),
      design_(std::move(other.design_)),
      response_(std::move(other.response_)),
      rows_(std::move(other.rows_)) {}
LeastSquaresObjective& LeastSquaresObjective::operator=(const LeastSquaresObjective& other) {
  if (this != &other) {
    LeastSquaresObjective copy(other);
    *this = std::move(copy);
  }
  return *this;
}
LeastSquaresObjective& LeastSquaresObjective::operator=(LeastSquaresObjective&& other) noexcept {
  if (this == &other) return *this;
  design_ = std::move(other.design_);
  response_ = std::move(other.response_);
  rows_ = std::move(other.rows_);
  return *this;
}
datamunge_optim_LeastSquaresObjective LeastSquaresObjective::view() const noexcept {
  return {response_.size(), design_.empty() ? 0 : design_[0].size(), rows_.data(), response_.data()};
}
LeastSquaresObjective LeastSquaresObjective::from_data(
    const dstruct::DataFrame& data, const std::string& formula) {
  const auto info =
      stats::Formula(formula).resolve(data, stats::ResponseKind::Numeric);
  const auto matrix = info.build_matrix(data, true);
  std::vector<std::vector<double>> x;
  for (std::size_t i = 0; i < matrix.X.rows(); ++i)
    x.push_back(matrix.X.row(i));
  return LeastSquaresObjective(x, matrix.y);
}
double LeastSquaresObjective::evaluate(const std::vector<double>& x) {
  if (typeid(*this) != typeid(LeastSquaresObjective)) {
    // A subclass may override evaluate_term(): compose through it as before the port.
    long double v = 0;
    for (std::size_t i = 0; i < response_.size(); ++i) v += evaluate_term(x, i);
    return v;
  }
  const auto f = view();
  double v = 0;
  base::check(datamunge_optim_LeastSquaresObjective_evaluate(&f, x.data(), x.size(), &v));
  return v;
}
std::vector<double> LeastSquaresObjective::gradient(
    const std::vector<double>& x) {
  if (typeid(*this) != typeid(LeastSquaresObjective)) {
    // A subclass may override gradient_term(): compose through it as before the port.
    check_point(x, design_[0].size());
    std::vector<double> g(x.size());
    for (std::size_t i = 0; i < response_.size(); ++i) {
      auto term = gradient_term(x, i);
      for (std::size_t j = 0; j < x.size(); ++j) g[j] += term[j];
    }
    return g;
  }
  const auto f = view();
  std::vector<double> g(f.cols);
  base::check(datamunge_optim_LeastSquaresObjective_gradient(&f, x.data(), x.size(), g.data()));
  return g;
}
double LeastSquaresObjective::evaluate_term(const std::vector<double>& x,
                                            std::size_t i) {
  const auto f = view();
  double v = 0;
  base::check(datamunge_optim_LeastSquaresObjective_evaluate_term(&f, x.data(), x.size(), i, &v));
  return v;
}
std::vector<double> LeastSquaresObjective::gradient_term(
    const std::vector<double>& x, std::size_t i) {
  const auto f = view();
  std::vector<double> g(f.cols);
  base::check(datamunge_optim_LeastSquaresObjective_gradient_term(&f, x.data(), x.size(), i, g.data()));
  return g;
}
double LeastSquaresObjective::mean_loss_lipschitz() const {
  const auto f = view();
  double v = 0;
  base::check(datamunge_optim_LeastSquaresObjective_mean_loss_lipschitz(&f, &v));
  return v;
}
L1LeastSquaresObjective::L1LeastSquaresObjective(
    std::vector<std::vector<double>> x, std::vector<double> y, double lambda,
    bool first)
    : least_squares_(std::move(x), std::move(y)),
      lambda_(lambda),
      penalize_first_(first) {
  base::check(datamunge_optim_L1LeastSquaresObjective_validate_lambda(lambda));
}
double L1LeastSquaresObjective::evaluate(const std::vector<double>& x) {
  const datamunge_optim_L1LeastSquaresObjective f{least_squares_.view(), lambda_, penalize_first_};
  double v = 0;
  base::check(datamunge_optim_L1LeastSquaresObjective_evaluate(&f, x.data(), x.size(), &v));
  return v;
}
std::vector<double> L1LeastSquaresObjective::gradient(
    const std::vector<double>& x) {
  const datamunge_optim_L1LeastSquaresObjective f{least_squares_.view(), lambda_, penalize_first_};
  std::vector<double> g(f.least_squares.cols);
  base::check(datamunge_optim_L1LeastSquaresObjective_gradient(&f, x.data(), x.size(), g.data()));
  return g;
}
std::vector<double> L1LeastSquaresObjective::proximal(
    const std::vector<double>& x, double step) {
  const datamunge_optim_L1LeastSquaresObjective f{least_squares_.view(), lambda_, penalize_first_};
  std::vector<double> out(f.least_squares.cols);
  base::check(datamunge_optim_L1LeastSquaresObjective_proximal(&f, x.data(), x.size(), step, out.data()));
  return out;
}
CurveResidual::CurveResidual(const dstruct::DataFrame& data, std::string model) {
  base::check(datamunge_optim_CurveModel_parse(ctext(model), "unknown curve family", &model_));
  for (std::size_t i = 0; i < data.nrows(); ++i) {
    if (data.is_null("x", i) || data.is_null("y", i))
      throw std::invalid_argument("missing curve data");
    x_.push_back(data.double_at("x", i));
    y_.push_back(data.double_at("y", i));
  }
  const datamunge_optim_CurveResidual f{data.nrows(), x_.data(), y_.data(), model_};
  base::check(datamunge_optim_CurveResidual_validate(&f));
}
std::vector<double> CurveResidual::predict(const std::vector<double>& x) {
  const datamunge_optim_CurveResidual f{x_.size(), x_.data(), y_.data(), model_};
  std::vector<double> out(x_.size());
  base::check(datamunge_optim_CurveResidual_predict(&f, x.data(), x.size(), out.data()));
  return out;
}
std::vector<double> CurveResidual::residuals(const std::vector<double>& x) {
  const datamunge_optim_CurveResidual f{x_.size(), x_.data(), y_.data(), model_};
  std::vector<double> out(x_.size());
  base::check(datamunge_optim_CurveResidual_residuals(&f, x.data(), x.size(), out.data()));
  return out;
}
std::vector<std::vector<double>> CurveResidual::jacobian(
    const std::vector<double>& x) {
  const datamunge_optim_CurveResidual f{x_.size(), x_.data(), y_.data(), model_};
  const auto p = datamunge_optim_CurveModel_parameters(model_);
  std::vector<double> flat(x_.size() * p);
  base::check(datamunge_optim_CurveResidual_jacobian(&f, x.data(), x.size(), flat.data()));
  std::vector<std::vector<double>> out(x_.size());
  for (std::size_t i = 0; i < x_.size(); ++i) out[i].assign(flat.begin() + i * p, flat.begin() + (i + 1) * p);
  return out;
}
dstruct::DataFrame optimization_curve_data(const std::string& model,
                                           std::size_t n, std::uint64_t seed) {
  double* x = nullptr;
  double* y = nullptr;
  double* truth = nullptr;
  base::check(datamunge_optim_optimization_curve_data(ctext(model), n, seed, &x, &y, &truth));
  base::CBuffer<double> ox(x), oy(y), ot(truth);
  dstruct::DataFrame out;
  out.add_column("x", column(x, n));
  out.add_column("y", column(y, n));
  out.add_column("truth", column(truth, n));
  return out;
}
graphics::RPlot optimization_comparison(
    ArbitraryFunction& objective, const std::vector<OptimizationRun>& runs,
    const std::vector<std::string>& labels, const std::string& kind,
    double reference, bool best_observed, bool term_axis) {
  std::vector<const datamunge_optim_OptimizationTrace*> traces;
  traces.reserve(runs.size());
  for (const auto& run : runs) traces.push_back(detail::TraceAccess::get(run.trace));
  const graphics::detail::TextArray text(labels);
  auto plot = graphics::RPlot::create();
  {
    detail::FunctionBridge bridge;
    graphics::detail::Builder b(plot);
    base::check(datamunge_optim_optimization_comparison(b.c(), bridge.arbitrary(objective), traces.data(),
                                                        traces.size(), text.data(), text.size(), ctext(kind),
                                                        reference, best_observed, term_axis));
  }
  return plot;
}

std::vector<double> EqualityQuadratic::optimum() const {
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  std::vector<double> x(target_.size());
  datamunge_optim_EqualityQuadratic_optimum(&f, x.data());
  return x;
}
dstruct::DataFrame EqualityQuadratic::diagnostics(
    const std::vector<double>& x) {
  if (typeid(*this) != typeid(EqualityQuadratic)) {
    // A subclass may override gradient()/constraints(): compose through them as before the port.
    auto g = gradient(x), truth = optimum();
    double total = 0.;
    for (double t : target_) total += t;
    const auto mu = (total - total_) / target_.size();
    std::vector<double> distance = x;
    for (std::size_t j = 0; j < x.size(); ++j) {
      g[j] += mu;
      distance[j] -= truth[j];
    }
    dstruct::DataFrame out;
    out.add_column("feasibility", std::vector<double>{std::abs(constraints(x)[0])});
    out.add_column("stationarity", std::vector<double>{detail::analysis_norm(g)});
    out.add_column("distance", std::vector<double>{detail::analysis_norm(distance)});
    out.add_column("multiplier", std::vector<double>{mu});
    return out;
  }
  const datamunge_optim_EqualityQuadratic f{target_.size(), target_.data(), total_};
  datamunge_optim_EqualityDiagnostics d{};
  base::check(datamunge_optim_EqualityQuadratic_diagnostics(&f, x.data(), x.size(), &d));
  dstruct::DataFrame out;
  out.add_column("feasibility", std::vector<double>{d.feasibility});
  out.add_column("stationarity", std::vector<double>{d.stationarity});
  out.add_column("distance", std::vector<double>{d.distance});
  out.add_column("multiplier", std::vector<double>{d.multiplier});
  return out;
}
std::vector<double> NonnegativeQuadratic::optimum() const {
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  std::vector<double> x(target_.size());
  datamunge_optim_NonnegativeQuadratic_optimum(&f, x.data());
  return x;
}
std::vector<double> NonnegativeQuadratic::barrier_optimum(double mu) const {
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  std::vector<double> x(target_.size());
  base::check(datamunge_optim_NonnegativeQuadratic_barrier_optimum(&f, mu, x.data()));
  return x;
}
dstruct::DataFrame NonnegativeQuadratic::diagnostics(
    const std::vector<double>& x) {
  if (typeid(*this) != typeid(NonnegativeQuadratic)) {
    // A subclass may override gradient(): compose through it as before the port.
    auto g = gradient(x), truth = optimum();
    std::vector<double> stationarity = g, distance = x;
    double feasibility = 0, complementarity = 0;
    for (std::size_t j = 0; j < x.size(); ++j) {
      double lambda = std::max(0., g[j]);
      stationarity[j] -= lambda;
      distance[j] -= truth[j];
      feasibility = std::max(feasibility, -x[j]);
      complementarity = std::max(complementarity, std::abs(lambda * x[j]));
    }
    dstruct::DataFrame out;
    out.add_column("feasibility", std::vector<double>{feasibility});
    out.add_column("stationarity", std::vector<double>{detail::analysis_norm(stationarity)});
    out.add_column("complementarity", std::vector<double>{complementarity});
    out.add_column("distance", std::vector<double>{detail::analysis_norm(distance)});
    return out;
  }
  const datamunge_optim_NonnegativeQuadratic f{target_.size(), target_.data()};
  datamunge_optim_NonnegativeDiagnostics d{};
  base::check(datamunge_optim_NonnegativeQuadratic_diagnostics(&f, x.data(), x.size(), &d));
  dstruct::DataFrame out;
  out.add_column("feasibility", std::vector<double>{d.feasibility});
  out.add_column("stationarity", std::vector<double>{d.stationarity});
  out.add_column("complementarity", std::vector<double>{d.complementarity});
  out.add_column("distance", std::vector<double>{d.distance});
  return out;
}
double proximal_mapping_norm(ProximalFunction& f, const std::vector<double>& x,
                             double step) {
  detail::FunctionBridge bridge;
  double v = 0;
  base::check(datamunge_optim_proximal_mapping_norm(bridge.proximal(f), x.data(), x.size(), step, &v));
  return v;
}
dstruct::DataFrame check_residual_jacobian(ResidualFunction& f,
                                           const std::vector<double>& x,
                                           double step) {
  ResidualBridge bridge(f);
  std::vector<double> error(x.size());
  base::check(datamunge_optim_check_residual_jacobian(bridge.table(), x.data(), x.size(), step, error.data()));
  std::vector<double> parameter;
  parameter.reserve(x.size());
  for (std::size_t k = 0; k < x.size(); ++k) parameter.push_back(k);
  dstruct::DataFrame out;
  out.add_column("parameter", parameter);
  out.add_column("max_absolute_error", error);
  return out;
}
double residual_gradient_norm(ResidualFunction& f,
                              const std::vector<double>& x) {
  ResidualBridge bridge(f);
  double v = 0;
  base::check(datamunge_optim_residual_gradient_norm(bridge.table(), x.data(), x.size(), &v));
  return v;
}
}  // namespace datamunge::optim
