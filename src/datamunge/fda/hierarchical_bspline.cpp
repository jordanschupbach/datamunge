/// @file hierarchical_bspline.cpp
/// @brief C++ wrappers of tensor B-splines, knot refinement, tensor P-spline fits and the
///        HB / THB hierarchical splines declared in fda/hierarchical_bspline.hpp, over the C API
///        in fda/hierarchical_bspline.h.

#include <datamunge/fda/hierarchical_bspline.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/hierarchical_bspline.h>

#include <array>
#include <cmath>
#include <utility>
#include <stdexcept>
#include <string>

namespace datamunge::fda {
/// @brief File-local conversions between the C++ types and the C views.
namespace {

using BasisView = datamunge_fda_BSplineBasisView;

/// @brief Borrowed C view of a basis. @param b Basis. @return View.
BasisView view_of(const BSplineBasis& b) noexcept {
    return {b.degree(), b.knots().data(), b.knots().size(), b.basis_size()};
}

/// @brief Borrowed C views of several bases. @param bases Bases. @return Views.
std::vector<BasisView> views_of(const std::vector<BSplineBasis>& bases) {
    std::vector<BasisView> out;
    out.reserve(bases.size());
    for (const auto& b : bases) out.push_back(view_of(b));
    return out;
}

/// @brief C solver options. @param o C++ options. @return C options.
datamunge_fda_SplineSolveOptions c_options(const SplineSolveOptions& o) noexcept {
    return {static_cast<datamunge_fda_SplineSolver>(o.method), o.direct_limit, o.tolerance, o.max_iterations};
}

/// @brief Borrowed C point list over a vector of points (sizes passed through for checking).
struct Points {
    std::vector<const double*> ptrs;  ///< Per-point data.
    std::vector<std::size_t>   sizes; ///< Per-point sizes.
    /// @brief Collects the pointers. @param points Points.
    explicit Points(const std::vector<std::vector<double>>& points) {
        ptrs.reserve(points.size());
        sizes.reserve(points.size());
        for (const auto& p : points) {
            ptrs.push_back(p.data());
            sizes.push_back(p.size());
        }
    }
    /// @brief The C view. @return Point list.
    datamunge_fda_PointList list() const noexcept { return {ptrs.data(), sizes.data(), ptrs.size()}; }
};

/// @brief Borrowed C grid axes.
struct Axes {
    std::vector<const double*> ptrs;  ///< Per-axis samples.
    std::vector<std::size_t>   sizes; ///< Per-axis counts.
    std::size_t                total{1}; ///< Number of grid points (when every axis is nonempty).
    /// @brief Collects the axes. @param axes Axes.
    explicit Axes(const std::vector<std::vector<double>>& axes) {
        ptrs.reserve(axes.size());
        sizes.reserve(axes.size());
        for (const auto& a : axes) {
            ptrs.push_back(a.data());
            sizes.push_back(a.size());
            total *= a.size();
        }
    }
};

/// @brief Output buffer of a grid evaluation (allocated only when the C call can succeed).
/// @param d Expected dimension. @param axes Axes. @return Buffer.
std::vector<double> grid_buffer(std::size_t d, const Axes& axes) {
    std::vector<double> out;
    if (axes.sizes.size() != d) return out;
    for (auto s : axes.sizes)
        if (s == 0) return out;
    out.reserve(axes.total);
    out.resize(axes.total);
    return out;
}

/// @brief A C view of a TensorBSpline built from its public interface.
struct TensorRef {
    std::vector<BasisView>   bases;   ///< Basis views.
    std::vector<std::size_t> strides; ///< Row-major strides.
    /// @brief Builds the view data. @param s Spline.
    explicit TensorRef(const TensorBSpline& s) : bases(views_of(s.bases())), strides(bases.size()) {
        std::size_t acc = 1;
        for (std::size_t k = bases.size(); k-- > 0;) {
            strides[k] = acc;
            acc *= bases[k].basis_size;
        }
    }
    /// @brief The view. @param s The same spline. @return View.
    datamunge_fda_TensorBSplineView view(const TensorBSpline& s) const noexcept {
        return {bases.size(), bases.data(), strides.data(), s.coefficients().data(), s.coefficients().size()};
    }
};

/// @brief Calls @p f with C basis views of @p bases (on the stack for up to 16 axes).
/// @param bases Bases. @param f Callback taking (const BasisView*). @return f's result.
template <typename F>
decltype(auto) with_views(const std::vector<BSplineBasis>& bases, F&& f) {
    if (bases.size() <= 16) {
        std::array<BasisView, 16> v;
        for (std::size_t k = 0; k < bases.size(); ++k) v[k] = view_of(bases[k]);
        return f(v.data());
    }
    const auto v = views_of(bases);
    return f(v.data());
}

/// @brief Converts a C refined spline into a TensorBSpline (releases @p c).
/// @param c C spline. @return The C++ spline.
TensorBSpline take_tensor(datamunge_fda_TensorBSpline& c) {
    struct Clear {
        datamunge_fda_TensorBSpline* p;
        ~Clear() { datamunge_fda_TensorBSpline_clear(p); }
    } guard{&c};
    std::vector<BSplineBasis> bases;
    bases.reserve(c.dims);
    for (std::size_t k = 0; k < c.dims; ++k) {
        const double* t = c.knots + c.knot_offsets[k];
        bases.emplace_back(c.degrees[k], std::vector<double>(t, t + c.knot_counts[k]));
    }
    return TensorBSpline(std::move(bases), std::vector<double>(c.coefficients, c.coefficients + c.coefficient_count));
}

/// @brief Converts a C refinement into a BSplineRefinement (releases @p r).
/// @param r C refinement. @return The C++ refinement.
BSplineRefinement take_refinement(datamunge_fda_BSplineRefinement& r) {
    struct Clear {
        datamunge_fda_BSplineRefinement* p;
        ~Clear() { datamunge_fda_BSplineRefinement_clear(p); }
    } guard{&r};
    BSplineBasis              refined(r.degree, std::vector<double>(r.knots, r.knots + r.knot_count));
    linalg::SparseCOO<double> m(r.rows, r.cols, r.nnz);
    for (std::size_t i = 0; i < r.rows; ++i)
        for (std::size_t e = r.row_ptr[i]; e < r.row_ptr[i + 1]; ++e) m.set(i, r.col_idx[e], r.values[e]);
    m.compress();
    return BSplineRefinement{std::move(refined), std::move(m)};
}

/// @brief Takes a library-allocated double array. @param p Array. @param n Count. @return Vector.
std::vector<double> take_doubles(double* p, std::size_t n) {
    base::CBuffer<double> owned(p);
    return p ? std::vector<double>(p, p + n) : std::vector<double>();
}

/// @brief A non-null pointer for possibly empty lambdas (NULL means "unpenalized" in C).
/// @param l Lambdas. @return Pointer.
const double* lambda_ptr(const std::vector<double>& l) noexcept {
    static const double none = 0.0;
    return l.empty() ? &none : l.data();
}

} // namespace

// ── BSplineRefinement / refinement ──────────────────────────────────────────

std::vector<double> BSplineRefinement::apply(const std::vector<double>& coefficients) const {
    if (coefficients.size() != matrix.cols())
        throw std::invalid_argument("BSplineRefinement::apply: coefficient count must equal the coarse basis size");
    std::vector<double> out(matrix.rows(), 0.0);
    base::check(datamunge_fda_bspline_refinement_apply(matrix.rows(), matrix.cols(), matrix.row_indices().data(),
                                                       matrix.col_indices().data(), matrix.values().data(),
                                                       matrix.values().size(), coefficients.data(),
                                                       coefficients.size(), out.data()));
    return out;
}

BSplineRefinement refine_basis(const BSplineBasis& basis, const std::vector<double>& inserted_knots) {
    const auto                      v = view_of(basis);
    datamunge_fda_BSplineRefinement r{};
    base::check(datamunge_fda_refine_basis(&v, inserted_knots.data(), inserted_knots.size(), &r));
    return take_refinement(r);
}

BSplineRefinement dyadic_refine(const BSplineBasis& basis) {
    const auto                      v = view_of(basis);
    datamunge_fda_BSplineRefinement r{};
    base::check(datamunge_fda_dyadic_refine(&v, &r));
    return take_refinement(r);
}

// ── TensorBSpline ───────────────────────────────────────────────────────────

TensorBSpline::TensorBSpline(BSplineBasis basis, std::vector<double> coefficients)
    : TensorBSpline(std::vector<BSplineBasis>{std::move(basis)}, std::move(coefficients)) {}

TensorBSpline::TensorBSpline(std::vector<BSplineBasis> bases, std::vector<double> coefficients)
    : bases_(std::move(bases)), coefficients_(std::move(coefficients)) {
    std::vector<std::size_t> sizes(bases_.size());
    for (std::size_t k = 0; k < bases_.size(); ++k) sizes[k] = bases_[k].basis_size();
    std::vector<std::size_t> strides(bases_.size());
    base::check(datamunge_fda_tensor_bspline_check(sizes.data(), sizes.size(), coefficients_.size(), strides.data()));
    strides_ = std::move(strides);
}

std::vector<int> TensorBSpline::shape() const {
    std::vector<int> out;
    for (const auto& b : bases_) out.push_back(static_cast<int>(b.basis_size()));
    return out;
}

std::vector<double> TensorBSpline::domain_min() const {
    std::vector<double> out;
    for (const auto& b : bases_) out.push_back(b.domain().first);
    return out;
}

std::vector<double> TensorBSpline::domain_max() const {
    std::vector<double> out;
    for (const auto& b : bases_) out.push_back(b.domain().second);
    return out;
}

std::size_t TensorBSpline::flat_index(const std::vector<int>& index) const {
    return with_views(bases_, [&](const BasisView* v) {
        const datamunge_fda_TensorBSplineView s{bases_.size(), v, strides_.data(), coefficients_.data(),
                                                coefficients_.size()};
        std::size_t f = 0;
        base::check(datamunge_fda_tensor_bspline_flat_index(&s, index.data(), index.size(), &f));
        return f;
    });
}

double TensorBSpline::coefficient(const std::vector<int>& index) const { return coefficients_[flat_index(index)]; }

void TensorBSpline::set_coefficient(const std::vector<int>& index, double value) {
    coefficients_[flat_index(index)] = value;
}

double TensorBSpline::evaluate(double x) const {
    return with_views(bases_, [&](const BasisView* v) {
        const datamunge_fda_TensorBSplineView s{bases_.size(), v, strides_.data(), coefficients_.data(),
                                                coefficients_.size()};
        double out = 0.0;
        base::check(datamunge_fda_tensor_bspline_evaluate_scalar(&s, x, &out));
        return out;
    });
}

double TensorBSpline::evaluate(const std::vector<double>& point) const {
    return with_views(bases_, [&](const BasisView* v) {
        const datamunge_fda_TensorBSplineView s{bases_.size(), v, strides_.data(), coefficients_.data(),
                                                coefficients_.size()};
        double out = 0.0;
        base::check(datamunge_fda_tensor_bspline_evaluate(&s, point.data(), point.size(), &out));
        return out;
    });
}

std::vector<double> TensorBSpline::evaluate_points(const std::vector<std::vector<double>>& points) const {
    std::vector<double> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back(evaluate(p));
    return out;
}

std::vector<double> TensorBSpline::evaluate_grid(const std::vector<std::vector<double>>& axes) const {
    const Axes a(axes);
    auto       out = grid_buffer(bases_.size(), a);
    with_views(bases_, [&](const BasisView* v) {
        const datamunge_fda_TensorBSplineView s{bases_.size(), v, strides_.data(), coefficients_.data(),
                                                coefficients_.size()};
        base::check(datamunge_fda_tensor_bspline_evaluate_grid(&s, a.ptrs.data(), a.sizes.data(), a.sizes.size(),
                                                               out.data()));
        return 0;
    });
    return out;
}

TensorBSpline TensorBSpline::dyadic_refine() const {
    datamunge_fda_TensorBSpline c{};
    with_views(bases_, [&](const BasisView* v) {
        const datamunge_fda_TensorBSplineView s{bases_.size(), v, strides_.data(), coefficients_.data(),
                                                coefficients_.size()};
        base::check(datamunge_fda_tensor_bspline_dyadic_refine(&s, &c));
        return 0;
    });
    return take_tensor(c);
}

// ── Penalties and fits ──────────────────────────────────────────────────────

linalg::SparseCOO<double> tensor_difference_penalty(const std::vector<int>& shape, const std::vector<double>& lambdas,
                                                    int order) {
    std::size_t n = 0, nnz = 0;
    std::size_t* rows = nullptr;
    std::size_t* cols = nullptr;
    double*      vals = nullptr;
    base::check(datamunge_fda_tensor_difference_penalty(shape.data(), shape.size(), lambdas.data(), lambdas.size(),
                                                        order, &n, &rows, &cols, &vals, &nnz));
    base::CBuffer<std::size_t> r(rows), c(cols);
    base::CBuffer<double>      v(vals);
    linalg::SparseCOO<double>  out(n, n, nnz);
    for (std::size_t i = 0; i < nnz; ++i) out.set(rows[i], cols[i], vals[i]);
    out.compress();
    return out;
}

TensorBSpline fit_tensor_bspline(std::vector<BSplineBasis> bases, const std::vector<std::vector<double>>& points,
                                 const std::vector<double>& values, const SplineSolveOptions& options) {
    const Points p(points);
    const auto   v    = views_of(bases);
    const auto   opts = c_options(options);
    double*      coef = nullptr;
    std::size_t  n    = 0;
    base::check(datamunge_fda_fit_tensor_bspline(v.data(), v.size(), p.list(), values.data(), values.size(), &opts,
                                                 &coef, &n));
    return TensorBSpline(std::move(bases), take_doubles(coef, n));
}

TensorBSpline fit_tensor_pspline(std::vector<BSplineBasis> bases, const std::vector<std::vector<double>>& points,
                                 const std::vector<double>& values, const std::vector<double>& lambdas, int order,
                                 const SplineSolveOptions& options) {
    const Points p(points);
    const auto   v    = views_of(bases);
    const auto   opts = c_options(options);
    double*      coef = nullptr;
    std::size_t  n    = 0;
    base::check(datamunge_fda_fit_tensor_pspline(v.data(), v.size(), p.list(), values.data(), values.size(),
                                                 lambdas.data(), lambdas.size(), order, &opts, &coef, &n));
    return TensorBSpline(std::move(bases), take_doubles(coef, n));
}

// ── OrthantCellTree ─────────────────────────────────────────────────────────

namespace detail {

OrthantCellTree::OrthantCellTree(std::vector<double> lo, std::vector<double> hi)
    : root_lo_(std::move(lo)), root_hi_(std::move(hi)) {
    if (root_lo_.empty() || root_lo_.size() != root_hi_.size())
        throw std::invalid_argument("hierarchical spline: domain corners must be non-empty and equal-sized");
    if (root_lo_.size() > 20) throw std::invalid_argument("hierarchical spline: at most 20 dimensions are supported");
    for (std::size_t k = 0; k < root_lo_.size(); ++k)
        if (!std::isfinite(root_lo_[k]) || !std::isfinite(root_hi_[k]) || !(root_lo_[k] < root_hi_[k]))
            throw std::invalid_argument("hierarchical spline: domain bounds must be finite with min < max");
    lo_.push_back(root_lo_);
    hi_.push_back(root_hi_);
    depth_.push_back(0);
    parent_.push_back(-1);
    children_.emplace_back();
    by_depth_.push_back({0});
}

void OrthantCellTree::check(int cell) const {
    if (cell < 0 || cell >= size()) throw std::out_of_range("hierarchical spline: invalid cell id");
}

void OrthantCellTree::check_slot(int slot) const {
    if (slot < 0 || slot >= arity()) throw std::out_of_range("hierarchical spline: child slot out of range");
}

int OrthantCellTree::child(int cell, int slot) const {
    const auto& c = children_[static_cast<std::size_t>(cell)];
    return c.empty() ? -1 : c[static_cast<std::size_t>(slot)];
}

std::pair<std::vector<double>, std::vector<double>> OrthantCellTree::child_box(int cell, int slot) const {
    const auto&         lo = lo_[static_cast<std::size_t>(cell)];
    const auto&         hi = hi_[static_cast<std::size_t>(cell)];
    std::vector<double> clo(lo.size()), chi(hi.size());
    datamunge_fda_orthant_child_box(lo.data(), hi.data(), lo.size(), slot, clo.data(), chi.data());
    return {std::move(clo), std::move(chi)};
}

int OrthantCellTree::ensure_child(int cell, int slot) {
    auto* c = &children_[static_cast<std::size_t>(cell)];
    if (c->empty()) c->assign(static_cast<std::size_t>(arity()), -1);
    if ((*c)[static_cast<std::size_t>(slot)] >= 0) return (*c)[static_cast<std::size_t>(slot)];
    auto [lo, hi]   = child_box(cell, slot);
    const int id    = size();
    const int depth = depth_[static_cast<std::size_t>(cell)] + 1;
    lo_.push_back(std::move(lo));
    hi_.push_back(std::move(hi));
    depth_.push_back(depth);
    parent_.push_back(cell);
    children_.emplace_back();
    children_[static_cast<std::size_t>(cell)][static_cast<std::size_t>(slot)] = id;
    if (static_cast<int>(by_depth_.size()) <= depth) by_depth_.resize(static_cast<std::size_t>(depth) + 1);
    by_depth_[static_cast<std::size_t>(depth)].push_back(id);
    max_depth_ = max_depth_ < depth ? depth : max_depth_;
    return id;
}

int OrthantCellTree::slot_for(int cell, const std::vector<double>& point) const {
    const auto& lo = lo_[static_cast<std::size_t>(cell)];
    return datamunge_fda_orthant_slot_for(lo.data(), hi_[static_cast<std::size_t>(cell)].data(), lo.size(),
                                          point.data());
}

bool OrthantCellTree::contains(int cell, const std::vector<double>& point) const {
    const auto& lo = lo_[static_cast<std::size_t>(cell)];
    return datamunge_fda_orthant_contains(lo.data(), hi_[static_cast<std::size_t>(cell)].data(), lo.size(),
                                          point.data()) != 0;
}

int OrthantCellTree::locate(const std::vector<double>& point) const {
    if (point.size() != dimensions())
        throw std::invalid_argument("hierarchical spline: point dimension mismatch");
    if (!contains(0, point)) return -1;
    int cell = 0;
    while (true) {
        const int c = child(cell, slot_for(cell, point));
        if (c < 0) return cell;
        cell = c;
    }
}

const std::vector<int>& OrthantCellTree::cells_at_depth(int depth) const {
    static const std::vector<int> empty;
    if (depth < 0 || depth >= static_cast<int>(by_depth_.size())) return empty;
    return by_depth_[static_cast<std::size_t>(depth)];
}

bool OrthantCellTree::overlaps(const std::vector<double>& lo, const std::vector<double>& hi,
                               const std::vector<double>& blo, const std::vector<double>& bhi) {
    return datamunge_fda_orthant_overlaps(lo.data(), hi.data(), blo.data(), bhi.data(), lo.size()) != 0;
}

bool OrthantCellTree::covered_to_depth(int target_depth, const std::vector<double>& blo,
                                       const std::vector<double>& bhi) const {
    if (target_depth > max_depth_) return !overlaps(root_lo_, root_hi_, blo, bhi);
    return covered_impl(0, target_depth, blo, bhi);
}

bool OrthantCellTree::covered_impl(int cell, int target_depth, const std::vector<double>& blo,
                                   const std::vector<double>& bhi) const {
    if (!overlaps(lo(cell), hi(cell), blo, bhi)) return true;
    if (depth(cell) >= target_depth) return true;
    for (int slot = 0; slot < arity(); ++slot) {
        auto [clo, chi] = child_box(cell, slot);
        if (!overlaps(clo, chi, blo, bhi)) continue;
        const int c = child(cell, slot);
        if (c < 0 || !covered_impl(c, target_depth, blo, bhi)) return false;
    }
    return true;
}

} // namespace detail

// ── HierarchicalBSpline ─────────────────────────────────────────────────────

HierarchicalBSpline::State::State(const State& other) {
    if (other.p) base::check(datamunge_fda_HierarchicalBSpline_clone(other.p, &p));
}

HierarchicalBSpline::State& HierarchicalBSpline::State::operator=(const State& other) {
    if (this != &other) {
        State copy(other);
        std::swap(p, copy.p);
    }
    return *this;
}

HierarchicalBSpline::State& HierarchicalBSpline::State::operator=(State&& other) noexcept {
    if (this != &other) {
        datamunge_fda_HierarchicalBSpline_free(p);
        p = std::exchange(other.p, nullptr);
    }
    return *this;
}

HierarchicalBSpline::State::~State() { datamunge_fda_HierarchicalBSpline_free(p); }

HierarchicalBSpline::HierarchicalBSpline(std::vector<double> domain_min, std::vector<double> domain_max) {
    datamunge_fda_HierarchicalBSpline* h = nullptr;
    base::check(datamunge_fda_HierarchicalBSpline_create(domain_min.data(), domain_min.size(), domain_max.data(),
                                                         domain_max.size(), &h));
    state_ = State(h);
    patches_.resize(1);
}

int HierarchicalBSpline::parent(int cell) const {
    int out = -1;
    base::check(datamunge_fda_HierarchicalBSpline_parent(state_.p, cell, &out));
    return out;
}

int HierarchicalBSpline::child(int cell, int slot) const {
    int out = -1;
    base::check(datamunge_fda_HierarchicalBSpline_child(state_.p, cell, slot, &out));
    return out;
}

int HierarchicalBSpline::depth(int cell) const {
    int out = 0;
    base::check(datamunge_fda_HierarchicalBSpline_depth(state_.p, cell, &out));
    return out;
}

std::vector<double> HierarchicalBSpline::cell_min(int cell) const {
    std::vector<double> out(dimensions());
    base::check(datamunge_fda_HierarchicalBSpline_cell_box(state_.p, cell, out.data(), nullptr));
    return out;
}

std::vector<double> HierarchicalBSpline::cell_max(int cell) const {
    std::vector<double> out(dimensions());
    base::check(datamunge_fda_HierarchicalBSpline_cell_box(state_.p, cell, nullptr, out.data()));
    return out;
}

int HierarchicalBSpline::locate(const std::vector<double>& point) const {
    int out = -1;
    base::check(datamunge_fda_HierarchicalBSpline_locate(state_.p, point.data(), point.size(), &out));
    return out;
}

bool HierarchicalBSpline::has_spline(int cell) const {
    int out = 0;
    base::check(datamunge_fda_HierarchicalBSpline_has_spline(state_.p, cell, &out));
    return out != 0;
}

const TensorBSpline& HierarchicalBSpline::spline(int cell) const {
    datamunge_fda_TensorBSplineView v{};
    base::check(datamunge_fda_HierarchicalBSpline_spline(state_.p, cell, &v));
    return *patches_[static_cast<std::size_t>(cell)];
}

void HierarchicalBSpline::set_spline(int cell, TensorBSpline spline) {
    const TensorRef ref(spline);
    const auto      v = ref.view(spline);
    base::check(datamunge_fda_HierarchicalBSpline_set_spline(state_.p, cell, &v));
    patches_[static_cast<std::size_t>(cell)] = std::move(spline);
}

void HierarchicalBSpline::clear_spline(int cell) {
    base::check(datamunge_fda_HierarchicalBSpline_clear_spline(state_.p, cell));
    patches_[static_cast<std::size_t>(cell)].reset();
}

std::vector<int> HierarchicalBSpline::subdivide(int cell) {
    const std::size_t arity = std::size_t{1} << dimensions();
    std::vector<int>  out(arity, -1);
    patches_.reserve(static_cast<std::size_t>(cell_count()) + arity);
    const auto st = datamunge_fda_HierarchicalBSpline_subdivide(state_.p, cell, out.data());
    patches_.resize(static_cast<std::size_t>(cell_count()));
    base::check(st);
    return out;
}

int HierarchicalBSpline::refine(int cell, int slot) {
    patches_.reserve(static_cast<std::size_t>(cell_count()) + 1);
    int        c  = -1;
    const auto st = datamunge_fda_HierarchicalBSpline_refine(state_.p, cell, slot, nullptr, &c);
    patches_.resize(static_cast<std::size_t>(cell_count()));
    base::check(st);
    return c;
}

int HierarchicalBSpline::refine(int cell, int slot, TensorBSpline spline) {
    const TensorRef ref(spline);
    const auto      v = ref.view(spline);
    patches_.reserve(static_cast<std::size_t>(cell_count()) + 1);
    int        c  = -1;
    const auto st = datamunge_fda_HierarchicalBSpline_refine(state_.p, cell, slot, &v, &c);
    patches_.resize(static_cast<std::size_t>(cell_count()));
    base::check(st);
    patches_[static_cast<std::size_t>(c)] = std::move(spline);
    return c;
}

void HierarchicalBSpline::refine_region(const std::vector<double>& region_min, const std::vector<double>& region_max,
                                        int depth) {
    const auto st = datamunge_fda_HierarchicalBSpline_refine_region(
        state_.p, region_min.data(), region_min.size(), region_max.data(), region_max.size(), depth, nullptr, nullptr);
    patches_.resize(static_cast<std::size_t>(cell_count()));
    base::check(st);
}

namespace {

/// @brief State of the refine_region() factory trampoline.
struct FactoryContext {
    const HierarchicalBSpline::SplineFactory*   factory; ///< User factory.
    std::vector<std::pair<int, TensorBSpline>> produced; ///< (cell, patch) in call order.
    std::vector<BasisView>                     bases;    ///< View storage of the latest patch.
    std::vector<std::size_t>                   strides;  ///< View storage of the latest patch.
};

/// @brief C patch factory calling the C++ factory.
datamunge_status factory_trampoline(void* user, int cell, const double* lo, const double* hi, std::size_t dims,
                                    datamunge_fda_TensorBSplineView* patch, int* has_patch) {
    auto& ctx = *static_cast<FactoryContext*>(user);
    return base::guard([&] {
        *has_patch = 0;
        auto out   = (*ctx.factory)(std::vector<double>(lo, lo + dims), std::vector<double>(hi, hi + dims));
        if (!out) return;
        ctx.produced.emplace_back(cell, std::move(*out));
        const TensorBSpline& s = ctx.produced.back().second;
        const TensorRef      ref(s);
        ctx.bases   = ref.bases;
        ctx.strides = ref.strides;
        *patch      = {ctx.bases.size(), ctx.bases.data(), ctx.strides.data(), s.coefficients().data(),
                       s.coefficients().size()};
        *has_patch  = 1;
    });
}

} // namespace

void HierarchicalBSpline::refine_region(const std::vector<double>& region_min, const std::vector<double>& region_max,
                                        int depth, const SplineFactory& factory) {
    FactoryContext ctx{&factory, {}, {}, {}};
    const auto     st = datamunge_fda_HierarchicalBSpline_refine_region(
        state_.p, region_min.data(), region_min.size(), region_max.data(), region_max.size(), depth,
        factory ? &factory_trampoline : nullptr, &ctx);
    patches_.resize(static_cast<std::size_t>(cell_count()));
    // Patches the C side accepted (every produced patch of matching dimension) are mirrored.
    for (auto& [cell, patch] : ctx.produced)
        if (patch.dimensions() == dimensions()) patches_[static_cast<std::size_t>(cell)] = std::move(patch);
    base::check(st);
}

double HierarchicalBSpline::evaluate(const std::vector<double>& point) const {
    double out = 0.0;
    base::check(datamunge_fda_HierarchicalBSpline_evaluate(state_.p, point.data(), point.size(), &out));
    return out;
}

std::vector<double> HierarchicalBSpline::evaluate_points(const std::vector<std::vector<double>>& points) const {
    std::vector<double> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back(evaluate(p));
    return out;
}

std::vector<double> HierarchicalBSpline::evaluate_grid(const std::vector<std::vector<double>>& axes) const {
    const Axes a(axes);
    auto       out = grid_buffer(dimensions(), a);
    base::check(datamunge_fda_HierarchicalBSpline_evaluate_grid(state_.p, a.ptrs.data(), a.sizes.data(),
                                                                a.sizes.size(), out.data()));
    return out;
}

namespace {

/// @brief Shared fit_cell() / fit_cell_penalized() wrapper.
/// @param h C object. @param patches Mirror. @param cell Cell. @param bases Bases (moved into the patch).
/// @param points Points. @param values Values. @param lambdas Lambdas or null. @param order Order.
/// @param options Options.
void fit_cell_impl(datamunge_fda_HierarchicalBSpline* h, std::vector<std::optional<TensorBSpline>>& patches, int cell,
                   std::vector<BSplineBasis> bases, const std::vector<std::vector<double>>& points,
                   const std::vector<double>& values, const std::vector<double>* lambdas, int order,
                   const SplineSolveOptions& options) {
    const Points p(points);
    const auto   v    = views_of(bases);
    const auto   opts = c_options(options);
    base::check(datamunge_fda_HierarchicalBSpline_fit_cell(h, cell, v.data(), v.size(), p.list(), values.data(),
                                                           values.size(), lambdas ? lambda_ptr(*lambdas) : nullptr,
                                                           lambdas ? lambdas->size() : 0, order, &opts));
    try {
        datamunge_fda_TensorBSplineView fitted{};
        base::check(datamunge_fda_HierarchicalBSpline_spline(h, cell, &fitted));
        patches[static_cast<std::size_t>(cell)] =
            TensorBSpline(std::move(bases), std::vector<double>(fitted.coefficients,
                                                                fitted.coefficients + fitted.coefficient_count));
    } catch (...) {
        datamunge_fda_HierarchicalBSpline_clear_spline(h, cell); // the cell had no patch before
        throw;
    }
}

} // namespace

void HierarchicalBSpline::fit_cell(int cell, std::vector<BSplineBasis> bases,
                                   const std::vector<std::vector<double>>& points, const std::vector<double>& values,
                                   const SplineSolveOptions& options) {
    fit_cell_impl(state_.p, patches_, cell, std::move(bases), points, values, nullptr, 0, options);
}

void HierarchicalBSpline::fit_cell_penalized(int cell, std::vector<BSplineBasis> bases,
                                             const std::vector<std::vector<double>>& points,
                                             const std::vector<double>& values, const std::vector<double>& lambdas,
                                             int order, const SplineSolveOptions& options) {
    fit_cell_impl(state_.p, patches_, cell, std::move(bases), points, values, &lambdas, order, options);
}

// ── TruncatedHierarchicalBSpline ────────────────────────────────────────────

TruncatedHierarchicalBSpline::State::State(const State& other) {
    if (other.p) base::check(datamunge_fda_TruncatedHierarchicalBSpline_clone(other.p, &p));
}

TruncatedHierarchicalBSpline::State& TruncatedHierarchicalBSpline::State::operator=(const State& other) {
    if (this != &other) {
        State copy(other);
        std::swap(p, copy.p);
    }
    return *this;
}

TruncatedHierarchicalBSpline::State& TruncatedHierarchicalBSpline::State::operator=(State&& other) noexcept {
    if (this != &other) {
        datamunge_fda_TruncatedHierarchicalBSpline_free(p);
        p = std::exchange(other.p, nullptr);
    }
    return *this;
}

TruncatedHierarchicalBSpline::State::~State() { datamunge_fda_TruncatedHierarchicalBSpline_free(p); }

TruncatedHierarchicalBSpline::TruncatedHierarchicalBSpline(TensorBSpline base) {
    const TensorRef ref(base);
    const auto      v = ref.view(base);
    datamunge_fda_TruncatedHierarchicalBSpline* s = nullptr;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_create(&v, &s));
    state_ = State(s);
    levels_.push_back(std::move(base));
}

std::vector<double*> TruncatedHierarchicalBSpline::nets() {
    std::vector<double*> out;
    out.reserve(levels_.size());
    for (auto& l : levels_) out.push_back(l.coefficients_.data());
    return out;
}

std::vector<const double*> TruncatedHierarchicalBSpline::nets() const {
    std::vector<const double*> out;
    out.reserve(levels_.size());
    for (const auto& l : levels_) out.push_back(l.coefficients_.data());
    return out;
}

void TruncatedHierarchicalBSpline::sync_levels() {
    const int n = datamunge_fda_TruncatedHierarchicalBSpline_level_count(state_.p);
    while (level_count() < n) {
        const int                       l = level_count();
        datamunge_fda_TensorBSplineView v{};
        base::check(datamunge_fda_TruncatedHierarchicalBSpline_level_view(state_.p, l, nullptr, &v));
        std::vector<BSplineBasis> bases;
        bases.reserve(v.dims);
        for (std::size_t k = 0; k < v.dims; ++k)
            bases.emplace_back(v.bases[k].degree,
                               std::vector<double>(v.bases[k].knots, v.bases[k].knots + v.bases[k].knot_count));
        std::vector<double> net(v.coefficient_count);
        base::check(datamunge_fda_TruncatedHierarchicalBSpline_refine_net(
            state_.p, l - 1, levels_[static_cast<std::size_t>(l) - 1].coefficients_.data(), net.data()));
        levels_.emplace_back(std::move(bases), std::move(net));
    }
}

const TensorBSpline& TruncatedHierarchicalBSpline::level(int level) const {
    datamunge_fda_TensorBSplineView v{};
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_level_view(state_.p, level, nullptr, &v));
    return levels_[static_cast<std::size_t>(level)];
}

int TruncatedHierarchicalBSpline::parent(int cell) const {
    int out = -1;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_parent(state_.p, cell, &out));
    return out;
}

int TruncatedHierarchicalBSpline::child(int cell, int slot) const {
    int out = -1;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_child(state_.p, cell, slot, &out));
    return out;
}

int TruncatedHierarchicalBSpline::depth(int cell) const {
    int out = 0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_depth(state_.p, cell, &out));
    return out;
}

std::vector<double> TruncatedHierarchicalBSpline::cell_min(int cell) const {
    std::vector<double> out(dimensions());
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_cell_box(state_.p, cell, out.data(), nullptr));
    return out;
}

std::vector<double> TruncatedHierarchicalBSpline::cell_max(int cell) const {
    std::vector<double> out(dimensions());
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_cell_box(state_.p, cell, nullptr, out.data()));
    return out;
}

int TruncatedHierarchicalBSpline::locate(const std::vector<double>& point) const {
    int out = -1;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_locate(state_.p, point.data(), point.size(), &out));
    return out;
}

int TruncatedHierarchicalBSpline::refine(int cell, int slot) {
    int c = -1;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_refine(state_.p, cell, slot, &c));
    sync_levels();
    return c;
}

std::vector<int> TruncatedHierarchicalBSpline::subdivide(int cell) {
    std::vector<int> out(std::size_t{1} << dimensions(), -1);
    const auto       st = datamunge_fda_TruncatedHierarchicalBSpline_subdivide(state_.p, cell, out.data());
    sync_levels();
    base::check(st);
    return out;
}

void TruncatedHierarchicalBSpline::refine_region(const std::vector<double>& region_min,
                                                 const std::vector<double>& region_max, int depth) {
    const auto st = datamunge_fda_TruncatedHierarchicalBSpline_refine_region(
        state_.p, region_min.data(), region_min.size(), region_max.data(), region_max.size(), depth);
    sync_levels();
    base::check(st);
}

std::vector<double> TruncatedHierarchicalBSpline::support_min(int level, const std::vector<int>& index) const {
    std::vector<double> out(dimensions());
    base::check(
        datamunge_fda_TruncatedHierarchicalBSpline_support(state_.p, level, index.data(), index.size(), out.data(), nullptr));
    return out;
}

std::vector<double> TruncatedHierarchicalBSpline::support_max(int level, const std::vector<int>& index) const {
    std::vector<double> out(dimensions());
    base::check(
        datamunge_fda_TruncatedHierarchicalBSpline_support(state_.p, level, index.data(), index.size(), nullptr, out.data()));
    return out;
}

bool TruncatedHierarchicalBSpline::is_active(int level, const std::vector<int>& index) const {
    int out = 0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_is_active(state_.p, level, index.data(), index.size(), &out));
    return out != 0;
}

std::vector<std::vector<int>> TruncatedHierarchicalBSpline::active_indices(int level) const {
    std::size_t* flats = nullptr;
    std::size_t  n     = 0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_active_flats(state_.p, level, &flats, &n));
    base::CBuffer<std::size_t>    owned(flats);
    std::vector<std::vector<int>> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<int> idx(dimensions());
        datamunge_fda_TruncatedHierarchicalBSpline_unflat(state_.p, level, flats[i], idx.data());
        out.push_back(std::move(idx));
    }
    return out;
}

std::size_t TruncatedHierarchicalBSpline::basis_size() const {
    std::size_t n = 0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_basis_size(state_.p, &n));
    return n;
}

double TruncatedHierarchicalBSpline::coefficient(int level, const std::vector<int>& index) const {
    std::size_t f = 0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_flat_index(state_.p, level, index.data(), index.size(), &f));
    return levels_[static_cast<std::size_t>(level)].coefficients_[f];
}

void TruncatedHierarchicalBSpline::set_coefficient(int level, const std::vector<int>& index, double value) {
    auto n = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(state_.p, n.data(), n.size(), level,
                                                                           index.data(), index.size(), value));
}

double TruncatedHierarchicalBSpline::truncated_basis(int level, const std::vector<int>& index,
                                                     const std::vector<double>& point) const {
    double out = 0.0;
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_truncated_basis(state_.p, level, index.data(), index.size(),
                                                                           point.data(), point.size(), &out));
    return out;
}

void TruncatedHierarchicalBSpline::fit_level(int level, const std::vector<std::vector<double>>& points,
                                             const std::vector<double>& values, const SplineSolveOptions& options) {
    const Points p(points);
    const auto   opts = c_options(options);
    auto         n    = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_fit_level(state_.p, n.data(), n.size(), level, p.list(),
                                                                     values.data(), values.size(), nullptr, 0, 0,
                                                                     &opts));
}

void TruncatedHierarchicalBSpline::fit_level_penalized(int level, const std::vector<std::vector<double>>& points,
                                                       const std::vector<double>& values,
                                                       const std::vector<double>& lambdas, int order,
                                                       const SplineSolveOptions& options) {
    const Points p(points);
    const auto   opts = c_options(options);
    auto         n    = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_fit_level(state_.p, n.data(), n.size(), level, p.list(),
                                                                     values.data(), values.size(), lambda_ptr(lambdas),
                                                                     lambdas.size(), order, &opts));
}

void TruncatedHierarchicalBSpline::fit(const std::vector<std::vector<double>>& points,
                                       const std::vector<double>& values, const SplineSolveOptions& options) {
    const Points p(points);
    const auto   opts = c_options(options);
    auto         n    = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_fit(state_.p, n.data(), n.size(), p.list(), values.data(),
                                                               values.size(), nullptr, 0, 0, &opts));
}

void TruncatedHierarchicalBSpline::fit_penalized(const std::vector<std::vector<double>>& points,
                                                 const std::vector<double>& values,
                                                 const std::vector<double>& lambdas, int order,
                                                 const SplineSolveOptions& options) {
    const Points p(points);
    const auto   opts = c_options(options);
    auto         n    = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_fit(state_.p, n.data(), n.size(), p.list(), values.data(),
                                                               values.size(), lambda_ptr(lambdas), lambdas.size(),
                                                               order, &opts));
}

double TruncatedHierarchicalBSpline::evaluate(const std::vector<double>& point) const {
    double out = 0.0;
    if (levels_.size() <= 32) {
        std::array<const double*, 32> n;
        for (std::size_t l = 0; l < levels_.size(); ++l) n[l] = levels_[l].coefficients_.data();
        base::check(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(state_.p, n.data(), levels_.size(),
                                                                        point.data(), point.size(), &out));
        return out;
    }
    const auto n = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_evaluate(state_.p, n.data(), n.size(), point.data(),
                                                                    point.size(), &out));
    return out;
}

std::vector<double> TruncatedHierarchicalBSpline::evaluate_points(const std::vector<std::vector<double>>& points) const {
    std::vector<double> out;
    out.reserve(points.size());
    for (const auto& p : points) out.push_back(evaluate(p));
    return out;
}

std::vector<double> TruncatedHierarchicalBSpline::evaluate_grid(const std::vector<std::vector<double>>& axes) const {
    const Axes a(axes);
    auto       out = grid_buffer(dimensions(), a);
    const auto n   = nets();
    base::check(datamunge_fda_TruncatedHierarchicalBSpline_evaluate_grid(
        state_.p, n.data(), n.size(), a.ptrs.data(), a.sizes.data(), a.sizes.size(), out.data()));
    return out;
}

} // namespace datamunge::fda
