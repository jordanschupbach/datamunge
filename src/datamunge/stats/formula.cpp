#include <datamunge/stats/formula.hpp>
#include "glm_impl.hpp"

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/bspline.h>
#include <datamunge/stats/formula.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

namespace datamunge::stats {

namespace {

using dstruct::DataFrame;

std::string str(datamunge_text t) { return t.size ? std::string(t.data, t.size) : std::string(); }

/// @brief C views (datamunge_stats_FormulaFrame) of a DataFrame's columns.
class FrameView {
 public:
    /// @brief Every column, in frame order; string cells only where @p cells_needed(name).
    template <class Pred>
    FrameView(const DataFrame& data, Pred cells_needed) : owned_names_(data.columns()) {
        reserve(owned_names_.size());
        for (const auto& name : owned_names_) add(data, name, cells_needed(name));
        finish(data.nrows());
    }

    /// @brief The named columns that exist (absent ones fail lazily in C, like the C++ accessors).
    FrameView(const DataFrame& data, const std::vector<const std::string*>& names) {
        reserve(names.size());
        for (const auto* name : names)
            if (data.has_column(*name)) add(data, *name, true);
        finish(data.nrows());
    }

    FrameView(const FrameView&) = delete;
    FrameView& operator=(const FrameView&) = delete;

    [[nodiscard]] const datamunge_stats_FormulaFrame* get() const { return &frame_; }

 private:
    std::vector<std::string>                 owned_names_;
    std::vector<datamunge_text>              name_texts_;
    std::vector<datamunge_dstruct_ColumnView> views_;
    std::vector<std::vector<datamunge_text>> texts_; // string cells (buffers stay put when moved)
    datamunge_stats_FormulaFrame             frame_{};

    void reserve(std::size_t n) {
        name_texts_.reserve(n);
        views_.reserve(n);
    }

    void add(const DataFrame& data, const std::string& name, bool cells) {
        datamunge_dstruct_ColumnView view{};
        if (data.column_type(name) == DataFrame::ColumnType::Numeric) {
            const auto& column = data.get_column<double>(name);
            view.size          = column.size();
            view.numbers       = column.values().data();
            view.valid         = column.validity().data();
        } else {
            const auto& column = data.get_column<std::string>(name);
            view.is_string     = 1;
            view.size          = column.size();
            view.valid         = column.validity().data();
            if (cells) {
                std::vector<datamunge_text> texts;
                texts.reserve(column.size());
                for (const auto& s : column.values()) texts.push_back(base::text(s));
                view.strings = texts.data();
                texts_.push_back(std::move(texts));
            }
        }
        name_texts_.push_back(base::text(name));
        views_.push_back(view);
    }

    void finish(std::size_t nrows) {
        frame_.nrows     = nrows;
        frame_.ncols     = views_.size();
        frame_.names     = name_texts_.data();
        frame_.columns   = views_.data();
        frame_.first_row = 0;
    }
};

/// @brief C views of C++ design columns (borrowing their strings, B-spline knots and trees).
class ToC {
 public:
    datamunge_stats_ResolvedColumn column(const ResolvedColumn& c) {
        datamunge_stats_ResolvedColumn out{};
        out.kind               = static_cast<datamunge_stats_ResolvedColumnKind>(c.kind);
        out.name               = base::text(c.name);
        out.source_column      = base::text(c.source_column);
        out.level              = base::text(c.level);
        out.has_negative_level = c.negative_level.has_value() ? 1 : 0;
        if (c.negative_level) out.negative_level = base::text(*c.negative_level);
        out.function_name = base::text(c.function_name);
        out.poly_degree   = c.poly_degree;
        switch (c.kind) {
            case ResolvedColumnKind::Numeric:
            case ResolvedColumnKind::CategoricalDummy:
            case ResolvedColumnKind::Function: note(c.source_column); break;
            default: break;
        }
        if (c.kind == ResolvedColumnKind::BSpline) {
            std::vector<datamunge_text> columns;
            columns.reserve(c.bspline_columns.size());
            for (const auto& name : c.bspline_columns) {
                columns.push_back(base::text(name));
                note(name);
            }
            out.bspline_columns      = columns.data();
            out.bspline_column_count = columns.size();
            bspline_columns_.push_back(std::move(columns));
            out.bspline              = spline(c.bspline.get());
        }
        out.bspline_component = c.bspline_component;
        if (c.kind == ResolvedColumnKind::Interaction) {
            std::vector<datamunge_stats_ResolvedColumn> parts;
            parts.reserve(c.interaction_parts.size());
            for (const auto& part : c.interaction_parts) parts.push_back(column(part));
            out.interaction_parts      = parts.data();
            out.interaction_part_count = parts.size();
            parts_.push_back(std::move(parts));
        }
        if (c.kind == ResolvedColumnKind::Expression) out.expression = expression(c.expression.get());
        return out;
    }

    const datamunge_stats_ExprNode* expression(const ExprNode* node) {
        if (!node) return nullptr;
        if (const auto it = exprs_.find(node); it != exprs_.end()) return it->second;
        datamunge_stats_ExprNode out{};
        out.op      = static_cast<datamunge_stats_ExprOp>(node->op);
        out.literal = node->literal;
        out.column  = base::text(node->column);
        if (node->op == ExprOp::Column) note(node->column);
        out.left         = expression(node->left.get());
        out.right        = expression(node->right.get());
        const auto* ptr = nodes_.emplace_back(std::make_unique<datamunge_stats_ExprNode>(out)).get();
        exprs_[node]    = ptr;
        return ptr;
    }

    /// @brief Records a frame column the design reads (the referenced string must outlive this).
    void note(const std::string& name) {
        for (const auto* known : names_)
            if (*known == name) return;
        names_.push_back(&name);
    }

    [[nodiscard]] const std::vector<const std::string*>& names() const { return names_; }

 private:
    struct Spline {
        std::vector<datamunge_fda_BSplineBasisView> bases;
        std::vector<std::size_t>                    strides;
        datamunge_stats_FormulaBSpline              view{};
    };

    // Element buffers (and unique_ptr targets) stay put when the outer vectors grow.
    std::vector<std::vector<datamunge_stats_ResolvedColumn>>               parts_;
    std::vector<std::vector<datamunge_text>>                               bspline_columns_;
    std::vector<std::unique_ptr<datamunge_stats_ExprNode>>                 nodes_;
    std::vector<std::unique_ptr<Spline>>                                   splines_;
    std::unordered_map<const ExprNode*, const datamunge_stats_ExprNode*>   exprs_;
    std::unordered_map<const fda::BSpline*, const datamunge_stats_FormulaBSpline*> splines_by_ptr_;
    std::vector<const std::string*>                                        names_;

    const datamunge_stats_FormulaBSpline* spline(const fda::BSpline* b) {
        if (!b) return nullptr;
        if (const auto it = splines_by_ptr_.find(b); it != splines_by_ptr_.end()) return it->second;
        auto& s = *splines_.emplace_back(std::make_unique<Spline>());
        std::vector<std::size_t> sizes;
        for (const auto& basis : b->bases()) {
            s.bases.push_back({basis.degree(), basis.knots().data(), basis.knots().size(), basis.basis_size()});
            sizes.push_back(basis.basis_size());
        }
        s.strides.resize(sizes.size());
        std::size_t total = 0;
        base::check(datamunge_fda_bspline_strides(sizes.data(), sizes.size(), s.strides.data(), &total));
        s.view = {s.bases.size(), s.bases.data(), s.strides.data(), total};
        splines_by_ptr_[b] = &s.view;
        return &s.view;
    }
};

/// @brief C++ design columns from a library-built C design (shared B-splines and trees stay shared).
class FromC {
 public:
    ResolvedColumn column(const datamunge_stats_ResolvedColumn& c) {
        ResolvedColumn out;
        out.kind          = static_cast<ResolvedColumnKind>(c.kind);
        out.name          = str(c.name);
        out.source_column = str(c.source_column);
        out.level         = str(c.level);
        out.function_name = str(c.function_name);
        out.poly_degree   = c.poly_degree;
        out.bspline_columns.reserve(c.bspline_column_count);
        for (std::size_t i = 0; i < c.bspline_column_count; ++i) out.bspline_columns.push_back(str(c.bspline_columns[i]));
        out.bspline           = spline(c.bspline);
        out.bspline_component = c.bspline_component;
        out.interaction_parts.reserve(c.interaction_part_count);
        for (std::size_t i = 0; i < c.interaction_part_count; ++i) out.interaction_parts.push_back(column(c.interaction_parts[i]));
        out.expression = expression(c.expression);
        if (c.has_negative_level) out.negative_level = str(c.negative_level);
        return out;
    }

 private:
    std::unordered_map<const datamunge_stats_FormulaBSpline*, std::shared_ptr<fda::BSpline>> splines_;
    std::unordered_map<const datamunge_stats_ExprNode*, std::shared_ptr<ExprNode>>           exprs_;

    std::shared_ptr<fda::BSpline> spline(const datamunge_stats_FormulaBSpline* b) {
        if (!b) return nullptr;
        if (const auto it = splines_.find(b); it != splines_.end()) return it->second;
        std::vector<fda::BSplineBasis> bases;
        bases.reserve(b->dims);
        for (std::size_t d = 0; d < b->dims; ++d) {
            const auto& v = b->bases[d];
            bases.emplace_back(v.degree, std::vector<double>(v.knots, v.knots + v.knot_count));
        }
        auto out = std::make_shared<fda::BSpline>(std::move(bases));
        splines_.emplace(b, out);
        return out;
    }

    std::shared_ptr<ExprNode> expression(const datamunge_stats_ExprNode* node) {
        if (!node) return nullptr;
        if (const auto it = exprs_.find(node); it != exprs_.end()) return it->second;
        auto out     = std::make_shared<ExprNode>();
        out->op      = static_cast<ExprOp>(node->op);
        out->literal = node->literal;
        out->column  = str(node->column);
        out->left    = expression(node->left);
        out->right   = expression(node->right);
        exprs_.emplace(node, out);
        return out;
    }
};

/// @brief Owns a library-built C design.
struct DesignOwner {
    datamunge_stats_DesignInfo info{};
    DesignOwner() = default;
    DesignOwner(const DesignOwner&) = delete;
    DesignOwner& operator=(const DesignOwner&) = delete;
    ~DesignOwner() { datamunge_stats_DesignInfo_free(&info); }
};

/// @brief Owns a parsed C formula.
struct FormulaOwner {
    datamunge_stats_Formula formula{};
    FormulaOwner() = default;
    FormulaOwner(const FormulaOwner&) = delete;
    FormulaOwner& operator=(const FormulaOwner&) = delete;
    ~FormulaOwner() { datamunge_stats_Formula_free(&formula); }
};

/// @brief Owns the arrays of a C model-matrix build.
struct MatrixOwner {
    double*      x    = nullptr;
    double*      y    = nullptr;
    std::size_t* rows = nullptr;
    std::size_t  n    = 0;
    MatrixOwner() = default;
    MatrixOwner(const MatrixOwner&) = delete;
    MatrixOwner& operator=(const MatrixOwner&) = delete;
    ~MatrixOwner() {
        datamunge_free(x);
        datamunge_free(y);
        datamunge_free(rows);
    }
};

/// @brief C view of a design's columns (and the frame columns they read).
struct DesignView {
    ToC                                         to_c;
    std::vector<datamunge_stats_ResolvedColumn> columns;
    datamunge_stats_DesignInfo                  info{};

    explicit DesignView(const DesignInfo& design) {
        columns.reserve(design.columns.size());
        for (const auto& col : design.columns) columns.push_back(to_c.column(col));
        to_c.note(design.response_name);
        info.response_name = base::text(design.response_name);
        info.has_intercept = design.has_intercept ? 1 : 0;
        info.columns       = columns.data();
        info.column_count  = columns.size();
    }
};

} // namespace

// ---- Per-row evaluation ----
//
// build_matrix converts the design once and lets the C evaluator read every cell. Per-row
// calls cannot amortise that conversion (it costs more than the evaluation), so they read
// cells with the DataFrame's own accessors -- the cell errors are the DataFrame's exceptions,
// raised where the C evaluator raises them -- and hand each step to the C kernels it uses:
// datamunge_stats_formula_dummy_code, _apply_function, _bspline_value and
// datamunge_stats_expr_apply. Interactions and expression trees are walked here in the C
// evaluator's order (POWER operands right first).

namespace {

/// @brief Throws the C evaluator's error for a caller-built expression node missing an operand.
[[noreturn]] void throw_missing_operand() {
    const datamunge_stats_ExprNode     lone{DATAMUNGE_STATS_EXPR_ADD, 0.0, {nullptr, 0}, nullptr, nullptr};
    const datamunge_stats_FormulaFrame empty{};
    double                             unused = 0.0;
    base::check(datamunge_stats_expr_evaluate(&lone, &empty, 0, &unused));
    throw std::logic_error("ResolvedColumn::evaluate: missing expression operand");
}

double expr_value(const ExprNode& node, const DataFrame& data, std::size_t row) {
    switch (node.op) {
        case ExprOp::Literal: return node.literal;
        case ExprOp::Column: {
            const auto value = data.optional_double_at(node.column, row);
            return value ? *value : std::numeric_limits<double>::quiet_NaN();
        }
        case ExprOp::Negate:
            if (!node.left) throw_missing_operand();
            return datamunge_stats_expr_apply(DATAMUNGE_STATS_EXPR_NEGATE, expr_value(*node.left, data, row), 0.0);
        case ExprOp::Add:
        case ExprOp::Subtract:
        case ExprOp::Multiply:
        case ExprOp::Divide:
        case ExprOp::Power: break;
        default: return 0.0;
    }
    if (!node.left || !node.right) throw_missing_operand();
    double l = 0.0;
    double r = 0.0;
    if (node.op == ExprOp::Power) {
        r = expr_value(*node.right, data, row);
        l = expr_value(*node.left, data, row);
    } else {
        l = expr_value(*node.left, data, row);
        r = expr_value(*node.right, data, row);
    }
    return datamunge_stats_expr_apply(static_cast<datamunge_stats_ExprOp>(node.op), l, r);
}

/// @brief One B-spline design column at a point with no null coordinate.
double bspline_value(const fda::BSpline* spline, const double* point, std::size_t dims, std::size_t component) {
    double out = 0.0;
    if (!spline) {
        base::check(datamunge_stats_formula_bspline_value(nullptr, point, dims, component, &out));
        return out;
    }
    constexpr std::size_t kSmall = 8;
    const auto&           bases  = spline->bases();
    const std::size_t     n      = bases.size();
    datamunge_fda_BSplineBasisView              small_views[kSmall];
    std::size_t                                 small_sizes[kSmall];
    std::size_t                                 small_strides[kSmall];
    std::vector<datamunge_fda_BSplineBasisView> big_views;
    std::vector<std::size_t>                    big_sizes;
    std::vector<std::size_t>                    big_strides;
    datamunge_fda_BSplineBasisView*             views   = small_views;
    std::size_t*                                sizes   = small_sizes;
    std::size_t*                                strides = small_strides;
    if (n > kSmall) {
        big_views.resize(n);
        big_sizes.resize(n);
        big_strides.resize(n);
        views   = big_views.data();
        sizes   = big_sizes.data();
        strides = big_strides.data();
    }
    for (std::size_t d = 0; d < n; ++d) {
        const auto& basis = bases[d];
        views[d]          = {basis.degree(), basis.knots().data(), basis.knots().size(), basis.basis_size()};
        sizes[d]          = basis.basis_size();
    }
    std::size_t total = 0;
    base::check(datamunge_fda_bspline_strides(sizes, n, strides, &total));
    const datamunge_stats_FormulaBSpline view{n, views, strides, total};
    base::check(datamunge_stats_formula_bspline_value(&view, point, dims, component, &out));
    return out;
}

} // namespace

double ExprNode::evaluate(const dstruct::DataFrame& data, std::size_t row) const { return expr_value(*this, data, row); }

bool ResolvedColumn::evaluate(const dstruct::DataFrame& data, std::size_t row, double& out) const {
    switch (kind) {
        case ResolvedColumnKind::Numeric: {
            const auto value = data.optional_double_at(source_column, row);
            if (!value) return false;
            out = *value;
            return true;
        }
        case ResolvedColumnKind::CategoricalDummy: {
            const auto& cells = data.string_column(source_column);
            if (cells.is_null(row)) return false;
            out = datamunge_stats_formula_dummy_code(base::text(cells.values()[row]), base::text(level),
                                                     negative_level ? 1 : 0,
                                                     negative_level ? base::text(*negative_level) : datamunge_text{});
            return true;
        }
        case ResolvedColumnKind::Function: {
            const auto value = data.optional_double_at(source_column, row);
            if (!value) return false;
            double result = 0.0;
            base::check(datamunge_stats_formula_apply_function(base::text(function_name), poly_degree,
                                                               base::text(source_column), *value, row, &result));
            out = result;
            return true;
        }
        case ResolvedColumnKind::BSpline: {
            const std::size_t   dims = bspline_columns.size();
            double              small[8];
            std::vector<double> big;
            double*             point = small;
            if (dims > 8) {
                big.resize(dims);
                point = big.data();
            }
            for (std::size_t d = 0; d < dims; ++d) {
                const auto value = data.optional_double_at(bspline_columns[d], row);
                if (!value) return false;
                point[d] = *value;
            }
            out = bspline_value(bspline.get(), point, dims, bspline_component);
            return true;
        }
        case ResolvedColumnKind::Interaction: {
            double product = 1.0;
            for (const auto& part : interaction_parts) {
                double value = 0.0;
                if (!part.evaluate(data, row, value)) return false;
                product *= value;
            }
            out = product;
            return true;
        }
        case ResolvedColumnKind::Expression: {
            if (!expression) {
                // The C evaluator's error for an expression column without a tree.
                datamunge_stats_ResolvedColumn     column{};
                const datamunge_stats_FormulaFrame empty{};
                column.kind  = DATAMUNGE_STATS_COLUMN_EXPRESSION;
                double value = 0.0;
                int    ok    = 0;
                base::check(datamunge_stats_resolved_column_evaluate(&column, &empty, row, &value, &ok));
                throw std::logic_error("ResolvedColumn::evaluate: missing expression");
            }
            const double value = expr_value(*expression, data, row);
            if (std::isnan(value)) return false;
            out = value;
            return true;
        }
    }
    return false;
}

DesignMatrixData DesignInfo::build_matrix(const dstruct::DataFrame& data, bool require_response) const {
    DesignView  view(*this);
    FrameView   frame(data, view.to_c.names());
    MatrixOwner m;
    base::check(datamunge_stats_DesignInfo_build_matrix(&view.info, frame.get(), require_response ? 1 : 0, &m.x, &m.y,
                                                        &m.rows, &m.n));
    const std::size_t p = columns.size() + (has_intercept ? 1u : 0u);
    linalg::DenseMatrix<double> X(m.n, p, std::vector<double>(m.x, m.x + m.n * p));
    std::vector<double>         y;
    if (require_response) y.assign(m.y, m.y + m.n);
    return DesignMatrixData{std::move(X), std::move(y), std::vector<std::size_t>(m.rows, m.rows + m.n)};
}

ClassificationDesignData DesignInfo::build_classification_matrix(const dstruct::DataFrame& data) const {
    DesignView  view(*this);
    FrameView   frame(data, view.to_c.names());
    MatrixOwner m;
    base::check(datamunge_stats_DesignInfo_build_classification_matrix(&view.info, frame.get(), &m.x, &m.rows, &m.n));
    const std::size_t           p = columns.size();
    linalg::DenseMatrix<double> X(m.n, p, std::vector<double>(m.x, m.x + m.n * p));
    const auto&                 response = data.get_column<std::string>(response_name).values();
    std::vector<std::string>    labels;
    labels.reserve(m.n);
    for (std::size_t i = 0; i < m.n; ++i) labels.push_back(response[m.rows[i]]);
    return ClassificationDesignData{std::move(X), std::move(labels), std::vector<std::size_t>(m.rows, m.rows + m.n)};
}

void DesignInfo::validate_categorical_levels(const dstruct::DataFrame& data, const std::string& caller) const {
    std::vector<const std::string*>                names;
    std::vector<std::vector<datamunge_text>>       texts;
    std::vector<datamunge_stats_CategoricalLevels> entries;
    names.reserve(categorical_levels.size());
    entries.reserve(categorical_levels.size());
    for (const auto& [source_column, levels] : categorical_levels) {
        names.push_back(&source_column);
        std::vector<datamunge_text> t;
        t.reserve(levels.size());
        for (const auto& level : levels) t.push_back(base::text(level));
        entries.push_back({base::text(source_column), t.data(), t.size()});
        texts.push_back(std::move(t));
    }
    FrameView frame(data, names);
    base::check(datamunge_stats_formula_validate_levels(frame.get(), base::text(caller), entries.data(), entries.size()));
}

Formula::Formula(std::string formula_text) : text_(std::move(formula_text)) { parse(); }

void Formula::parse() {
    FormulaOwner owner;
    base::check(datamunge_stats_formula_parse(base::text(text_), &owner.formula));
    const auto& f = owner.formula;
    std::vector<std::string> terms;
    std::vector<std::string> removed;
    terms.reserve(f.term_count);
    removed.reserve(f.removed_count);
    for (std::size_t i = 0; i < f.term_count; ++i) terms.push_back(str(f.terms[i]));
    for (std::size_t i = 0; i < f.removed_count; ++i) removed.push_back(str(f.removed_terms[i]));
    response_name_       = str(f.response_name);
    intercept_requested_ = f.intercept_requested != 0;
    raw_terms_           = std::move(terms);
    removed_terms_       = std::move(removed);
}

DesignInfo Formula::resolve(const dstruct::DataFrame& data, ResponseKind response_kind, bool force_no_intercept) const {
    return resolve_impl(data, response_kind, force_no_intercept, {});
}

DesignInfo Formula::resolve_with_contrasts(const dstruct::DataFrame& data,
                            const std::unordered_map<std::string, FactorContrast>& contrasts) const {
    return resolve_impl(data, ResponseKind::Numeric, false, contrasts);
}

namespace {

/// @brief Copies the native design metadata without retaining borrowed storage.
/// @param c Owned or borrowed native design.
/// @return An independent C++ design.
DesignInfo copy_design(const datamunge_stats_DesignInfo& c) {
    DesignInfo info;
    info.response_name = str(c.response_name);
    info.has_intercept = c.has_intercept != 0;
    FromC from_c;
    info.columns.reserve(c.column_count);
    for (std::size_t i = 0; i < c.column_count; ++i) info.columns.push_back(from_c.column(c.columns[i]));
    info.coefficient_names.reserve(c.coefficient_count);
    for (std::size_t i = 0; i < c.coefficient_count; ++i) info.coefficient_names.push_back(str(c.coefficient_names[i]));
    info.term_groups.reserve(c.term_group_count);
    for (std::size_t g = 0; g < c.term_group_count; ++g) {
        const auto& cg = c.term_groups[g];
        TermGroup   group;
        group.label = str(cg.label);
        group.column_indices.assign(cg.column_indices, cg.column_indices + cg.column_index_count);
        group.factors.reserve(cg.factor_count);
        for (std::size_t i = 0; i < cg.factor_count; ++i) group.factors.push_back(str(cg.factors[i]));
        info.term_groups.push_back(std::move(group));
    }
    // Same insertion sequence as the column-by-column resolution, so the map iterates alike.
    for (std::size_t i = 0; i < c.categorical_count; ++i) {
        const auto&              entry = c.categorical_levels[i];
        std::vector<std::string> levels;
        levels.reserve(entry.level_count);
        for (std::size_t k = 0; k < entry.level_count; ++k) levels.push_back(str(entry.levels[k]));
        info.categorical_levels[str(entry.column)] = std::move(levels);
    }
    return info;
}

} // namespace

DesignInfo Formula::resolve_impl(const dstruct::DataFrame& data, ResponseKind response_kind,
    bool force_no_intercept, const std::unordered_map<std::string, FactorContrast>& contrasts) const {
    std::vector<datamunge_text> terms;
    std::vector<datamunge_text> removed;
    terms.reserve(raw_terms_.size());
    removed.reserve(removed_terms_.size());
    for (const auto& t : raw_terms_) terms.push_back(base::text(t));
    for (const auto& t : removed_terms_) removed.push_back(base::text(t));
    datamunge_stats_Formula f{};
    f.text                = base::text(text_);
    f.response_name       = base::text(response_name_);
    f.intercept_requested = intercept_requested_ ? 1 : 0;
    f.terms               = terms.data();
    f.term_count          = terms.size();
    f.removed_terms       = removed.data();
    f.removed_count       = removed.size();

    std::vector<datamunge_stats_FormulaContrast> codings;
    codings.reserve(contrasts.size());
    for (const auto& [name, coding] : contrasts) codings.push_back({base::text(name), static_cast<int>(coding)});

    // resolve reads string cells only of factor columns named in a term ('.' names them all).
    const bool      dot = std::find(raw_terms_.begin(), raw_terms_.end(), ".") != raw_terms_.end();
    const FrameView frame(data, [&](const std::string& name) {
        if (dot) return true;
        for (const auto& term : raw_terms_)
            if (term.find(name) != std::string::npos) return true;
        return false;
    });
    DesignOwner     owner;
    base::check(datamunge_stats_formula_resolve(&f, frame.get(), static_cast<int>(response_kind),
                                                force_no_intercept ? 1 : 0, codings.data(), codings.size(), &owner.info));
    return copy_design(owner.info);
}

namespace detail {

/// @brief Borrows numeric columns and only the string cells that the formula can use.
static FrameView glm_frame(const dstruct::DataFrame& data, const datamunge_stats_Formula& f) {
    bool dot = false;
    for (std::size_t i = 0; i < f.term_count; ++i)
        dot |= std::string_view(f.terms[i].data, f.terms[i].size) == ".";
    return FrameView(data, [&](const std::string& name) {
        if (dot) return true;
        for (std::size_t i = 0; i < f.term_count; ++i)
            if (std::string_view(f.terms[i].data, f.terms[i].size).find(name) != std::string_view::npos)
                return true;
        return false;
    });
}

DesignInfo fit_glm_frame(const dstruct::DataFrame& data, datamunge_text formula,
                         const datamunge_stats_GLMOptions& options, const datamunge_text* trials,
                         const datamunge_text* weights, datamunge_stats_GLMFormulaFit* fitted) {
    FormulaOwner parsed;
    base::check(datamunge_stats_formula_parse(formula, &parsed.formula));
    const auto& f = parsed.formula;
    const auto frame = glm_frame(data, f);
    base::check(datamunge_stats_glm_fit_formula(&f, frame.get(), &options, trials, weights, fitted));
    return copy_design(fitted->design);
}

void refit_glm_envelope_frame(const dstruct::DataFrame& data, datamunge_text formula, datamunge_stats_GLMEnvelopeRefit refit,
    const datamunge_stats_GLMResidualData& model, const double* residuals, std::size_t simulations,
    datamunge_stats_GLMEnvelopeDraw draw, void* user, datamunge_stats_HalfNormalEnvelope* out) {
    FormulaOwner parsed;
    base::check(datamunge_stats_formula_parse(formula, &parsed.formula));
    const auto frame = glm_frame(data, parsed.formula);
    refit.formula = &parsed.formula;
    refit.frame = frame.get();
    base::check(datamunge_stats_glm_refit_half_normal(&model, residuals, &refit, simulations, .95, 0, draw, user, out));
}

void plot_glm_formula_frame(datamunge_plot_PlotBuilder* plot, const dstruct::DataFrame& data, const DesignInfo& design,
    datamunge_stats_GLMFormulaPlotFit fit, datamunge_text x, const datamunge_text* y, std::size_t resolution,
    double level) {
    DesignView view(design);
    const FrameView frame(data, [](const std::string&) { return false; });
    std::vector<std::vector<datamunge_text>> level_text;
    std::vector<datamunge_stats_CategoricalLevels> factors;
    level_text.reserve(design.categorical_levels.size());
    factors.reserve(design.categorical_levels.size());
    for (const auto& [name, levels] : design.categorical_levels) {
        auto& labels = level_text.emplace_back();
        labels.reserve(levels.size());
        for (const auto& level : levels) labels.push_back(base::text(level));
        factors.push_back({base::text(name), labels.data(), labels.size()});
    }
    view.info.categorical_levels = factors.data();
    view.info.categorical_count = factors.size();
    fit.design = &view.info;
    base::check(y ? datamunge_stats_plot_logistic_formula_surface(plot, &fit, frame.get(), x, *y, resolution)
                  : datamunge_stats_plot_logistic_formula_curve(plot, &fit, frame.get(), x, level));
}

void predict_glm_frame(const DesignInfo& design, const dstruct::DataFrame& data, datamunge_cvec_f64 coefficients,
                       datamunge_stats_GLMFamily family, datamunge_stats_GLMBinomialLink link,
                       datamunge_vec_f64 means, const datamunge_stats_GLMMeanInterval* interval) {
    const DesignView view(design);
    const FrameView frame(data, view.to_c.names());
    base::check(datamunge_stats_glm_predict_formula(&view.info, frame.get(), coefficients, family, link, means, interval));
}

std::size_t score_glm_frame(const DesignInfo& design, const dstruct::DataFrame& data,
                             datamunge_cvec_f64 coefficients, datamunge_stats_GLMBinomialLink link,
                             double threshold, double scores[3]) {
    const DesignView view(design);
    const FrameView frame(data, view.to_c.names());
    std::size_t count;
    base::check(datamunge_stats_glm_binomial_score_formula(&view.info, frame.get(), coefficients,
        link, threshold, &count, scores));
    return count;
}

} // namespace detail

} // namespace datamunge::stats
