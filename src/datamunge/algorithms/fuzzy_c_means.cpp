/// @file fuzzy_c_means.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/fuzzy_c_means.h).
#include <datamunge/algorithms/fuzzy_c_means.h>
#include <datamunge/algorithms/fuzzy_c_means.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

/// @brief Borrowed row view of a C++ matrix.
struct Rows {
    std::vector<const double*> rows;
    std::vector<std::size_t>   widths;
    explicit Rows(const FuzzyCMeansMatrix& x) {
        rows.reserve(x.size());
        widths.reserve(x.size());
        for (const auto& r : x) {
            rows.push_back(r.data());
            widths.push_back(r.size());
        }
    }
    datamunge_algorithms_FuzzyCMeansRows c() const { return {rows.data(), widths.data(), rows.size()}; }
};

/// @brief base::check (DATAMUNGE_UNDERFLOW_ERROR maps to std::underflow_error).
void check(datamunge_status s) { b::check(s); }

FuzzyCMeansMatrix nested(const double* data, std::size_t r, std::size_t cols) {
    FuzzyCMeansMatrix out;
    out.reserve(r);
    for (std::size_t i = 0; i < r; ++i) out.emplace_back(data + i * cols, data + (i + 1) * cols);
    return out;
}

void convert(const datamunge_algorithms_FuzzyCMeansRun& c, FuzzyCMeansRun& out) {
    const auto& r                 = c.result;
    out.result.centers            = nested(r.centers, r.c, r.d);
    out.result.membership         = nested(r.membership, r.n, r.c);
    out.result.objective          = r.objective;
    out.result.iterations         = r.iterations;
    auto& w                       = out.work;
    w.initial_draws               = c.work.initial_draws;
    w.center_weights              = c.work.center_weights;
    w.weighted_coordinates        = c.work.weighted_coordinates;
    w.center_divisions            = c.work.center_divisions;
    w.membership_distances        = c.work.membership_distances;
    w.ratio_powers                = c.work.ratio_powers;
    w.membership_updates          = c.work.membership_updates;
    w.final_objective_pairs       = c.work.final_objective_pairs;
    w.diagnostic_objective_pairs  = c.work.diagnostic_objective_pairs;
    out.stopped_by_tolerance      = c.stopped_by_tolerance;
    out.max_change                = c.max_change;
}

struct RunOwner {
    datamunge_algorithms_FuzzyCMeansRun r{};
    ~RunOwner() { datamunge_algorithms_FuzzyCMeansRun_free(&r); }
};
struct TraceOwner {
    datamunge_algorithms_FuzzyCMeansTrace t{};
    ~TraceOwner() { datamunge_algorithms_FuzzyCMeansTrace_free(&t); }
};

FuzzyCMeansTrace convert(const datamunge_algorithms_FuzzyCMeansTrace& t) {
    FuzzyCMeansTrace out;
    convert(t.run, out);
    const auto n = t.run.result.n, c = t.run.result.c, d = t.run.result.d;
    out.data               = nested(t.data, n, d);
    out.initial_membership = nested(t.initial_membership, n, c);
    out.initial_centers    = nested(t.initial_centers, c, d);
    out.initial_objective  = t.initial_objective;
    out.frames.reserve(t.frame_count);
    for (std::size_t i = 0; i < t.frame_count; ++i) {
        const auto&      f = t.frames[i];
        FuzzyCMeansFrame g;
        g.iteration            = f.iteration;
        g.centers              = nested(f.centers, c, d);
        g.membership           = nested(f.membership, n, c);
        g.numerators           = nested(f.numerators, c, d);
        g.distances            = nested(f.distances, n, c);
        g.denominators.assign(f.denominators, f.denominators + c);
        g.max_change           = f.max_change;
        g.objective_before     = f.objective_before;
        g.objective_centers    = f.objective_centers;
        g.objective_membership = f.objective_membership;
        out.frames.push_back(std::move(g));
    }
    return out;
}
} // namespace

FuzzyCMeansResult fuzzy_c_means(const FuzzyCMeansMatrix& data, std::size_t c, double m, std::size_t t, double tol,
                                std::uint64_t seed) {
    return fuzzy_c_means_work(data, c, m, t, tol, seed).result;
}

FuzzyCMeansRun fuzzy_c_means_work(const FuzzyCMeansMatrix& data, std::size_t c, double m, std::size_t t, double tol,
                                  std::uint64_t seed) {
    const Rows x(data);
    RunOwner   o;
    check(datamunge_algorithms_fuzzy_c_means_work(x.c(), c, m, t, tol, seed, &o.r));
    FuzzyCMeansRun out;
    convert(o.r, out);
    return out;
}

std::size_t fuzzy_c_means_trace_entries(std::size_t n, std::size_t d, std::size_t c, std::size_t t) {
    std::size_t out = 0;
    b::check(datamunge_algorithms_fuzzy_c_means_trace_entries(n, d, c, t, &out));
    return out;
}

FuzzyCMeansTrace fuzzy_c_means_trace(const FuzzyCMeansMatrix& data, std::size_t c, double m, std::size_t t, double tol,
                                     std::uint64_t seed, std::size_t cap) {
    const Rows x(data);
    TraceOwner o;
    check(datamunge_algorithms_fuzzy_c_means_trace(x.c(), c, m, t, tol, seed, cap, &o.t));
    return convert(o.t);
}

FuzzyCMeansTrace fuzzy_c_means_trace_from(const FuzzyCMeansMatrix& data, const FuzzyCMeansMatrix& u, double m,
                                          std::size_t t, double tol, std::size_t cap) {
    const Rows x(data), v(u);
    TraceOwner o;
    check(datamunge_algorithms_fuzzy_c_means_trace_from(x.c(), v.c(), m, t, tol, cap, &o.t));
    return convert(o.t);
}

FuzzyCMeansMatrix fuzzy_c_means_membership(const FuzzyCMeansMatrix& data, const FuzzyCMeansMatrix& centers, double m) {
    const Rows  x(data), v(centers);
    double*     u    = nullptr;
    std::size_t rows = 0, cols = 0;
    b::check(datamunge_algorithms_fuzzy_c_means_membership(x.c(), v.c(), m, &u, &rows, &cols));
    b::CBuffer<double> owned(u);
    return nested(u, rows, cols);
}

double fuzzy_c_means_objective(const FuzzyCMeansMatrix& data, const FuzzyCMeansMatrix& centers,
                               const FuzzyCMeansMatrix& u, double m) {
    const Rows x(data), v(centers), w(u);
    double     out = 0;
    b::check(datamunge_algorithms_fuzzy_c_means_objective(x.c(), v.c(), w.c(), m, &out));
    return out;
}

FuzzyCMeansPartition fuzzy_c_means_partition(const FuzzyCMeansMatrix& u) {
    const Rows                                w(u);
    datamunge_algorithms_FuzzyCMeansPartition p{};
    b::check(datamunge_algorithms_fuzzy_c_means_partition(w.c(), &p));
    return {p.coefficient, p.entropy_nats};
}

FuzzyCMeansMatrix fuzzy_c_means_example_data() {
    double x[DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_EXAMPLE_POINTS];
    datamunge_algorithms_fuzzy_c_means_example_data(x);
    return nested(x, DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_EXAMPLE_POINTS, 1);
}
} // namespace datamunge::algorithms
