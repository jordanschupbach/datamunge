/// @file terrain_search.cpp
/// @brief C++ wrappers over the C terrain searches (datamunge/algorithms/terrain_search.h);
///        DataFrame column access stays here.

#include <datamunge/algorithms/terrain_search.h>
#include <datamunge/algorithms/terrain_search.hpp>
#include <datamunge/base/bridge.hpp>

#include <cmath>

namespace datamunge::algorithms {

namespace {

/// @brief Borrowed C view of a grid.
datamunge_algorithms_TerrainGrid view(const TerrainGrid& g) {
    return {g.rows, g.cols, g.elevation.data(), g.elevation.size(), g.cell_size, g.climb_cost};
}

/// @brief The C heuristic kind.
datamunge_algorithms_TerrainHeuristic ckind(TerrainHeuristic k) {
    return static_cast<datamunge_algorithms_TerrainHeuristic>(static_cast<int>(k));
}

/// @brief Copies a C path into the C++ struct.
TerrainPath convert(const datamunge_algorithms_TerrainPath& p) {
    TerrainPath out;
    out.found = p.found != 0;
    out.cost  = p.cost;
    out.path.assign(p.path, p.path + p.path_size);
    out.expansion_order.assign(p.expansion_order, p.expansion_order + p.expansion_count);
    out.pushes  = p.pushes;
    out.length  = p.length;
    out.ascent  = p.ascent;
    out.descent = p.descent;
    return out;
}

/// @brief Frees a C path on scope exit.
struct PathGuard {
    datamunge_algorithms_TerrainPath p{};  ///< The C result.
    ~PathGuard() { datamunge_algorithms_TerrainPath_free(&p); }
};

/// @brief Converts C edges and frees them.
std::vector<std::tuple<std::size_t, std::size_t, double>> take_edges(datamunge_algorithms_TerrainEdge* raw,
                                                                     std::size_t count) {
    const base::CBuffer<datamunge_algorithms_TerrainEdge> owned(raw);
    std::vector<std::tuple<std::size_t, std::size_t, double>> edges;
    edges.reserve(count);
    for (std::size_t i = 0; i < count; ++i) edges.emplace_back(raw[i].from, raw[i].to, raw[i].cost);
    return edges;
}

}  // namespace

TerrainGrid terrain_from_frame(const dstruct::DataFrame& frame, const std::string& x_column,
                               const std::string& y_column, const std::string& elevation_column,
                               double climb_cost) {
    const std::size_t n = frame.nrows();
    const double*       x = nullptr;
    const double*       y = nullptr;
    const std::uint8_t* xv = nullptr;
    const std::uint8_t* yv = nullptr;
    if (n) {  // the original read x then y of row 0 first: absent columns and a null x(0) throw in that order
        const auto& xc = frame.get_column(x_column);
        (void)xc.at(0);
        const auto& yc = frame.get_column(y_column);
        x = xc.values().data(), xv = xc.validity().data();
        y = yc.values().data(), yv = yc.validity().data();
    }
    std::vector<std::size_t> cells(n);
    TerrainGrid              g;
    base::check(datamunge_algorithms_terrain_frame_axes(x, xv, y, yv, n, &g.rows, &g.cols, &g.cell_size,
                                                        cells.data()));
    g.climb_cost = climb_cost;
    const auto& ec = frame.get_column(elevation_column);
    g.elevation.assign(n, 0.0);
    base::check(datamunge_algorithms_terrain_frame_fill(cells.data(), ec.values().data(), ec.validity().data(), n,
                                                        g.elevation.data()));
    return g;
}

double terrain_step_cost(const TerrainGrid& g, std::size_t from, std::size_t to) {
    const auto v   = view(g);
    double     out = 0;
    base::check(datamunge_algorithms_terrain_step_cost(&v, from, to, &out));
    return out;
}

double terrain_heuristic(const TerrainGrid& g, std::size_t cell, std::size_t goal, TerrainHeuristic kind) {
    const auto v   = view(g);
    double     out = 0;
    base::check(datamunge_algorithms_terrain_heuristic(&v, cell, goal, ckind(kind), &out));
    return out;
}

TerrainPath terrain_a_star(const TerrainGrid& g, std::size_t start, std::size_t goal, TerrainHeuristic kind,
                           double weight, bool reopen) {
    const auto v = view(g);
    PathGuard  r;
    base::check(datamunge_algorithms_terrain_a_star(&v, start, goal, ckind(kind), weight, reopen ? 1 : 0, &r.p));
    return convert(r.p);
}

TerrainPath terrain_best_first(const TerrainGrid& g, std::size_t start, std::size_t goal,
                               const std::vector<double>& heuristic, double g_weight) {
    const auto v = view(g);
    PathGuard  r;
    base::check(datamunge_algorithms_terrain_best_first(&v, start, goal, heuristic.data(), heuristic.size(),
                                                        g_weight, &r.p));
    return convert(r.p);
}

TerrainBeamResult terrain_beam_search(const TerrainGrid& g, std::size_t start, std::size_t goal, TerrainHeuristic kind,
                                      std::size_t width, BeamRanking ranking, bool stop_at_first) {
    const auto v = view(g);
    struct Guard {
        datamunge_algorithms_TerrainBeamResult r{};
        ~Guard() { datamunge_algorithms_TerrainBeamResult_free(&r); }
    } guard;
    base::check(datamunge_algorithms_terrain_beam_search(
        &v, start, goal, ckind(kind), width,
        ranking == BeamRanking::Heuristic ? DATAMUNGE_ALGORITHMS_BEAM_HEURISTIC
                                          : DATAMUNGE_ALGORITHMS_BEAM_COST_PLUS_HEURISTIC,
        stop_at_first ? 1 : 0, &guard.r));
    const auto&       r = guard.r;
    TerrainBeamResult out;
    out.best         = convert(r.best);
    out.first_cost   = r.first_cost;
    out.first_layer  = r.first_layer;
    out.layers       = r.layers;
    out.max_beam     = r.max_beam;
    out.width_pruned = r.width_pruned;
    out.bound_pruned = r.bound_pruned;
    out.layer_start.assign(r.layer_start, r.layer_start + r.layers);
    out.incumbent_costs.assign(r.incumbent_costs, r.incumbent_costs + r.incumbent_count);
    out.incumbent_layers.assign(r.incumbent_layers, r.incumbent_layers + r.incumbent_count);
    return out;
}

TerrainBeamStackResult terrain_beam_stack_search(const TerrainGrid& g, std::size_t start, std::size_t goal,
                                                 TerrainHeuristic kind, std::size_t width, double upper_bound,
                                                 bool remember_finished, std::size_t max_expansions) {
    const auto v = view(g);
    struct Guard {
        datamunge_algorithms_TerrainBeamStackResult r{};
        ~Guard() { datamunge_algorithms_TerrainBeamStackResult_free(&r); }
    } guard;
    base::check(datamunge_algorithms_terrain_beam_stack_search(&v, start, goal, ckind(kind), width, upper_bound,
                                                               remember_finished ? 1 : 0, max_expansions, &guard.r));
    const auto&            r = guard.r;
    TerrainBeamStackResult out;
    out.best       = convert(r.best);
    out.backtracks = r.backtracks;
    out.max_stored = r.max_stored;
    out.max_depth  = r.max_depth;
    out.incumbent_costs.assign(r.incumbent_costs, r.incumbent_costs + r.incumbent_count);
    out.incumbent_expansions.assign(r.incumbent_expansions, r.incumbent_expansions + r.incumbent_count);
    out.exhausted = r.exhausted != 0;
    return out;
}

std::vector<double> terrain_cost_to_go(const TerrainGrid& g, std::size_t goal) {
    const auto          v = view(g);
    std::vector<double> dist(g.elevation.size());
    base::check(datamunge_algorithms_terrain_cost_to_go(&v, goal, dist.data()));
    return dist;
}

std::vector<double> terrain_cost_from(const TerrainGrid& g, std::size_t start) {
    const auto          v = view(g);
    std::vector<double> dist(g.elevation.size());
    base::check(datamunge_algorithms_terrain_cost_from(&v, start, dist.data()));
    return dist;
}

std::vector<std::tuple<std::size_t, std::size_t, double>> terrain_edges(const TerrainGrid& g) {
    const auto                        v     = view(g);
    datamunge_algorithms_TerrainEdge* raw   = nullptr;
    std::size_t                       count = 0;
    base::check(datamunge_algorithms_terrain_edges(&v, &raw, &count));
    return take_edges(raw, count);
}

std::vector<std::tuple<std::size_t, std::size_t, double>> terrain_energy_edges(const TerrainGrid& g,
                                                                               double descent_credit) {
    const auto                        v     = view(g);
    datamunge_algorithms_TerrainEdge* raw   = nullptr;
    std::size_t                       count = 0;
    base::check(datamunge_algorithms_terrain_energy_edges(&v, descent_credit, &raw, &count));
    return take_edges(raw, count);
}

}  // namespace datamunge::algorithms
