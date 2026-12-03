/// @file connected_components.cpp
/// @brief C++ API over the C component labeller (datamunge/algorithms/connected_components.h).
#include <datamunge/algorithms/connected_components.h>
#include <datamunge/algorithms/connected_components.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
using Image = std::vector<std::vector<int>>; ///< Owned row vectors.

/// @brief Borrowed row pointers and lengths of an image.
struct Rows {
    std::vector<const int*> data;   ///< Row pointers.
    std::vector<std::size_t> sizes; ///< Row lengths.
    /// @brief Views every row of @p image.
    /// @param image Borrowed rows.
    explicit Rows(const Image& image) {
        data.reserve(image.size());sizes.reserve(image.size());
        for (const auto& row:image) {data.push_back(row.data());sizes.push_back(row.size());}
    }
};

/// @brief Copies a row-major C image into rows.
/// @param data Row-major values.
/// @param rows Rows.
/// @param cols Columns.
/// @return Owned rows.
Image unflatten(const int* data,std::size_t rows,std::size_t cols) {
    Image out(rows,std::vector<int>(cols));
    for (std::size_t r=0;r<rows;++r) for (std::size_t c=0;c<cols;++c) out[r][c]=data[r*cols+c];
    return out;
}

/// @brief Copies C labels.
/// @param c C labels.
/// @return C++ labels.
ConnectedComponents convert(const datamunge_algorithms_ConnectedComponents& c) {
    ConnectedComponents out;out.labels=unflatten(c.labels,c.rows,c.cols);out.count=c.count;return out;
}

/// @brief Copies C work counts.
/// @param w C counts.
/// @return C++ counts.
ComponentLabelWork convert(const datamunge_algorithms_ComponentLabelWork& w) {
    return {w.validated_cells,w.first_pass_cells,w.second_pass_cells,w.foreground,w.neighbor_probes,w.neighbor_labels,
            w.labels_created,w.union_calls,w.successful_unions,w.find_calls,w.find_steps,w.parent_writes,w.remapped_cells};
}

/// @brief Converts options.
/// @param o C++ options.
/// @return C options.
datamunge_algorithms_ComponentLabelOptions convert(const ComponentLabelOptions& o) {return {o.max_cells,o.max_events};}
} // namespace

ConnectedComponents connected_components(const std::vector<std::vector<int>>& image, bool eight_connected) {
    const Rows rows(image);
    struct Owner {
        datamunge_algorithms_ConnectedComponents c{};
        ~Owner() {datamunge_algorithms_ConnectedComponents_free(&c);}
    } owner;
    base::check(datamunge_algorithms_connected_components(rows.data.data(),rows.sizes.data(),image.size(),eight_connected,&owner.c));
    return convert(owner.c);
}
ComponentLabelAnalysis connected_components_analyze(const std::vector<std::vector<int>>& image,
    bool eight_connected, ComponentLabelOptions options) {
    const Rows rows(image);
    struct Owner {
        datamunge_algorithms_ComponentLabelAnalysis a{};
        ~Owner() {datamunge_algorithms_ComponentLabelAnalysis_free(&a);}
    } owner;
    base::check(datamunge_algorithms_connected_components_analyze(rows.data.data(),rows.sizes.data(),image.size(),
                                                                  eight_connected,convert(options),&owner.a));
    return {convert(owner.a.result),convert(owner.a.work)};
}
ComponentLabelTrace connected_components_trace(const std::vector<std::vector<int>>& image,
    bool eight_connected, ComponentLabelOptions options) {
    const Rows rows(image);
    struct Owner {
        datamunge_algorithms_ComponentLabelTrace t{};
        ~Owner() {datamunge_algorithms_ComponentLabelTrace_free(&t);}
    } owner;
    base::check(datamunge_algorithms_connected_components_trace(rows.data.data(),rows.sizes.data(),image.size(),
                                                                eight_connected,convert(options),&owner.t));
    const auto& t=owner.t;
    ComponentLabelTrace out;
    out.analysis={convert(t.analysis.result),convert(t.analysis.work)};
    out.provisional=unflatten(t.provisional,t.analysis.result.rows,t.analysis.result.cols);
    out.cells.reserve(t.cell_count);
    for (std::size_t i=0;i<t.cell_count;++i) {
        const auto& c=t.cells[i];ComponentLabelCell cell;
        cell.row=c.row;cell.col=c.col;
        for (std::size_t k=0;k<4;++k) cell.earlier_labels[k]=c.earlier_labels[k];
        cell.earlier_count=c.earlier_count;cell.assigned=c.assigned;cell.created=c.created;
        cell.union_begin=c.union_begin;cell.union_end=c.union_end;
        out.cells.push_back(cell);
    }
    out.unions.reserve(t.union_count);
    for (std::size_t i=0;i<t.union_count;++i) {
        const auto& u=t.unions[i];
        out.unions.push_back({u.a,u.b,u.root_a,u.root_b,u.winner,u.loser,u.merged});
    }
    out.parents.assign(t.parents,t.parents+t.parent_count);
    out.root_to_dense.assign(t.root_to_dense,t.root_to_dense+t.parent_count);
    return out;
}
std::vector<ConnectedComponentStats> connected_component_stats(const ConnectedComponents& components) {
    const Rows rows(components.labels);
    datamunge_algorithms_ConnectedComponentStats* stats=nullptr;std::size_t count=0;
    base::check(datamunge_algorithms_connected_component_stats(rows.data.data(),rows.sizes.data(),components.labels.size(),
                                                               components.count,&stats,&count));
    base::CBuffer<datamunge_algorithms_ConnectedComponentStats> owned(stats);
    std::vector<ConnectedComponentStats> out;out.reserve(count);
    for (std::size_t i=0;i<count;++i) {
        const auto& s=stats[i];
        out.push_back({s.label,s.area,s.min_row,s.min_col,s.max_row,s.max_col,s.centroid_row,s.centroid_col,s.perimeter4});
    }
    return out;
}
std::vector<std::vector<int>> component_blobs_example() {
    constexpr std::size_t n=DATAMUNGE_ALGORITHMS_COMPONENT_BLOBS_SIZE;
    int data[n*n];
    datamunge_algorithms_component_blobs_example(data);
    return unflatten(data,n,n);
}
std::vector<std::vector<int>> component_checkerboard(std::size_t rows,std::size_t cols,std::size_t max_cells) {
    int* data=nullptr;
    base::check(datamunge_algorithms_component_checkerboard(rows,cols,max_cells,&data));
    base::CBuffer<int> owned(data);
    return unflatten(data,rows,cols);
}
} // namespace datamunge::algorithms
