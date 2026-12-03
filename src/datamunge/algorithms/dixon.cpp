/// @file dixon.cpp
/// @brief C++ API over the C Dixon kernels (datamunge/algorithms/dixon.h).
#include <datamunge/algorithms/dixon.h>
#include <datamunge/algorithms/dixon.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Converts a C collection (not released).
/// @param c The C collection.
/// @return The C++ collection.
DixonCollection convert(const datamunge_algorithms_DixonCollection& c) {
    DixonCollection out;out.n=c.n;out.start=c.start;out.base.assign(c.base,c.base+c.base_size);
    out.scanned=c.scanned;out.zero_residues=c.zero_residues;out.relations.reserve(c.relation_count);
    for(std::size_t r=0;r<c.relation_count;++r) {
        const unsigned* e=c.exponents+r*c.base_size;
        out.relations.push_back({c.relations[r].x,c.relations[r].residue,c.relations[r].offset,std::vector<unsigned>(e,e+c.base_size)});
    }
    return out;
}
} // namespace

DixonCollection dixon_collect(std::uint64_t n, int k, std::size_t candidates, std::size_t cap) {
    datamunge_algorithms_DixonCollection c{};
    base::check(datamunge_algorithms_dixon_collect(n,k,candidates,cap,&c));
    struct Owner {datamunge_algorithms_DixonCollection* p;~Owner(){datamunge_algorithms_DixonCollection_free(p);}} owner{&c};
    return convert(c);
}
DixonTrace dixon_factor_trace(std::uint64_t n, int k, std::size_t candidates, std::size_t cap) {
    datamunge_algorithms_DixonTrace t{};
    base::check(datamunge_algorithms_dixon_factor_trace(n,k,candidates,cap,&t));
    struct Owner {datamunge_algorithms_DixonTrace* p;~Owner(){datamunge_algorithms_DixonTrace_free(p);}} owner{&t};
    DixonTrace out;out.collection=convert(t.collection);
    const std::size_t k_size=t.collection.base_size;
    out.dependencies.reserve(t.dependency_count);
    for(std::size_t i=0;i<t.dependency_count;++i) {
        const auto& d=t.dependencies[i];DixonDependency r;
        r.relation_indices.assign(t.dependency_indices+d.index_begin,t.dependency_indices+d.index_begin+d.index_count);
        r.exponent_sums.assign(t.exponent_sums+i*k_size,t.exponent_sums+(i+1)*k_size);
        r.X=d.X;r.Y=d.Y;r.gcd_minus=d.gcd_minus;r.gcd_plus=d.gcd_plus;
        out.dependencies.push_back(std::move(r));
    }
    out.factor=t.factor;out.rank=t.rank;out.row_xors=t.row_xors;out.successful_divisions=t.successful_divisions;
    out.captured_cells=t.captured_cells;
    return out;
}
std::uint64_t dixon_factor(std::uint64_t n, int k) {
    std::uint64_t f=0;base::check(datamunge_algorithms_dixon_factor(n,k,&f));return f;
}
} // namespace datamunge::algorithms
