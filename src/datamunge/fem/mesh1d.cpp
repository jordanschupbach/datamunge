#include <datamunge/fem/mesh1d.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fem/mesh1d.h>

namespace datamunge::fem {

Mesh1D make_uniform_mesh1d(double a, double b, std::size_t num_elements) {
    double* nodes = nullptr;
    std::size_t count = 0;
    base::check(datamunge_fem_make_uniform_mesh1d(a, b, num_elements, &nodes, &count));
    const base::CBuffer<double> owned(nodes);
    Mesh1D mesh;
    mesh.nodes.assign(nodes, nodes + count);
    return mesh;
}

} // namespace datamunge::fem
