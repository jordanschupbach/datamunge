// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/// @file predicates.cpp
/// @brief C++ value and exception adapters for native CAD predicates.
#include <datamunge/cad/predicates.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/cad/predicates.h>

namespace datamunge::cad {

int Orient2D(const double* pa, const double* pb, const double* pc) {
    int sign = 0;
    const auto status = datamunge_cad_orient2d(pa, pb, pc, &sign);
    if (status != DATAMUNGE_OK) base::check(status);
    return sign;
}

int Orient3D(const double* pa, const double* pb, const double* pc, const double* pd) {
    int sign = 0;
    const auto status = datamunge_cad_orient3d(pa, pb, pc, pd, &sign);
    if (status != DATAMUNGE_OK) base::check(status);
    return sign;
}

int InCircle(const double* pa, const double* pb, const double* pc, const double* pd) {
    int sign = 0;
    const auto status = datamunge_cad_in_circle(pa, pb, pc, pd, &sign);
    if (status != DATAMUNGE_OK) base::check(status);
    return sign;
}

int InSphere(const double* pa, const double* pb, const double* pc, const double* pd, const double* pe) {
    int sign = 0;
    const auto status = datamunge_cad_in_sphere(pa, pb, pc, pd, pe, &sign);
    if (status != DATAMUNGE_OK) base::check(status);
    return sign;
}

bool PredicatesSelfTest() { return datamunge_cad_predicates_self_test() != 0; }

/// @brief Borrows the components owned by an expansion value.
static datamunge_cad_ExpansionView borrow(const std::vector<double>& data) {
    return {data.data(), data.size()};
}

/// @brief Copies native components into the C++ expansion layout and releases the native buffer.
static std::vector<double> take(datamunge_status status, datamunge_cad_Expansion result) {
    const base::CBuffer<double> owner(result.data);
    base::check(status);
    if (!result.count) return {};
    return {result.data, result.data + result.count};
}

Expansion::Expansion(double v) {
    if (v != 0.0) c_.push_back(v);
}

Expansion Expansion::operator+(const Expansion& o) const {
    datamunge_cad_Expansion native{};
    const auto status = datamunge_cad_expansion_add(borrow(c_), borrow(o.c_), &native);
    Expansion result;
    result.c_ = take(status, native);
    return result;
}

Expansion Expansion::operator-(const Expansion& o) const {
    datamunge_cad_Expansion native{};
    const auto status = datamunge_cad_expansion_subtract(borrow(c_), borrow(o.c_), &native);
    Expansion result;
    result.c_ = take(status, native);
    return result;
}

Expansion Expansion::operator*(const Expansion& o) const {
    datamunge_cad_Expansion native{};
    const auto status = datamunge_cad_expansion_multiply(borrow(c_), borrow(o.c_), &native);
    Expansion result;
    result.c_ = take(status, native);
    return result;
}

Expansion Expansion::operator-() const {
    datamunge_cad_Expansion native{};
    const auto status = datamunge_cad_expansion_negate(borrow(c_), &native);
    Expansion result;
    result.c_ = take(status, native);
    return result;
}

int Expansion::Sign() const { return datamunge_cad_expansion_sign(borrow(c_)); }

double Expansion::Estimate() const { return datamunge_cad_expansion_estimate(borrow(c_)); }

} // namespace datamunge::cad
