/// @file cannon.cpp
/// @brief C++ API over the C Cannon simulation (datamunge/algorithms/cannon.h).
#include <datamunge/algorithms/cannon.h>
#include <datamunge/algorithms/cannon.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C work counts.
/// @param w The C counts.
/// @return The C++ counts.
CannonWork convert(const datamunge_algorithms_CannonWork& w) {
  return {w.block_updates,w.multiply_adds,w.skew_copies,w.shift_copies};
}
/// @brief Product as an owned vector.
/// @param A Left matrix.
/// @param B Right matrix.
/// @param n Matrix side.
/// @param q Mesh side.
/// @param budget Block-update limit, zero for none.
/// @return Row-major n-by-n product.
std::vector<double> multiply(const std::vector<double>& A,const std::vector<double>& B,int n,int q,std::size_t budget) {
  double* out=nullptr;
  base::check(datamunge_algorithms_cannon_block_matmul(A.data(),A.size(),B.data(),B.size(),n,q,budget,&out));
  base::CBuffer<double> owned(out);
  const auto count=n>0?static_cast<std::size_t>(n)*static_cast<std::size_t>(n):0;
  return std::vector<double>(out,out+count);
}
} // namespace
CannonWork cannon_work(int n,int mesh_dimension) {
  datamunge_algorithms_CannonWork w{};
  base::check(datamunge_algorithms_cannon_work(n,mesh_dimension,&w));
  return convert(w);
}
std::vector<double> cannon_matmul(const std::vector<double>& A,const std::vector<double>& B,int n) {
  return multiply(A,B,n,n,0);
}
std::vector<double> cannon_block_matmul(const std::vector<double>& A,const std::vector<double>& B,
    int n,int mesh_dimension,std::size_t max_block_updates) {
  return multiply(A,B,n,mesh_dimension,max_block_updates);
}
CannonTrace cannon_matmul_trace(const std::vector<double>& A,const std::vector<double>& B,
    int n,int mesh_dimension,std::size_t max_block_updates) {
  struct Owner {
    datamunge_algorithms_CannonTrace t{};
    ~Owner() {datamunge_algorithms_CannonTrace_free(&t);}
  } owner;
  base::check(datamunge_algorithms_cannon_matmul_trace(A.data(),A.size(),B.data(),B.size(),n,mesh_dimension,
                                                       max_block_updates,&owner.t));
  const auto& t=owner.t;
  const auto count=t.dimension>0?static_cast<std::size_t>(t.dimension)*static_cast<std::size_t>(t.dimension):0;
  CannonTrace out;
  out.dimension=t.dimension;out.mesh_dimension=t.mesh_dimension;out.block_dimension=t.block_dimension;
  out.output.assign(t.output,t.output+count);
  out.rounds.reserve(t.round_count);
  for (std::size_t i=0;i<t.round_count;++i) {
    const auto& r=t.rounds[i];
    out.rounds.push_back({r.step,std::vector<std::size_t>(r.a_sources,r.a_sources+t.cell_count),
        std::vector<std::size_t>(r.b_sources,r.b_sources+t.cell_count),std::vector<double>(r.partial,r.partial+count)});
  }
  out.final_a_sources.assign(t.final_a_sources,t.final_a_sources+(t.final_a_sources?t.cell_count:0));
  out.final_b_sources.assign(t.final_b_sources,t.final_b_sources+(t.final_b_sources?t.cell_count:0));
  out.work=convert(t.work);
  return out;
}
} // namespace datamunge::algorithms
