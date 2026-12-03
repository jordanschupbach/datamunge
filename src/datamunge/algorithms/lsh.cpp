/// @file lsh.cpp
/// @brief C++ wrapper over the C cosine LSH (datamunge/algorithms/lsh.h).
#include <datamunge/algorithms/lsh.h>
#include <datamunge/algorithms/lsh.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Concatenates one table's planes (bits x dim).
std::vector<double> flat_table(const std::vector<std::vector<double>>& planes, std::size_t dim) {
  std::vector<double> out;
  out.reserve(planes.size() * dim);
  for (const auto& p : planes)
    out.insert(out.end(), p.begin(), p.end());
  return out;
}
/// @brief Bucket lookup over the C++ index's tables.
datamunge_status lookup(
    void*          context,
    std::size_t    table,
    std::uint64_t  key,
    const std::size_t** members,
    std::size_t*   count,
    bool*          found) {
  const auto& buckets = *static_cast<const std::vector<std::unordered_map<std::uint64_t, std::vector<std::size_t>>>*>(context);
  const auto  it      = buckets[table].find(key);
  *found              = it != buckets[table].end();
  *members            = *found ? it->second.data() : nullptr;
  *count              = *found ? it->second.size() : 0;
  return DATAMUNGE_OK;
}
} // namespace
CosineLSH::CosineLSH(
    const std::vector<std::vector<double>>& data,
    std::size_t                             num_tables,
    std::size_t                             bits_per_table,
    std::uint64_t                           seed)
    : dim_(data.empty() ? 0 : data.front().size()), tables_(num_tables), bits_(bits_per_table) {
  std::vector<double> flat;
  for (std::size_t r = 0; r < data.size(); ++r) {
    if (data[r].size() != dim_) {
      base::check(datamunge_algorithms_lsh_validate_index(flat.data(), r, dim_, 0, bits_));
      base::check(datamunge_algorithms_lsh_validate_row(data[r].data(), data[r].size(), dim_));
    }
    flat.insert(flat.end(), data[r].begin(), data[r].end());
  }
  base::check(datamunge_algorithms_lsh_validate_index(flat.data(), data.size(), dim_, tables_, bits_));
  data_ = data;
  const std::size_t   stride = bits_ * dim_;
  std::vector<double> planes(tables_ * stride);
  base::check(datamunge_algorithms_lsh_planes(planes.size(), seed, planes.data()));
  hyperplanes_.assign(tables_, {});
  for (std::size_t t = 0; t < tables_; ++t) {
    hyperplanes_[t].resize(bits_);
    for (std::size_t b = 0; b < bits_; ++b)
      hyperplanes_[t][b].assign(planes.begin() + t * stride + b * dim_, planes.begin() + t * stride + (b + 1) * dim_);
  }
  buckets_.assign(tables_, {});
  for (std::size_t i = 0; i < data_.size(); ++i)
    for (std::size_t t = 0; t < tables_; ++t) {
      std::uint64_t key = 0;
      base::check(datamunge_algorithms_lsh_signature(planes.data() + t * stride, bits_, dim_, flat.data() + i * dim_, &key));
      buckets_[t][key].push_back(i);
    }
}
double CosineLSH::cosine(const std::vector<double>& a, const std::vector<double>& b) {
  double out = 0;
  base::check(datamunge_algorithms_lsh_cosine(a.data(), a.size(), b.data(), b.size(), &out));
  return out;
}
std::uint64_t CosineLSH::signature(const std::vector<double>& x, std::size_t t) const {
  base::check(datamunge_algorithms_lsh_validate_row(x.data(), x.size(), dim_));
  datamunge_algorithms_CosineLSH view{};
  view.dim    = dim_;
  view.tables = tables_;
  view.bits   = bits_;
  std::vector<double> planes;
  if (t < tables_) {
    planes      = flat_table(hyperplanes_[t], dim_);
    view.tables = 1; // the view holds only table t
    t           = 0;
  }
  view.planes       = planes.data();
  std::uint64_t key = 0;
  base::check(datamunge_algorithms_CosineLSH_signature(&view, x.data(), x.size(), t, &key));
  return key;
}
LSHQueryAnalysis
CosineLSH::produce(const std::vector<double>& q, LSHQueryTrace* trace, std::size_t quota) const {
  std::vector<double> data, planes;
  data.reserve(data_.size() * dim_);
  for (const auto& r : data_)
    data.insert(data.end(), r.begin(), r.end());
  planes.reserve(tables_ * bits_ * dim_);
  for (const auto& table : hyperplanes_)
    for (const auto& p : table)
      planes.insert(planes.end(), p.begin(), p.end());
  struct Owner {
    datamunge_algorithms_LSHQueryTrace t{};
    ~Owner() { datamunge_algorithms_LSHQueryTrace_free(&t); }
  } o;
  datamunge_algorithms_LSHQueryAnalysis a{};
  base::check(datamunge_algorithms_lsh_query_with(
      data.data(), data_.size(), dim_, planes.data(), tables_, bits_, lookup,
      const_cast<void*>(static_cast<const void*>(&buckets_)), q.data(), q.size(), quota, &a,
      trace ? &o.t : nullptr));
  if (trace) {
    trace->query.assign(o.t.query, o.t.query + o.t.query_size);
    trace->projections.reserve(o.t.projection_count);
    for (std::size_t k = 0; k < o.t.projection_count; ++k) {
      const auto& p = o.t.projections[k];
      trace->projections.push_back({p.table, p.bit, p.dot, p.nonnegative, p.scaled});
    }
    trace->buckets.reserve(o.t.bucket_count);
    for (std::size_t k = 0; k < o.t.bucket_count; ++k) {
      const auto& b = o.t.buckets[k];
      trace->buckets.push_back({b.table, b.signature, std::vector<std::size_t>(b.members, b.members + b.member_count)});
    }
    trace->candidates.reserve(o.t.candidate_count);
    for (std::size_t k = 0; k < o.t.candidate_count; ++k) {
      const auto& c = o.t.candidates[k];
      trace->candidates.push_back({c.table, c.id, c.duplicate, c.similarity, c.new_best});
    }
    trace->captured_entries = o.t.captured_entries;
  }
  return {a.best, a.similarity, a.examined, a.projections, a.bucket_visits, a.seen_entries};
}
std::size_t CosineLSH::query(const std::vector<double>& q, std::size_t* out_examined) const {
  auto out = produce(q, nullptr, 0);
  if (out_examined)
    *out_examined = out.examined;
  return out.best;
}
LSHQueryAnalysis CosineLSH::query_analysis(const std::vector<double>& q) const {
  return produce(q, nullptr, 0);
}
LSHQueryTrace CosineLSH::query_trace(const std::vector<double>& q, std::size_t max_entries) const {
  LSHQueryTrace out;
  out.analysis = produce(q, &out, max_entries);
  return out;
}
double lsh_collision_probability(double theta) {
  double out = 0;
  base::check(datamunge_algorithms_lsh_collision_probability(theta, &out));
  return out;
}
} // namespace datamunge::algorithms
