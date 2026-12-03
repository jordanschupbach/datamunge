/// @file blast.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/blast.h).
#include <datamunge/algorithms/blast.h>
#include <datamunge/algorithms/blast.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
std::vector<BlastSeed> blast_seeds(const std::string& query,const std::string& db,int word_size) {
    datamunge_algorithms_BlastSeed* seeds=nullptr;std::size_t count=0;
    base::check(datamunge_algorithms_blast_seeds(query.data(),query.size(),db.data(),db.size(),word_size,&seeds,&count));
    base::CBuffer<datamunge_algorithms_BlastSeed> owned(seeds);
    std::vector<BlastSeed> result;
    result.reserve(count);
    for (std::size_t k=0;k<count;++k) result.push_back({seeds[k].query_start,seeds[k].db_start});
    return result;
}

BlastExtensionTrace blast_extend_trace(const std::string& query,const std::string& db,
    BlastSeed seed,int word_size,int match,int mismatch,int xdrop) {
    struct Owner {
        datamunge_algorithms_BlastExtensionTrace c{};
        ~Owner() { datamunge_algorithms_BlastExtensionTrace_free(&c); }
    } owner;
    base::check(datamunge_algorithms_blast_extend_trace(query.data(),query.size(),db.data(),db.size(),
        {seed.query_start,seed.db_start},word_size,match,mismatch,xdrop,&owner.c));
    const auto& c=owner.c;
    BlastExtensionTrace result;
    result.seed={c.seed.query_start,c.seed.db_start};
    result.hsp={c.hsp.query_start,c.hsp.db_start,c.hsp.length,c.hsp.score};
    result.steps.reserve(c.step_count);
    for (std::size_t k=0;k<c.step_count;++k) {
        const auto& s=c.steps[k];
        result.steps.push_back({s.left,s.query_position,s.db_position,s.delta,s.running_score,s.best_score,s.stopped});
    }
    return result;
}

std::vector<HSP> blast_search(const std::string& query,const std::string& db,
    int word_size,int match,int mismatch,int xdrop,int min_score) {
    datamunge_algorithms_HSP* hsps=nullptr;std::size_t count=0;
    base::check(datamunge_algorithms_blast_search(query.data(),query.size(),db.data(),db.size(),word_size,match,
        mismatch,xdrop,min_score,&hsps,&count));
    base::CBuffer<datamunge_algorithms_HSP> owned(hsps);
    std::vector<HSP> result;
    result.reserve(count);
    for (std::size_t k=0;k<count;++k) result.push_back({hsps[k].query_start,hsps[k].db_start,hsps[k].length,hsps[k].score});
    return result;
}
} // namespace datamunge::algorithms
