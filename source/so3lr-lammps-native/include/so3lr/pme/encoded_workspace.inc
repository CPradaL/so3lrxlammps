// Included in Workspace's public section. Numerical PME backends continue to
// consume the SAME uint64 sender/receiver views after this staging operation.
using EncodedView=Kokkos::View<unsigned long long*>;
std::size_t dev22_encoded_uploads=0,dev22_encoded_reuses=0,dev22_device_decodes=0;
bool dev22_encoded_mode=false;
std::size_t dev22_key_storage_bytes() const {
  std::size_t bytes=0;for(const auto &entry:dev22_key_pool_)bytes+=entry.second.extent(0)*sizeof(unsigned long long);
  return bytes;
}
void update_encoded_pairs(const std::vector<unsigned long long>&keys,
                          std::size_t n,std::size_t generation) {
  const auto start=mark();
  if(dev22_encoded_mode&&dev9_epoch_.matches(n,keys.size(),generation)) {
    ++pair_reuses;++dev22_encoded_reuses;index_stage_ms=elapsed(start,mark());return;
  }
  if(!n||n>(~std::uint64_t(0))/n)throw std::runtime_error("dev22 invalid node/key bound");
  // Exactly one packed-key H2D copy. No per-pair host quotient/remainder or
  // temporary host sender/receiver arrays. Retain storage between rebuilds.
  auto encoded=acquire(dev22_key_pool_,"dev22_encoded_keys",keys.size());
  using HostKeys=Kokkos::View<const unsigned long long*,Kokkos::HostSpace,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  if(!keys.empty())Kokkos::deep_copy(encoded,HostKeys(keys.data(),keys.size()));
  dev9_candidates_i_=acquire(index_,"dev9_candidates_i",keys.size());
  dev9_candidates_j_=acquire(index_,"dev9_candidates_j",keys.size());
  dev9_active_i_=acquire(index_,"dev9_active_i",keys.size());
  dev9_active_j_=acquire(index_,"dev9_active_j",keys.size());
  const auto ci=dev9_candidates_i_,cj=dev9_candidates_j_;
  const std::uint64_t nodes=n;std::size_t invalid=0;Exec exec;
  Kokkos::parallel_reduce("dev22_decode_candidate_keys",Kokkos::RangePolicy<Exec>(exec,0,keys.size()),
    KOKKOS_LAMBDA(std::size_t p,std::size_t &bad) {
      const auto value=so3lr_pme::encoded::decode(encoded(p),nodes);
      if(!value.valid||(p>0&&encoded(p)<=encoded(p-1))){++bad;return;}
      ci(p)=value.first;cj(p)=value.second;
    },invalid);
  if(invalid) {
    dev9_epoch_.valid=false;dev9_active_count_=0;
    throw std::runtime_error("dev22 invalid/noncanonical encoded candidate keys");
  }
  dev9_epoch_.commit(n,keys.size(),generation);dev22_encoded_mode=true;
  ++pair_uploads;++dev22_encoded_uploads;++dev22_device_decodes;
  index_stage_ms=elapsed(start,mark());
}
private:
std::map<std::string,EncodedView> dev22_key_pool_;
public:
