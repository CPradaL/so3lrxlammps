#pragma once
#include <cmath>
#include "so3lr/pme/settings.hpp"
#include <cstdlib>
#include "so3lr/pme/pair_upload_epoch.hpp"
#include <Kokkos_Core.hpp>
#define SO3LR_DEV22_HD KOKKOS_INLINE_FUNCTION
#include "so3lr/pme/encoded_pair_math.hpp"
#undef SO3LR_DEV22_HD
#define SO3LR_DEV9_HD KOKKOS_INLINE_FUNCTION
#include "so3lr/pme/active_pair_math.hpp"
#include <cufft.h>
#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace so3lr_pme::workspace {
// Owned by one Pair's PersistentCache, never process-global/static. Destroy
// before Kokkos/CUDA finalization. Sequential electrostatic and dispersion
// evaluations share mesh storage/plans; no concurrent use is supported.
class Workspace {
 public:
  using View=Kokkos::View<double*>;
  using Index=Kokkos::View<std::uint64_t*>;
  using Complex=Kokkos::View<cufftDoubleComplex*>;
  using Exec=Kokkos::DefaultExecutionSpace;
  Settings settings;
  Workspace()=default;
  Workspace(const Workspace&)=delete;
  Workspace& operator=(const Workspace&)=delete;
  ~Workspace() {
    // Pair destruction happens while the execution space is still alive.
    if (Kokkos::is_initialized()) Exec().fence();
    destroy_plans();
  }

  View values(const char*name,const std::vector<double>&v) {
    auto out=real(name,v.size());
    using Host=Kokkos::View<const double*,Kokkos::HostSpace,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    if (!v.empty()) Kokkos::deep_copy(out,Host(v.data(),v.size()));
    return out;
  }
  Index indices(const char*name,const std::vector<std::uint64_t>&v) {
    auto out=acquire(index_,name,v.size());
    using Host=Kokkos::View<const std::uint64_t*,Kokkos::HostSpace,Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    if (!v.empty()) Kokkos::deep_copy(out,Host(v.data(),v.size()));
    return out;
  }
  View real(const char*name,std::size_t n) { return acquire(real_,name,n); }
  Complex complex(const char*name,std::size_t n) { return acquire(complex_,name,n); }

  void prepare_fft(const int*shape,cudaStream_t stream) {
    int device=-1;
    if (cudaGetDevice(&device)!=cudaSuccess) throw std::runtime_error("dev7 cudaGetDevice failed");
    if (device_!=-1 && device_!=device) throw std::runtime_error("dev7 Pair workspace cannot change CUDA device");
    const std::array<int,3> next{shape[0],shape[1],shape[2]};
    if (forward_ && backward_ && next==shape_) {
      checked(cufftSetStream(forward_,stream),"reuse forward stream");
      checked(cufftSetStream(backward_,stream),"reuse backward stream");
      ++fft_pair_hits; return;
    }
    Exec().fence(); destroy_plans(); device_=device; shape_=next;
    const auto start=std::chrono::steady_clock::now();
    try {
      checked(cufftPlan3d(&forward_,shape[0],shape[1],shape[2],CUFFT_D2Z),"create forward plan");
      checked(cufftPlan3d(&backward_,shape[0],shape[1],shape[2],CUFFT_Z2D),"create backward plan");
      checked(cufftSetStream(forward_,stream),"set forward stream");
      checked(cufftSetStream(backward_,stream),"set backward stream");
    } catch (...) { destroy_plans(); throw; }
    ++fft_pair_builds;
    planning_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  }
  cufftHandle forward() const { return forward_; }
  cufftHandle backward() const { return backward_; }
  std::size_t fft_pair_builds=0,fft_pair_hits=0,buffer_growths=0,buffer_bytes=0;
  double planning_ms=0.;

  using Clock=std::chrono::steady_clock;
  using Mark=Clock::time_point;
  std::size_t dev10_electro_delta_calls=0,dev10_electro_real_passes=0;
  std::size_t dev10_electro_real_reductions=0,dev10_dispersion_real_reductions=0;
  struct BackendTiming {
    double upload_ms=0.,real_ms=0.,assignment_fft_ms=0.,spectral_inverse_ms=0.,gather_download_ms=0.;
  };
  BackendTiming electro_timing,dispersion_timing;
  std::size_t dev19_electro_calls=0,dev19_dispersion_calls=0;
  std::size_t dev19_electro_reductions=0,dev19_dispersion_reductions=0;
  std::size_t dev19_electro_mesh_passes=0,dev19_dispersion_mesh_passes=0;
  double dev19_electro_spectral_ms=0.,dev19_dispersion_spectral_ms=0.;
  static bool dev19_fused_spectral() {
    const char *value=std::getenv("SO3LR_PME_FUSED_SPECTRAL");
    if(!value||std::string(value)=="1")return true;
    if(std::string(value)=="0")return false;
    throw std::runtime_error("dev19 spectral policy must be0 or1");
  }
  std::size_t pair_uploads=0,pair_reuses=0,active_refreshes=0;
  double index_stage_ms=0.,active_refresh_ms=0.;
  void begin_frame(bool profile) {
    dev9_profile_=profile; electro_timing={}; dispersion_timing={};
    index_stage_ms=active_refresh_ms=0.;
  }
  Mark mark() const { if(dev9_profile_) Exec().fence(); return Clock::now(); }
  static double elapsed(Mark a,Mark b) { return std::chrono::duration<double,std::milli>(b-a).count(); }

#include "so3lr/pme/encoded_workspace.inc"

  void update_pairs(const std::vector<std::pair<std::size_t,std::size_t>>&pairs,
                    std::size_t n,std::size_t generation) {
    const auto start=mark();
    if (!dev22_encoded_mode && dev9_epoch_.matches(n,pairs.size(),generation)) {
      ++pair_reuses; index_stage_ms=elapsed(start,mark()); return;
    }
    if (!n) throw std::runtime_error("dev9 empty owned frame");
    std::vector<std::uint64_t> i(pairs.size()),j(pairs.size());
    for(std::size_t p=0;p<pairs.size();++p) {
      const auto [a,b]=pairs[p];
      if (!(a<b && b<n)) throw std::runtime_error("dev9 invalid unique owned pair");
      i[p]=a; j[p]=b;
    }
    dev9_candidates_i_=indices("dev9_candidates_i",i);
    dev9_candidates_j_=indices("dev9_candidates_j",j);
    dev9_active_i_=acquire(index_,"dev9_active_i",pairs.size());
    dev9_active_j_=acquire(index_,"dev9_active_j",pairs.size());
    dev9_epoch_.commit(n,pairs.size(),generation); dev22_encoded_mode=false; ++pair_uploads;
    index_stage_ms=elapsed(start,mark());
  }
  void refresh_active(const std::vector<double>&positions,
                      const std::array<double,3>&lengths,double cutoff) {
    const auto start=mark();
    if (!dev9_epoch_.valid || positions.size()!=3*dev9_epoch_.nodes || !(cutoff>0.) || !std::isfinite(cutoff))
      throw std::runtime_error("dev9 active frame contract");
    for(double L:lengths) if(!std::isfinite(L) || !(L>2.*cutoff)) throw std::runtime_error("dev9 cell contract");
    for(double v:positions) if(!std::isfinite(v)) throw std::runtime_error("dev9 nonfinite position");
    dev9_positions_=values("dev9_positions",positions);
    const auto R=dev9_positions_; const auto ci=dev9_candidates_i_,cj=dev9_candidates_j_;
    const auto ai=dev9_active_i_,aj=dev9_active_j_;
    const double lx=lengths[0],ly=lengths[1],lz=lengths[2];
    std::size_t active=0; Exec exec;
    // Stable compaction preserves candidate order, but membership is recomputed
    // from current coordinates/cell on EVERY force call, including cache hits.
    Kokkos::parallel_scan("dev9_compact_active_pairs",Kokkos::RangePolicy<Exec>(exec,0,dev9_epoch_.pairs),
      KOKKOS_LAMBDA(std::size_t p,std::size_t &offset,bool final) {
        const bool inside=so3lr_pme::active::inside_cutoff(
          R(3*ci(p))-R(3*cj(p)),R(3*ci(p)+1)-R(3*cj(p)+1),R(3*ci(p)+2)-R(3*cj(p)+2),lx,ly,lz,cutoff);
        if(final && inside) { ai(offset)=ci(p); aj(offset)=cj(p); }
        if(inside) ++offset;
      },active);
    dev9_active_count_=active; ++active_refreshes;
    active_refresh_ms=elapsed(start,mark());
  }
  std::size_t active_count() const { return dev9_active_count_; }
  std::size_t candidate_count() const { return dev9_epoch_.pairs; }
  void require_frame(std::size_t n) const {
    if(!active_refreshes || !dev9_epoch_.valid || n!=dev9_epoch_.nodes)
      throw std::runtime_error("dev9 backend has no refreshed shared frame");
  }
  View current_positions() const { return dev9_positions_; }
  Index active_sender() const { return Kokkos::subview(dev9_active_i_,std::make_pair(std::size_t(0),dev9_active_count_)); }
  Index active_receiver() const { return Kokkos::subview(dev9_active_j_,std::make_pair(std::size_t(0),dev9_active_count_)); }

 private:
  so3lr_pme::active::PairUploadEpoch dev9_epoch_;
  Index dev9_candidates_i_,dev9_candidates_j_,dev9_active_i_,dev9_active_j_;
  View dev9_positions_;
  std::size_t dev9_active_count_=0;
  bool dev9_profile_=false;
 public:

 private:
  template<class T> T acquire(std::map<std::string,T>&pool,const char*name,std::size_t n) {
    auto &storage=pool[std::string(name)];
    if (storage.extent(0)<n) {
      const auto old=storage.extent(0);
      const auto capacity=n+n/10+32;
      storage=T(std::string("dev7_")+name,capacity);
      ++buffer_growths;
      buffer_bytes+=(capacity-old)*sizeof(typename T::value_type);
    }
    return Kokkos::subview(storage,std::make_pair(std::size_t(0),n));
  }
  static void checked(cufftResult r,const char*where) {
    if (r!=CUFFT_SUCCESS) throw std::runtime_error(std::string("dev7 ")+where+" cuFFT="+std::to_string(r));
  }
  void destroy_plans() noexcept {
    if (forward_) cufftDestroy(forward_);
    if (backward_) cufftDestroy(backward_);
    forward_=backward_=0;
  }
  std::map<std::string,View> real_;
  std::map<std::string,Index> index_;
  std::map<std::string,Complex> complex_;
  cufftHandle forward_=0,backward_=0;
  std::array<int,3> shape_{};
  int device_=-1;
};
}
