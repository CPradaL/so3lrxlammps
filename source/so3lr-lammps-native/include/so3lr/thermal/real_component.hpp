#pragma once
#include "real_pair.hpp"
#include "so3lr/so3lr_repulsion_setup.hpp"
namespace {
struct RealResult {
  std::vector<double> U, F, C, head_response;
  std::vector<std::size_t> local_nodes;
  std::vector<int> response_counts;
  std::size_t response_accumulator_elements = 0;
  std::size_t response_collectives = 0;
};

KOKKOS_INLINE_FUNCTION std::size_t real_response_index(bool owner_reduced,
    std::size_t node, std::size_t nodes, int head, int row)
{
  return owner_reduced ? 12 * node + 4 * head + row : (4 * head + row) * nodes + node;
}

RealResult real_component(const so3lr::NativeModel& model,const so3lr::So3lrRepulsion& rep,
    const std::vector<double>& R,const std::vector<double>& P,const std::vector<std::int64_t>& Z,
    const std::vector<std::size_t>& physical,const std::vector<std::size_t>& srS,const std::vector<std::size_t>& srT,
    const std::vector<std::size_t>& lrS,const std::vector<std::size_t>& lrT,const std::vector<int>& owner,
    const std::vector<double>& q,const std::vector<double>& a,const std::vector<double>& c,
    const std::vector<int>& node_owner, bool owner_reduced,
    const so3lr::thermal::CurrentParameters& p){
  const auto n=R.size()/3,m=Z.size();std::vector<std::size_t> ls,lt;
  std::unique_ptr<so3lr::thermal::RealResponseLayout> layout;
  Indices response_slots;
  if (owner_reduced) {
    layout = std::make_unique<so3lr::thermal::RealResponseLayout>(node_owner, rank_id, rank_count);
    response_slots = Indices("real_response_slots", m);
    upload(response_slots, layout->slots);
  }
  for(std::size_t e=0;e<lrS.size();++e)if(owner[lrT[e]]==rank_id){ls.push_back(lrS[e]);lt.push_back(lrT[e]);}
  Integers zz("27_lr_Z",m);Indices s("27_lr_s",ls.size()),t("27_lr_t",lt.size()),pid("27_pid",m);
  Values pos("27_positions",P.size()),roots("27_R",R.size()),qq("27_q",m),aa("27_a",m),cc("27_c",m);
  upload(zz,Z);upload(s,ls);upload(t,lt);upload(pid,physical);upload(pos,P);upload(roots,R);upload(qq,q);upload(aa,a);upload(cc,c);
  const auto& at=model.tensor("physical.reference_alphas");const auto& ct=model.tensor("physical.reference_c6");
  std::vector<double> av(at.shape[0]),cv(ct.shape[0]);for(std::size_t i=0;i<av.size();++i)av[i]=model.float64(at,i);for(std::size_t i=0;i<cv.size();++i)cv[i]=model.float64(ct,i);
  Values ar("27_alpha_ref",av.size()),cr("27_c6_ref",cv.size());upload(ar,av);upload(cr,cv);
  Values U("27_real_U",3*n),F("27_real_F",3*n),C("27_real_C",9*n),head_response("real_head_response",12*m);
  for(auto v:{U,F,C,head_response})Kokkos::deep_copy(v,0.);
  Kokkos::parallel_for("dev27_owned_real_energy_force_current_seeds",Kokkos::RangePolicy<>(0,ls.size()),KOKKOS_LAMBDA(std::size_t edge){
    const auto i=t(edge),j=s(edge),pj=pid(j);double d[3],r2=0.;for(int b=0;b<3;++b){d[b]=pos(3*i+b)-pos(3*j+b);r2+=d[b]*d[b];}const double r=::sqrt(r2);
    double kernel,dk;so3lr_pme::real_kernel(r,p.charge_width,p.electro_smear,p.electro_cuton,p.long_cutoff,true,kernel,dk);
    const double eq=.5*14.399645351950548*qq(i)*qq(j)*kernel;
    const auto ed=real27::dispersion(r,aa(i),aa(j),cc(i),cc(j),ar(zz(i)-1),ar(zz(j)-1),cr(zz(i)-1),cr(zz(j)-1),
        p.dispersion_smear,p.dispersion_cuton,p.long_cutoff);
    Kokkos::atomic_add(&U(n+i),eq);Kokkos::atomic_add(&U(2*n+i),ed.v);
    const double radial=.5*14.399645351950548*qq(i)*qq(j)*dk+ed.d[0];
    for(int b=0;b<3;++b){double f=radial*d[b]/r;Kokkos::atomic_add(&F(3*i+b),-f);Kokkos::atomic_add(&F(3*pj+b),f);
      for(int a=0;a<3;++a)Kokkos::atomic_add(&C(9*pj+3*a+b),-d[a]*f);}
    const auto ri = owner_reduced ? response_slots(i) : i;
    const auto rj = owner_reduced ? response_slots(j) : j;
    for(int k=0;k<4;++k){const double weight=k?roots(3*i+k-1):1.;
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,ri,m,0,k)),weight*.5*14.399645351950548*qq(j)*kernel);
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,rj,m,0,k)),weight*.5*14.399645351950548*qq(i)*kernel);
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,ri,m,1,k)),weight*ed.d[1]);
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,rj,m,1,k)),weight*ed.d[2]);
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,ri,m,2,k)),weight*ed.d[3]);
      Kokkos::atomic_add(&head_response(real_response_index(owner_reduced,rj,m,2,k)),weight*ed.d[4]);}
  });Kokkos::fence();
  // Use the actual frozen NLH radial kernel; idle edge ranks join reductions.
  std::vector<std::size_t> rs,rt;std::vector<double> dist,vec;
  for(std::size_t e=0;e<srS.size();++e)if(srT[e]<n&&owner[srT[e]]==rank_id){rs.push_back(srS[e]);rt.push_back(srT[e]);double r2=0.;
    for(int b=0;b<3;++b){double d=P[3*srT[e]+b]-P[3*srS[e]+b];vec.push_back(d);r2+=d*d;}dist.push_back(std::sqrt(r2));}
  if(!rs.empty()){
    Indices ps("27_rep_s",rs.size()),pt("27_rep_t",rt.size());Values rr("27_rep_r",dist.size()),vv("27_rep_vec",vec.size());upload(ps,rs);upload(pt,rt);upload(rr,dist);upload(vv,vec);
    so3lr::PhysicalZblWorkspace ws(n,rs.size());so3lr::launch_so3lr_zbl_device(zz,n,rr,ps,pt,rep.parameters,ws,rep.nlh_a,rep.nlh_b);
    const auto energy=ws.edge_energy,rad=ws.edge_radial_gradient;
    Kokkos::parallel_for("dev27_owned_NLH_tally",Kokkos::RangePolicy<>(0,rs.size()),KOKKOS_LAMBDA(std::size_t e){
      const auto i=pt(e),j=pid(ps(e));Kokkos::atomic_add(&U(i),energy(e));
      for(int b=0;b<3;++b){const double f=rad(e)*vv(3*e+b)/rr(e);Kokkos::atomic_add(&F(3*i+b),-f);Kokkos::atomic_add(&F(3*j+b),f);
        for(int a=0;a<3;++a)Kokkos::atomic_add(&C(9*j+3*a+b),-vv(3*e+a)*f);}
    });Kokkos::fence();
  }
  RealResult result;
  result.U = sum(download(U));
  result.F = sum(download(F));
  result.C = sum(download(C));
  auto partial = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), head_response);
  result.response_accumulator_elements = head_response.extent(0);
  if (layout) {
    result.head_response = so3lr::thermal::reduce_real_response(partial.data(), *layout, rank_id, so3lr_thermal_world);
    result.local_nodes = std::move(layout->local_nodes);
    result.response_counts = std::move(layout->receive_counts);
    result.response_collectives = rank_count > 1;
  } else {
    result.response_counts.assign(rank_count, static_cast<int>(12*m));
    result.head_response.resize(12*m);
    // Keep the three original dense all-reductions as an A/B control.
    for (std::size_t head = 0; head < 3; ++head) {
      const auto offset = head * 4 * m;
      mpi(MPI_Allreduce(partial.data() + offset, result.head_response.data() + offset,
          static_cast<int>(4*m), MPI_DOUBLE, MPI_SUM, so3lr_thermal_world), "reduce dense real head response");
    }
    result.response_collectives = 3;
  }
  return result;
}
}
