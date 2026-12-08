#pragma once
// dev_29_thermo: lifted-graph build with a dense (atom, image) node table.
//
// Same graph as thermal28::build_graph (centroid_lift off, binned neighbours):
// identical node order, depths, positions, SR/LR edges and edge order. Only
// the bookkeeping changes:
//   * node index: a dense table over (atom, image) with |image| <= s, where
//     s bounds every image the lifted graph can reach (was an unordered_map);
//   * neighbour keys are packed as 2*table index + (r < sr) in 32 bits; the
//     index is monotone in (atom, image), so the per-receiver sort is an
//     integer sort with the same order as the Key sort;
//   * cells of ~lr/4 with a per-cell minimum-distance cull for the LR search
//     (was cells of sr width, no cull): same neighbours, fewer pair tests;
//   * one reusable neighbour buffer and a CSR short-range adjacency (was a
//     vector per receiver and a vector<vector<Key>>);
//   * the LR neighbour search runs on SO3LR_CURRENT_GRAPH_THREADS host
//     threads (default: the rank's CPU affinity, at most 8), each over a
//     contiguous block of receivers; insertion stays sequential, in receiver
//     order, so the numbering is unchanged.
// SO3LR_CURRENT_FAST_GRAPH=0 restores the previous build.
// Included after exchange.hpp (inside its private namespace): no new system
// headers here; graph_policy.hpp, included before exchange.hpp, brings them.
#include "live_graph.hpp"
namespace thermal28 {
inline Graph build_graph_dense(const std::vector<double>& R,const std::vector<std::int64_t>& species,const std::array<double,3>& L,
    const std::vector<int>& owner,int rank,int ranks,double sr_cutoff,double lr_cutoff,int threads=1){
  const auto n=species.size();
  if(!n||n>so3lr::thermal::current_atom_limit||R.size()!=3*n)throw std::runtime_error("current graph physical atom capacity");
  if(!std::isfinite(sr_cutoff)||!std::isfinite(lr_cutoff)||sr_cutoff<=0.||lr_cutoff<sr_cutoff)
    throw std::runtime_error("current graph cutoff");
  const double sr2=sr_cutoff*sr_cutoff,lr2=lr_cutoff*lr_cutoff;
  const std::size_t node_limit=100000,edge_limit=2000000;
  for(int a=0;a<3;++a)if(!std::isfinite(L[a])||L[a]<16.)throw std::runtime_error("current backend needs box lengths >=16A");
  for(std::size_t i=0;i<R.size();++i)if(!std::isfinite(R[i])||R[i]<0.||R[i]>=L[i%3])throw std::runtime_error("graph needs wrapped coordinates");
  const bool partitioned=rank!=-1||ranks!=0||!owner.empty();
  if(partitioned){
    if(owner.size()!=n||rank<0||rank>=ranks)throw std::runtime_error("topology owner/rank shape");
    for(auto r:owner)if(r<0||r>=ranks)throw std::runtime_error("topology owner outside world");
  }
  // Image bound: a node at depth d<=3 lies within lr+3*sr of a wrapped atom,
  // so its image along each axis satisfies |image| <= 1+ceil((lr+3 sr)/L).
  int s=1;for(int a=0;a<3;++a)s=std::max(s,1+int(std::ceil((lr_cutoff+3.*sr_cutoff)/L[a])));
  const std::size_t W=2*std::size_t(s)+1,W3=W*W*W;
  if(2*n*W3>=(std::size_t(1)<<32))throw std::runtime_error("current dense graph table too large");
  std::vector<std::int32_t> index(n*W3,-1);
  const auto encode=[&](std::size_t j,int x,int y,int z)->std::size_t{
    if(x<-s||x>s||y<-s||y>s||z<-s||z>s)throw std::runtime_error("current graph image outside the dense table");
    return j*W3+(std::size_t(x+s)*W+std::size_t(y+s))*W+std::size_t(z+s);};
  Graph g;std::vector<std::uint32_t> atom;std::vector<Shift> image;
  atom.reserve(40000);image.reserve(40000);g.depth.reserve(40000);
  const auto insert=[&](std::size_t code,std::size_t j,const Shift& sh,int depth)->std::size_t{
    auto& slot=index[code];if(slot>=0)return std::size_t(slot);
    if(atom.size()>=node_limit)throw std::runtime_error("current lifted node capacity");
    slot=std::int32_t(atom.size());atom.push_back(std::uint32_t(j));image.push_back(sh);g.depth.push_back(depth);return std::size_t(slot);};
  for(std::size_t i=0;i<n;++i)insert(encode(i,0,0,0),i,Shift{0,0,0},0);
  // Cell list for the LR search. Cells of ~lr/4 with a minimum-distance cull
  // per cell (previous build: cells of sr width, no cull). The candidate set
  // shrinks; the neighbours found (r < lr) and their sorted order do not change.
  std::array<int,3> count{};std::array<double,3> width{};
  for(int a=0;a<3;++a){if(L[a]<=lr_cutoff)throw std::runtime_error("invalid periodic neighbor box");
    count[a]=std::max(1,int(std::floor(L[a]/std::max(2.,lr_cutoff/4.))));width[a]=L[a]/count[a];}
  const auto bin=[&](double x,int a){return int(std::floor(x/width[a]));};
  const std::size_t cells=std::size_t(count[0])*count[1]*count[2];
  std::vector<std::uint32_t> cell_start(cells+1,0),cell_atoms(n),cell_of(n);std::vector<double> cell_pos(3*n);
  for(std::size_t i=0;i<n;++i){std::array<int,3> c{};
    for(int a=0;a<3;++a)c[a]=std::min(count[a]-1,bin(R[3*i+a],a));
    cell_of[i]=std::uint32_t((std::size_t(c[0])*count[1]+c[1])*count[2]+c[2]);++cell_start[cell_of[i]+1];}
  for(std::size_t c=0;c<cells;++c)cell_start[c+1]+=cell_start[c];
  {std::vector<std::uint32_t> fill(cell_start.begin(),cell_start.end()-1);
   for(std::size_t i=0;i<n;++i){const auto k=fill[cell_of[i]]++;cell_atoms[k]=std::uint32_t(i);
     for(int a=0;a<3;++a)cell_pos[3*k+a]=R[3*i+a];}}
  const double cull=(lr_cutoff+1e-6)*(lr_cutoff+1e-6);
  // LR neighbour lists per receiver as packed keys 2*code+(r < sr), sorted:
  // the code order is the (atom, image) order of the previous Key sort.
  std::vector<std::vector<std::uint32_t>> block_hits(std::max(1,threads));std::vector<std::vector<std::uint32_t>> block_count(block_hits.size());
  std::vector<int> block_error(block_hits.size(),0);
  const auto split=[](int c,int count,int& w,int& sh){const int r=c%count;w=r<0?r+count:r;sh=(c-w)/count;};
  const auto gap=[](double x,double lo,double hi){return x<lo?lo-x:(x>hi?x-hi:0.);};
  int key_bits=1;while((std::uint64_t(1)<<key_bits)<std::uint64_t(2*n*W3))++key_bits;
  const auto search=[&](std::size_t b,std::size_t first,std::size_t last){
    std::vector<std::uint32_t> scratch;std::array<std::uint32_t,257> histogram{};
    // LSD radix sort of one receiver's keys (8-bit digits): same order as std::sort.
    const auto radix=[&](std::uint32_t* keys,std::size_t size){
      if(size<64){std::sort(keys,keys+size);return;}
      if(scratch.size()<size){scratch.resize(size);}
      std::uint32_t* in=keys;std::uint32_t* out=scratch.data();
      for(int shift=0;shift<key_bits;shift+=8){histogram.fill(0);
        for(std::size_t k=0;k<size;++k)++histogram[((in[k]>>shift)&255u)+1];
        for(int d=0;d<256;++d)histogram[d+1]+=histogram[d];
        for(std::size_t k=0;k<size;++k)out[histogram[(in[k]>>shift)&255u]++]=in[k];
        std::swap(in,out);}
      if(in!=keys)std::copy(in,in+size,keys);};
    auto& hits=block_hits[b];auto& counts=block_count[b];counts.assign(last-first,0);hits.reserve((last-first)*450);
    for(std::size_t i=first;i<last;++i){const std::size_t begin=hits.size();const double* ri=&R[3*i];
      std::array<int,3> lo{},hi{};for(int a=0;a<3;++a){lo[a]=bin(ri[a]-lr_cutoff,a);hi[a]=bin(ri[a]+lr_cutoff,a);}
      for(int x=lo[0];x<=hi[0];++x){const double gx=gap(ri[0],x*width[0],(x+1)*width[0]),gx2=gx*gx;if(gx2>cull)continue;
        int wx,sx;split(x,count[0],wx,sx);
        for(int y=lo[1];y<=hi[1];++y){const double gy=gap(ri[1],y*width[1],(y+1)*width[1]),gxy=gx2+gy*gy;if(gxy>cull)continue;
          int wy,sy;split(y,count[1],wy,sy);
          for(int z=lo[2];z<=hi[2];++z){const double gz=gap(ri[2],z*width[2],(z+1)*width[2]);if(gxy+gz*gz>cull)continue;
            int wz,sz;split(z,count[2],wz,sz);
            if(sx<-s||sx>s||sy<-s||sy>s||sz<-s||sz>s){block_error[b]=2;return;}
            const std::size_t cell=(std::size_t(wx)*count[1]+wy)*count[2]+wz;
            const double px=ri[0]-L[0]*sx,py=ri[1]-L[1]*sy,pz=ri[2]-L[2]*sz;
            const std::uint64_t image_code=(std::uint64_t(sx+s)*W+std::uint64_t(sy+s))*W+std::uint64_t(sz+s);
            const bool self_image=sx==0&&sy==0&&sz==0;
            for(auto k=cell_start[cell];k<cell_start[cell+1];++k){const auto j=cell_atoms[k];
              if(self_image&&j==i)continue;
              const double dx=px-cell_pos[3*k],dy=py-cell_pos[3*k+1],dz=pz-cell_pos[3*k+2],r2=dx*dx+dy*dy+dz*dz;
              if(r2<1e-10){block_error[b]=1;return;}
              if(r2<lr2)hits.push_back(std::uint32_t(2*(j*W3+image_code)+(r2<sr2?1:0)));
            }
          }
        }
      }
      radix(hits.data()+begin,hits.size()-begin);
      counts[i-first]=std::uint32_t(hits.size()-begin);
    }};
  const std::size_t blocks=block_hits.size(),chunk=(n+blocks-1)/blocks;
  if(blocks==1)search(0,0,n);
  else{std::vector<std::thread> pool;
    for(std::size_t b=0;b<blocks;++b){const auto first=std::min(n,b*chunk),last=std::min(n,(b+1)*chunk);
      pool.emplace_back(search,b,first,last);}
    for(auto& t:pool)t.join();}
  for(auto e:block_error){if(e==1)throw std::runtime_error("coincident periodic atoms");
    if(e==2)throw std::runtime_error("current graph image outside the dense table");}
  // Sequential insertion in receiver order (same numbering as before).
  std::vector<std::uint32_t> adj_start(n+1,0);std::vector<std::uint32_t> adj_j;std::vector<Shift> adj_shift;
  adj_j.reserve(n*48);adj_shift.reserve(n*48);
  std::size_t total=0;for(const auto& h:block_hits)total+=h.size();
  g.LS.reserve(partitioned?total/std::max(1,ranks)+total/8:total);g.LT.reserve(g.LS.capacity());
  for(std::size_t b=0;b<blocks;++b){const auto first=std::min(n,b*chunk);std::size_t cursor=0;
    for(std::size_t r=0;r<block_count[b].size();++r){const auto i=first+r;const bool own=!partitioned||owner[i]==rank;
      for(std::uint32_t q=0;q<block_count[b][r];++q,++cursor){const auto key=block_hits[b][cursor];const std::size_t code=key>>1;
        const auto j=code/W3;std::size_t rest=code-j*W3;const Shift sh{int(rest/(W*W))-s,int(rest/W%W)-s,int(rest%W)-s};
        const auto sender=insert(code,j,sh,0);++g.lr_edges;
        if(g.lr_edges>3000000)throw std::runtime_error("current real-space LR edge capacity");
        if(own){g.LS.push_back(sender);g.LT.push_back(i);}
        if(key&1u){adj_j.push_back(std::uint32_t(j));adj_shift.push_back(sh);}
      }
      adj_start[i+1]=std::uint32_t(adj_j.size());
    }
    std::vector<std::uint32_t>().swap(block_hits[b]);
  }
  g.nr=atom.size();g.roots=atom.size();
  g.S.reserve(partitioned?edge_limit/std::max(1,ranks):edge_limit/2);g.T.reserve(g.S.capacity());
  for(std::size_t cursor=0;cursor<atom.size();++cursor){const auto depth=g.depth[cursor];if(depth>=3)continue;
    const auto i=atom[cursor];const Shift base=image[cursor];const bool own=!partitioned||owner[i]==rank;
    for(auto e=adj_start[i];e<adj_start[i+1];++e){const auto j=adj_j[e];const auto& sh=adj_shift[e];
      const Shift next{base[0]+sh[0],base[1]+sh[1],base[2]+sh[2]};
      const auto sender=insert(encode(j,next[0],next[1],next[2]),j,next,depth+1);++g.sr_edges;
      if(g.sr_edges>edge_limit)throw std::runtime_error("current lifted SR edge capacity");
      if(own){g.S.push_back(sender);g.T.push_back(cursor);}
    }
  }
  const auto m=atom.size();g.pid.resize(m);g.Z.resize(m);g.P.resize(3*m);g.images.resize(3*m);
  for(std::size_t k=0;k<m;++k){const auto i=atom[k];g.pid[k]=i;g.Z[k]=species[i];
    for(int a=0;a<3;++a){g.P[3*k+a]=R[3*i+a]+L[a]*image[k][a];g.images[3*k+a]=image[k][a];}}
  return g;
}
}  // namespace thermal28
