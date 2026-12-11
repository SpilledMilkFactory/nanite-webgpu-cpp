#include "nanite_webgpu/GpuMetadata.h"
#include <cstring>
#include <stdexcept>
namespace nanite_webgpu {
namespace {void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}}
std::vector<std::uint32_t> PackGpuMetadata(const GpuHierarchyPacking& p,std::span<const HardwareRange> ranges,
 std::span<const GpuPageMapping> maps,std::uint64_t generation,std::uint64_t vertexCount,std::uint64_t indexCount,const GraphicsLimits& limits){
 require(vertexCount<=UINT32_MAX&&indexCount<=UINT32_MAX,"GPU metadata addressability");
    const auto metadataBytes=32+p.bundles.size()*64ull+p.clusters.size()*4ull+ranges.size()*16ull+
        (maps.empty()?0ull:32+maps.size()*32ull);
    require(metadataBytes<=(32ull<<20) && metadataBytes<=limits.maxBufferSize && metadataBytes<=limits.maxStorageBufferBindingSize,
        "GPU immutable metadata admission before duplication");
    std::vector<std::uint32_t> words(8+p.bundles.size()*16+p.clusters.size()+ranges.size()*4);
    words[0]=p.bundles.size();words[1]=ranges.size();words[2]=p.capacity.primitiveIndices.size();
    words[3]=p.capacity.bundles;words[4]=8;words[5]=8+p.bundles.size()*16;words[6]=words[5]+p.clusters.size();words[7]=words.size();
    std::memcpy(words.data()+8,p.bundles.data(),p.bundles.size()*sizeof(GpuBundle));
    std::copy(p.clusters.begin(),p.clusters.end(),words.begin()+words[5]);
    std::memcpy(words.data()+words[6],ranges.data(),ranges.size()*sizeof(HardwareRange));
    if(!maps.empty()) {
        require(maps.size()==ranges.size() && generation,"GPU page snapshot shape");
        const auto at=words.size();words.resize(at+8+maps.size()*8);
        words[at]=0x37504756u;words[at+1]=1;words[at+2]=maps.size();
        words[at+3]=vertexCount;
        words[at+4]=indexCount;
        words[at+5]=std::uint32_t(generation);words[at+6]=std::uint32_t(generation>>32);
        for(unsigned c=0;c<maps.size();++c){const auto& m=maps[c];const auto& r=ranges[c];
            require(m.logical==c && m.indexCount==r.indexCount,"GPU page logical identity");
            if(m.slot!=UINT32_MAX)require(m.generation && m.generation==m.expectedGeneration && m.firstIndex==r.firstIndex &&
                m.vertexCount<=words[at+3] && m.firstVertex<=words[at+3]-m.vertexCount &&
                m.indexCount<=words[at+4] && m.firstIndex<=words[at+4]-m.indexCount,"GPU page physical range/generation");
        }
        std::memcpy(words.data()+at+8,maps.data(),maps.size()*sizeof(GpuPageMapping));words[7]=words.size();
    }
    return words;
}
}
