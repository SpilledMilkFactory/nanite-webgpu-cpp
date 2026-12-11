#pragma once
#include "nanite_webgpu/HardwarePacking.h"
#include "nanite_webgpu/GeometryArtifact.h"
#include <webgpu/webgpu.h>
#include <thread>

namespace nanite_webgpu {
namespace cpu {class PagedDirectory;}
class HardwareGeometry {
    // Retain the exact published CPU revision AND its memory-admission lease,
    // not only the hierarchy payload, through graphics/GPU retirement.
    std::shared_ptr<const void> cpuOwner;
public:
    ~HardwareGeometry();
    HardwareGeometry(const HardwareGeometry&)=delete;
    HardwareGeometry& operator=(const HardwareGeometry&)=delete;
    static std::shared_ptr<const HardwareGeometry> Upload(WGPUInstance,WGPUDevice,WGPUQueue,
        const cpu::GeometryArtifact&,std::uint64_t maxBytes,std::uint64_t deviceGeneration,
        std::shared_ptr<const void> cpuRevisionOwner={},const math::Mat4& coordinateBasis=math::Mat4::identity());
    WGPUBuffer vertices=nullptr,indices=nullptr;
    std::vector<HardwareRange> ranges;
    math::Mat4 sourceToRender=math::Mat4::identity();
    std::shared_ptr<const cpu::Hierarchy> hierarchy;
    cpu::Digest identity{};
    std::uint64_t bytes=0,deviceGeneration=0;
    std::vector<GpuPageMapping> pageMappings; // empty for legacy all-resident geometry
    std::uint64_t residencyGeneration=0;
    cpu::Digest pageDirectoryIdentity{};
    std::shared_ptr<const cpu::PagedDirectory> pagedDirectory;
    std::shared_ptr<const void> arenaAdmission;
private:
    friend class GpuPageArena;
    HardwareGeometry():owner(std::this_thread::get_id()){}
    std::thread::id owner;
};
}
