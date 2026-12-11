#pragma once
#include "GpuDrivenGeometry.h"

namespace nanite_webgpu {
// Optional diagnostic schema 1: captured owner-thread values, never a render input.
// No later World/asset lookup is needed to interpret
// a completed GPU result, and logical identities never depend on native pointers.
struct GpuDiagnosticIdentity {
    std::uint64_t instance=0;
    std::uint64_t instanceGeneration=0,sourceGeneration=0,domain=0;
    std::string source;
    math::Mat4 world=math::Mat4::identity();
    std::vector<std::uint64_t> materials;
};
struct GpuDiagnosticInstance {
    GpuDiagnosticIdentity identity;
    std::vector<std::uint32_t> bundles,clusters;
    std::vector<float> projectedErrors;
    std::uint32_t visited=0,culled=0;
    std::vector<std::uint32_t> occludedBundles;
    std::vector<std::uint32_t> bundleVisibilityReasons; // aligned with complete bundles; runtime extension 1
    bool occlusionRejected=false;
    bool oracleChecked=false,oracleEqual=false,conservativeRefinement=false;
    bool residencyLimited=false;
    std::uint32_t residencyLimitedBundles=0;
};
struct GpuDiagnosticResult {
    std::uint64_t serial=0,epoch=0,deviceGeneration=0,bytes=0;
    cpu::Digest geometryIdentity{};
    cpu::Digest pageDirectoryIdentity{};
    std::uint64_t residencyGeneration=0;
    SelectionView view;
    SelectionPolicy policy;
    bool frustumDisabled=false;
    std::vector<GpuDiagnosticInstance> instances;
    std::vector<std::uint32_t> arguments,mappings;
    std::uint64_t triangles=0,activeBatches=0,visited=0;
    bool occlusionApplied=false;
    bool occlusionCountersAvailable=false;
    std::uint64_t occlusionTestedBundles=0,occlusionRejectedBundles=0,occlusionRejectedInstances=0;
    std::uint64_t occluderPrepassTriangles=0;
    std::uint64_t occlusionUncertainBundles=0,occlusionIncompleteCoverageBundles=0;
    double maximumProjectedError=0;
    std::string error;
};
// At most 4 live buffers / 16 MiB staging (including queue-retained generations)
// are admitted by HardwareRuntime. Allocation scopes must finish before copies. There is
// no wait loop. Copy commands precede rendering; mapping starts only after submit.
// Callbacks touch independent atomic flags, never this object or renderer state.
class GpuDiagnosticReadback {
public:
    static constexpr std::uint64_t StorageBytes=4ull<<20;
    static std::shared_ptr<GpuDiagnosticReadback> Create(WGPUDevice);
    bool AllocationReady() const {return allocation->completed.load(std::memory_order_acquire)==ErrorScopeCount && !allocation->failed.load();}
    bool AllocationFailed() const {return allocation->failed.load();}
    void Encode(WGPUCommandEncoder,
        const GpuDrivenFrame&,std::vector<GpuDiagnosticIdentity>,const SelectionView&,
        const SelectionPolicy&,bool disableFrustum,std::uint64_t epoch,std::uint64_t serial);
    // Refresh after current-frame visibility, before the color pass. Optional
    // copy only; no CPU visibility dependency or callback-side registry access.
    void RefreshRasterResult(WGPUCommandEncoder,const GpuDrivenFrame&,WGPUBuffer mask);
    ~GpuDiagnosticReadback();
    void Submitted();
    bool Ready() const;
    GpuDiagnosticResult Resolve(); // owner, once, after Ready; includes bounded oracle work
    GpuDiagnosticResult captured;
private:
    friend class GpuFramePool;
    GpuDiagnosticReadback()=default;
    struct State {std::atomic<bool> done=false,success=false;};
    std::shared_ptr<State> state=std::make_shared<State>();
    std::shared_ptr<GpuAllocationStatus> allocation=std::make_shared<GpuAllocationStatus>();
    std::thread::id owner=std::this_thread::get_id();
    WGPUBuffer staging=nullptr;
    bool submitted=false,resolved=false;
    std::uint64_t selectionBytes=0,argumentBytes=0;
    std::uint64_t maskBytes=0;
    GpuFramePlan plan;
    std::shared_ptr<const GpuDrivenGeometry> geometry;
};
}
