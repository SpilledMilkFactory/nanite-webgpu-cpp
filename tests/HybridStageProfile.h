#pragma once
// Explicit diagnostic replay of captured immutable GPU work. Never a production
// stage split or promotion trial. Cumulative shader variants retain observable
// results but compiler liveness changes are an acknowledged measurement bias.
#include <filesystem>
#include <fstream>

template<class Device>
void hybridStageProfile(Device& d, const nanite_webgpu::HybridShaderSources& source,
                        WGPUBindGroupLayout layout, WGPUPipelineLayout pipelineLayout) {
    const char* capture=std::getenv("DWARF_VG_PROFILE_CAPTURE");
    const char* output=std::getenv("DWARF_VG_PROFILE_OUTPUT");
    check(capture && output,"profile requires capture and new output path");
    const std::filesystem::path destination(output);
    check(!std::filesystem::exists(destination),"profile refuses to overwrite evidence");
    std::filesystem::create_directories(destination);
    std::array<const char*,8> names={"vertices","references","instances","visibility","arguments","parameters","records","hardware-work"};
    std::array<std::vector<std::uint32_t>,8> input;
    std::array<WGPUBuffer,8> buffers{};
    std::array<WGPUBindGroupEntry,8> entries{};
    std::uint64_t totalBytes=0;
    for(unsigned i=0;i<8;i++) {
        const auto path=std::filesystem::path(capture)/(std::string("diagnostic-")+names[i]+".bin");
        const auto size=std::filesystem::file_size(path);
        check(size>0 && size<=64ull*1024*1024 && size%4==0,"profile input outside bounded word layout");
        totalBytes+=size;check(totalBytes<=64ull*1024*1024,"aggregate diagnostic capture budget exceeded");
        input[i].resize(size/4);std::ifstream file(path,std::ios::binary);
        file.read(reinterpret_cast<char*>(input[i].data()),size);check(bool(file),"profile capture read failed");
        buffers[i]=d.buffer(size,(i==5?WGPUBufferUsage_Uniform:WGPUBufferUsage_Storage)|WGPUBufferUsage_CopyDst|WGPUBufferUsage_CopySrc);
        wgpuQueueWriteBuffer(d.queue,buffers[i],0,input[i].data(),size);
        entries[i].binding=i;entries[i].buffer=buffers[i];entries[i].size=size;
    }
    check(input[5].size()>=24 && input[5].size()<=64,"profile parameter layout mismatch (96-byte record with <=256-byte binding padding)");
    const auto batch=input[5][20];check(batch*4ull+3<input[4].size(),"profile batch outside captured arguments");
    const auto count=input[4][batch*4];check(count%3==0 && count>0,"profile empty/invalid triangle work");
    const auto start=input[4][batch*4+2],capacity=input[5][21];
    check(start%3==0 && start<=capacity && count<=capacity-start && count/3<=65536,"profile bounded reference/dispatch admission");
    check(std::uint64_t(capacity)*4<=input[1].size() && std::uint64_t(capacity/3)*84<=input[6].size(),"profile reference/record capacity mismatch");
    check(std::uint64_t(input[5][22])*14<=input[0].size() && std::uint64_t(input[5][23])*68<=input[2].size(),"profile vertex/instance capacity mismatch");
    check(input[5][16]*std::uint64_t(input[5][17])*8<=64ull*1024*1024,"profile visibility bounds");
    check(input[5][16]*std::uint64_t(input[5][17])*2<=input[3].size(),"profile visibility capture truncated");
    WGPUBindGroupDescriptor bg{};bg.layout=layout;bg.entryCount=8;bg.entries=entries.data();
    auto binding=wgpuDeviceCreateBindGroup(d.device,&bg);
    const auto recordBegin=source.raster.find(" if(polygon.eligible){for(var i=0u;i<polygon.count;i++){");
    const auto rasterBegin=source.raster.rfind(" if(!polygon.eligible){return;}");
    check(recordBegin!=std::string::npos && rasterBegin!=std::string::npos && recordBegin<rasterBegin,"profile shader contract changed");
    std::string recordsOnly=source.raster.substr(0,rasterBegin)+"\n}\n";
    std::string headerOnly=source.raster.substr(0,recordBegin)+"\n}\n";
    auto clipOnly=recordsOnly;
    auto admissionBegin=clipOnly.find(" if(out.count<3u){return out;}");
    const auto admissionEnd=clipOnly.find(" out.eligible=true;return out;",admissionBegin);
    check(admissionBegin!=std::string::npos && admissionEnd!=std::string::npos,"profile admission contract changed");
    clipOnly.erase(admissionBegin,admissionEnd-admissionBegin);
    auto transformOnly=clipOnly;
    const auto clipBegin=transformOnly.find(" for(var plane=0u;plane<6u;plane++) {");
    const auto clipEnd=transformOnly.find(" out.eligible=true;return out;",clipBegin);
    check(clipBegin!=std::string::npos && clipEnd!=std::string::npos,"profile clipping contract changed");
    transformOnly.erase(clipBegin,clipEnd-clipBegin);
    const std::array<std::pair<const char*,std::string>,5> variants={{{"transform-input",transformOnly},
        {"clip-record",clipOnly},{"admission-header",headerOnly},{"admission-record",recordsOnly},{"full-atomic-raster",source.raster}}};
    WGPUQuerySetDescriptor qd{};qd.type=WGPUQueryType_Timestamp;qd.count=2;
    auto queries=wgpuDeviceCreateQuerySet(d.device,&qd);
    auto results=d.buffer(256,WGPUBufferUsage_QueryResolve|WGPUBufferUsage_CopySrc);
    constexpr unsigned repetitions=128,samples=32,warmup=4;
    std::ofstream csv(destination/"stage-replay.csv");
    csv<<"variant,sample,repetitions,elapsed_ns,per_repetition_ms,triangles,dispatches\n";
    for(const auto& [name,code]:variants) {
        std::ofstream wgsl(destination/(std::string(name)+".wgsl"));wgsl<<code;wgsl.close();
        auto shader=d.shader(code);WGPUComputePipelineDescriptor pd{};pd.layout=pipelineLayout;
        pd.compute.module=shader;pd.compute.entryPoint={"hybrid_raster",13};auto pipeline=wgpuDeviceCreateComputePipeline(d.device,&pd);
        for(unsigned sample=0;sample<warmup+samples;sample++) {
            auto encoder=wgpuDeviceCreateCommandEncoder(d.device,nullptr);
            for(unsigned iteration=0;iteration<repetitions;iteration++) {
                WGPUPassTimestampWrites writes{};writes.querySet=queries;
                writes.beginningOfPassWriteIndex=iteration==0?0:WGPU_QUERY_SET_INDEX_UNDEFINED;
                writes.endOfPassWriteIndex=iteration+1==repetitions?1:WGPU_QUERY_SET_INDEX_UNDEFINED;
                WGPUComputePassDescriptor passDesc{};
                if(iteration==0 || iteration+1==repetitions)passDesc.timestampWrites=&writes;
                auto pass=wgpuCommandEncoderBeginComputePass(encoder,&passDesc);
                wgpuComputePassEncoderSetPipeline(pass,pipeline);wgpuComputePassEncoderSetBindGroup(pass,0,binding,0,nullptr);
                wgpuComputePassEncoderDispatchWorkgroups(pass,(count/3+63)/64,1,1);
                wgpuComputePassEncoderEnd(pass);wgpuComputePassEncoderRelease(pass);
            }
            wgpuCommandEncoderResolveQuerySet(encoder,queries,0,2,results,0);d.submit(encoder);
            const auto words=d.read(results);
            const auto first=std::uint64_t(words[0])+(std::uint64_t(words[1])<<32);
            const auto last=std::uint64_t(words[2])+(std::uint64_t(words[3])<<32);
            check(last>=first && !d.errors,"profile timestamp execution/validation failed");
            if(sample>=warmup)csv<<name<<','<<sample-warmup<<','<<repetitions<<','<<last-first<<','
                <<double(last-first)/repetitions/1e6<<','<<count/3<<','<<repetitions<<'\n';
        }
        std::cout<<"PROFILE "<<name<<" samples="<<samples<<" repetitions="<<repetitions<<'\n';
        wgpuComputePipelineRelease(pipeline);wgpuShaderModuleRelease(shader);
    }
    check(bool(csv),"profile evidence write failed");
    wgpuBufferRelease(results);wgpuQuerySetRelease(queries);wgpuBindGroupRelease(binding);
    for(auto b:buffers)wgpuBufferRelease(b);
    std::cout<<"PASS diagnostic cumulative replay; NOT production-frame attribution or promotion\n";
}
