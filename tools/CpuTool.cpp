#include "nanite_webgpu/GeometryPages.h"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace nanite_webgpu;
using namespace nanite_webgpu::cpu;
namespace {
void check(bool b,const char* m){if(!b)throw std::runtime_error(m);}
std::vector<std::byte> read(const std::filesystem::path& p){auto n=std::filesystem::file_size(p);check(n>=200&&n<=(256ull<<20),"artifact file budget");std::vector<std::byte> b(n);std::ifstream f(p,std::ios::binary);f.read(reinterpret_cast<char*>(b.data()),b.size());check(bool(f),"read failed");return b;}
void write(const std::filesystem::path& p,std::span<const std::byte> b){check(!std::filesystem::exists(p),"output exists; choose a new path");auto stage=p;stage+=".staging";check(!std::filesystem::exists(stage),"staging path exists");struct Cleanup{std::filesystem::path p;~Cleanup(){std::error_code ec;std::filesystem::remove(p,ec);}}cleanup{stage};std::ofstream f(stage,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());f.close();check(bool(f),"write failed");std::filesystem::rename(stage,p);}
}
int main(int argc,char** argv)try{
 check(argc>=3,"usage: nanite_cpu_tool inspect INPUT.vgc | cook-grid N NEW.vgc | pages INPUT.vgc NEW.vgpages");
 const std::string mode=argv[1];
 if(mode=="inspect") {check(argc==3,"inspect takes one input");auto a=ReadArtifact(read(argv[2]));std::cout<<"format="<<ArtifactFormatVersion<<" layout="<<ArtifactLayoutVersion<<" clusters="<<a.geometry->clusters.size()<<" roots="<<a.geometry->roots.size()<<" key="<<Hex(a.key)<<'\n';}
 else if(mode=="pages") {check(argc==4,"pages needs input and new output");auto s=ReadPagedSource(read(argv[2]));auto archive=SerializePagedGeometry(*s);auto prefix=PagedHeaderBytes+s->Artifact().geometry->clusters.size()*PageDirectoryEntryBytes;auto d=ReadPagedDirectory(std::span(archive).first(prefix),archive.size(),s);for(const auto&e:d->Pages())DecodeGeometryPage(*d,e.id,std::span(archive).subspan(e.offset,e.compressedBytes));write(argv[3],archive);std::cout<<"validated_pages="<<d->Pages().size()<<'\n';}
 else if(mode=="cook-grid") {check(argc==4,"cook-grid needs size and new output");std::size_t parsed=0;auto n=std::stoul(argv[2],&parsed);check(parsed==std::string(argv[2]).size()&&n>=2&&n<=64,"grid size must be 2..64");Mesh m;m.name="procedural-grid";for(unsigned y=0;y<=n;++y)for(unsigned x=0;x<=n;++x){Vertex v;v.position={float(x)/n,float(y)/n,float(x*x+y*y)/float(n*n*4)};v.normal={0,0,1};m.vertices.push_back(v);}for(unsigned y=0;y<n;++y)for(unsigned x=0;x<n;++x){auto a=std::uint32_t(y*(n+1)+x);m.indices.insert(m.indices.end(),{a,a+1,a+std::uint32_t(n)+2,a,a+std::uint32_t(n)+2,a+std::uint32_t(n)+1});}m.primitives={{0,std::uint32_t(m.indices.size()),0}};auto r=CookMesh(m);check(bool(r),r.error.c_str());write(argv[3],SerializeArtifact(SourceInfo{},*r.hierarchy));std::cout<<"cooked_triangles="<<m.indices.size()/3<<'\n';}
 else throw std::runtime_error("unknown command");return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
