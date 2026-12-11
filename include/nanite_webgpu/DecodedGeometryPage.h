#pragma once
#include "GeometryPages.h"
namespace nanite_webgpu::cpu {
class DecodedGeometryPage {
public:
 static std::shared_ptr<const DecodedGeometryPage> Decode(std::shared_ptr<const PagedDirectory> directory,
     std::uint32_t id,std::span<const std::byte> compressed,std::shared_ptr<const void> admission={},
     std::uint64_t decodedBudget=PageByteLimit) {
  if(!directory)throw std::invalid_argument("missing page directory");
  auto page=std::shared_ptr<DecodedGeometryPage>(new DecodedGeometryPage);
  page->bytes=DecodeGeometryPage(*directory,id,compressed,decodedBudget);
  page->directory=std::move(directory);page->id=id;page->admission=std::move(admission);return page;
 }
 std::uint32_t Id()const noexcept{return id;}
 const std::vector<std::byte>& Bytes()const noexcept{return bytes;}
 const PagedDirectory& Directory()const noexcept{return *directory;}
private:
 DecodedGeometryPage()=default;
 std::shared_ptr<const PagedDirectory> directory;std::shared_ptr<const void> admission;
 std::uint32_t id=0;std::vector<std::byte> bytes;
};
}
