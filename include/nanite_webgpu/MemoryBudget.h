#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
namespace nanite_webgpu {
// Shared lease ledger; no allocator, IO worker or native resource ownership.
class MemoryBudget {
 struct State {const std::uint64_t limit;std::atomic<std::uint64_t> used=0;explicit State(std::uint64_t n):limit(n){}};
 struct Lease {std::shared_ptr<State> state;std::uint64_t bytes;Lease(std::shared_ptr<State> s,std::uint64_t n):state(std::move(s)),bytes(n){}~Lease(){state->used.fetch_sub(bytes);}};
 std::shared_ptr<State> state;
public:
 explicit MemoryBudget(std::uint64_t limit):state(std::make_shared<State>(limit)){if(!limit||limit>(64ull<<20))throw std::invalid_argument("memory budget exceeds runtime ceiling");}
 std::shared_ptr<const void> TryReserve(std::uint64_t n)const {
  if(!n)return {};auto used=state->used.load();do{if(n>state->limit-used)return {};}while(!state->used.compare_exchange_weak(used,used+n));
  try{return std::make_shared<Lease>(state,n);}catch(...){state->used.fetch_sub(n);throw;}
 }
 std::uint64_t Reserved()const{return state->used.load();}
};
}
