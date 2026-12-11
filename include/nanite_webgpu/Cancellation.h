#pragma once
#include <stop_token>
namespace nanite_webgpu {
// Caller-owned cancellation, synchronous polling, no hidden worker pool.
class CancellationToken {
 std::stop_token token_; const void* context_=nullptr; bool(*poll_)(const void*)noexcept=nullptr;
public:
 CancellationToken()=default;
 explicit CancellationToken(std::stop_token token):token_(token){}
 CancellationToken(const void* context,bool(*poll)(const void*)noexcept):context_(context),poll_(poll){}
 bool IsCancellationRequested()const noexcept{return token_.stop_requested()||(poll_&&poll_(context_));}
};
class CancellationSource {
 std::stop_source source_;
public:
 void Cancel()noexcept{source_.request_stop();}
 CancellationToken Token()const noexcept{return CancellationToken(source_.get_token());}
};
}
