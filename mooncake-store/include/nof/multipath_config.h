#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace mooncake {

// Optional endpoint expansion for NVMe-oF/RDMA-CM over several interfaces.
// Each logical NoF segment still has one registered endpoint; the initiator
// expands that endpoint into independent controllers and queue pairs.
// Empty target/source lists mean the original single-controller behavior.
// Invalid means an explicitly requested multipath configuration is malformed;
// callers must reject it instead of silently falling back to one path.
struct NofMultipathConfig {
    bool valid = true;
    std::vector<std::string> target_addresses;
    std::vector<std::string> source_addresses;
    uint64_t max_paths = 0;
};

NofMultipathConfig NofMultipathConfigFromEnvironment();

class NofMultipathEnvironment {
   public:
    NofMultipathEnvironment();
    bool MatchesCurrent() const;

   private:
    std::string targets_;
    std::string sources_;
    std::string max_paths_;
};

// Return the namespace-aware logical segment key for an SPDK transport string.
// Unlike spdk_nvme_transport_id, this includes NoF's ns:N extension.
std::string NofTransportSegmentKey(const std::string& transport_str);

// Expand only the traddr token of a complete SPDK transport string. The
// source address, when present, is kept separate from the transport string:
// SPDK's NVMe/RDMA initiator consumes it when resolving the RDMA-CM route.
// Returns an empty list if parsing fails or the target address has no match.
std::vector<std::string> ExpandNofTransportAddresses(
    const std::string& transport_str, const NofMultipathConfig& config);

// Supply a missing %interface suffix from the paired RDMA path address. Both
// target and source need the same scope when IPv6 link-local addresses are
// used for RDMA-CM. Existing explicit scopes are preserved.
std::string NofAddressScope(const std::string& scoped_address,
                            const std::string& reference_address);

}  // namespace mooncake
