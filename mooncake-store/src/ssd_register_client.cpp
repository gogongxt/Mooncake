#include "ssd_register_client.h"

#include <arpa/inet.h>

#include <cstdlib>
#include <stdexcept>

#include "config/nof_register_config.h"

namespace mooncake {

std::string BuildNoFEndpoint(const std::string &nqn, size_t nsid,
                             const std::string &traddr, size_t trsvcid,
                             const std::string &transport_type) {
    in6_addr ipv6{};
    const size_t scope_pos = traddr.find('%');
    const std::string address = traddr.substr(0, scope_pos);
    const bool is_ipv6 = inet_pton(AF_INET6, address.c_str(), &ipv6) == 1;
    std::string client_traddr = traddr;
    if (is_ipv6 && IN6_IS_ADDR_LINKLOCAL(&ipv6) &&
        scope_pos == std::string::npos) {
        const char *interface = std::getenv("MC_NOF_LINK_LOCAL_IF");
        if (interface == nullptr || *interface == '\0') {
            throw std::invalid_argument(
                "IPv6 link-local NoF registration requires "
                "MC_NOF_LINK_LOCAL_IF");
        }
        client_traddr += "%" + std::string(interface);
    }
    return "traddr:" + client_traddr + " trsvcid:" + std::to_string(trsvcid) +
           " subnqn:" + nqn + " trtype:" + transport_type +
           (is_ipv6 ? " adrfam:IPv6 ns:" : " adrfam:IPv4 ns:") +
           std::to_string(nsid);
}

NoFRegisterClient::NoFRegisterClient()
    : master_client_(generate_uuid(), nullptr) {}

NoFRegisterClient::~NoFRegisterClient() = default;

int NoFRegisterClient::set_register(const std::string &nqn, size_t nsid,
                                    const std::string &traddr, size_t trsvcid,
                                    uintptr_t base, size_t size,
                                    const std::string &master_server_addr) {
    LOG(INFO) << "Registering SSD: nqn=" << nqn << ",nsid=" << nsid
              << ",traddr=" << traddr << ",trsvcid=" << trsvcid
              << ",master=" << master_server_addr << ",base=" << base
              << ",size=" << size;

    auto err = master_client_.Connect(master_server_addr);
    if (err != ErrorCode::OK) {
        LOG(ERROR) << "Failed to connect to master";
        return OPERATION_FAILED;
    }

    const auto config = NoFRegisterConfig::FromEnvironment();

    std::string te_endpoint;
    try {
        te_endpoint =
            BuildNoFEndpoint(nqn, nsid, traddr, trsvcid, config.transport_type);
    } catch (const std::invalid_argument &error) {
        LOG(ERROR) << error.what();
        return OPERATION_FAILED;
    }

    NoFSegment segment;
    segment.base = base;
    segment.size = size;
    segment.id = generate_uuid();
    segment.name = te_endpoint;
    segment.te_endpoint = te_endpoint;
    auto mount_result = master_client_.MountNoFSegment(segment);
    if (!mount_result) {
        LOG(ERROR) << "mount_segment_to_master_failed ";
        return OPERATION_FAILED;
    }

    return OPERATION_OK;
}

int NoFRegisterClient::set_unregister_by_endpoint(
    const std::string &nqn, size_t nsid, const std::string &traddr,
    size_t trsvcid, const std::string &master_server_addr) {
    LOG(INFO) << "Unregistering SSD by endpoint: nqn=" << nqn
              << ",nsid=" << nsid << ",traddr=" << traddr
              << ",trsvcid=" << trsvcid << ",master=" << master_server_addr;

    // Connect to master server
    auto err = master_client_.Connect(master_server_addr);
    if (err != ErrorCode::OK) {
        LOG(ERROR) << "Failed to connect to master: " << static_cast<int>(err);
        return OPERATION_FAILED;
    }

    const auto config = NoFRegisterConfig::FromEnvironment();

    // Use the same scoped endpoint as registration to find the exact segment.
    std::string te_endpoint;
    try {
        te_endpoint =
            BuildNoFEndpoint(nqn, nsid, traddr, trsvcid, config.transport_type);
    } catch (const std::invalid_argument &error) {
        LOG(ERROR) << error.what();
        return OPERATION_FAILED;
    }

    LOG(INFO) << "Built te_endpoint: " << te_endpoint;

    auto matching_segments_result =
        master_client_.GetNoFSegmentsByName(te_endpoint);
    if (!matching_segments_result) {
        LOG(ERROR) << "Failed to get NoF segments by name: "
                   << static_cast<int>(matching_segments_result.error());
        return OPERATION_FAILED;
    }

    std::vector<NoFSegmentOwnerInfo> matching_segments =
        matching_segments_result.value();
    LOG(INFO) << "Retrieved " << matching_segments.size()
              << " mounted NoF segments for te_endpoint";
    if (matching_segments.empty()) {
        LOG(ERROR) << "No segment found for te_endpoint: " << te_endpoint;
        return OPERATION_FAILED;
    }

    // Unmount all matching segments
    bool all_unmounted = true;
    for (const auto &segment : matching_segments) {
        LOG(INFO) << "Found matching segment: id=" << segment.segment_id
                  << ", owner_client_id=" << segment.client_id;
        MasterClient owner_master_client(segment.client_id, nullptr);
        err = owner_master_client.Connect(master_server_addr);
        if (err != ErrorCode::OK) {
            LOG(ERROR) << "Failed to connect owner master client for segment "
                       << segment.segment_id << ": " << static_cast<int>(err);
            all_unmounted = false;
            continue;
        }

        auto unmount_result =
            owner_master_client.UnmountNoFSegment(segment.segment_id);
        if (!unmount_result) {
            LOG(ERROR) << "Failed to unmount segment " << segment.segment_id
                       << ": " << static_cast<int>(unmount_result.error());
            all_unmounted = false;
        } else {
            LOG(INFO) << "Successfully unmounted segment " << segment.segment_id
                      << ", owner_client_id=" << segment.client_id;
        }
    }

    return all_unmounted ? OPERATION_OK : OPERATION_FAILED;
}

}  // namespace mooncake
