#include "nof/multipath_config.h"

#include <glog/logging.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>

namespace mooncake {
namespace {

std::vector<std::string> SplitList(const char* raw) {
    std::vector<std::string> result;
    if (raw == nullptr) {
        return result;
    }
    std::istringstream input(raw);
    std::string item;
    while (std::getline(input, item, ',')) {
        const size_t first = item.find_first_not_of(" \t");
        if (first == std::string::npos) {
            continue;
        }
        const size_t last = item.find_last_not_of(" \t");
        result.emplace_back(item.substr(first, last - first + 1));
    }
    return result;
}

const char* EnvOrEmpty(const char* name) {
    const char* value = std::getenv(name);
    return value ? value : "";
}

}  // namespace

NofMultipathEnvironment::NofMultipathEnvironment()
    : targets_(EnvOrEmpty("MC_NOF_TARGET_ADDRS")),
      sources_(EnvOrEmpty("MC_NOF_SOURCE_ADDRS")),
      max_paths_(EnvOrEmpty("MC_NOF_MAX_PATHS")) {}

bool NofMultipathEnvironment::MatchesCurrent() const {
    return targets_ == EnvOrEmpty("MC_NOF_TARGET_ADDRS") &&
           sources_ == EnvOrEmpty("MC_NOF_SOURCE_ADDRS") &&
           max_paths_ == EnvOrEmpty("MC_NOF_MAX_PATHS");
}

NofMultipathConfig NofMultipathConfigFromEnvironment() {
    NofMultipathConfig config;
    config.target_addresses = SplitList(std::getenv("MC_NOF_TARGET_ADDRS"));
    config.source_addresses = SplitList(std::getenv("MC_NOF_SOURCE_ADDRS"));
    if (const char* raw = std::getenv("MC_NOF_MAX_PATHS")) {
        const std::string value(raw);
        uint64_t parsed = 0;
        const auto result =
            std::from_chars(value.data(), value.data() + value.size(), parsed);
        if (result.ec != std::errc{} ||
            result.ptr != value.data() + value.size() || parsed == 0) {
            LOG(WARNING) << "Invalid MC_NOF_MAX_PATHS=" << raw
                         << "; using all configured paths";
        } else {
            config.max_paths = parsed;
        }
    }
    if (config.max_paths != 0) {
        const size_t limit = static_cast<size_t>(std::min<uint64_t>(
            config.max_paths, std::numeric_limits<size_t>::max()));
        if (config.target_addresses.size() > limit) {
            config.target_addresses.resize(limit);
        }
        if (config.source_addresses.size() > limit) {
            config.source_addresses.resize(limit);
        }
    }
    if (config.source_addresses.size() != config.target_addresses.size() &&
        config.target_addresses.size() > 1) {
        LOG(ERROR) << "Multipath requires an explicit MC_NOF_SOURCE_ADDRS "
                      "for every MC_NOF_TARGET_ADDRS entry; refusing NoF "
                      "single-path fallback";
        NofMultipathConfig invalid;
        invalid.valid = false;
        return invalid;
    }
    if (!config.source_addresses.empty() &&
        config.source_addresses.size() != config.target_addresses.size()) {
        LOG(ERROR) << "MC_NOF_SOURCE_ADDRS count must match "
                      "MC_NOF_TARGET_ADDRS; refusing NoF single-path fallback";
        NofMultipathConfig invalid;
        invalid.valid = false;
        return invalid;
    }
    if (config.target_addresses.size() == 1) {
        LOG(INFO) << "One NoF path configured; using the original single-path "
                     "transport";
    }
    return config;
}

std::string NofTransportSegmentKey(const std::string& transport_str) {
    // spdk_nvme_transport_id ignores ns:N. Keep that complete token in the
    // key; a substring in an NQN or address must not become a namespace.
    std::istringstream tokens(transport_str);
    std::string token;
    std::string ns = "1";
    std::map<std::string, std::string> fields;
    while (tokens >> token) {
        const size_t separator = token.find(':');
        if (separator != std::string::npos) {
            fields[token.substr(0, separator)] = token.substr(separator + 1);
        }
    }
    if (fields.count("ns")) {
        ns = fields.at("ns");
        uint32_t parsed = 0;
        const auto result =
            std::from_chars(ns.data(), ns.data() + ns.size(), parsed);
        if (result.ec != std::errc{} || result.ptr != ns.data() + ns.size() ||
            parsed == 0) {
            return {};
        }
    }
    // Canonicalize token order so an omitted ns and an explicit ns:1 cannot
    // create separate handles. ConnectPath validates all SPDK-owned fields
    // with the native parser before opening a segment.
    std::ostringstream key;
    key << "trtype:" << (fields.count("trtype") ? fields.at("trtype") : "")
        << " adrfam:" << (fields.count("adrfam") ? fields.at("adrfam") : "")
        << " traddr:" << (fields.count("traddr") ? fields.at("traddr") : "")
        << " trsvcid:" << (fields.count("trsvcid") ? fields.at("trsvcid") : "")
        << " subnqn:" << (fields.count("subnqn") ? fields.at("subnqn") : "")
        << "|ns:" << ns;
    return key.str();
}

std::string NofLinkLocalInterface(const std::string& scoped_address) {
    const size_t scope = scoped_address.find('%');
    return scope == std::string::npos ? "" : scoped_address.substr(scope + 1);
}

std::string NofAddressScope(const std::string& scoped_address,
                            const std::string& reference_address) {
    if (scoped_address.find('%') != std::string::npos) {
        return scoped_address;
    }
    const std::string interface = NofLinkLocalInterface(reference_address);
    return interface.empty() ? scoped_address
                             : scoped_address + "%" + interface;
}

std::vector<std::string> ExpandNofTransportAddresses(
    const std::string& transport_str, const NofMultipathConfig& config) {
    if (!config.valid) {
        return {};
    }
    if (config.target_addresses.size() <= 1) {
        return {transport_str};
    }
    const std::string prefix = "traddr:";
    const size_t begin = transport_str.find(prefix);
    if (begin == std::string::npos ||
        (begin != 0 && transport_str[begin - 1] != ' ' &&
         transport_str[begin - 1] != '\t')) {
        return {};
    }
    const size_t value_begin = begin + prefix.size();
    const size_t end = transport_str.find_first_of(" \t", value_begin);
    // spdk_nvme_transport_id_parse accepts token-separated fields in any
    // order, including the benchmark's leading "ns:N" field.
    const size_t value_end =
        end == std::string::npos ? transport_str.size() : end;
    if (value_end == value_begin) {
        return {};
    }
    const std::string current =
        transport_str.substr(value_begin, value_end - value_begin);
    // Configuration may use canonical addresses for matching, but an expanded
    // link-local path must retain an explicit interface for RDMA-CM.
    const size_t scope = current.find('%');
    const std::string address = current.substr(0, scope);
    const std::string configured = config.target_addresses.front();
    const size_t configured_scope = configured.find('%');
    if (address != configured.substr(0, configured_scope)) {
        return {};
    }
    if (address.rfind("fe80:", 0) == 0 &&
        current.find('%') == std::string::npos) {
        LOG(ERROR) << "NoF link-local target requires %interface scope";
        return {};
    }
    std::vector<std::string> result;
    result.reserve(config.target_addresses.size());
    for (size_t i = 0; i < config.target_addresses.size(); ++i) {
        const auto& target = config.target_addresses[i];
        if (target.empty() ||
            target.find_first_of(" \t") != std::string::npos) {
            return {};
        }
        const std::string source = i < config.source_addresses.size()
                                       ? config.source_addresses[i]
                                       : "";
        const std::string scoped_target = NofAddressScope(target, source);
        if (target.rfind("fe80:", 0) == 0 &&
            scoped_target.find('%') == std::string::npos) {
            LOG(ERROR) << "NoF link-local target/source pair requires an "
                          "explicit %interface scope";
            return {};
        }
        result.emplace_back(transport_str.substr(0, value_begin) +
                            scoped_target + transport_str.substr(value_end));
    }
    return result;
}

}  // namespace mooncake
