#include "nof/multipath_config.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace mooncake {
namespace {

class ScopedEnv {
   public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        const char* previous = std::getenv(name);
        if (previous) previous_ = previous;
        if (value) {
            EXPECT_EQ(setenv(name, value, 1), 0);
        } else {
            EXPECT_EQ(unsetenv(name), 0);
        }
    }
    ~ScopedEnv() {
        if (previous_) {
            setenv(name_.c_str(), previous_->c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

   private:
    std::string name_;
    std::optional<std::string> previous_;
};

TEST(NofMultipathConfigTest, EndpointCacheRequiresUnchangedEnvironment) {
    ScopedEnv targets("MC_NOF_TARGET_ADDRS", "a,b");
    ScopedEnv sources("MC_NOF_SOURCE_ADDRS", "c,d");
    ScopedEnv limit("MC_NOF_MAX_PATHS", nullptr);
    const NofMultipathEnvironment snapshot;
    EXPECT_TRUE(snapshot.MatchesCurrent());
    for (const char* name :
         {"MC_NOF_TARGET_ADDRS", "MC_NOF_SOURCE_ADDRS", "MC_NOF_MAX_PATHS"}) {
        ScopedEnv changed(name, "1");
        EXPECT_FALSE(snapshot.MatchesCurrent());
    }
    EXPECT_TRUE(snapshot.MatchesCurrent());
}

TEST(NofMultipathConfigTest, EmptyPreservesSingleEndpoint) {
    ScopedEnv targets("MC_NOF_TARGET_ADDRS", nullptr);
    ScopedEnv sources("MC_NOF_SOURCE_ADDRS", nullptr);
    ScopedEnv limit("MC_NOF_MAX_PATHS", nullptr);
    const auto config = NofMultipathConfigFromEnvironment();
    EXPECT_TRUE(config.target_addresses.empty());
    const std::string endpoint =
        "traddr:fe80::a:0%ib0 trsvcid:4421 subnqn:nqn.example "
        "trtype:RDMA adrfam:IPv6 ns:1";
    EXPECT_EQ(ExpandNofTransportAddresses(endpoint, config),
              std::vector<std::string>{endpoint});
}

TEST(NofMultipathConfigTest, ExpandsCanonicalTargetAndKeepsNamespace) {
    NofMultipathConfig config;
    config.target_addresses = {"fe80::a:0", "fe80::a:1", "fe80::a:2"};
    config.source_addresses = {"fe80::c:0%ib0", "fe80::c:1%ib1",
                               "fe80::c:2%ib2"};
    const std::string endpoint =
        "traddr:fe80::a:0%ib0 trsvcid:4421 subnqn:nqn.example "
        "trtype:RDMA adrfam:IPv6 ns:5";
    EXPECT_EQ(ExpandNofTransportAddresses(endpoint, config),
              std::vector<std::string>({
                  "traddr:fe80::a:0%ib0 trsvcid:4421 subnqn:nqn.example "
                  "trtype:RDMA adrfam:IPv6 ns:5",
                  "traddr:fe80::a:1%ib1 trsvcid:4421 subnqn:nqn.example "
                  "trtype:RDMA adrfam:IPv6 ns:5",
                  "traddr:fe80::a:2%ib2 trsvcid:4421 subnqn:nqn.example "
                  "trtype:RDMA adrfam:IPv6 ns:5",
              }));
}

TEST(NofMultipathConfigTest, ExpandsLeadingNamespaceAndTrailingTarget) {
    NofMultipathConfig config;
    config.target_addresses = {"fe80::a:0", "fe80::a:1"};
    config.source_addresses = {"fe80::c:0%ib0", "fe80::c:1%ib1"};
    const std::string endpoint =
        "ns:5 trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 "
        "trsvcid:4421 subnqn:nqn.example";
    EXPECT_EQ(ExpandNofTransportAddresses(endpoint, config),
              std::vector<std::string>({
                  "ns:5 trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 "
                  "trsvcid:4421 subnqn:nqn.example",
                  "ns:5 trtype:RDMA adrfam:IPv6 traddr:fe80::a:1%ib1 "
                  "trsvcid:4421 subnqn:nqn.example",
              }));
}

TEST(NofMultipathConfigTest, RejectsUnscopedLinkLocalExpansion) {
    NofMultipathConfig config;
    config.target_addresses = {"fe80::a:0", "fe80::a:1"};
    config.source_addresses = {"fe80::c:0", "fe80::c:1"};
    EXPECT_TRUE(ExpandNofTransportAddresses(
                    "ns:1 trtype:RDMA adrfam:IPv6 traddr:fe80::a:0 "
                    "trsvcid:4421 subnqn:nqn.example",
                    config)
                    .empty());
}

TEST(NofMultipathConfigTest, MatchesScopedTargetConfiguration) {
    NofMultipathConfig config;
    config.target_addresses = {"fe80::a:0%ib0", "fe80::a:1%ib1"};
    config.source_addresses = {"fe80::c:0%ib0", "fe80::c:1%ib1"};
    EXPECT_EQ(ExpandNofTransportAddresses(
                  "ns:1 trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 "
                  "trsvcid:4421 subnqn:nqn.example",
                  config),
              std::vector<std::string>({
                  "ns:1 trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 "
                  "trsvcid:4421 subnqn:nqn.example",
                  "ns:1 trtype:RDMA adrfam:IPv6 traddr:fe80::a:1%ib1 "
                  "trsvcid:4421 subnqn:nqn.example",
              }));
}

TEST(NofMultipathConfigTest, SegmentKeyKeepsNamespacesIndependent) {
    const std::string suffix =
        " trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 trsvcid:4421 "
        "subnqn:nqn.example";
    const std::string first = NofTransportSegmentKey("ns:1" + suffix);
    const std::string second = NofTransportSegmentKey("ns:2" + suffix);
    EXPECT_FALSE(first.empty());
    EXPECT_NE(first, second);
    EXPECT_NE(first.find("|ns:1"), std::string::npos);
    EXPECT_NE(second.find("|ns:2"), std::string::npos);
    EXPECT_EQ(NofTransportSegmentKey(suffix),
              NofTransportSegmentKey("ns:1" + suffix));
    EXPECT_EQ(first, NofTransportSegmentKey(suffix + " ns:1"));
}

TEST(NofMultipathConfigTest, SegmentKeyRejectsInvalidNamespace) {
    const std::string suffix =
        " trtype:RDMA adrfam:IPv6 traddr:fe80::a:0%ib0 trsvcid:4421 "
        "subnqn:nqn.example";
    EXPECT_TRUE(NofTransportSegmentKey("ns:0" + suffix).empty());
    EXPECT_TRUE(NofTransportSegmentKey("ns:" + suffix).empty());
    EXPECT_TRUE(NofTransportSegmentKey("ns:1junk" + suffix).empty());
    EXPECT_TRUE(NofTransportSegmentKey("ns:4294967296" + suffix).empty());
}

TEST(NofMultipathConfigTest, MultipathRequiresExplicitSourceAddresses) {
    ScopedEnv targets("MC_NOF_TARGET_ADDRS", "fe80::a:0,fe80::a:1");
    ScopedEnv sources("MC_NOF_SOURCE_ADDRS", nullptr);
    ScopedEnv limit("MC_NOF_MAX_PATHS", nullptr);
    const auto config = NofMultipathConfigFromEnvironment();
    EXPECT_FALSE(config.valid);
    EXPECT_TRUE(config.target_addresses.empty());
    EXPECT_TRUE(
        ExpandNofTransportAddresses("ns:1 trtype:RDMA traddr:fe80::a:0", config)
            .empty());
}

TEST(NofMultipathConfigTest, RejectsUnmatchedTarget) {
    NofMultipathConfig config;
    config.target_addresses = {"fe80::a:0", "fe80::a:1"};
    EXPECT_TRUE(ExpandNofTransportAddresses(
                    "traddr:fe80::b:0 trsvcid:4421 ns:1", config)
                    .empty());
}

TEST(NofMultipathConfigTest, ReadsSourcesAndAppliesLimit) {
    ScopedEnv targets("MC_NOF_TARGET_ADDRS", "fe80::a:0, fe80::a:1,fe80::a:2");
    ScopedEnv sources("MC_NOF_SOURCE_ADDRS", "fe80::c:0,fe80::c:1,fe80::c:2");
    ScopedEnv limit("MC_NOF_MAX_PATHS", "2");
    const auto config = NofMultipathConfigFromEnvironment();
    EXPECT_EQ(config.target_addresses,
              std::vector<std::string>({"fe80::a:0", "fe80::a:1"}));
    EXPECT_EQ(config.source_addresses,
              std::vector<std::string>({"fe80::c:0", "fe80::c:1"}));
}

TEST(NofMultipathConfigTest, RejectsMismatchedSourceCount) {
    ScopedEnv targets("MC_NOF_TARGET_ADDRS", "fe80::a:0,fe80::a:1");
    ScopedEnv sources("MC_NOF_SOURCE_ADDRS", "fe80::c:0");
    ScopedEnv limit("MC_NOF_MAX_PATHS", nullptr);
    const auto config = NofMultipathConfigFromEnvironment();
    EXPECT_FALSE(config.valid);
    EXPECT_TRUE(config.target_addresses.empty());
    EXPECT_TRUE(
        ExpandNofTransportAddresses("ns:1 trtype:RDMA traddr:fe80::a:0", config)
            .empty());
}

}  // namespace
}  // namespace mooncake
