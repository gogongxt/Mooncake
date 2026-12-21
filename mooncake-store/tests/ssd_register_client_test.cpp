#include "ssd_register_client.h"

#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

namespace mooncake {
namespace {

class ScopedLinkLocalInterface {
   public:
    explicit ScopedLinkLocalInterface(const char *value) {
        if (const char *previous = std::getenv("MC_NOF_LINK_LOCAL_IF")) {
            previous_ = previous;
        }
        if (value == nullptr) {
            EXPECT_EQ(unsetenv("MC_NOF_LINK_LOCAL_IF"), 0);
        } else {
            EXPECT_EQ(setenv("MC_NOF_LINK_LOCAL_IF", value, 1), 0);
        }
    }
    ~ScopedLinkLocalInterface() {
        if (previous_) {
            setenv("MC_NOF_LINK_LOCAL_IF", previous_->c_str(), 1);
        } else {
            unsetenv("MC_NOF_LINK_LOCAL_IF");
        }
    }

   private:
    std::optional<std::string> previous_;
};

TEST(NoFEndpointTest, RegistrationAndUnregistrationUseTheSameEndpoint) {
    ScopedLinkLocalInterface interface(nullptr);
    EXPECT_EQ(BuildNoFEndpoint("nqn.example:disk", 2, "10.0.0.8", 4421, "RDMA"),
              "traddr:10.0.0.8 trsvcid:4421 subnqn:nqn.example:disk "
              "trtype:RDMA adrfam:IPv4 ns:2");
    EXPECT_EQ(
        BuildNoFEndpoint("nqn.example:disk", 3, "2001:db8::8", 4421, "RDMA"),
        "traddr:2001:db8::8 trsvcid:4421 subnqn:nqn.example:disk "
        "trtype:RDMA adrfam:IPv6 ns:3");
    EXPECT_EQ(
        BuildNoFEndpoint("nqn.example:disk", 4, "fe80::8%ib0", 4421, "RDMA"),
        "traddr:fe80::8%ib0 trsvcid:4421 subnqn:nqn.example:disk "
        "trtype:RDMA adrfam:IPv6 ns:4");
}

TEST(NoFEndpointTest, LinkLocalRequiresAnInterfaceScope) {
    ScopedLinkLocalInterface interface(nullptr);
    EXPECT_THROW(
        BuildNoFEndpoint("nqn.example:disk", 1, "fe80::8", 4421, "RDMA"),
        std::invalid_argument);
}

TEST(NoFEndpointTest, LinkLocalAddsConfiguredInterfaceScope) {
    ScopedLinkLocalInterface interface("ib0");
    EXPECT_EQ(BuildNoFEndpoint("nqn.example:disk", 1, "fe80::8", 4421, "RDMA"),
              "traddr:fe80::8%ib0 trsvcid:4421 subnqn:nqn.example:disk "
              "trtype:RDMA adrfam:IPv6 ns:1");
}

}  // namespace
}  // namespace mooncake
