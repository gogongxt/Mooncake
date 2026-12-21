#ifndef MOONCAKE_SSD_REGISTER_CLIENT_H
#define MOONCAKE_SSD_REGISTER_CLIENT_H

#include "master_client.h"
#include "types.h"
#include <string>

namespace mooncake {
#define OPERATION_OK 0
#define OPERATION_FAILED -1

// Build the endpoint stored in the master and consumed by NoF clients.
// Link-local IPv6 addresses must include an interface scope, either in traddr
// or through MC_NOF_LINK_LOCAL_IF. Throws std::invalid_argument if it is
// absent.
std::string BuildNoFEndpoint(const std::string &nqn, size_t nsid,
                             const std::string &traddr, size_t trsvcid,
                             const std::string &transport_type);

class NoFRegisterClient {
   public:
    NoFRegisterClient();
    ~NoFRegisterClient();

    int set_register(const std::string &nqn, size_t nsid,
                     const std::string &traddr, size_t trsvcid, uintptr_t base,
                     size_t size, const std::string &master_server_addr);

    /**
     * @brief Unregister a NoF SSD segment by its te_endpoint
     * @param nqn NQN of the SSD
     * @param nsid Namespace ID
     * @param traddr Transport address
     * @param trsvcid Transport service ID
     * @param master_server_addr Master server address
     * @return int OPERATION_OK or OPERATION_FAILED
     */
    int set_unregister_by_endpoint(const std::string &nqn, size_t nsid,
                                   const std::string &traddr, size_t trsvcid,
                                   const std::string &master_server_addr);

   private:
    MasterClient master_client_;
};
}  // namespace mooncake

#endif  // MOONCAKE_SSD_REGISTER_CLIENT_H
