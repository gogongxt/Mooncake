#pragma once

namespace mooncake {

struct NoFWorkerPoolConfig {
    int worker_count = 4;
    bool padded_objects = false;
    bool staging_only = false;

    static NoFWorkerPoolConfig FromEnvironment();
    static const NoFWorkerPoolConfig& AtFirstUse();
};

}  // namespace mooncake
