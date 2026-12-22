// transfer_task_test.cpp
#include "transfer_task.h"

#include <glog/logging.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <deque>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "types.h"
#include "pinned_buffer_pool.h"
#if defined(USE_CUDA) || defined(MOONCAKE_TEST_CUDA_H2D)
#include <cuda_runtime_api.h>
#endif

namespace mooncake {

struct TransferSubmitterTestPeer {
    static void SetStagingAllocator(
        TransferSubmitter& submitter,
        std::shared_ptr<DmaBufferAllocator> allocator) {
        submitter.padded_objects_ = true;
        submitter.staging_allocator_ = allocator;
        submitter.nof_pool_->staging_allocator_ = std::move(allocator);
    }
};
// Test fixture for TransferTask tests
// TODO: Currently, this test does not cover TransferSubmitter and
// TransferEngine integration. Will add more tests in the future.
class ScopedEnvVar {
   public:
    ScopedEnvVar(const char* name, const char* value) : name_(name) {
        if (const char* old_value = std::getenv(name)) {
            had_old_value_ = true;
            old_value_ = old_value;
        }
        if (value) {
            setenv(name_.c_str(), value, 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

    ~ScopedEnvVar() {
        if (had_old_value_) {
            setenv(name_.c_str(), old_value_.c_str(), 1);
        } else {
            unsetenv(name_.c_str());
        }
    }

   private:
    std::string name_;
    bool had_old_value_ = false;
    std::string old_value_;
};

class TransferTaskTest : public ::testing::Test {
   protected:
    void SetUp() override {
        // Initialize glog for logging
        google::InitGoogleLogging("TransferTaskTest");
        FLAGS_logtostderr = 1;  // Output logs to stderr
        unsetenv("MC_STORE_MEMCPY");
    }

    void TearDown() override {
        unsetenv("MC_STORE_MEMCPY");
        // Cleanup glog
        google::ShutdownGoogleLogging();
    }
};

namespace {

class NofStagingMockInitiator final : public NVMeoFInitiator {
   public:
    NofSegmentHandle* OpenSegment(const std::string&) override {
        return reinterpret_cast<NofSegmentHandle*>(&sentinel_);
    }
    NofSegmentHandle* OpenReadSegment(const std::string& endpoint) override {
        ++read_opens;
        return NVMeoFInitiator::OpenReadSegment(endpoint);
    }
    std::atomic<size_t> read_opens{0};
    std::thread::id submit_thread;
    bool reject = false;
    bool ProbeSegment(const std::string&, uint32_t, std::string*) override {
        return true;
    }
    uint32_t GetBlockSize(const NofSegmentHandle*) override { return 4096; }
    int SubmitIO(NofSegmentHandle*, void* ptr, uint64_t offset, uint64_t size,
                 NofIOOp op, NofIOAdaptor* adaptor) override {
        EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr) % 4096, 0u);
        EXPECT_EQ(offset % 4096, 0u);
        EXPECT_EQ(size % 4096, 0u);
        std::lock_guard<std::mutex> lock(mutex_);
        submit_thread = std::this_thread::get_id();
        if (reject) return -1;
        if (storage_.size() < offset + size) storage_.resize(offset + size);
        if (op == NofIOOp::kWrite) {
            std::memcpy(storage_.data() + offset, ptr, size);
        } else {
            std::memcpy(ptr, storage_.data() + offset, size);
        }
        pending_.push_back(adaptor);
        return 0;
    }
    int64_t PollCompletion(NofSegmentHandle*, uint32_t) override {
        std::deque<NofIOAdaptor*> callbacks;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            callbacks.swap(pending_);
        }
        for (auto* adaptor : callbacks) {
            adaptor->cb(adaptor->ctx, NofIOCompletion{.success = true});
        }
        return callbacks.size();
    }
    ErrorCode RegisterMemory(void*, size_t) override { return ErrorCode::OK; }
    ErrorCode UnregisterMemory(void*) override { return ErrorCode::OK; }
    NofCapabilities GetCapabilities() const override { return {}; }

    std::vector<uint8_t> ReadStorage(size_t offset, size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        return {storage_.begin() + offset, storage_.begin() + offset + size};
    }

   private:
    uint64_t sentinel_ = 0;
    std::mutex mutex_;
    std::vector<uint8_t> storage_;
    std::deque<NofIOAdaptor*> pending_;
};

class NofOwnerAllocator final : public SystemDmaAllocator {
   public:
    std::thread::id owner;
    size_t allocs = 0, frees = 0;
    bool reject = false;
    void* Alloc(size_t size, size_t align, int socket) override {
        if (reject) return nullptr;
        if (!allocs++) owner = std::this_thread::get_id();
        EXPECT_EQ(owner, std::this_thread::get_id());
        return SystemDmaAllocator::Alloc(size, align, socket);
    }
    void Free(void* ptr) override {
        EXPECT_EQ(owner, std::this_thread::get_id());
        ++frees;
        SystemDmaAllocator::Free(ptr);
    }
};

TEST(TransferTaskTest, NofReadBufferReuseAndFailure) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    auto staging = std::make_shared<NofOwnerAllocator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    std::vector<uint8_t> data(32768, 0x5a);
    {
        TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                    nullptr, 0, initiator);
        TransferSubmitterTestPeer::SetStagingAllocator(submitter, staging);
        auto transfer = [&](size_t size, TransferRequest::OpCode op) {
            Replica::Descriptor replica;
            replica.descriptor_variant =
                NoFDescriptor{{size, 0, "nvmeof", "mock"}};
            std::vector<Slice> slices{{data.data(), size}};
            auto f = submitter.submit(replica, slices, op);
            return f ? f->get() : ErrorCode::TRANSFER_FAIL;
        };
        for (int i = 0; i < 4; ++i) {
            const size_t n = 17408 + i;
            std::fill(data.begin(), data.end(), 0x51 + i);
            ASSERT_EQ(transfer(n, TransferRequest::WRITE), ErrorCode::OK);
            std::fill(data.begin(), data.end(), 0xa5);
            ASSERT_EQ(transfer(n, TransferRequest::READ), ErrorCode::OK);
            EXPECT_TRUE(std::all_of(data.begin(), data.begin() + n,
                                    [i](auto v) { return v == 0x51 + i; }));
            EXPECT_TRUE(std::all_of(data.begin() + n, data.end(),
                                    [](auto v) { return v == 0xa5; }));
        }
        EXPECT_EQ(staging->allocs, 5u);
        EXPECT_EQ(staging->frees, 4u);
        initiator->reject = true;
        std::fill(data.begin(), data.end(), 0xb7);
        EXPECT_EQ(transfer(17408, TransferRequest::READ),
                  ErrorCode::TRANSFER_FAIL);
        EXPECT_TRUE(std::all_of(data.begin(), data.end(),
                                [](auto v) { return v == 0xb7; }));
        EXPECT_EQ(staging->allocs, staging->frees);
        initiator->reject = false;
        ASSERT_EQ(transfer(17408, TransferRequest::READ), ErrorCode::OK);
        staging->reject = true;
        EXPECT_EQ(transfer(26112, TransferRequest::READ),
                  ErrorCode::TRANSFER_FAIL);
        EXPECT_EQ(staging->allocs, staging->frees);
        staging->reject = false;
        ASSERT_EQ(transfer(17408, TransferRequest::READ), ErrorCode::OK);
    }
    EXPECT_EQ(staging->allocs, staging->frees);
}

TEST(TransferTaskTest, NofStagingOwnedBySegmentWorkerUntilDrain) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    auto staging = std::make_shared<NofOwnerAllocator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    std::vector<uint8_t> data(224640, 0x5a);
    std::vector<Slice> slices{{data.data(), data.size()}};
    Replica::Descriptor replica;
    replica.descriptor_variant =
        NoFDescriptor{{data.size(), 0, "nvmeof", "mock"}};
    std::vector<std::optional<TransferFuture>> pending;
    {
        TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                    nullptr, 0, initiator);
        TransferSubmitterTestPeer::SetStagingAllocator(submitter, staging);
        auto write = [&] {
            return submitter.submit(replica, slices, TransferRequest::WRITE);
        };
        staging->reject = true;
        auto failed = write();
        ASSERT_TRUE(failed);
        EXPECT_EQ(failed->get(), ErrorCode::TRANSFER_FAIL);
        EXPECT_EQ(staging->frees, 0u);
        staging->reject = false;
        initiator->reject = true;
        auto rejected = write();
        ASSERT_TRUE(rejected);
        EXPECT_EQ(rejected->get(), ErrorCode::TRANSFER_FAIL);
        EXPECT_EQ(staging->frees, 1u);
        initiator->reject = false;
        for (int i = 0; i < 64; ++i) pending.push_back(write());
    }
    for (auto& f : pending) {
        ASSERT_TRUE(f && f->isReady());
        EXPECT_EQ(f->get(), ErrorCode::OK);
    }
    EXPECT_EQ(staging->allocs, 65u);
    EXPECT_EQ(staging->allocs, staging->frees);
    EXPECT_EQ(staging->owner, initiator->submit_thread);
    EXPECT_NE(staging->owner, std::this_thread::get_id());
}

TEST(TransferTaskTest, NofAlignedBufferRetainsZeroCopyRuns) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    auto staging = std::make_shared<SystemDmaAllocator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                nullptr, 0, initiator);
    TransferSubmitterTestPeer::SetStagingAllocator(submitter, staging);
    auto* data = static_cast<uint8_t*>(aligned_alloc(4096, 8192));
    ASSERT_NE(data, nullptr);
    std::memset(data, 0x5a, 8192);
    std::vector<Slice> slices{{data, 4096}, {data + 4096, 4096}};
    Replica::Descriptor replica;
    replica.descriptor_variant = NoFDescriptor{{8192, 0, "nvmeof", "mock"}};
    auto write = submitter.submit(replica, slices, TransferRequest::WRITE);
    ASSERT_TRUE(write.has_value());
    ASSERT_EQ(write->get(), ErrorCode::OK);
    auto read = submitter.submit(replica, slices, TransferRequest::READ);
    ASSERT_TRUE(read.has_value());
    ASSERT_EQ(read->get(), ErrorCode::OK);
    free(data);
}

TEST(TransferTaskTest, NofStagingCompletesAllObjectsUnderConcurrency) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    auto staging = std::make_shared<SystemDmaAllocator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                nullptr, 0, initiator);
    TransferSubmitterTestPeer::SetStagingAllocator(submitter, staging);
    std::vector<std::vector<uint8_t>> inputs(24);
    std::vector<std::vector<uint8_t>> outputs(24);
    std::vector<Replica::Descriptor> replicas(24);
    std::vector<std::optional<TransferFuture>> writes;
    uintptr_t offset = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
        const size_t size = 149760 + (i % 3) * 2048;
        inputs[i].resize(size);
        outputs[i].resize(size, 0xcc);
        for (size_t j = 0; j < size; ++j) inputs[i][j] = (i * 19 + j) & 0xff;
        replicas[i].descriptor_variant =
            NoFDescriptor{{size, offset, "nvmeof", "mock"}};
        offset += (size + 4095) / 4096 * 4096;
        std::vector<Slice> slices{{inputs[i].data(), 137},
                                  {inputs[i].data() + 137, size - 137}};
        auto future =
            submitter.submit(replicas[i], slices, TransferRequest::WRITE);
        ASSERT_TRUE(future);
        writes.push_back(std::move(future));
    }
    for (auto& future : writes) ASSERT_EQ(future->get(), ErrorCode::OK);
    EXPECT_EQ(initiator->read_opens.load(), 0u);
    std::vector<std::optional<TransferFuture>> reads;
    for (size_t i = 0; i < inputs.size(); ++i) {
        std::vector<Slice> slices{
            {outputs[i].data(), 137},
            {outputs[i].data() + 137, inputs[i].size() - 137}};
        auto future =
            submitter.submit(replicas[i], slices, TransferRequest::READ);
        ASSERT_TRUE(future);
        reads.push_back(std::move(future));
    }
    for (auto& future : reads) ASSERT_EQ(future->get(), ErrorCode::OK);
    EXPECT_EQ(initiator->read_opens.load(), inputs.size());
    EXPECT_EQ(inputs, outputs);
}

TEST(TransferTaskTest, NofStagingFailsCleanlyWithoutDmaBuffer) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                nullptr, 0, initiator);
    TransferSubmitterTestPeer::SetStagingAllocator(submitter, nullptr);
    std::vector<uint8_t> input(149760, 0x5a);
    std::vector<Slice> slices{{input.data(), input.size()}};
    Replica::Descriptor replica;
    replica.descriptor_variant =
        NoFDescriptor{{input.size(), 0, "nvmeof", "mock"}};
    auto write = submitter.submit(replica, slices, TransferRequest::WRITE);
    ASSERT_TRUE(write);
    EXPECT_EQ(write->get(), ErrorCode::TRANSFER_FAIL);
}

TEST(TransferTaskTest, NofStagingHandlesCompactNoncontiguousPages) {
    auto initiator = std::make_shared<NofStagingMockInitiator>();
    auto staging = std::make_shared<SystemDmaAllocator>();
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:0"), 0);
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort(),
                                nullptr, 0, initiator);
    TransferSubmitterTestPeer::SetStagingAllocator(submitter, staging);

    uintptr_t device_offset = 0;
    for (const size_t size :
         {size_t{149760}, size_t{17408}, size_t{224640}, size_t{26112}}) {
        std::vector<uint8_t> first(size / 3 + 1, 0x5a);
        std::vector<uint8_t> second(size - first.size(), 0xa5);
        for (size_t i = 0; i < first.size(); ++i) first[i] = i * 17 + size;
        for (size_t i = 0; i < second.size(); ++i) second[i] = i * 31 + size;
        std::vector<Slice> source{{first.data(), first.size()},
                                  {second.data(), second.size()}};
        Replica::Descriptor replica;
        NoFDescriptor nof;
        nof.buffer_descriptor = {size, device_offset, "nvmeof", "mock"};
        replica.descriptor_variant = nof;
        auto write = submitter.submit(replica, source, TransferRequest::WRITE);
        ASSERT_TRUE(write.has_value());
        ASSERT_EQ(write->get(), ErrorCode::OK);

        const size_t reserved = (size + 4095) / 4096 * 4096;
        auto stored = initiator->ReadStorage(device_offset, reserved);
        ASSERT_EQ(stored.size(), reserved);
        EXPECT_TRUE(std::all_of(stored.begin() + size, stored.end(),
                                [](uint8_t byte) { return byte == 0; }));
        for (size_t i = 0; i < size; ++i) {
            const auto& buffer = i < first.size() ? first : second;
            const size_t index = i < first.size() ? i : i - first.size();
            ASSERT_EQ(stored[i], buffer[index]) << "offset=" << i;
        }

        std::vector<uint8_t> out_first(first.size(), 0xcc);
        std::vector<uint8_t> out_second(second.size(), 0xcc);
        std::vector<Slice> destination{{out_first.data(), out_first.size()},
                                       {out_second.data(), out_second.size()}};
        auto read =
            submitter.submit(replica, destination, TransferRequest::READ);
        ASSERT_TRUE(read.has_value());
        ASSERT_EQ(read->get(), ErrorCode::OK);
        EXPECT_EQ(out_first, first);
        EXPECT_EQ(out_second, second);
        auto bad_length = destination;
        bad_length.back().size -= 1;
        EXPECT_FALSE(
            submitter.submit(replica, bad_length, TransferRequest::READ));
        device_offset += reserved;
    }
}

}  // namespace

TEST(TransferIntentTest, UsesStableNamedValues) {
    EXPECT_EQ(static_cast<int>(TransferIntent::kUnspecified),
              transfer_intent_values::kUnspecified);
    EXPECT_EQ(static_cast<int>(TransferIntent::kForegroundGet),
              transfer_intent_values::kForegroundGet);
    EXPECT_EQ(static_cast<int>(TransferIntent::kBackgroundPrefetch),
              transfer_intent_values::kBackgroundPrefetch);
    EXPECT_EQ(static_cast<int>(TransferIntent::kMigration),
              transfer_intent_values::kMigration);
}

TEST(TransferIntentTest, ParsesLegacyIntegerValues) {
    EXPECT_EQ(TransferIntentFromInt(0), TransferIntent::kUnspecified);
    EXPECT_EQ(TransferIntentFromInt(1), TransferIntent::kForegroundGet);
    EXPECT_EQ(TransferIntentFromInt(2), TransferIntent::kBackgroundPrefetch);
    EXPECT_EQ(TransferIntentFromInt(3), TransferIntent::kMigration);
    EXPECT_FALSE(TransferIntentFromInt(-1).has_value());
    EXPECT_FALSE(TransferIntentFromInt(4).has_value());
}

TEST(TransferScatterApiTest, SubmitterOwnsScatterOperation) {
    using ScatterRanges = std::vector<TransferEngine::ScatterTransferRange>;
    static_assert(std::is_same_v<
                  decltype(std::declval<TransferSubmitter&>().submitScatter(
                      std::declval<const ScatterRanges&>())),
                  TransferEngine::ScatterTransferOperation>);
    static_assert(
        std::is_same_v<
            decltype(std::declval<TransferSubmitter&>().submitNativeScatter(
                std::declval<const ScatterRanges&>(),
                TransferIntent::kForegroundGet)),
            StoreScatterTransferOperation>);
}

// Test MemcpyOperationState functionality
TEST_F(TransferTaskTest, MemcpyOperationState) {
    auto state = std::make_shared<MemcpyOperationState>();

    // Initially not completed
    EXPECT_FALSE(state->is_completed());
    EXPECT_EQ(state->get_strategy(), TransferStrategy::LOCAL_MEMCPY);

    // Set completed with success
    state->set_completed(ErrorCode::OK);
    EXPECT_TRUE(state->is_completed());
    EXPECT_EQ(state->get_result(), ErrorCode::OK);
}

// Test MemcpyWorkerPool basic functionality
TEST_F(TransferTaskTest, MemcpyWorkerPoolBasic) {
    MemcpyWorkerPool pool;

    const size_t data_size = 512;
    std::vector<char> src_data(data_size, 'X');
    std::vector<char> dest_data(data_size, 'Y');

    auto state = std::make_shared<MemcpyOperationState>();

    // Create memcpy operations
    std::vector<MemcpyOperation> operations;
    operations.emplace_back(dest_data.data(), src_data.data(), data_size);

    // Create and submit task
    MemcpyTask task(std::move(operations), state);
    pool.submitTask(std::move(task));

    // Wait for completion
    state->wait_for_completion();

    // Verify completion and result
    EXPECT_TRUE(state->is_completed());
    EXPECT_EQ(state->get_result(), ErrorCode::OK);

    // Verify data was copied correctly
    for (size_t i = 0; i < data_size; ++i) {
        EXPECT_EQ(dest_data[i], 'X');
    }
}

// Test multiple memcpy operations in one task
TEST_F(TransferTaskTest, MemcpyWorkerPoolMultipleOperations) {
    MemcpyWorkerPool pool;

    const size_t num_ops = 3;
    const size_t data_size = 256;

    std::vector<std::vector<char>> src_buffers(num_ops);
    std::vector<std::vector<char>> dest_buffers(num_ops);

    // Initialize source buffers with different patterns
    for (size_t i = 0; i < num_ops; ++i) {
        src_buffers[i].resize(data_size, 'A' + i);
        dest_buffers[i].resize(data_size, 'Z');
    }

    auto state = std::make_shared<MemcpyOperationState>();

    // Create multiple memcpy operations
    std::vector<MemcpyOperation> operations;
    for (size_t i = 0; i < num_ops; ++i) {
        operations.emplace_back(dest_buffers[i].data(), src_buffers[i].data(),
                                data_size);
    }

    // Create and submit task
    MemcpyTask task(std::move(operations), state);
    pool.submitTask(std::move(task));

    // Wait for completion
    state->wait_for_completion();

    // Verify completion and result
    EXPECT_TRUE(state->is_completed());
    EXPECT_EQ(state->get_result(), ErrorCode::OK);

    // Verify all data was copied correctly
    for (size_t i = 0; i < num_ops; ++i) {
        for (size_t j = 0; j < data_size; ++j) {
            EXPECT_EQ(dest_buffers[i][j], 'A' + i);
        }
    }
}

TEST_F(TransferTaskTest, TransferScatterHandlesFragmentedCpuBuffers) {
    constexpr size_t kBufferSize = 512;
    constexpr size_t kFragmentCount = 128;
    std::vector<char> source(kBufferSize), destination(kBufferSize, 0);
    std::iota(source.begin(), source.end(), 0);
    std::vector<size_t> completions(kFragmentCount, 0);
    std::vector<size_t> destination_offsets, source_offsets,
        lengths(kFragmentCount, 1);
    for (size_t i = 0; i < kFragmentCount; ++i) {
        destination_offsets.push_back(i * 2);
        source_offsets.push_back(i * 3);
    }

    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17931"), 0);
    if (!engine.isUsingTent()) {
        ASSERT_NE(engine.installTransport("tcp", nullptr), nullptr);
    }
    ASSERT_EQ(engine.registerLocalMemory(source.data(), source.size(), "cpu:0"),
              0);
    ASSERT_EQ(engine.registerLocalMemory(destination.data(), destination.size(),
                                         "cpu:0"),
              0);

    ASSERT_TRUE(engine
                    .transferScatter({{
                        .opcode = TransferRequest::READ,
                        .remote_segment = engine.getLocalIpAndPort(),
                        .remote_base_offset =
                            reinterpret_cast<uintptr_t>(source.data()),
                        .remote_size = source.size(),
                        .local_buffer = destination.data(),
                        .local_capacity = destination.size(),
                        .local_offsets = destination_offsets,
                        .remote_offsets = source_offsets,
                        .lengths = lengths,
                        .on_fragment_complete =
                            [&](size_t i, const Status& status) {
                                EXPECT_TRUE(status.ok());
                                ++completions[i];
                            },
                    }})
                    .ok());
    for (size_t i = 0; i < kFragmentCount; ++i) {
        EXPECT_EQ(destination[destination_offsets[i]],
                  source[source_offsets[i]]);
        EXPECT_EQ(completions[i], 1u);
    }
}

#ifdef USE_TENT
TEST_F(TransferTaskTest, NativeScatterPreservesSharedRemoteSegment) {
    ScopedEnvVar use_tent("MC_USE_TENT", "1");
    ScopedEnvVar force_tcp("MC_FORCE_TCP", "1");
    ScopedEnvVar ipv6("MC_USE_IPV6", nullptr);
    ScopedEnvVar tcp_bind("MC_TCP_BIND_ADDRESS", "127.0.0.1");
    TransferEngine client(false), server(false);
    ASSERT_EQ(client.init("P2PHANDSHAKE", "127.0.0.1:0", "", 0, "tcp"), 0);
    ASSERT_EQ(server.init("P2PHANDSHAKE", "127.0.0.1:0", "", 0, "tcp"), 0);
    ASSERT_TRUE(client.isUsingTent());
    constexpr size_t kSize = 128;
    std::vector<char> source(kSize, 'T'), destination(kSize, 0);
    ASSERT_EQ(server.registerLocalMemory(source.data(), kSize, "cpu:0"), 0);
    ASSERT_EQ(client.registerLocalMemory(destination.data(), kSize, "cpu:0"),
              0);

    const auto peer = server.getLocalIpAndPort();
    const auto shared_handle = client.openSegment(peer);
    ASSERT_NE(shared_handle, static_cast<uint64_t>(ERR_INVALID_ARGUMENT));
    std::vector<SegmentBufferInfo> buffers;
    ASSERT_EQ(client.getSegmentBuffers(shared_handle, buffers), 0);
    std::vector<size_t> offsets{0};
    std::vector<size_t> lengths{kSize};
    std::shared_ptr<StorageBackend> backend;
    {
        TransferSubmitter submitter(client, backend,
                                    client.getLocalIpAndPort());
        for (bool invalid_range : {false, true}) {
            lengths[0] = invalid_range ? kSize + 1 : kSize;
            {
                auto operation = submitter.submitNativeScatter(
                    {{.opcode = TransferRequest::READ,
                      .remote_segment = peer,
                      .remote_base_offset =
                          reinterpret_cast<uintptr_t>(source.data()),
                      .remote_size = kSize,
                      .local_buffer = destination.data(),
                      .local_capacity = kSize,
                      .local_offsets = offsets,
                      .remote_offsets = offsets,
                      .lengths = lengths}},
                    TransferIntent::kForegroundGet);
                EXPECT_EQ(operation.wait().ok(), !invalid_range);
                // Another caller may still use the same idempotently opened
                // handle after this operation finishes or is destroyed.
                EXPECT_EQ(client.getSegmentBuffers(shared_handle, buffers), 0);
            }
            EXPECT_EQ(client.getSegmentBuffers(shared_handle, buffers), 0);
            EXPECT_EQ(client.openSegment(peer), shared_handle);
        }
    }
    EXPECT_EQ(destination, source);
    EXPECT_EQ(client.closeSegment(shared_handle), 0);
    EXPECT_EQ(client.unregisterLocalMemory(destination.data()), 0);
    EXPECT_EQ(server.unregisterLocalMemory(source.data()), 0);
}

TEST_F(TransferTaskTest, TransferSubmitterScatterUsesTentDataPath) {
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17934"), 0);
    if (!engine.isUsingTent()) GTEST_SKIP() << "TENT is unavailable";

    constexpr size_t kSize = 128;
    std::vector<char> source(kSize, 'T'), destination(kSize, 0);
    std::vector<size_t> offsets{0};
    std::vector<size_t> lengths{kSize};
    ASSERT_EQ(engine.registerLocalMemory(source.data(), kSize, "cpu:0"), 0);
    ASSERT_EQ(engine.registerLocalMemory(destination.data(), kSize, "cpu:0"),
              0);

    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort());
    auto operation = submitter.submitNativeScatter(
        {{.opcode = TransferRequest::READ,
          .remote_segment = engine.getLocalIpAndPort(),
          .remote_base_offset = reinterpret_cast<uintptr_t>(source.data()),
          .remote_size = kSize,
          .local_buffer = destination.data(),
          .local_capacity = kSize,
          .local_offsets = offsets,
          .remote_offsets = offsets,
          .lengths = lengths}},
        TransferIntent::kForegroundGet);
    ASSERT_TRUE(operation.wait().ok());
    EXPECT_EQ(destination, source);
    EXPECT_EQ(engine.freeEngine(), 0);
}

TEST_F(TransferTaskTest, TransferSubmitterScatterContainsCallbackFailure) {
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17935"), 0);
    if (!engine.isUsingTent()) GTEST_SKIP() << "TENT is unavailable";

    std::vector<char> source(8, 'T'), destination(8, 0);
    std::vector<size_t> offsets{0};
    std::vector<size_t> lengths{8};
    ASSERT_EQ(engine.registerLocalMemory(source.data(), source.size(), "cpu:0"),
              0);
    ASSERT_EQ(engine.registerLocalMemory(destination.data(), destination.size(),
                                         "cpu:0"),
              0);

    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort());
    auto operation = submitter.submitNativeScatter(
        {{.opcode = TransferRequest::READ,
          .remote_segment = engine.getLocalIpAndPort(),
          .remote_base_offset = reinterpret_cast<uintptr_t>(source.data()),
          .remote_size = source.size(),
          .local_buffer = destination.data(),
          .local_capacity = destination.size(),
          .local_offsets = offsets,
          .remote_offsets = {},
          .lengths = lengths,
          .on_fragment_complete =
              [](size_t, const Status&) {
                  throw std::runtime_error("callback failure");
              }}},
        TransferIntent::kForegroundGet);
    EXPECT_FALSE(operation.wait().ok());
    EXPECT_EQ(engine.freeEngine(), 0);
}

TEST_F(TransferTaskTest, TransferSubmitterScatterRejectsInvalidRangeIntent) {
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17936"), 0);
    if (!engine.isUsingTent()) GTEST_SKIP() << "TENT is unavailable";

    std::vector<char> source(8, 'T'), destination(8, 0);
    std::vector<size_t> offsets{0};
    std::vector<size_t> lengths{8};
    ASSERT_EQ(engine.registerLocalMemory(source.data(), source.size(), "cpu:0"),
              0);
    ASSERT_EQ(engine.registerLocalMemory(destination.data(), destination.size(),
                                         "cpu:0"),
              0);

    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, engine.getLocalIpAndPort());
    auto operation = submitter.submitNativeScatter(
        {{.opcode = TransferRequest::READ,
          .remote_segment = engine.getLocalIpAndPort(),
          .remote_base_offset = reinterpret_cast<uintptr_t>(source.data()),
          .remote_size = source.size(),
          .local_buffer = destination.data(),
          .local_capacity = destination.size(),
          .local_offsets = offsets,
          .remote_offsets = offsets,
          .lengths = lengths,
          .intent_type = 4}},
        TransferIntent::kForegroundGet);

    const auto status = operation.wait();
    EXPECT_TRUE(status.IsInvalidArgument()) << status.ToString();
    EXPECT_EQ(destination, std::vector<char>(destination.size(), 0));
    EXPECT_EQ(engine.unregisterLocalMemory(source.data()), 0);
    EXPECT_EQ(engine.unregisterLocalMemory(destination.data()), 0);
    EXPECT_EQ(engine.freeEngine(), 0);
}
#endif

#ifdef USE_CUDA
TEST_F(TransferTaskTest, TransferScatterHandlesFragmentedGpuBuffers) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device is unavailable";
    }

    constexpr size_t kBufferSize = 512;
    constexpr size_t kFragmentCount = 128;
    std::vector<char> source(kBufferSize), cpu_destination(kBufferSize, 0);
    std::iota(source.begin(), source.end(), 0);
    void *gpu_source = nullptr, *gpu_destination = nullptr;
    ASSERT_EQ(cudaMalloc(&gpu_source, kBufferSize), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&gpu_destination, kBufferSize), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(gpu_source, source.data(), kBufferSize,
                         cudaMemcpyHostToDevice),
              cudaSuccess);

    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17932"), 0);
    if (!engine.isUsingTent()) {
        ASSERT_NE(engine.installTransport("tcp", nullptr), nullptr);
    }
    ASSERT_EQ(engine.registerLocalMemory(source.data(), source.size(), "cpu:0"),
              0);
    ASSERT_EQ(engine.registerLocalMemory(cpu_destination.data(),
                                         cpu_destination.size(), "cpu:0"),
              0);
    ASSERT_EQ(engine.registerLocalMemory(gpu_source, kBufferSize, "cuda:0"), 0);
    ASSERT_EQ(
        engine.registerLocalMemory(gpu_destination, kBufferSize, "cuda:0"), 0);

    std::vector<size_t> destination_offsets, source_offsets,
        lengths(kFragmentCount, 1);
    std::vector<char> expected(kBufferSize, 0), actual(kBufferSize);
    for (size_t i = 0; i < kFragmentCount; ++i) {
        destination_offsets.push_back(i * 2);
        source_offsets.push_back(i * 3);
        expected[i * 2] = source[i * 3];
    }
    auto make_transfer = [&](void* remote_source, void* local_destination) {
        return TransferEngine::ScatterTransferRange{
            .opcode = TransferRequest::READ,
            .remote_segment = engine.getLocalIpAndPort(),
            .remote_base_offset = reinterpret_cast<uintptr_t>(remote_source),
            .remote_size = kBufferSize,
            .local_buffer = local_destination,
            .local_capacity = kBufferSize,
            .local_offsets = destination_offsets,
            .remote_offsets = source_offsets,
            .lengths = lengths,
            .on_fragment_complete = {},
        };
    };

    auto invalid_transfer = make_transfer(source.data(), gpu_destination);
    invalid_transfer.remote_offsets = {};
    EXPECT_TRUE(engine.transferScatter({invalid_transfer}).IsInvalidArgument());

    ASSERT_EQ(cudaMemset(gpu_destination, 0, kBufferSize), cudaSuccess);
    ASSERT_TRUE(
        engine.transferScatter({make_transfer(source.data(), gpu_destination)})
            .ok());
    ASSERT_EQ(cudaMemcpy(actual.data(), gpu_destination, kBufferSize,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(actual, expected);

    ASSERT_TRUE(engine
                    .transferScatter(
                        {make_transfer(gpu_source, cpu_destination.data())})
                    .ok());
    EXPECT_EQ(cpu_destination, expected);

    ASSERT_EQ(cudaMemset(gpu_destination, 0, kBufferSize), cudaSuccess);
    auto operation =
        engine.submitScatter({make_transfer(gpu_source, gpu_destination)});
    ASSERT_EQ(engine.freeEngine(), 0);
    ASSERT_TRUE(operation.wait().ok());
    ASSERT_EQ(cudaMemcpy(actual.data(), gpu_destination, kBufferSize,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(actual, expected);

    EXPECT_EQ(cudaFree(gpu_source), cudaSuccess);
    EXPECT_EQ(cudaFree(gpu_destination), cudaSuccess);
}
#endif

// Same-host endpoints from different processes are not locally addressable.
TEST_F(TransferTaskTest, IsSameProcessEndpoint) {
    // Empty inputs -> not same-process (cannot prove locality).
    EXPECT_FALSE(TransferSubmitter::isSameProcessEndpoint("", ""));
    EXPECT_FALSE(
        TransferSubmitter::isSameProcessEndpoint("", "192.168.1.10:12345"));
    EXPECT_FALSE(
        TransferSubmitter::isSameProcessEndpoint("192.168.1.10:12345", ""));

    // Identical ip:port -> same process.
    EXPECT_TRUE(TransferSubmitter::isSameProcessEndpoint("192.168.1.10:12345",
                                                         "192.168.1.10:12345"));

    // Same host, different port -> different process, NOT local.
    // This is the regression case fixed by this change.
    EXPECT_FALSE(TransferSubmitter::isSameProcessEndpoint(
        "192.168.1.10:12345", "192.168.1.10:12346"));

    // Different hosts -> not local.
    EXPECT_FALSE(TransferSubmitter::isSameProcessEndpoint(
        "192.168.1.10:12345", "192.168.1.11:12345"));

    // Hostname endpoints (non-P2P metadata mode) compare as full strings.
    EXPECT_TRUE(TransferSubmitter::isSameProcessEndpoint("host-a", "host-a"));
    EXPECT_FALSE(TransferSubmitter::isSameProcessEndpoint("host-a", "host-b"));
}

TEST_F(TransferTaskTest, BatchGetOffloadObjectHonorsLocalMemcpySetting) {
    setenv("MC_STORE_MEMCPY", "1", 1);
    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17933"), 0);
    const std::string endpoint = engine.getLocalIpAndPort();

    std::vector<char> source(512, 'A');
    std::vector<char> destination(512, 0);
    const std::vector<std::string> keys{"key"};
    const std::vector<uint64_t> pointers{
        reinterpret_cast<uintptr_t>(source.data())};
    const std::unordered_map<std::string, std::vector<Slice>> slices{
        {"key", {{nullptr, 0}, {destination.data(), destination.size()}}}};

    for (const auto access : {OffloadBufferAccess::kLocalAddress,
                              OffloadBufferAccess::kTransferEngine}) {
        std::shared_ptr<StorageBackend> backend;
        TransferSubmitter submitter(engine, backend, endpoint);
        std::fill(destination.begin(), destination.end(), 0);
        auto future = submitter.submit_batch_get_offload_object(
            endpoint, keys, pointers, slices, access,
            TransferIntent::kBackgroundPrefetch);
        ASSERT_TRUE(future);
        EXPECT_EQ(future->strategy(), TransferStrategy::LOCAL_MEMCPY);
        EXPECT_EQ(future->get(), ErrorCode::OK);
        EXPECT_EQ(destination, source);
        EXPECT_FALSE(submitter.submit_batch_get_offload_object(
            endpoint, keys, {std::numeric_limits<uint64_t>::max() - 7},
            {{"key", {{destination.data(), 16}}}},
            OffloadBufferAccess::kLocalAddress,
            TransferIntent::kBackgroundPrefetch));
    }
    EXPECT_EQ(destination, source);

    setenv("MC_STORE_MEMCPY", "0", 1);
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(engine, backend, endpoint);
    EXPECT_FALSE(submitter.submit_batch_get_offload_object(
        endpoint, keys, pointers, slices, OffloadBufferAccess::kLocalAddress,
        TransferIntent::kBackgroundPrefetch));
    EXPECT_EQ(engine.freeEngine(), 0);
}

#ifdef MOONCAKE_TEST_CUDA_H2D
TEST_F(TransferTaskTest, BatchGetOffloadObjectCopiesPinnedHostToGpu) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        GTEST_SKIP() << "CUDA device is unavailable";
    }

    setenv("MC_STORE_MEMCPY", "1", 1);
    constexpr size_t kSourceOffset = 128;
    constexpr size_t kSize = 4096;
    auto pinned_buffer =
        PinnedBufferPool::AllocatePinned(kSourceOffset + kSize);
    ASSERT_NE(pinned_buffer.pinned_host.addr, nullptr);
    void* pinned_source = pinned_buffer.data;
    void* gpu_destination = nullptr;
    ASSERT_EQ(cudaMalloc(&gpu_destination, kSize), cudaSuccess);
    std::memset(static_cast<char*>(pinned_source) + kSourceOffset, 0x5a, kSize);

    TransferEngine engine(false);
    ASSERT_EQ(engine.init("P2PHANDSHAKE", "localhost:17934"), 0);
    const std::string endpoint = engine.getLocalIpAndPort();
    {
        std::shared_ptr<StorageBackend> backend;
        TransferSubmitter submitter(engine, backend, endpoint);
        auto future = submitter.submit_batch_get_offload_object(
            endpoint, {"gpu"},
            {reinterpret_cast<uintptr_t>(static_cast<char*>(pinned_source) +
                                         kSourceOffset)},
            {{"gpu", {{gpu_destination, kSize}}}},
            OffloadBufferAccess::kLocalAddress,
            TransferIntent::kBackgroundPrefetch);
        ASSERT_TRUE(future);
        EXPECT_EQ(future->get(), ErrorCode::OK);
    }

    std::vector<unsigned char> actual(kSize);
    EXPECT_EQ(cudaMemcpy(actual.data(), gpu_destination, kSize,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(actual, std::vector<unsigned char>(kSize, 0x5a));
    EXPECT_EQ(engine.freeEngine(), 0);
    EXPECT_EQ(cudaFree(gpu_destination), cudaSuccess);
}
#endif
TEST_F(TransferTaskTest, CanUseLocalMemcpyRequiresSameProcessEndpoint) {
    ScopedEnvVar memcpy_enabled("MC_STORE_MEMCPY", "1");

    TransferEngine engine(false);
    ASSERT_EQ(
        engine.init("P2PHANDSHAKE", "127.0.0.1:30991", "127.0.0.1", 30991), 0);
    ASSERT_NE(engine.installTransport("tcp", nullptr), nullptr);

    std::shared_ptr<StorageBackend> storage_backend;
    TransferSubmitter submitter(engine, storage_backend, "127.0.0.1:30991");

    const auto local_endpoint = engine.getLocalIpAndPort();
    ASSERT_FALSE(local_endpoint.empty());
    EXPECT_TRUE(submitter.canUseLocalMemcpy(local_endpoint));

    EXPECT_FALSE(submitter.canUseLocalMemcpy("127.0.0.1:30992"));
    EXPECT_FALSE(submitter.canUseLocalMemcpy(""));
}

TEST_F(TransferTaskTest, CanUseLocalMemcpyHonorsMemcpyEnv) {
    ScopedEnvVar memcpy_disabled("MC_STORE_MEMCPY", "0");

    TransferEngine engine(false);
    ASSERT_EQ(
        engine.init("P2PHANDSHAKE", "127.0.0.1:30993", "127.0.0.1", 30993), 0);
    ASSERT_NE(engine.installTransport("tcp", nullptr), nullptr);

    std::shared_ptr<StorageBackend> storage_backend;
    TransferSubmitter submitter(engine, storage_backend, "127.0.0.1:30993");

    EXPECT_FALSE(submitter.canUseLocalMemcpy(engine.getLocalIpAndPort()));
}

TEST_F(TransferTaskTest, BatchWriteHonorsLocalMemcpySetting) {
    ScopedEnvVar memcpy_enabled("MC_STORE_MEMCPY", "1");

    TransferEngine engine(false);
    ASSERT_EQ(
        engine.init("P2PHANDSHAKE", "127.0.0.1:30995", "127.0.0.1", 30995), 0);

    std::vector<char> source(512, 'A');
    std::vector<char> destination(source.size(), 0);
    MemoryDescriptor memory;
    memory.buffer_descriptor.buffer_address_ =
        reinterpret_cast<uintptr_t>(destination.data());
    memory.buffer_descriptor.size_ = destination.size();
    memory.buffer_descriptor.transport_endpoint_ = engine.getLocalIpAndPort();
    memory.buffer_descriptor.protocol_ = "tcp";
    Replica::Descriptor replica;
    replica.descriptor_variant = memory;
    replica.status = ReplicaStatus::PROCESSING;

    std::shared_ptr<StorageBackend> storage_backend;
    {
        TransferSubmitter submitter(engine, storage_backend,
                                    engine.getLocalIpAndPort());
        std::vector<std::vector<Slice>> slices{
            {{source.data(), source.size()}}};
        auto future =
            submitter.submit_batch({replica}, slices, TransferRequest::WRITE,
                                   TransferIntent::kUnspecified);

        ASSERT_TRUE(future);
        EXPECT_EQ(future->strategy(), TransferStrategy::LOCAL_MEMCPY);
        EXPECT_EQ(future->get(), ErrorCode::OK);
    }
    EXPECT_EQ(destination, source);
    EXPECT_EQ(engine.freeEngine(), 0);
}

TEST_F(TransferTaskTest, RemoteTransferWaitCompletesCorrectly) {
    ScopedEnvVar memcpy_disabled("MC_STORE_MEMCPY", "0");
    ScopedEnvVar tent_config("MC_TENT_CONF", nullptr);
    constexpr size_t kSize = 16 * 1024 * 1024;
    std::vector<char> local(kSize, 0), remote(kSize, 'A');
    TransferEngine client(false), server(false);
    ASSERT_EQ(client.init("P2PHANDSHAKE", "127.0.0.1:0", "", 0, "tcp"), 0);
    ASSERT_EQ(server.init("P2PHANDSHAKE", "127.0.0.1:0", "", 0, "tcp"), 0);
    if (!client.isUsingTent()) {
        ASSERT_NE(client.installTransport("tcp", nullptr), nullptr);
        ASSERT_NE(server.installTransport("tcp", nullptr), nullptr);
    }
    ASSERT_EQ(client.registerLocalMemory(local.data(), local.size(), "cpu:0"),
              0);
    ASSERT_EQ(server.registerLocalMemory(remote.data(), remote.size(), "cpu:0"),
              0);

    MemoryDescriptor memory;
    memory.buffer_descriptor.buffer_address_ =
        reinterpret_cast<uintptr_t>(remote.data());
    memory.buffer_descriptor.size_ = remote.size();
    memory.buffer_descriptor.transport_endpoint_ = server.getLocalIpAndPort();
    memory.buffer_descriptor.protocol_ = "tcp";
    Replica::Descriptor replica;
    replica.descriptor_variant = memory;
    replica.status = ReplicaStatus::COMPLETE;
    std::shared_ptr<StorageBackend> backend;
    TransferSubmitter submitter(client, backend, client.getLocalIpAndPort());
    std::vector<Slice> slices{{local.data(), local.size()}};

    for (auto opcode : {TransferRequest::READ, TransferRequest::WRITE}) {
        if (opcode == TransferRequest::WRITE) {
            std::fill(local.begin(), local.end(), 'B');
        }
        auto future = submitter.submit(replica, slices, opcode);
        ASSERT_TRUE(future);
        EXPECT_EQ(future->strategy(), TransferStrategy::TRANSFER_ENGINE);
        ASSERT_EQ(future->get(), ErrorCode::OK);
        EXPECT_EQ(local, remote);
    }
    EXPECT_EQ(client.unregisterLocalMemory(local.data()), 0);
    EXPECT_EQ(server.unregisterLocalMemory(remote.data()), 0);
}

// Test TransferStrategy enum and stream operator
TEST_F(TransferTaskTest, TransferStrategyEnum) {
    // Test enum values
    EXPECT_EQ(static_cast<int>(TransferStrategy::LOCAL_MEMCPY), 0);
    EXPECT_EQ(static_cast<int>(TransferStrategy::TRANSFER_ENGINE), 1);
    EXPECT_EQ(static_cast<int>(TransferStrategy::FILE_READ), 2);
    EXPECT_EQ(static_cast<int>(TransferStrategy::EMPTY), 3);
    EXPECT_EQ(static_cast<int>(TransferStrategy::SPDK_NVMF), 4);

    // Test stream operator
    std::ostringstream oss;
    oss << TransferStrategy::LOCAL_MEMCPY;
    EXPECT_EQ(oss.str(), "LOCAL_MEMCPY");

    oss.str("");
    oss << TransferStrategy::TRANSFER_ENGINE;
    EXPECT_EQ(oss.str(), "TRANSFER_ENGINE");

    oss.str("");
    oss << TransferStrategy::SPDK_NVMF;
    EXPECT_EQ(oss.str(), "SPDK_NVMF");

    oss.str("");
    oss << TransferStrategy::FILE_READ;
    EXPECT_EQ(oss.str(), "FILE_READ");

    oss.str("");
    oss << TransferStrategy::EMPTY;
    EXPECT_EQ(oss.str(), "EMPTY");
}

}  // namespace mooncake

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
