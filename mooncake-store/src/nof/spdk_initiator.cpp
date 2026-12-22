#define _GNU_SOURCE

#include "nof/spdk_initiator.h"

#include <glog/logging.h>

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <map>
#include <mutex>
#include <sstream>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif
#include <thread>
#include <vector>

#include <spdk/env.h>
#include <spdk/nvme.h>

#include "config/spdk_controller_config.h"
#include "nof/multipath_config.h"
#include "nof/page_registry.h"
#include "nof/probe_context_pool.h"

namespace mooncake {
namespace {

void ApplyCtrlrOptsFromEnv(struct spdk_nvme_ctrlr_opts* opts) {
    opts->keep_alive_timeout_ms = 0;
    const auto config = SpdkControllerConfig::FromEnvironment();
    if (config.num_io_queues.has_value()) {
        opts->num_io_queues = *config.num_io_queues;
    }
    if (config.io_queue_size.has_value()) {
        opts->io_queue_size = *config.io_queue_size;
    }
    if (config.io_queue_requests.has_value()) {
        opts->io_queue_requests = *config.io_queue_requests;
    }
    if (config.transport_ack_timeout.has_value()) {
        opts->transport_ack_timeout = *config.transport_ack_timeout;
    }
    if (config.admin_queue_size.has_value()) {
        opts->admin_queue_size = *config.admin_queue_size;
    }
    if (config.fabrics_connect_timeout_us.has_value()) {
        opts->fabrics_connect_timeout_us = *config.fabrics_connect_timeout_us;
    }
    if (config.header_digest.has_value()) {
        opts->header_digest = *config.header_digest;
    }
    if (config.data_digest.has_value()) {
        opts->data_digest = *config.data_digest;
    }
    LOG(INFO) << "NVMe ctrlr opts: num_io_queues=" << opts->num_io_queues
              << ", io_queue_size=" << opts->io_queue_size
              << ", io_queue_requests=" << opts->io_queue_requests
              << ", keep_alive_timeout_ms=" << opts->keep_alive_timeout_ms
              << ", transport_ack_timeout="
              << static_cast<int>(opts->transport_ack_timeout)
              << ", admin_queue_size=" << opts->admin_queue_size
              << ", fabrics_connect_timeout_us="
              << opts->fabrics_connect_timeout_us
              << ", header_digest=" << opts->header_digest
              << ", data_digest=" << opts->data_digest;
}

// spdk_nvme_probe/spdk_nvme_detach mutate the NVMe driver's process-global
// controller state and are not thread-safe against each other. The
// pre-refactor SpdkWrapper was a process singleton whose ctrlrs_mutex
// serialized them; with per-instance initiators a process-wide lock is
// needed instead. Held only around the SPDK calls; the lock order is
// segments_mutex_ < NvmeCtrlrStateMutex (the destructor takes this lock while
// holding segments_mutex_, and no path takes segments_mutex_ while holding this
// one), so a slow probe still cannot stall cache lookups. Leaked to avoid
// any static destruction-order hazard.
std::mutex& NvmeCtrlrStateMutex() {
    static std::mutex* m = new std::mutex();
    return *m;
}

}  // namespace

// ---------------------------------------------------------------------------
// Shared, refcounted SPDK environment guard.
//
// DPDK EAL init is process-global. The env is acquired lazily on first use
// and, once initialized, pinned until process exit: SPDK v23.01.1 rejects a
// non-NULL-opts spdk_env_init after spdk_env_fini with -EINVAL, so a
// mid-process fini would break every later Acquire() in this process.
// ---------------------------------------------------------------------------

class SpdkEnvGuard {
   public:
    static std::shared_ptr<SpdkEnvGuard> Acquire() {
        std::lock_guard<std::mutex> lock(RegistryMutex());
        if (auto existing = Registry().lock()) {
            return existing;
        }
        // Raw pointer so an init failure can be plain-deleted under the lock
        // (the Deleter locks RegistryMutex; destroying a shared_ptr while
        // holding it would deadlock).
        auto* raw = new SpdkEnvGuard();
        if (!raw->ok_) {
            delete raw;
            return nullptr;
        }
        std::shared_ptr<SpdkEnvGuard> guard(raw, Deleter());
        Registry() = guard;
        ProcessPin() = guard;  // pinned until process exit (class comment)
        return guard;
    }

    SpdkEnvGuard(const SpdkEnvGuard&) = delete;
    SpdkEnvGuard& operator=(const SpdkEnvGuard&) = delete;

   private:
    SpdkEnvGuard() {
        // rte_eal_init may restrict the calling thread's CPU affinity, and
        // Linux threads inherit the creator's mask — without a restore,
        // threads the host app spawns later would be pinned to one core.
        // Save/restore the affinity around spdk_env_init (glibc-only APIs,
        // hence Linux-gated).
#if defined(__linux__)
        cpu_set_t orig_cpuset;
        CPU_ZERO(&orig_cpuset);
        const bool affinity_saved =
            pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t),
                                   &orig_cpuset) == 0;
#endif

        struct spdk_env_opts opts;
        spdk_env_opts_init(&opts);
        opts.name = "mooncake";
        // These are deployment knobs, not a no-huge compatibility mode. In
        // particular, env_context can select an isolated hugetlbfs mount with
        // DPDK's --huge-dir option while retaining the standard SPDK path.
        const char* core_mask = std::getenv("MC_NOF_CORE_MASK");
        if (core_mask && *core_mask != '\0') {
            opts.core_mask = core_mask;
        }
        const char* env_context = std::getenv("MC_NOF_ENV_CONTEXT");
        if (env_context && *env_context != '\0') {
            // SPDK 23.01.1 declares this as void*, but its DPDK backend reads
            // the argument string without modifying it. getenv's storage
            // outlives spdk_env_init.
            opts.env_context = const_cast<char*>(env_context);
        }
        const char* mem_size = std::getenv("MC_NOF_MEM_SIZE");
        if (mem_size && *mem_size != '\0') {
            char* end = nullptr;
            errno = 0;
            const unsigned long long size = std::strtoull(mem_size, &end, 10);
            if (errno != 0 || end == mem_size || *end != '\0' || size == 0 ||
                size > INT_MAX) {
                LOG(ERROR) << "Invalid MC_NOF_MEM_SIZE: " << mem_size
                           << "; expected a positive integer in MiB";
                return;
            }
            opts.mem_size = static_cast<int>(size);
        }
        // Containers without physical-address access (restricted
        // /proc/self/pagemap) cannot run IOVA-as-PA; MC_NOF_IOVA_MODE lets
        // operators opt into "va" there. When unset, SPDK keeps its
        // PA-preferred default (matching baseline SpdkWrapper).
        const char* iova_mode = std::getenv("MC_NOF_IOVA_MODE");
        if (iova_mode && *iova_mode != '\0') {
            opts.iova_mode = iova_mode;
        }
        ok_ = (spdk_env_init(&opts) == 0);

        // Best-effort restore of the caller's original affinity.
#if defined(__linux__)
        if (affinity_saved &&
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t),
                                   &orig_cpuset) != 0) {
            LOG(WARNING) << "Failed to restore calling thread CPU affinity "
                            "after SPDK env init";
        }
#endif

        if (!ok_) {
            LOG(ERROR) << "spdk_env_init failed"
                       << (iova_mode && *iova_mode != '\0'
                               ? ""
                               : " (in a container without "
                                 "physical-address access, set "
                                 "MC_NOF_IOVA_MODE=va)");
        }
    }

    // Runs when the last reference dies. In practice that never happens:
    // ProcessPin is deliberately leaked (see below), so one reference is
    // always alive and spdk_env_fini never runs — the OS reclaims DPDK
    // resources at process exit, and SPDK v23.01.1 could not be
    // re-initialized after fini anyway. spdk_env_fini is serialized with
    // Acquire via RegistryMutex: a concurrent Acquire holds the same mutex
    // while running spdk_env_init, so DPDK teardown and re-init can never
    // race.
    struct Deleter {
        void operator()(SpdkEnvGuard* p) const {
            std::lock_guard<std::mutex> lock(RegistryMutex());
            if (p->ok_) {
                spdk_env_fini();
            }
            delete p;
        }
    };

    static std::mutex& RegistryMutex() {
        // Deliberately leaked (like the ShmHelper singleton): the Deleter
        // can run after this mutex during static destruction when a guard's
        // last reference is held by an earlier-constructed function static.
        static std::mutex* m = new std::mutex();
        return *m;
    }
    static std::weak_ptr<SpdkEnvGuard>& Registry() {
        // Deliberately leaked (like RegistryMutex): a probe-only initiator
        // never registers memory, so the NofRegistryBundle below is first
        // constructed by its ~Impl backstop during static destruction —
        // after function-local static objects like this one have already been
        // destroyed. The bundle's constructor calls Acquire(), which must
        // not touch a destroyed static. Leaking also means the pin below
        // never releases, so spdk_env_fini never runs at all; the OS
        // reclaims DPDK resources at exit.
        static std::weak_ptr<SpdkEnvGuard>* w =
            new std::weak_ptr<SpdkEnvGuard>();
        return *w;
    }
    // Process-lifetime pin: keeps one reference from the first successful
    // Acquire until process exit, so the env is never finalized mid-process
    // (SPDK v23.01.1 cannot be re-initialized after fini). Leaked like
    // Registry() for the same static-destruction-order reason.
    static std::shared_ptr<SpdkEnvGuard>& ProcessPin() {
        static std::shared_ptr<SpdkEnvGuard>* pin =
            new std::shared_ptr<SpdkEnvGuard>();
        return *pin;
    }

    bool ok_{false};
};

// ---------------------------------------------------------------------------
// Process-global page registry singleton (#3131).
//
// SPDK's translation table is process-global, so the bookkeeping must be
// too: per-instance refcounts would let one initiator instance unmap pages
// another still uses. Each SpdkInitiator::Impl registers under its own
// `this` as the owner token.
//
// The bundle also pins the SPDK env from first use until process exit, so an
// UnregisterMemory can never run after spdk_env_fini.
// ---------------------------------------------------------------------------

#ifdef HAVE_SPDK_MEM_REGISTER
struct NofRegistryBundle {
    std::shared_ptr<SpdkEnvGuard> env;
    NofPageRegistry registry;

    NofRegistryBundle()
        : env(SpdkEnvGuard::Acquire()),
          registry(&spdk_mem_register, &spdk_mem_unregister) {}
};

NofRegistryBundle& GetNofRegistryBundle() {
    // Deliberately leaked (like RegistryMutex and the ShmHelper singleton):
    // avoids static-destruction-order issues with probe initiators' backstop
    // UnregisterAll. A probe-only process first constructs the bundle inside
    // that backstop during static destruction, so its constructor's Acquire()
    // runs late too — safe because Registry()/ProcessPin() are likewise
    // leaked and never destroyed.
    static NofRegistryBundle* bundle = new NofRegistryBundle();
    return *bundle;
}
#endif  // HAVE_SPDK_MEM_REGISTER

// ---------------------------------------------------------------------------
// Opaque handle definition — visible only inside this file.
// ---------------------------------------------------------------------------

class NofSegmentHandle {
   public:
    struct Path {
        struct spdk_nvme_ctrlr* ctrlr;
        struct spdk_nvme_qpair* qpair;
        struct spdk_nvme_ns* ns;
        std::string target_address;
        std::string source_address;
    };

    // A logical Mooncake segment is backed by independent NVMe-oF controllers
    // when multipath is enabled. Every sub-I/O is kept intact on one qpair.
    // Task queues can route one handle to more than one worker, while SPDK
    // qpairs are single-threaded: the same mutex covers submit and polling.
    std::mutex io_mutex;
    std::vector<Path> paths;
    size_t next_path{0};
    std::vector<uint64_t> submitted_reads;
    std::vector<uint64_t> submitted_writes;
    const bool trace_paths = std::getenv("MC_NOF_TRACE_PATHS") != nullptr;

    Path* NextPath() {
        if (paths.empty()) {
            return nullptr;
        }
        Path* path = &paths[next_path];
        next_path = (next_path + 1) % paths.size();
        return path;
    }
};

namespace {

struct tr_info {
    struct spdk_nvme_transport_id trid;
    std::string source_address;
    uint32_t ns;
};

struct ctrlr_info {
    struct spdk_nvme_ctrlr* ctrlr;
    std::string source_address;
};

// Process-unique owner tokens for the page registry: unlike an Impl's heap
// address, a monotonically increasing id is never recycled (a new Impl could
// otherwise inherit a dead one's leftover registration records).
std::atomic<uint64_t> g_nof_owner_token{1};

}  // namespace

// ---------------------------------------------------------------------------
// SpdkInitiator::Impl
// ---------------------------------------------------------------------------

class SpdkInitiator::Impl {
   public:
    Impl() = default;

    ~Impl() {
        if (!env_guard_) {
            return;
        }
        // Give timed-out probe commands a bounded chance to complete before
        // the qpairs are freed below.
        DrainQuarantinedProbes();
        {
            std::lock_guard<std::mutex> lock(segments_mutex_);
            std::lock_guard<std::mutex> nvme_lock(NvmeCtrlrStateMutex());
            for (auto& [_, segment] : segments_) {
                if (segment->trace_paths) {
                    for (size_t i = 0; i < segment->paths.size(); ++i) {
                        LOG(INFO)
                            << "NoF path I/O summary target="
                            << segment->paths[i].target_address
                            << " path_index=" << i
                            << " read_blocks=" << segment->submitted_reads[i]
                            << " write_blocks=" << segment->submitted_writes[i];
                    }
                }
                CleanupSegment(segment.get());
            }
            endpoints_.clear();
            segments_.clear();
        }
        {
            std::lock_guard<std::mutex> lock(probe_buffers_mutex_);
            for (auto& [_, probe_buffer] : probe_buffers_) {
                if (probe_buffer && probe_buffer->ptr) {
                    spdk_free(probe_buffer->ptr);
                    probe_buffer->ptr = nullptr;
                    probe_buffer->size = 0;
                }
            }
            probe_buffers_.clear();
        }
#ifdef HAVE_SPDK_MEM_REGISTER
        // Backstop, after all I/O teardown above: release every page
        // registration this instance still holds, in case the real-client
        // teardown path missed any.
        if (GetNofRegistryBundle().registry.UnregisterAll(owner_token_) !=
            ErrorCode::OK) {
            LOG(ERROR) << "NoF initiator teardown could not release all page "
                          "registrations; they stay registered until process "
                          "exit";
        }
#endif
        // env_guard_ is released after all qpair/ctrlr teardown above. That
        // only drops this instance's reference: in HAVE_SPDK_MEM_REGISTER
        // builds the leaked NofRegistryBundle keeps the env pinned for the
        // whole process, so spdk_env_fini (in ~SpdkEnvGuard) never runs here.
    }

    NofSegmentHandle* OpenSegment(const std::string& tr_str,
                                  bool use_read_cache = false) {
        if (!EnsureEnv()) {
            return nullptr;
        }
        if (use_read_cache) {
            std::lock_guard<std::mutex> lock(segments_mutex_);
            auto cached = endpoints_.find(tr_str);
            if (cached != endpoints_.end() &&
                cached->second.environment.MatchesCurrent()) {
                return cached->second.handle;
            }
        }
        const auto multipath = NofMultipathConfigFromEnvironment();
        if (!multipath.valid) {
            LOG(ERROR) << "Invalid NoF multipath configuration; refusing to "
                          "connect with reduced RDMA paths";
            return nullptr;
        }
        const auto expanded = ExpandNofTransportAddresses(tr_str, multipath);
        if (expanded.empty()) {
            LOG(ERROR) << "NoF transport does not match the configured "
                          "multipath target list: "
                       << tr_str;
            return nullptr;
        }

        // One transport string identifies one logical segment and therefore
        // one worker-affinity handle. Controllers and qpairs are expanded
        // inside that handle rather than registered as additional segments.
        const std::string segment_key = NofTransportSegmentKey(tr_str);
        if (segment_key.empty()) {
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(segments_mutex_);
        auto existing = segments_.find(segment_key);
        if (existing != segments_.end()) {
            return existing->second.get();
        }

        auto segment = std::make_unique<NofSegmentHandle>();
        for (size_t i = 0; i < expanded.size(); ++i) {
            tr_info tr;
            if (ParseTransPortStr(expanded[i], &tr) != 0) {
                CleanupFailedSegment(segment.get());
                return nullptr;
            }
            if (i < multipath.source_addresses.size()) {
                tr.source_address = NofAddressScope(
                    multipath.source_addresses[i], tr.trid.traddr);
            }
            if (!ConnectPath(&tr, segment.get())) {
                CleanupFailedSegment(segment.get());
                return nullptr;
            }
        }
        NofSegmentHandle* result = segment.get();
        result->submitted_reads.resize(result->paths.size(), 0);
        result->submitted_writes.resize(result->paths.size(), 0);
        segments_[segment_key] = std::move(segment);
        // Index only the first spelling per connected segment. Arbitrary
        // equivalent transport strings must not grow the index indefinitely.
        endpoints_.emplace(tr_str, Endpoint{result, {}});
        return result;
    }

    uint32_t GetBlockSize(const NofSegmentHandle* handle) {
        if (!handle || handle->paths.empty() || !handle->paths.front().ns) {
            return kInvalidBlockSize;
        }
        return spdk_nvme_ns_get_sector_size(handle->paths.front().ns);
    }

    int SubmitIO(NofSegmentHandle* handle, void* buffer, uint64_t byte_offset,
                 uint64_t byte_length, NofIOOp op, NofIOAdaptor* adaptor) {
        if (!handle || !buffer || byte_length == 0 || !adaptor ||
            !adaptor->cb) {
            return -EINVAL;
        }
        std::lock_guard<std::mutex> lock(handle->io_mutex);
        const size_t path_index = handle->next_path;
        auto* path = handle->NextPath();
        if (!path || !path->qpair || !path->ns) {
            return -EINVAL;
        }
        const uint32_t block_size = spdk_nvme_ns_get_sector_size(path->ns);
        // Interface precondition, enforced at submit time.
        if (block_size == 0 || byte_offset % block_size != 0 ||
            byte_length % block_size != 0) {
            LOG(ERROR) << "SubmitIO alignment violation: offset=" << byte_offset
                       << " length=" << byte_length
                       << " block_size=" << block_size;
            return -EINVAL;
        }

        const uint64_t lba = byte_offset / block_size;
        const uint32_t lba_count =
            static_cast<uint32_t>(byte_length / block_size);
        if (op == NofIOOp::kRead) {
            const int rc = spdk_nvme_ns_cmd_read(
                path->ns, path->qpair, buffer, lba, lba_count,
                IOCompleteTrampoline, adaptor, 0);
            if (rc == 0) {
                handle->submitted_reads[path_index] += lba_count;
            }
            return rc;
        }
        if (op == NofIOOp::kWrite) {
            const int rc = spdk_nvme_ns_cmd_write(
                path->ns, path->qpair, buffer, lba, lba_count,
                IOCompleteTrampoline, adaptor, 0);
            if (rc == 0) {
                handle->submitted_writes[path_index] += lba_count;
            }
            return rc;
        }
        return -EINVAL;
    }

    int64_t PollCompletion(NofSegmentHandle* handle, uint32_t max_completions) {
        if (!handle || handle->paths.empty()) {
            return -EINVAL;
        }
        int64_t total = 0;
        std::lock_guard<std::mutex> lock(handle->io_mutex);
        for (auto& path : handle->paths) {
            // max_completions == 0 means "all pending" (SPDK dialect, kept as
            // an explicit interface contract).
            const int64_t rc = spdk_nvme_qpair_process_completions(
                path.qpair, max_completions);
            if (rc < 0) {
                return rc;
            }
            total += rc;
        }
        return total;
    }

    ErrorCode RegisterMemory(void* ptr, size_t size) {
        if (!ptr || size == 0) {
            return ErrorCode::INVALID_PARAMS;
        }
        if (!EnsureEnv()) {
            return ErrorCode::INTERNAL_ERROR;
        }
#ifdef HAVE_SPDK_MEM_REGISTER
        // A non-aligned ptr is floored to its 2MB page, which assumes the
        // whole containing page is mapped and hugepage-backed — warn loudly
        // rather than fail silently later inside SPDK.
        if (reinterpret_cast<uintptr_t>(ptr) & ((2ULL << 20) - 1)) {
            LOG(WARNING) << "RegisterMemory: ptr " << ptr
                         << " is not 2MB-aligned; registering the whole "
                            "containing 2MB pages, which must be mapped "
                            "and hugepage-backed";
        }
        // Registrations are charged per initiator instance via owner_token_.
        return GetNofRegistryBundle().registry.Register(owner_token_, ptr,
                                                        size);
#else
        LOG(WARNING) << "SPDK build lacks spdk_mem_register; NoF over RDMA "
                        "will fail for unregistered user buffers (#3131)";
        return ErrorCode::OK;
#endif
    }

    ErrorCode UnregisterMemory(void* ptr) {
#ifdef HAVE_SPDK_MEM_REGISTER
        return GetNofRegistryBundle().registry.Unregister(owner_token_, ptr);
#else
        (void)ptr;
        return ErrorCode::OK;
#endif
    }

    bool ProbeSegment(const std::string& tr_str, uint32_t timeout_ms,
                      std::string* error_reason) {
        if (!EnsureEnv()) {
            if (error_reason) {
                *error_reason = "spdk_env_init_fail";
            }
            return false;
        }

        NofSegmentHandle* seg_handle = OpenSegment(tr_str);
        if (!seg_handle) {
            if (error_reason) {
                *error_reason = "open_fail";
            }
            return false;
        }

        uint32_t block_size = GetBlockSize(seg_handle);
        if (block_size == kInvalidBlockSize || block_size == 0) {
            if (error_reason) {
                *error_reason = "invalid_block_size";
            }
            return false;
        }

        ProbeBuffer* probe_buffer =
            GetOrCreateProbeBuffer(tr_str, block_size, error_reason);
        if (!probe_buffer || !probe_buffer->ptr) {
            return false;
        }

        NofProbeContext* probe_ctx = probe_pool_.Acquire();
        // The probe reuses the normal submit path with an embedded adaptor,
        // exactly like the worker pool's pooled sub-tasks.
        probe_ctx->adaptor = {&ProbeReadComplete, probe_ctx};
        probe_ctx->seg = seg_handle;
        int ret = SubmitIO(seg_handle, probe_buffer->ptr, 0, block_size,
                           NofIOOp::kRead, &probe_ctx->adaptor);
        if (ret != 0) {
            // Nothing was submitted, so no completion can arrive.
            probe_pool_.Recycle(probe_ctx);
            if (error_reason) {
                *error_reason = "submit_fail";
            }
            return false;
        }

        auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(timeout_ms);
        while (!probe_ctx->done.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
            PollCompletion(seg_handle, 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }

        const bool done = probe_ctx->done.load(std::memory_order_acquire);
        const bool ok =
            done && probe_ctx->success.load(std::memory_order_acquire);
        if (!ok && error_reason) {
            if (!done) {
                *error_reason = "completion_timeout";
            } else {
                std::lock_guard<std::mutex> lock(probe_ctx->error_mutex);
                *error_reason = probe_ctx->error_reason.empty()
                                    ? "completion_error"
                                    : probe_ctx->error_reason;
            }
        }

        if (done) {
            // Recycle only after the caller has read all results, never
            // inside the callback.
            probe_pool_.Recycle(probe_ctx);
        } else {
            // The timed-out command is still in flight and retains
            // &probe_ctx->adaptor: quarantine until the stale callback runs.
            probe_pool_.Quarantine(probe_ctx);
        }
        return ok;
    }

   private:
    struct ProbeBuffer {
        void* ptr{nullptr};
        uint32_t size{0};

        ProbeBuffer() = default;
        ProbeBuffer(const ProbeBuffer&) = delete;
        ProbeBuffer& operator=(const ProbeBuffer&) = delete;
        ProbeBuffer(ProbeBuffer&&) = delete;
        ProbeBuffer& operator=(ProbeBuffer&&) = delete;
    };

    bool EnsureEnv() {
        // Locked check-then-set: an unlocked read of a shared_ptr member is
        // a torn-read UB. Cold path, one mutex acquisition is negligible.
        std::lock_guard<std::mutex> lock(env_mutex_);
        if (!env_guard_) {
            env_guard_ = SpdkEnvGuard::Acquire();
        }
        return env_guard_ != nullptr;
    }

    static void IOCompleteTrampoline(void* cb_arg,
                                     const struct spdk_nvme_cpl* cpl) {
        auto* adaptor = static_cast<NofIOAdaptor*>(cb_arg);
        NofIOCompletion completion;
        if (spdk_nvme_cpl_is_error(cpl)) {
            completion.success = false;
            completion.sc = cpl->status.sc;
            completion.sct = cpl->status.sct;
            completion.error_string =
                spdk_nvme_cpl_get_status_string(&cpl->status);
        } else {
            completion.success = true;
        }
        adaptor->cb(adaptor->ctx, completion);
    }

    static void ProbeReadComplete(void* ctx, const NofIOCompletion& c) {
        auto* probe_ctx = reinterpret_cast<NofProbeContext*>(ctx);
        if (!c.success) {
            {
                std::lock_guard<std::mutex> lock(probe_ctx->error_mutex);
                probe_ctx->error_reason =
                    std::string("completion_error:") + c.error_string;
            }
            probe_ctx->success.store(false, std::memory_order_release);
        } else {
            probe_ctx->success.store(true, std::memory_order_release);
        }
        probe_ctx->done.store(true, std::memory_order_release);
        // No recycle here — see ProbeSegment.
    }

    int ParseTransPortStr(const std::string& tr_str, tr_info* info) {
        std::memset(&info->trid, 0, sizeof(info->trid));
        info->ns = 1;

        // SPDK 23.01.1 does not recognize Mooncake's ns:N extension. Its
        // parser returns on that unknown token without consuming later fields,
        // so a leading namespace would silently leave traddr empty. Its parse
        // loop also requires the final value to end at NUL rather than trailing
        // whitespace. Pass only native fields, preserving %interface scope.
        std::istringstream tokens(tr_str);
        std::string native_transport;
        std::string token;
        while (tokens >> token) {
            if (token.rfind("ns:", 0) == 0) {
                const auto* end = token.data() + token.size();
                const auto result =
                    std::from_chars(token.data() + 3, end, info->ns);
                if (result.ec != std::errc{} || result.ptr != end ||
                    !info->ns) {
                    LOG(ERROR) << "Invalid NoF namespace";
                    return -1;
                }
                continue;
            }
            if (!native_transport.empty()) {
                native_transport += ' ';
            }
            native_transport += token;
        }
        if (spdk_nvme_transport_id_parse(&info->trid,
                                         native_transport.c_str()) != 0) {
            LOG(ERROR) << "Error parsing transport address";
            return -1;
        }

        VLOG(1) << "Native NoF transport input=" << native_transport;
        LOG(INFO) << "traddr:" << info->trid.traddr
                  << "trsvcid:" << info->trid.trsvcid << "ns:" << info->ns
                  << "subnqn:" << info->trid.subnqn
                  << "trtype:" << info->trid.trtype;

        return 0;
    }

    int ConnectController(const struct spdk_nvme_transport_id* trid,
                          ctrlr_info* info) {
        struct spdk_nvme_ctrlr_opts opts;
        spdk_nvme_ctrlr_get_default_ctrlr_opts(&opts, sizeof(opts));
        ApplyCtrlrOptsFromEnv(&opts);
        if (!info->source_address.empty()) {
            if (info->source_address.size() > sizeof(opts.src_addr) - 1) {
                LOG(ERROR) << "NoF source address is too long";
                return -1;
            }
            std::memcpy(opts.src_addr, info->source_address.c_str(),
                        info->source_address.size() + 1);
            // Zero selects an ephemeral RDMA-CM source port while keeping the
            // explicitly selected source interface/address.
            std::memcpy(opts.src_svcid, "0", 2);
        }
        LOG(INFO) << "Directly connecting to " << trid->traddr << " "
                  << trid->subnqn
                  << (info->source_address.empty()
                          ? ""
                          : " from " + info->source_address);

        // A full subsystem NQN selects SPDK's direct-connect path. Each path
        // uses an independent controller and retains its source-address opts;
        // do not use discovery, whose records carry canonical link-local
        // addresses without %interface.
        std::lock_guard<std::mutex> nvme_lock(NvmeCtrlrStateMutex());
        info->ctrlr = spdk_nvme_connect(trid, &opts, sizeof(opts));
        if (info->ctrlr) {
            LOG(INFO) << "Attached to " << trid->traddr << " " << trid->subnqn;
            return 0;
        }
        return -1;
    }

    bool ConnectPath(const tr_info* tr, NofSegmentHandle* segment) {
        ctrlr_info info;
        info.ctrlr = nullptr;
        info.source_address = tr->source_address;
        if (ConnectController(&tr->trid, &info) != 0) {
            LOG(ERROR) << "Failed to connect NoF path target="
                       << tr->trid.traddr << " source=" << tr->source_address;
            return false;
        }

        struct spdk_nvme_ns* ns = nullptr;
        if (spdk_nvme_ctrlr_is_active_ns(info.ctrlr, tr->ns)) {
            ns = spdk_nvme_ctrlr_get_ns(info.ctrlr, tr->ns);
        } else {
            LOG(ERROR) << "spdk_nvme_ctrlr_is_active_ns failed for ns="
                       << tr->ns;
        }
        if (ns && !segment->paths.empty()) {
            auto* first = segment->paths.front().ns;
            const auto* a = spdk_nvme_ns_get_data(first);
            const auto* b = spdk_nvme_ns_get_data(ns);
            if (!a || !b ||
                spdk_nvme_ns_get_sector_size(first) !=
                    spdk_nvme_ns_get_sector_size(ns) ||
                spdk_nvme_ns_get_num_sectors(first) !=
                    spdk_nvme_ns_get_num_sectors(ns) ||
                std::memcmp(a->nguid, b->nguid, sizeof(a->nguid)) ||
                std::memcmp(&a->eui64, &b->eui64, sizeof(a->eui64))) {
                LOG(ERROR) << "NoF paths disagree on namespace geometry or "
                              "identity, ns="
                           << tr->ns;
                std::lock_guard<std::mutex> nvme_lock(NvmeCtrlrStateMutex());
                spdk_nvme_detach(info.ctrlr);
                return false;
            }
        }
        struct spdk_nvme_qpair* qpair =
            ns ? spdk_nvme_ctrlr_alloc_io_qpair(info.ctrlr, nullptr, 0)
               : nullptr;
        if (!qpair) {
            LOG(ERROR) << "alloc spdk_nvme_qpair failed for target="
                       << tr->trid.traddr;
            std::lock_guard<std::mutex> nvme_lock(NvmeCtrlrStateMutex());
            spdk_nvme_detach(info.ctrlr);
            return false;
        }
        segment->paths.push_back(
            {info.ctrlr, qpair, ns, tr->trid.traddr, tr->source_address});
        LOG(INFO) << "NoF path ready ns=" << tr->ns
                  << " target=" << tr->trid.traddr
                  << " source=" << tr->source_address
                  << " path_index=" << segment->paths.size() - 1;
        return true;
    }

    void CleanupFailedSegment(NofSegmentHandle* segment) {
        std::lock_guard<std::mutex> nvme_lock(NvmeCtrlrStateMutex());
        CleanupSegment(segment);
    }

    static void CleanupSegment(NofSegmentHandle* segment) {
        for (auto& path : segment->paths) {
            if (path.qpair) {
                spdk_nvme_ctrlr_free_io_qpair(path.qpair);
                path.qpair = nullptr;
            }
            if (path.ctrlr) {
                spdk_nvme_detach(path.ctrlr);
                path.ctrlr = nullptr;
            }
        }
    }

    ProbeBuffer* GetOrCreateProbeBuffer(const std::string& tr_str,
                                        uint32_t block_size,
                                        std::string* error_reason) {
        std::lock_guard<std::mutex> lock(probe_buffers_mutex_);
        auto& probe_buffer = probe_buffers_[tr_str];
        if (!probe_buffer) {
            probe_buffer = std::make_unique<ProbeBuffer>();
        }

        if (probe_buffer->ptr != nullptr && probe_buffer->size == block_size) {
            return probe_buffer.get();
        }

        if (probe_buffer->ptr != nullptr) {
            spdk_free(probe_buffer->ptr);
            probe_buffer->ptr = nullptr;
            probe_buffer->size = 0;
        }

        probe_buffer->ptr =
            spdk_zmalloc(block_size, 0x1000, nullptr, -1, SPDK_MALLOC_DMA);
        if (!probe_buffer->ptr) {
            if (error_reason) {
                *error_reason = "alloc_fail";
            }
            return nullptr;
        }
        probe_buffer->size = block_size;
        return probe_buffer.get();
    }

    // Bounded grace period for timed-out probes at teardown: SPDK requires
    // a qpair to have no outstanding I/O when freed, and completions are
    // only processed by polling.
    void DrainQuarantinedProbes() {
        const auto stale = probe_pool_.QuarantinedSnapshot();
        if (stale.empty()) {
            return;
        }
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
        bool pending = true;
        while (pending && std::chrono::steady_clock::now() < deadline) {
            pending = false;
            for (auto* ctx : stale) {
                if (ctx->done.load(std::memory_order_acquire) || !ctx->seg) {
                    continue;
                }
                PollCompletion(ctx->seg, 0);
                pending = pending || !ctx->done.load(std::memory_order_acquire);
            }
            if (pending) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        if (pending) {
            LOG(WARNING) << "Timed-out probe command(s) still outstanding at "
                            "initiator teardown; dropped with the qpair";
        }
    }

    // Member order matters: env_guard_ is declared FIRST so it is destroyed
    // LAST — all qpairs/ctrlrs are detached before spdk_env_fini runs.
    std::shared_ptr<SpdkEnvGuard> env_guard_;
    // Process-unique registry owner token (see g_nof_owner_token).
    const uint64_t owner_token_ =
        g_nof_owner_token.fetch_add(1, std::memory_order_relaxed);
    std::mutex env_mutex_;
    std::map<std::string, std::unique_ptr<NofSegmentHandle>> segments_;
    struct Endpoint {
        NofSegmentHandle* handle;
        NofMultipathEnvironment environment;
    };
    std::map<std::string, Endpoint> endpoints_;
    std::mutex segments_mutex_;
    std::map<std::string, std::unique_ptr<ProbeBuffer>> probe_buffers_;
    std::mutex probe_buffers_mutex_;
    NofProbeContextPool probe_pool_;
};

// ---------------------------------------------------------------------------
// SpdkInitiator forwarding
// ---------------------------------------------------------------------------

SpdkInitiator::SpdkInitiator() : impl_(std::make_unique<Impl>()) {}
SpdkInitiator::~SpdkInitiator() = default;

NofSegmentHandle* SpdkInitiator::OpenSegment(const std::string& tr_str) {
    return impl_->OpenSegment(tr_str);
}

NofSegmentHandle* SpdkInitiator::OpenReadSegment(const std::string& tr_str) {
    return impl_->OpenSegment(tr_str, true);
}

bool SpdkInitiator::ProbeSegment(const std::string& tr_str, uint32_t timeout_ms,
                                 std::string* error_reason) {
    return impl_->ProbeSegment(tr_str, timeout_ms, error_reason);
}

uint32_t SpdkInitiator::GetBlockSize(const NofSegmentHandle* handle) {
    return impl_->GetBlockSize(handle);
}

int SpdkInitiator::SubmitIO(NofSegmentHandle* handle, void* buffer,
                            uint64_t byte_offset, uint64_t byte_length,
                            NofIOOp op, NofIOAdaptor* adaptor) {
    return impl_->SubmitIO(handle, buffer, byte_offset, byte_length, op,
                           adaptor);
}

int64_t SpdkInitiator::PollCompletion(NofSegmentHandle* handle,
                                      uint32_t max_completions) {
    return impl_->PollCompletion(handle, max_completions);
}

ErrorCode SpdkInitiator::RegisterMemory(void* ptr, size_t size) {
    return impl_->RegisterMemory(ptr, size);
}

ErrorCode SpdkInitiator::UnregisterMemory(void* ptr) {
    return impl_->UnregisterMemory(ptr);
}

NofCapabilities SpdkInitiator::GetCapabilities() const {
    NofCapabilities caps;
    caps.supports_sgl = false;  // flips when PR #3251's SGL path lands here
    caps.dma_alignment = 4;
    // Upper bound: registration capability exists in this build;
    // not transport-specific. RegisterMemory on TCP NVMe-oF is harmless,
    // callers must not skip it based on this flag.
#ifdef HAVE_SPDK_MEM_REGISTER
    caps.requires_memory_registration = true;
#else
    caps.requires_memory_registration = false;
#endif
    return caps;
}

// ---------------------------------------------------------------------------
// SpdkDmaAllocator
// ---------------------------------------------------------------------------

SpdkDmaAllocator::SpdkDmaAllocator() = default;
SpdkDmaAllocator::~SpdkDmaAllocator() = default;

void* SpdkDmaAllocator::Alloc(size_t size, size_t align, int socket_id) {
    {
        // Locked check-then-set: an unlocked read of a shared_ptr member is
        // a torn-read UB.
        std::lock_guard<std::mutex> lock(env_mutex_);
        if (!env_guard_) {
            env_guard_ = SpdkEnvGuard::Acquire();
            if (!env_guard_) {
                return nullptr;
            }
        }
    }
    return spdk_zmalloc(size, align, nullptr, socket_id, SPDK_MALLOC_DMA);
}

void SpdkDmaAllocator::Free(void* ptr) {
    if (ptr) {
        spdk_free(ptr);
    }
}

}  // namespace mooncake
