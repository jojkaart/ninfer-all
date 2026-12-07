#pragma once

// Disk-resident experts: they stay in the artifact's files and a device pool of slots holds the
// ones passes route to. Before a layer's experts run, prepare() makes every expert the layer's
// tokens routed to resident: the slots of the least recently used experts (never one the same call
// needs) take the missing ones, read from the files through the OS page cache into a page-locked
// staging ring (several reads in flight at once) and copied on the layer's stream, and the layer's
// expert tables are pointed at them. Empty slots are taken first, then released ones, then by
// CLOCK. Each device's layers share one pool whose slots fit their
// widest expert, except a layer marked own_pool whose experts are wider: it has slots of its own
// when the device's budget holds them beside the widest call of the others.
// The host memory this mode needs is the staging ring; the page cache keeps what the system can
// spare.

#include "core/qtype.h"
#include "core/device.h"
#include "core/expert_disk.h"
#include "models/qwen4_exp/model.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ninfer::models::qwen4_exp {

// A projection's geometry, for CPU products (ops/moe_experts/gguf_expert_cpu.h).
struct ExpertCpuProjection {
    QType format           = QType::GGUF_Q2_0;
    std::int64_t row_bytes = 0;
    std::int32_t rows      = 0;
    std::int32_t k         = 0;
};

struct ExpertStreamLayer {
    std::size_t rank    = 0;
    cudaStream_t stream = nullptr;
    // Gate, up and down: every expert's location, and the device table the kernels read.
    std::array<std::span<const ExpertLocation>, 3> experts;
    std::array<void*, 3> tables{};
    // The most experts one call routes to, 0 for every expert of the layer.
    std::size_t widest_call = 0;
    // The MTP block, whose experts may be stored wider than the text layers': with slots of their
    // own, the text layers' slots are not sized for them.
    bool own_pool = false;
    // Gate, up and down for CPU products of experts held in the RAM tier; rows 0 leaves every
    // expert of the layer to the GPU.
    std::array<ExpertCpuProjection, 3> cpu{};
    // Experts each token routes to (for weighing a prompt chunk's routes); 0 if unknown.
    std::int32_t top = 0;
};

struct ExpertStreamStats {
    std::uint64_t routes     = 0; // distinct (call, expert) needs
    std::uint64_t hits       = 0; // of them, already resident
    std::uint64_t read_bytes = 0;
    std::uint32_t slots      = 0;
    double read_seconds      = 0.0;
    // Pools of two slot sizes: room one size took from the other, and the experts it moved.
    std::uint64_t conversions = 0;
    std::uint64_t relocations = 0;
    // Misses copied back from the RAM tier (NINFER_EXPERT_RAM_MIB) instead of read from the files.
    std::uint64_t ram_hits = 0;
    // Times the RAM tier moved the line between its entry sizes.
    std::uint64_t ram_conversions = 0;
    // Experts and pairs the CPU computed from the RAM tier instead of copying them to the device.
    std::uint64_t cpu_experts = 0;
    std::uint64_t cpu_pairs   = 0;
    std::uint64_t promotions  = 0; // CPU experts copied into device slots in the background
    // Times a RAM entry was needed while a promotion's write-back into it was still running.
    std::uint64_t writeback_waits = 0;
    // CPU experts not promoted: not hot enough to evict the coldest slot's expert for.
    std::uint64_t promotions_refused = 0;
    std::uint64_t preloaded = 0; // experts preload() loaded
    std::uint64_t prefetched = 0; // experts copied ahead of a prompt pass's next layer
    std::uint64_t lent_slots = 0; // slots in the workspace lent between prompts
    std::uint64_t lent_hits  = 0; // routes those slots served
    std::uint64_t lent_fills = 0; // experts copied into them
    std::uint64_t prefetched_ssd = 0; // of them, read from the files in the background
    // Experts only in the files that a prefetch left to the next layer: no room in the buffer.
    std::uint64_t prefetch_ssd_skipped = 0;
};

class ExpertStream {
public:
    // With `grows` (the automatic cache) the pools are laid out as `bytes_by_rank` lays them, but
    // start at half of it, or at the widest call of their layers if that is more; grow() adds to
    // them once startup is done. `disk`: a drive mirror whose copies the reads of odd stripes go
    // to, and the direct path (core/expert_disk.h).
    ExpertStream(DeviceContext& device, const std::vector<std::filesystem::path>& files,
                 std::vector<ExpertStreamLayer> layers,
                 std::span<const std::uint64_t> bytes_by_rank, bool grows = false,
                 const ExpertDiskReads& disk = {});
    ~ExpertStream();
    ExpertStream(const ExpertStream&)            = delete;
    ExpertStream& operator=(const ExpertStream&) = delete;

    // Makes every expert in `ids` resident for `layer` and its tables point at them, on the
    // layer's stream. Returns once the copies are queued; the staging ring is reused only after
    // the copies that read it finish. With `release_others` (a prompt span's last chunk), the
    // layer's residents `ids` lacks become the first slots later calls take once every slot holds
    // an expert, oldest release first, unless a call routes to them before: the earlier layers keep
    // their last chunk's experts while the later layers of the span read theirs.
    // With `cpu` (a decode call, cpu_enabled()), missing experts held in the RAM tier may be left
    // to the CPU: they stay in RAM, and cpu_pairs() says how many pairs compute_cpu() must give.
    // So that the layer never waits for those copies, the experts the CPU computes are also copied
    // to device slots on a separate stream once compute_cpu() has read them (unless
    // NINFER_EXPERT_PROMOTE=0); the layer's next prepare() switches its tables to them.
    // One sequence's columns in a pass: its slot, columns [column, column + count) of the call's
    // routes, and the position of its first column.
    struct PassSpan {
        std::uint32_t sequence = 0;
        std::int32_t column    = 0;
        std::int32_t count     = 0;
        std::uint32_t position = 0;
    };
    // Says what the layer calls until the next begin_pass() are: a prompt pass (its routes count
    // as decoding the prompt would count them, for each sequence apart) or a decode or
    // verification pass (each expert routed to counts once per call).
    void begin_pass(bool prompt, std::span<const PassSpan> spans);

    void prepare(std::size_t layer, std::span<const std::int32_t> ids, bool release_others,
                 bool cpu = false);
    // Whether prepare may leave experts to the CPU: a RAM tier and NINFER_EXPERT_CPU_SHARE > 0 or
    // auto (the split that the measured CPU and copy speeds give).
    [[nodiscard]] bool cpu_enabled() const noexcept;
    // After prepare: the pairs left to the CPU (0: none), and the call's routes with those -1,
    // which the device's routes must become before the experts' kernels run.
    [[nodiscard]] std::int32_t cpu_pairs() const noexcept;
    [[nodiscard]] const std::int32_t* cpu_ids() const noexcept;
    // The CPU's products of those pairs from the layer input `m` (BF16 [hidden, tokens], host),
    // bit for bit the GPU's decode products, into products(), product_pairs() and product_count():
    // page-locked host memory the kernels read (ops::moe_experts_gguf_decode_finish). The next
    // prepare() overwrites them, so the kernels that read them must have run by then.
    void compute_cpu(const std::uint16_t* m, std::int32_t tokens);
    [[nodiscard]] const float* products() const noexcept;
    [[nodiscard]] const std::int32_t* product_pairs() const noexcept;
    [[nodiscard]] const std::int32_t* product_count() const noexcept;
    [[nodiscard]] ExpertStreamStats stats() const noexcept;
    // The device memory of `layer`'s slots, its pool's own block and grow's (empty until then):
    // a table entry inside either is a resident expert.
    using Ranges = std::array<std::pair<std::uintptr_t, std::uintptr_t>, 2>;
    [[nodiscard]] Ranges storage(std::size_t layer) const;
    // Once startup's allocations are done: more empty slots for the pool of each rank that the
    // budget sizes (not a layer's own slots, which hold its widest call), from `bytes_by_rank`,
    // taken before any slot that holds an expert. Returns the bytes each rank gave. At most once.
    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank);
    // Fills the device slots, then the RAM tier, with the experts `counts` (a routing profile:
    // per layer, routes per expert) ranks highest. Call once, after grow and before serving.
    void preload(const std::vector<std::vector<std::uint64_t>>& counts);
    // Routes per expert since startup plus half the preloaded profile's: the profile to save.
    [[nodiscard]] std::vector<std::vector<std::uint64_t>> totals() const;
    // The device memory the pools of `rank` hold.
    [[nodiscard]] std::uint64_t pool_bytes(std::size_t rank) const;
    // Device memory of `rank` that no decode or verification pass reaches: each region
    // [base, base + bytes).
    // Between prompts it holds copies of the hottest experts in the RAM tier, which serve their
    // routes as resident experts do; each keeps its RAM entry, so taking the workspace back costs
    // nothing but the copies. `lent(true)` is called when the region starts holding experts and
    // `lent(false)` when it stops (the caller guards the workspace in between). The first decode
    // pass after a prompt lends it; a prompt pass (begin_pass) and reclaim_workspace() take it
    // back. Call once, after grow().
    void set_lendable(std::size_t rank, std::span<const std::pair<void*, std::uint64_t>> regions,
                      std::function<void(bool)> lent);
    // Takes the lent workspace back: work queued on the rank's stream from now on runs after
    // every copy into it, and no table points into it.
    void reclaim_workspace();
    // Takes it back for good.
    void stop_lending();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4_exp
