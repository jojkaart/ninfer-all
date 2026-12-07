#include "models/qwen4_exp/expert_stream.h"

#include "core/cpu_spin_pool.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/expert_direct.h"
#include "core/expert_mirror.h"
#include "core/file_read_error.h"
#include "core/pinned_memory.h"
#include "models/qwen4_exp/read_pool.h"
#include "ops/moe_experts/gguf_expert_cpu.h"

#include <algorithm>
#include <atomic>
#include <functional>
#include <optional>
#include <set>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <deque>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <cerrno>
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

namespace ninfer::models::qwen4_exp {
namespace {

constexpr std::uint64_t kAlign = 256;
// Two halves of the page-locked ring: one fills from the files while the other's copies run.
constexpr std::size_t kStagingHalf = 128ULL << 20;
// Reads in flight at once: an NVMe drive reaches its bandwidth only with several requests queued.
constexpr std::size_t kReadThreads = 8;
// Zero bytes after every slot's down matrix. The expert matrix kernel reads whole 256-value K steps
// past a 640-value down row's end and decodes what follows as the down's blocks: another format's
// bytes there (the next slot's gate, or a larger down an earlier layer left) can hold a non-finite
// scale, which times the activation's zero padding is NaN.
constexpr std::uint64_t kTail = 256;

std::uint64_t aligned(std::uint64_t value) { return (value + kAlign - 1) / kAlign * kAlign; }

// A read-only file read at explicit offsets, through the page cache.
class File {
public:
    explicit File(const std::filesystem::path& path) {
#ifdef _WIN32
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("expert stream: cannot open " + path.string());
        }
#else
        descriptor_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (descriptor_ < 0) {
            throw std::runtime_error("expert stream: cannot open " + path.string() + ": " +
                                     std::strerror(errno));
        }
#    if defined(POSIX_FADV_RANDOM)
        (void)::posix_fadvise(descriptor_, 0, 0, POSIX_FADV_RANDOM);
#    endif
#endif
    }

    ~File() {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
#else
        if (descriptor_ >= 0) ::close(descriptor_);
#endif
    }

    File(const File&)            = delete;
    File& operator=(const File&) = delete;

    void read(std::uint64_t offset, std::byte* destination, std::size_t bytes) const {
        while (bytes > 0) {
#ifdef _WIN32
            OVERLAPPED position{};
            position.Offset     = static_cast<DWORD>(offset & 0xffffffffULL);
            position.OffsetHigh = static_cast<DWORD>(offset >> 32U);
            const DWORD request = static_cast<DWORD>(
                std::min<std::size_t>(bytes, std::numeric_limits<DWORD>::max() / 2));
            DWORD done = 0;
            if (!ReadFile(handle_, destination, request, &done, &position) || done == 0) {
                throw FileReadError("expert stream: read failed");
            }
#else
            const ssize_t done =
                ::pread(descriptor_, destination, bytes, static_cast<off_t>(offset));
            if (done < 0 && errno == EINTR) continue;
            if (done <= 0) {
                throw FileReadError(std::string("expert stream: read failed: ") +
                                    (done < 0 ? std::strerror(errno) : "end of file"));
            }
#endif
            destination += done;
            offset += static_cast<std::uint64_t>(done);
            bytes -= static_cast<std::size_t>(done);
        }
    }

private:
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int descriptor_ = -1;
#endif
};

// One read of a staged batch.
struct Read {
    const File* file       = nullptr;
    std::uint64_t offset   = 0;
    std::byte* destination = nullptr;
    std::size_t bytes      = 0;
};

// A device slot of a pool. Slots are cut from a pool's arenas as their class needs them and given
// back to the arena when the line between the classes moves (see Arena).
struct Slot {
    std::int32_t layer  = -1;
    std::int32_t expert = -1;
    std::uint64_t call  = 0; // the last prepare() that needed it
    bool referenced     = false;
    bool released       = false; // in its class's released queue
    bool alive          = false; // cut from an arena; false once given back (the index is reused)
    std::uint8_t cls    = 0;     // its class in Pool::classes
    std::uint8_t arena  = 0;
    std::byte* base     = nullptr;
    // Bytes from the start of the down region that may be nonzero: past a smaller down, the tail
    // must be zeroed again. A slot cut from memory another slot used starts with the whole region.
    std::uint64_t down_written = 0;
    // A promotion's copy into it runs on the copy stream (see Impl::Promotion): no table points
    // at it yet, and it is neither evicted nor moved until its layer's next prepare().
    bool pending = false;
};

// Slots of one size: the widest expert of the class's layers.
struct SlotClass {
    std::uint64_t bytes = 0;
    std::array<std::uint64_t, 3> offset{};
    std::size_t count    = 0; // live slots
    std::size_t minimum  = 0; // the widest call of the class's layers, which a call must fit
    std::size_t hand     = 0; // CLOCK, over Pool::slots, skipping other classes' slots
    // Empty slots, taken before released ones, in the order they became empty.
    std::deque<std::uint32_t> empty;
    // Taken before the hand's slots: a queued slot routed to again since is skipped.
    std::deque<std::uint32_t> released;
};

// A device block that both classes cut slots from: the small class's from its start upward, the
// large class's from its end downward. The bytes between them are free. Moving the line between
// the classes gives back the slots nearest it, so each side keeps its slots in cut order.
struct Arena {
    std::byte* base     = nullptr;
    std::uint64_t bytes = 0;
    std::uint64_t low   = 0; // the end of the small class's slots
    std::uint64_t high  = 0; // the start of the large class's slots
    // The extent either side has ever reached: memory outside [low_reach, high_reach) has held
    // other slots, memory inside is still zero from allocation.
    std::uint64_t low_reach = 0, high_reach = 0;
    std::array<std::vector<std::uint32_t>, 2> stack; // each class's slots, the last at the line
};

struct Pool {
    // The first block, then grow's: one arena each.
    DeviceBuffer storage, grown;
    std::size_t rank = 0;
    bool own         = false; // a layer's own slots, sized to its widest call
    // The slot size that fits every expert of the pool, which sizes its blocks.
    std::uint64_t slot_bytes = 0;
    // One class, or two when the pool's layers store experts of different sizes: 0 the smaller.
    std::vector<SlotClass> classes;
    std::vector<Arena> arenas;
    std::vector<Slot> slots;
    std::vector<std::uint32_t> dead; // indices of slots given back, reused first
};

// An entry of the RAM tier. A hole is an entry whose expert left; it stays cut until the line
// between the sizes reaches it.
struct RamSlot {
    std::int32_t layer  = -1; // -1 a hole, -2 being filled
    std::int32_t expert = -1;
    // Its expert's Layer::score when it entered: its key in RamTier::cold. A held expert is
    // not used, so the key stays its score.
    double score        = -std::numeric_limits<double>::infinity();
    std::uint8_t cls    = 0;
    bool alive          = false; // cut; false once given back (the index is reused)
    // Read by the CPU during the current call (ExpertStream::compute_cpu): outside RamTier::cold,
    // and neither moved nor dropped until the call's products are done.
    bool pinned         = false;
    // The write-back on the copy stream that fills it (ExpertStream::reserve_promotions), until
    // known to have landed; 0 for none.
    std::uint64_t written = 0;
    std::byte* base     = nullptr;
};

// The RAM tier's block, laid out like a two-class Arena: small entries from its start upward,
// large ones from its end downward, free bytes between.
struct RamTier {
    std::byte* base     = nullptr;
    std::uint64_t bytes = 0, low = 0, high = 0;
    std::size_t classes = 0;
    std::array<std::uint64_t, 2> slot_bytes{};
    std::array<std::vector<std::uint32_t>, 2> stack; // each size's entries in cut order
    // Each size's holes. May name entries since filled, given back or reused: checked on use.
    std::array<std::vector<std::uint32_t>, 2> holes;
    std::array<std::size_t, 2> hole_count{};
    // Each size's held entries, coldest first. A held expert's count is never used, so its
    // score stays fixed and the order stays valid.
    std::array<std::set<std::pair<double, std::uint32_t>>, 2> cold;
    std::vector<RamSlot> slots;
    std::vector<std::uint32_t> dead;
    std::uint64_t held = 0; // bytes of the experts held
};

} // namespace

struct ExpertStream::Impl {
    struct Layer {
        ExpertStreamLayer spec;
        std::size_t pool = 0;
        // Its experts, once loaded, are never evicted (NINFER_MTP_ALL_EXPERTS=1 on the MTP
        // block's layer, the one marked own_pool).
        bool locked = false;
        // Every route to each expert since startup, plus half the counts of the profile preload()
        // was given: the routing profile the server saves (totals()).
        std::vector<std::uint64_t> totals;
        std::vector<std::int32_t> slot_of;
        // Each expert's decayed use count in log form, wherever the expert is: at layer call t the
        // count is exp(score + t * log_decay). Every count decays by the same factor per call, so
        // comparing scores compares counts at any common time, and a score changes only when its
        // expert is used.
        std::vector<double> score;
        std::array<std::vector<const void*>, 3> mirror;
        std::unique_ptr<PinnedHostBuffer> table_staging;
        std::uint8_t cls = 0; // its slot class in the pool
        // A relocation moved one of its experts since its tables were last uploaded.
        bool dirty = false;
        // The RAM tier: each expert's entry or -1, its entry size, and the projections' offsets.
        std::vector<std::int32_t> ram_of;
        std::uint8_t ram_cls = 0;
        std::array<std::uint64_t, 3> ram_offset{};
        std::uint64_t ram_entry_bytes = 0;
        // Each expert's lent slot (Impl::LentSlot) or -1: a copy of its RAM entry in the workspace.
        std::vector<std::int32_t> lent_of;
    };

    DeviceContext& device;
    std::vector<std::unique_ptr<File>> files, mirror_files; // the artifact's, a drive mirror's
    std::vector<Layer> layers;
    std::vector<Pool> pools;
    std::unique_ptr<PinnedHostBuffer> staging;
    // Each half's event of every rank: the copies out of a half run on the stream of the rank
    // that filled it, and CUDA records an event only on a stream of the device it was made on.
    std::vector<std::array<cudaEvent_t, 2>> half_done;
    std::array<std::size_t, 2> half_rank{}; // the rank that last filled each half
    std::size_t half         = 0; // the half being filled
    std::size_t cursor       = 0; // bytes used in it
    cudaStream_t half_stream = nullptr;
    std::uint64_t call       = 0;
    bool grew                = false;
    ExpertStreamStats stats;
    // Diagnostic dump (NINFER_RESIDENCY_DUMP=<path>): every few seconds, each layer's resident
    // experts and its routes and hits since startup, so the device cache's mix by layer is visible.
    std::string dump_path;
    std::chrono::steady_clock::time_point dumped{};
    std::vector<std::uint64_t> layer_routes, layer_hits;
    // The decay of a use count per layer call: a count halves over `half_life` decode passes
    // (NINFER_EXPERT_HALF_LIFE, default 256).
    double half_life = 256.0;
    // A CPU expert is promoted into a slot whose expert must be evicted only when its count is at
    // least admit_factor times the victim's plus admit_margin (NINFER_EXPERT_ADMIT; 0 promotes
    // every CPU expert). ExpertTier's rule, tuned upstream.
    double admit_factor = 1.5;
    double admit_margin = 2.0;
    // How a prompt counts (NINFER_EXPERT_PROMPT_WEIGHT). The counts estimate decode demand, so a
    // prompt adds what decoding it would add for its own sequence, and nothing else: its tokens
    // in pseudo-passes of one sequence's decode pace, one use per expert routed to in a pass,
    // decayed by the passes from it to the prompt's end. A long prompt so adds what a sequence
    // that had been decoding all along holds, a short one less; the decay clock does not move,
    // so other sequences' counts keep their weight. 1 counts that, a weight between scales it,
    // 0 ignores prompts, negative counts one use for each expert routed to, as a decode call does.
    double prompt_weight = 1.0;
    // A sequence's decode pace: the positions a decode or verification pass advances it by.
    double tokens_per_pass = 1.0;
    // The current pass (begin_pass).
    bool pass_prompt = false;
    std::vector<ExpertStream::PassSpan> pass_spans;
    // Each sequence's position at its last pass, for the pace.
    std::map<std::uint32_t, std::uint32_t> last_position;
    // What a sequence's prompt has added so far, by layer and expert, weighted at its last pass
    // (`pass`), and the pass each expert was last counted in: later chunks decay it to their own
    // end, and the difference goes into the counts. Dropped when the sequence decodes.
    struct PromptCounts {
        std::vector<std::vector<double>> added;
        std::vector<std::vector<std::int64_t>> last;
        std::vector<std::int64_t> pass;
        std::uint64_t used = 0; // begin_pass serial, to drop the oldest
    };
    std::map<std::uint32_t, PromptCounts> prompt_counts;
    std::uint64_t pass_serial = 0;
    bool preloading = false; // preload() sets the counts from the profile itself
    double log_decay = 0.0;
    // A miss takes room from the other slot size only when its own victim's use count is more
    // than this many times the evicted experts' (NINFER_EXPERT_CONVERT_GAIN, default 2; 0 or less:
    // only when the call finds no slot of its size).
    double convert_gain = 2.0;
    std::uint64_t random_state              = 0x9e3779b97f4a7c15ULL;
    std::uint64_t evictions = 0;
    // The RAM tier (NINFER_EXPERT_RAM_MIB, off when unset): experts that leave the device slots
    // are copied from their slot into page-locked RAM, and a later miss copies them back from
    // there instead of reading the files. It is exclusive: an expert that returns to a slot gives
    // its entry up. Like a two-class pool, it has two entry sizes and a line between them, and
    // room goes to the hotter expert by the experts' use counts (Layer::score).
    std::unique_ptr<PinnedHostBuffer> ram;
    RamTier tier;
    std::uint64_t ram_kept = 0, ram_dropped = 0, ram_skipped = 0, ram_conversions = 0,
                  ram_relocations = 0;
    // The CPU share (NINFER_EXPERT_CPU_SHARE, 0..1, off when unset): of a decode call's missing
    // experts held in the RAM tier, the coldest share the CPU computes from RAM while the GPU runs
    // the resident ones, instead of copying them to the device. A computed expert crosses no bus
    // and takes no slot, so no other expert leaves the device for it.
    double cpu_share = 0.0;
    std::unique_ptr<CpuSpinPool> cpu_pool;
    ops::GgufCpuBackend cpu_backend = ops::GgufCpuBackend::Scalar;
    struct CpuJob {
        std::int32_t expert = -1;
        std::uint32_t entry = 0;
        std::vector<std::int32_t> pairs; // indices into the call's routes
        std::vector<int> tokens;
        bool every_token = false; // its tokens are 0..n-1: it reads the shared activations
        bool promote     = false; // a slot is pending for it: its entry stays pinned after the call
        ops::GgufCpuActivation input, input_up, middle;
        std::vector<float> gate, up;
        std::vector<std::uint16_t> middle_bf16;
        std::int32_t first = 0; // its first product
    };
    std::vector<CpuJob> cpu_jobs;
    // The CPU share's split (NINFER_EXPERT_CPU_SHARE=auto): a layer waits for the later of the
    // CPU's experts and the copies of the rest, so the CPU takes the share g / (c + g) of the
    // held misses, from the measured seconds per expert of the CPU (c) and of a copy (g).
    // Damped running estimates: one outlier moves them little.
    bool cpu_auto = false;
    double cpu_seconds_per_expert = 0.0;
    std::chrono::microseconds cpu_spin{0};
    // A layer whose promotion copies wait for compute_cpu (see prepare), and its stream.
    std::optional<std::pair<std::size_t, cudaStream_t>> promotion_due;
    // Profile of compute_cpu: summed seconds of each phase, calls and experts.
    double cpu_phase[5] = {0, 0, 0, 0, 0};
    std::uint64_t cpu_calls = 0, cpu_call_experts = 0, cpu_calls_by_size[5] = {0, 0, 0, 0, 0};
    double copy_seconds_per_byte  = 0.0;
    // Promotion (NINFER_EXPERT_PROMOTE, default on with a CPU share): an expert the CPU computes
    // also moves into a device slot, but on a copy stream the layer does not wait for. The
    // layer's next prepare() points its tables at the slot, behind the copies' end event; until
    // then the slot is pending and the RAM entry stays pinned. The decision to compute on the CPU
    // is thereby separate from the decision to make an expert resident.
    // A copy (one without a source zeroes its target).
    struct Copy {
        void* target            = nullptr;
        const std::byte* source = nullptr;
        std::size_t bytes       = 0;
    };
    struct Promotion {
        struct Item {
            std::int32_t expert = -1;
            std::uint32_t slot = 0, entry = 0;
        };
        std::vector<Item> items;
        // The victims' copies into the RAM tier and the slots' tail zeroing, in order: they run
        // on the copy stream ahead of the promotion copies, off the layer's critical path.
        std::vector<Copy> writes;
        std::uint64_t seq = 0; // the write-back's sequence number; 0 without writes
        std::uint64_t bytes = 0;
        cudaEvent_t start = nullptr, end = nullptr;
        // Some items are read from the files by the SSD prefetch: their copies are queued later,
        // so start to end is no copy rate.
        bool ssd = false;
    };
    // Write-backs started on a copy stream, oldest first, until known to have landed.
    struct Writeback {
        std::uint64_t seq = 0;
        cudaEvent_t done  = nullptr;
    };
    std::deque<Writeback> writebacks;
    std::vector<cudaEvent_t> spare_events;
    std::uint64_t writeback_seq = 0, writeback_done = 0;
    // The compute stream of the call being prepared: where copies touching the RAM tier queue.
    cudaStream_t batch_stream = nullptr;
    bool promote = true;
    // A prompt call of at least kPrefetchTokens routes to nearly every expert of a layer, so the
    // next layer's experts held in the RAM tier are copied to device slots on the copy stream
    // while this layer computes, instead of on the compute stream once the next layer's routes
    // are known (NINFER_EXPERT_PREFETCH=0 turns it off).
    bool prefetch = true;
    // The next layer's experts that are only in the files are read by background threads into a
    // pinned buffer while this layer computes, instead of by the next layer's prepare() while the
    // device waits; their copies go on the copy stream once the reads have finished. The buffer
    // (NINFER_EXPERT_PREFETCH_MIB, default 96; 0 turns this off) has two halves that alternate,
    // so a new prefetch's reads never wait for the copies out of the previous one.
    static constexpr std::uint32_t kNoEntry = std::numeric_limits<std::uint32_t>::max();
    static constexpr std::size_t kSsdReadThreads = 4;
    std::size_t ssd_half_bytes = 0;
    std::unique_ptr<PinnedHostBuffer> ssd_buffer;
    std::array<cudaEvent_t, 2> ssd_half_done{};
    std::size_t ssd_half = 0;
    std::unique_ptr<ReadPool> ssd_reads;
    struct SsdJob {
        bool active = false; // reads started, copies not queued yet
        std::size_t layer = 0, half = 0;
        std::vector<Read> reads;
        std::vector<Copy> copies;
        std::atomic<std::size_t> left{0}; // reads not finished
    } ssd_job;
    // Workspace lending (ExpertStream::set_lendable). Between prompts the workspace that only
    // prompt passes reach holds copies of the hottest experts held in the RAM tier, cut into the
    // pool's slot sizes in the proportion of its slots. A copy serves its expert's routes as a
    // resident slot does, and its RAM entry stays, so a prompt pass takes the workspace back by
    // forgetting the copies. They are copied on a stream of their own, so the promotions' copies
    // never queue behind them.
    struct LentSlot {
        std::int32_t layer = -1, expert = -1;
        std::uint8_t cls   = 0;
        std::byte* base    = nullptr;
        double key         = -std::numeric_limits<double>::infinity(); // in lent_cold while ready
        std::uint64_t fill = 0; // the fill that copies its expert in, until known landed
        std::uint64_t down_written = 0; // as Slot's
    };
    struct LentFill {
        std::uint64_t seq = 0;
        cudaEvent_t done  = nullptr;
        std::vector<std::uint32_t> slots;
    };
    std::vector<LentSlot> lent_slots;
    std::array<std::vector<std::uint32_t>, 2> lent_free;
    // Each size's ready copies, coldest first, keyed by their experts' scores at their last use.
    std::array<std::set<std::pair<double, std::uint32_t>>, 2> lent_cold;
    std::deque<LentFill> lent_fills;
    std::uint64_t lent_seq = 0;
    // A decode call's misses held in the RAM tier: the next call copies the hottest of those still
    // there into lent slots.
    std::vector<std::pair<std::int32_t, std::int32_t>> lent_wanted;
    // When the RAM tier holds too few experts to fill the lent slots, the hottest experts only in
    // the files fill the rest: the SSD prefetch's reader threads read a buffer half of them at a
    // time into its buffer (idle between prompts), and their copies go on the lent stream once
    // the reads finish. The files keep every expert, so these copies need no RAM entry either.
    struct LentSsd {
        bool active = false; // reads started, copies not queued yet
        std::size_t half = 0;
        std::vector<std::pair<std::int32_t, std::int32_t>> queue; // hottest first
        std::size_t next = 0;
        std::vector<Read> reads;
        struct Item {
            std::int32_t layer = -1, expert = -1;
            std::uint32_t slot = 0;
            std::byte* source  = nullptr;
        };
        std::vector<Item> items;
        std::atomic<std::size_t> left{0};
    } lent_ssd;
    std::size_t lent_pool = 0, lent_rank = 0;
    bool lendable = false, lent_active = false;
    cudaStream_t lent_stream = nullptr, lent_compute = nullptr;
    cudaEvent_t lent_mark = nullptr;
    std::function<void(bool)> lent_notify;
    // While reserve_promotions() or prefetch_next() collects write-backs for the copy stream: the
    // list and its sequence number. Those copies run only once the batch has been sent, so a tier
    // change that goes into the batch first moves them into it (demote_reserved), in order.
    std::vector<Copy>* reserving = nullptr;
    std::uint64_t* reserving_seq = nullptr;
    bool prefetch_sync = false; // debugging: the device finishes each prefetch before going on
    // Debugging (NINFER_EXPERT_VERIFY): compares an expert's bytes with the artifact's where it is
    // used, and names the first mismatches.
    bool verify = false;
    bool prefetch_batch = false; // debugging: the prefetch's write-backs go into the batch
    std::size_t verify_failures = 0;
    struct Kept { std::int32_t layer, expert; std::uint32_t entry; const char* where; std::int32_t in_layer = -1, in_expert = -1; };
    std::int32_t keep_note_layer = -1, keep_note_expert = -1; // the expert taking the victim's slot
    std::vector<Kept> verify_kept; // write-backs to check once they land
    const char* keep_where = "miss";
    void verify_kept_entries() {
        if (!verify || verify_kept.empty()) { return; }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<Kept> later; // write-backs reserved but not started yet
        for (const Kept& kept : verify_kept) {
            const RamSlot& entry = tier.slots[kept.entry];
            if (entry.layer != kept.layer || entry.expert != kept.expert) { continue; } // moved on
            if (entry.written > writeback_done &&
                (writebacks.empty() || writebacks.back().seq < entry.written)) {
                later.push_back(kept);
                continue;
            }
            const std::size_t before = verify_failures;
            for (int k = 0; k < 3; ++k) {
                verify_expert(kept.where, std::size_t(kept.layer), kept.expert, k,
                              entry.base + layers[std::size_t(kept.layer)].ram_offset[k], false);
            }
            if (verify_failures > before && kept.in_layer >= 0) {
                const auto& in = layers[std::size_t(kept.in_layer)].spec.experts[0][std::size_t(kept.in_expert)];
                std::vector<std::byte> want(in.bytes);
                std::uint64_t at = 0;
                for (const auto& run : in.runs) {
                    if (run.bytes == 0) { continue; }
                    files.at(run.file)->read(run.offset, want.data() + at, run.bytes);
                    at += run.bytes;
                }
                const auto* got = entry.base + layers[std::size_t(kept.layer)].ram_offset[0];
                const bool same = std::memcmp(want.data(), got, std::min<std::uint64_t>(in.bytes, layers[std::size_t(kept.layer)].spec.experts[0][std::size_t(kept.expert)].bytes)) == 0;
                std::fprintf(stderr, "[expert-verify]   entry %u: incoming layer %d expert %d %s\n",
                             kept.entry, kept.in_layer, kept.in_expert, same ? "MATCHES" : "does not match");
            }
        }
        verify_kept = std::move(later);
    }
    static constexpr std::size_t kPrefetchTokens = 256;
    std::vector<Promotion> promotions;       // by layer
    std::vector<cudaStream_t> copy_streams;  // by rank, made on first use
    std::vector<cudaEvent_t> compute_marks;  // by rank: where the copies wait on the compute stream
    std::size_t cpu_layer = 0;
    std::int32_t cpu_pair_count = 0, cpu_route_count = 0, cpu_pair_capacity = 0;
    std::unique_ptr<PinnedHostBuffer> cpu_routes, cpu_products, cpu_product_pairs, cpu_count;
    ops::GgufCpuActivation cpu_shared, cpu_shared_up;
    std::int64_t ram_protected = -1; // the held entry outside the coldest-first order (see prepare)
    bool ram_checks = false; // NINFER_RAM_CHECK: verify the entries' layout after every change
    ReadPool reads{kReadThreads - 1, "expert stream"}; // the caller reads too

    // The batch being staged in the current half: its reads, then the copies out of the half.

    std::vector<Read> batch_reads;
    std::vector<Copy> batch_copies;
    // Direct reads (core/expert_direct.h): a window per rank that serves layers, by rank, in place
    // of the host staging (its halves at the same offsets); the batch's reads, by window file (the
    // artifact's files, then a drive mirror's).
    std::vector<std::unique_ptr<DirectExpertWindow>> windows;
    std::vector<DirectRead> direct_batch;

    Impl(DeviceContext& d, const std::vector<std::filesystem::path>& paths,
         std::vector<ExpertStreamLayer> specs, std::span<const std::uint64_t> bytes_by_rank,
         bool grows, const ExpertDiskReads& disk)
        : device(d) {
        if (const char* path = std::getenv("NINFER_RESIDENCY_DUMP")) { dump_path = path; }
        if (const char* value = std::getenv("NINFER_EXPERT_HALF_LIFE")) { half_life = std::atof(value); }
        if (const char* value = std::getenv("NINFER_EXPERT_CONVERT_GAIN")) {
            convert_gain = std::atof(value);
        }
        if (!(half_life > 0.0)) { half_life = 256.0; }
        if (const char* value = std::getenv("NINFER_EXPERT_ADMIT")) { admit_factor = std::atof(value); }
        if (const char* value = std::getenv("NINFER_EXPERT_PROMPT_WEIGHT")) {
            prompt_weight = std::atof(value);
        }
        for (const auto& path : paths) { files.push_back(std::make_unique<File>(path)); }
        for (const auto& path : expert_mirror_files(paths, disk.mirror)) {
            mirror_files.push_back(std::make_unique<File>(path));
        }
        for (auto& spec : specs) {
            Layer layer;
            const std::size_t experts = spec.experts[0].size();
            layer.slot_of.assign(experts, -1);
            layer.lent_of.assign(experts, -1);
            for (auto& mirror : layer.mirror) { mirror.assign(experts, nullptr); }
            layer.table_staging = std::make_unique<PinnedHostBuffer>(3 * experts * sizeof(void*));
            layer.spec          = std::move(spec);
            layers.push_back(std::move(layer));
        }
        layer_routes.assign(layers.size(), 0);
        log_decay = std::log(0.5) / (half_life * double(std::max<std::size_t>(layers.size(), 1)));
        ram_checks = std::getenv("NINFER_RAM_CHECK") != nullptr;
        std::uint64_t ram_bytes = 0;
        if (const char* value = std::getenv("NINFER_EXPERT_RAM_MIB")) {
            const double mib = std::atof(value);
            if (mib > 0.0) { ram_bytes = static_cast<std::uint64_t>(mib * 1048576.0) / kAlign * kAlign; }
        }
        for (Layer& layer : layers) {
            layer.ram_of.assign(layer.slot_of.size(), -1);
            layer.totals.assign(layer.slot_of.size(), 0);
            layer.score.assign(layer.slot_of.size(), -std::numeric_limits<double>::infinity());
            std::uint64_t at = 0;
            for (int k = 0; k < 3; ++k) {
                std::uint64_t widest = 0;
                for (const auto& location : layer.spec.experts[k]) {
                    widest = std::max(widest, location.bytes);
                }
                layer.ram_offset[k] = at;
                at += aligned(widest);
            }
            layer.ram_entry_bytes = at;
        }
        if (ram_bytes > 0 && !layers.empty()) {
            ram = std::make_unique<PinnedHostBuffer>(ram_bytes);
            tier.base  = static_cast<std::byte*>(ram->data());
            tier.bytes = ram_bytes;
            tier.high  = ram_bytes;
            // Two entry sizes, split where the fewest bytes go unused, as add_pool splits slots.
            std::vector<std::uint64_t> distinct;
            for (const Layer& layer : layers) { distinct.push_back(layer.ram_entry_bytes); }
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            std::uint64_t split = distinct.back();
            if (distinct.size() > 1) {
                std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
                for (std::size_t k = 0; k + 1 < distinct.size(); ++k) {
                    std::uint64_t waste = 0;
                    for (const Layer& layer : layers) {
                        const std::uint64_t entry = layer.ram_entry_bytes;
                        waste += ((entry <= distinct[k] ? distinct[k] : distinct.back()) - entry) *
                                 layer.slot_of.size();
                    }
                    if (waste < best) {
                        best  = waste;
                        split = distinct[k];
                    }
                }
            }
            tier.classes       = distinct.size() > 1 ? 2 : 1;
            tier.slot_bytes[0] = split;
            tier.slot_bytes[1] = distinct.back();
            for (Layer& layer : layers) {
                layer.ram_cls = tier.classes == 2 && layer.ram_entry_bytes > split ? 1 : 0;
            }
        }
        if (const char* value = std::getenv("NINFER_MTP_ALL_EXPERTS");
            value != nullptr && std::string_view(value) == "1") {
            for (Layer& layer : layers) { layer.locked = layer.spec.own_pool; }
        }
        if (const char* value = std::getenv("NINFER_EXPERT_CPU_SHARE"); value != nullptr && ram) {
            if (std::string_view(value) == "auto") {
                cpu_auto  = true;
                cpu_share = 1.0;
            } else {
                cpu_share = std::clamp(std::atof(value), 0.0, 1.0);
            }
        }
        if (const char* value = std::getenv("NINFER_EXPERT_PROMOTE");
            value != nullptr && std::string_view(value) == "0") {
            promote = false;
        }
        if (const char* value = std::getenv("NINFER_EXPERT_PREFETCH");
            value != nullptr && std::string_view(value) == "0") {
            prefetch = false;
        }
        if (prefetch) {
            std::size_t mib = 96;
            if (const char* value = std::getenv("NINFER_EXPERT_PREFETCH_MIB"); value != nullptr) {
                mib = static_cast<std::size_t>(std::max(0, std::atoi(value)));
            }
            ssd_half_bytes = (mib << 20U) / 2;
        }
        prefetch_sync = std::getenv("NINFER_EXPERT_PREFETCH_SYNC") != nullptr;
        verify        = std::getenv("NINFER_EXPERT_VERIFY") != nullptr;
        prefetch_batch = std::getenv("NINFER_EXPERT_PREFETCH_BATCH") != nullptr;
        promotions.resize(this->layers.size());
        std::int32_t widest_hidden = 0;
        for (const Layer& layer : layers) {
            bool supported = layer.spec.cpu[0].rows > 0;
            for (const auto& projection : layer.spec.cpu) {
                supported = supported && ops::gguf_cpu_supported(projection.format);
            }
            if (supported) { widest_hidden = std::max(widest_hidden, layer.spec.cpu[2].rows); }
        }
        if (cpu_share > 0.0 && widest_hidden > 0) {
            std::uint32_t threads = 4;
            if (const char* value = std::getenv("NINFER_EXPERT_CPU_THREADS")) {
                threads = static_cast<std::uint32_t>(std::max(1, std::atoi(value)));
            }
            // A sleeping worker takes tens of microseconds to wake, twice per call;
            // NINFER_EXPERT_CPU_SPIN_US keeps the workers spinning that long after each call. On an
            // i7-8700K that made calls ~30 us faster but decode no faster, with three cores busy
            // throughout, so it is off by default. NINFER_EXPERT_CPU_PIN=1 pins the workers to
            // physical cores (no measurable effect there).
            const char* pin_env  = std::getenv("NINFER_EXPERT_CPU_PIN");
            const char* spin_env = std::getenv("NINFER_EXPERT_CPU_SPIN_US");
            cpu_spin   = std::chrono::microseconds(spin_env ? std::max(0, std::atoi(spin_env)) : 0);
            cpu_pool    = std::make_unique<CpuSpinPool>(threads, pin_env && std::atoi(pin_env) == 1);
            cpu_backend = ops::gguf_cpu_backend_selected(ops::GgufCpuBackend::Automatic);
            std::fprintf(stderr, "[expert-stream] cpu threads %u backend %d pin %d spin %lld us\n", threads,
                         int(cpu_backend), pin_env ? std::atoi(pin_env) : 0,
                         static_cast<long long>(cpu_spin.count()));
            // A decode call's routes: up to 8 tokens of up to 16 experts each.
            cpu_pair_capacity = 128;
            cpu_routes        = std::make_unique<PinnedHostBuffer>(cpu_pair_capacity * sizeof(std::int32_t));
            cpu_product_pairs = std::make_unique<PinnedHostBuffer>(cpu_pair_capacity * sizeof(std::int32_t));
            cpu_count         = std::make_unique<PinnedHostBuffer>(64);
            cpu_products      = std::make_unique<PinnedHostBuffer>(
                std::size_t(cpu_pair_capacity) * std::size_t(widest_hidden) * sizeof(float));
        } else {
            cpu_share = 0.0;
        }
        layer_hits.assign(layers.size(), 0);
        std::map<std::size_t, std::vector<std::size_t>> on_rank;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            on_rank[layers[i].spec.rank].push_back(i);
        }
        for (const auto& [rank, members] : on_rank) {
            const std::uint64_t budget = rank < bytes_by_rank.size() ? bytes_by_rank[rank] : 0;
            // The slots a pool starts with: all of the budget's, or with `grows` those of half the
            // budget (`first`), at least its widest call.
            const std::uint64_t first = grows ? budget / 2 : budget;
            const auto start = [](std::uint64_t count, std::uint64_t bytes, std::uint64_t slot,
                                  std::uint64_t widest) {
                return std::min(count, std::max(widest, bytes / slot));
            };
            // A layer with slots of its own takes as many as its widest call routes to, wider
            // than the shared slots; the shared slots must still hold the widest call of the
            // others. Otherwise every layer of the rank shares slots fitting the widest.
            std::vector<std::size_t> shared, own;
            for (const std::size_t i : members) {
                (layers[i].spec.own_pool ? own : shared).push_back(i);
            }
            std::uint64_t own_bytes = 0, widest_shared_call = 0;
            for (const std::size_t i : own) { own_bytes += slot_shape({i}).first * call_slots(i); }
            for (const std::size_t i : shared) {
                widest_shared_call = std::max<std::uint64_t>(widest_shared_call, call_slots(i));
            }
            const std::uint64_t shared_slot = shared.empty() ? 0 : slot_shape(shared).first;
            bool split = !own.empty() && !shared.empty() && own_bytes < budget &&
                         (budget - own_bytes) / shared_slot >= widest_shared_call;
            for (const std::size_t i : own) {
                split = split && slot_shape({i}).first > shared_slot;
            }
            if (!split) {
                const std::uint64_t slot = slot_shape(members).first;
                std::uint64_t widest     = 0;
                for (const std::size_t i : members) { widest = std::max(widest, call_slots(i)); }
                add_pool(rank, members, start(budget / slot, first, slot, widest));
                continue;
            }
            for (const std::size_t i : own) {
                add_pool(rank, {i}, call_slots(i));
                pools.back().own = true;
            }
            add_pool(rank, shared,
                     start((budget - own_bytes) / shared_slot,
                           first > own_bytes ? first - own_bytes : 0, shared_slot,
                           widest_shared_call));
        }
        // Every serving rank reads directly, or none does.
        if (disk.direct != ExpertDirect::Off && !on_rank.empty()) {
            std::vector<std::filesystem::path> all = paths;
            const auto mirror                      = expert_mirror_files(paths, disk.mirror);
            all.insert(all.end(), mirror.begin(), mirror.end());
            windows.resize(device.size());
            for (const auto& [rank, members] : on_rank) {
                RankBinding bind(device, rank);
                windows[rank] = open_direct_window(disk, device.rank(rank).device, all,
                                                   2 * kStagingHalf, "expert stream");
                if (!windows[rank]) {
                    windows.clear();
                    break;
                }
            }
        }
        if (windows.empty()) { staging = std::make_unique<PinnedHostBuffer>(2 * kStagingHalf); }
        half_done.resize(device.size());
        if (!on_rank.empty()) { half_rank.fill(on_rank.begin()->first); }
        for (const auto& [rank, members] : on_rank) {
            RankBinding bind(device, rank);
            for (auto& event : half_done.at(rank)) {
                CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
            }
        }
    }

    // The most experts one call of layer `i` routes to.
    [[nodiscard]] std::uint64_t call_slots(std::size_t i) const {
        const std::size_t experts = layers[i].slot_of.size();
        const std::size_t widest  = layers[i].spec.widest_call;
        return widest == 0 ? experts : std::min(widest, experts);
    }

    // The slot bytes and the offsets of the up and down in a slot that fits every expert of
    // `members`.
    [[nodiscard]] std::pair<std::uint64_t, std::array<std::uint64_t, 3>>
    slot_shape(const std::vector<std::size_t>& members) const {
        std::array<std::uint64_t, 3> sizes{};
        for (const std::size_t i : members) {
            for (int k = 0; k < 3; ++k) {
                for (const auto& location : layers[i].spec.experts[k]) {
                    sizes[k] = std::max(sizes[k], location.bytes);
                }
            }
        }
        const std::array<std::uint64_t, 3> offset = {0, aligned(sizes[0]),
                                                     aligned(sizes[0]) + aligned(sizes[1])};
        return {offset[2] + aligned(sizes[2] + kTail), offset};
    }

    void add_pool(std::size_t rank, const std::vector<std::size_t>& members, std::uint64_t count) {
        Pool pool;
        pool.rank       = rank;
        pool.slot_bytes = slot_shape(members).first;
        // Layers whose experts need slots of different sizes split into two classes, at the size
        // that wastes the fewest slot bytes when every layer holds as many experts as another.
        std::vector<std::uint64_t> sizes;
        for (const std::size_t i : members) { sizes.push_back(slot_shape({i}).first); }
        std::vector<std::uint64_t> distinct = sizes;
        std::sort(distinct.begin(), distinct.end());
        distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
        std::vector<std::size_t> group(members.size(), 0);
        if (distinct.size() > 1) {
            std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
            for (std::size_t k = 0; k + 1 < distinct.size(); ++k) {
                std::vector<std::size_t> small, large;
                for (std::size_t m = 0; m < members.size(); ++m) {
                    (sizes[m] <= distinct[k] ? small : large).push_back(members[m]);
                }
                const std::uint64_t small_bytes = slot_shape(small).first;
                const std::uint64_t large_bytes = slot_shape(large).first;
                std::uint64_t waste = 0;
                for (std::size_t m = 0; m < members.size(); ++m) {
                    waste += (sizes[m] <= distinct[k] ? small_bytes : large_bytes) - sizes[m];
                }
                if (waste < best) {
                    best = waste;
                    for (std::size_t m = 0; m < members.size(); ++m) {
                        group[m] = sizes[m] <= distinct[k] ? 0 : 1;
                    }
                }
            }
        }
        const std::size_t classes = distinct.size() > 1 ? 2 : 1;
        for (std::size_t c = 0; c < classes; ++c) {
            std::vector<std::size_t> of_class;
            for (std::size_t m = 0; m < members.size(); ++m) {
                if (group[m] == c) { of_class.push_back(members[m]); }
            }
            const auto [bytes, offset] = slot_shape(of_class);
            SlotClass slot_class;
            slot_class.bytes  = bytes;
            slot_class.offset = offset;
            for (const std::size_t i : of_class) {
                slot_class.minimum = std::max<std::size_t>(slot_class.minimum, call_slots(i));
            }
            pool.classes.push_back(std::move(slot_class));
        }
        for (std::size_t m = 0; m < members.size(); ++m) {
            layers[members[m]].cls  = static_cast<std::uint8_t>(group[m]);
            layers[members[m]].pool = pools.size();
        }
        if (count > 0) {
            // Zeroed, so each slot's tail stays zero: copies write the matrices only.
            RankBinding bind(device, rank);
            pool.storage = DeviceBuffer(static_cast<std::size_t>(count) * pool.slot_bytes);
            CUDA_CHECK(ninfer::fill_and_wait(pool.storage.p, 0, pool.storage.bytes));
            add_arena(pool, pool.storage);
        }
        pools.push_back(std::move(pool));
    }

    // A block of `pool` becomes an arena. Reserves the slots it can hold, so that cutting one never
    // moves the others. A pool of one class cuts them all at once, empty, as slots of one size need
    // no line between classes; a pool of two cuts each as a call needs it.
    void add_arena(Pool& pool, const DeviceBuffer& block) {
        Arena arena;
        arena.base       = static_cast<std::byte*>(block.p);
        arena.bytes      = block.bytes;
        arena.high       = block.bytes;
        arena.high_reach = block.bytes;
        pool.arenas.push_back(std::move(arena));
        std::uint64_t smallest = pool.classes.front().bytes;
        for (const auto& slot_class : pool.classes) { smallest = std::min(smallest, slot_class.bytes); }
        std::uint64_t most = 0;
        for (const auto& each : pool.arenas) { most += each.bytes / smallest; }
        pool.slots.reserve(static_cast<std::size_t>(most) + 1);
        if (pool.classes.size() == 1) {
            const std::size_t a = pool.arenas.size() - 1;
            for (std::int64_t index = cut(pool, 0, a); index >= 0; index = cut(pool, 0, a)) {
                pool.classes[0].empty.push_back(static_cast<std::uint32_t>(index));
            }
        }
    }

    std::vector<std::uint64_t> grow(std::span<const std::uint64_t> bytes_by_rank) {
        if (grew) { throw std::logic_error("expert stream: the pools have grown already"); }
        grew = true;
        std::vector<std::uint64_t> added(device.size(), 0);
        for (Pool& pool : pools) {
            if (pool.own || pool.arenas.empty() || pool.rank >= bytes_by_rank.size()) { continue; }
            const std::size_t count =
                (bytes_by_rank[pool.rank] - added[pool.rank]) / pool.slot_bytes;
            if (count == 0) { continue; }
            RankBinding bind(device, pool.rank);
            pool.grown = DeviceBuffer(count * pool.slot_bytes);
            CUDA_CHECK(ninfer::fill_and_wait(pool.grown.p, 0, pool.grown.bytes));
            add_arena(pool, pool.grown);
            added[pool.rank] += pool.grown.bytes;
        }
        return added;
    }

    // The decayed use count of slot `slot`'s expert at the current call; 0 for an empty slot.
    [[nodiscard]] double count_now(const Slot& slot) const {
        if (slot.expert < 0) { return 0.0; }
        return count_of(layers[std::size_t(slot.layer)].score[std::size_t(slot.expert)]);
    }

    // A use of slot `slot`'s expert at the current call: its count decays to now and grows by one.
    void count_use(const Slot& slot) { count_use(slot.layer, slot.expert); }

    // A use of an expert at the current call: its count decays to now and grows by one.
    void count_use(std::int32_t layer_index, std::int32_t expert) {
        double& score      = layers[std::size_t(layer_index)].score[std::size_t(expert)];
        const double now   = double(call) * log_decay;
        const double count = std::isinf(score) ? 0.0 : std::exp(std::min(score + now, 700.0));
        score              = std::log(count + 1.0) - now;
    }

    void begin_pass(bool prompt, std::span<const ExpertStream::PassSpan> spans) {
        if (prompt) {
            lent_reclaim();
        } else {
            lend();
        }
        ++pass_serial;
        pass_prompt = prompt;
        pass_spans.assign(spans.begin(), spans.end());
        for (const auto& span : spans) {
            if (prompt) {
                last_position[span.sequence] = span.position + std::uint32_t(span.count);
                continue;
            }
            // A decode or verification pass: the sequence's prompt is over, and the positions it
            // advanced by since its last pass give the pace.
            prompt_counts.erase(span.sequence);
            if (const auto it = last_position.find(span.sequence); it != last_position.end()) {
                const std::int64_t moved = std::int64_t(span.position) - std::int64_t(it->second);
                if (moved >= 1 && moved <= 16) { tokens_per_pass += 0.05 * (double(moved) - tokens_per_pass); }
            }
            last_position[span.sequence] = span.position;
        }
        // Prompts abandoned without decoding: keep the 16 most recently used.
        while (prompt_counts.size() > 16) {
            auto oldest = prompt_counts.begin();
            for (auto it = prompt_counts.begin(); it != prompt_counts.end(); ++it) {
                if (it->second.used < oldest->second.used) { oldest = it; }
            }
            prompt_counts.erase(oldest);
        }
    }

    // A prompt pass's routes, for each sequence of the pass apart (see prompt_weight): its
    // tokens fall in pseudo-passes by position, and its earlier chunks' uses decay to this chunk's
    // last pass; what changes goes into the counts.
    void count_prompt(std::size_t index, std::span<const std::int32_t> ids, std::size_t top) {
        Layer& layer        = layers[index];
        const auto experts  = static_cast<std::int32_t>(layer.slot_of.size());
        const double pace   = std::max(tokens_per_pass, 1.0);
        const double per_pass_decay = log_decay * double(std::max<std::size_t>(layers.size(), 1));
        const double now    = double(call) * log_decay;
        const std::size_t columns = ids.size() / top;
        std::vector<double> change(std::size_t(experts), 0.0);
        for (const auto& span : pass_spans) {
            if (span.count <= 0 || std::size_t(span.column + span.count) > columns) { continue; }
            PromptCounts& counts = prompt_counts[span.sequence];
            counts.used          = pass_serial;
            if (counts.added.size() != layers.size()) {
                counts.added.assign(layers.size(), {});
                counts.last.assign(layers.size(), {});
                counts.pass.assign(layers.size(), -1);
            }
            auto& added = counts.added[index];
            auto& last  = counts.last[index];
            if (added.size() != std::size_t(experts)) {
                added.assign(std::size_t(experts), 0.0);
                last.assign(std::size_t(experts), -1);
            }
            const auto pass_of = [&](std::uint32_t position) {
                return static_cast<std::int64_t>(double(position) / pace);
            };
            const std::int64_t end = pass_of(span.position + std::uint32_t(span.count) - 1);
            // The earlier chunks' uses decay to this chunk's end.
            if (counts.pass[index] >= 0 && end > counts.pass[index]) {
                const double f = std::exp(per_pass_decay * double(end - counts.pass[index]));
                for (std::int32_t e = 0; e < experts; ++e) {
                    if (added[std::size_t(e)] == 0.0) { continue; }
                    change[std::size_t(e)] += added[std::size_t(e)] * (f - 1.0);
                    added[std::size_t(e)] *= f;
                }
            }
            counts.pass[index] = std::max(counts.pass[index], end);
            for (std::int32_t c = 0; c < span.count; ++c) {
                const std::int64_t pass = pass_of(span.position + std::uint32_t(c));
                const double w = std::exp(per_pass_decay * double(counts.pass[index] - pass));
                const std::size_t row = std::size_t(span.column + c) * top;
                for (std::size_t k = 0; k < top; ++k) {
                    const std::int32_t e = ids[row + k];
                    if (e < 0 || e >= experts || last[std::size_t(e)] == pass) { continue; }
                    last[std::size_t(e)] = pass;
                    added[std::size_t(e)] += w;
                    change[std::size_t(e)] += w;
                }
            }
        }
        for (std::int32_t e = 0; e < experts; ++e) {
            const double g = prompt_weight * change[std::size_t(e)];
            if (g == 0.0) { continue; }
            double& score      = layer.score[std::size_t(e)];
            const double count = (std::isinf(score) ? 0.0 : std::exp(std::min(score + now, 700.0))) + g;
            score = count > 1e-9 ? std::log(count) - now : -std::numeric_limits<double>::infinity();
        }
    }

    // A new slot of class `c` from the free bytes of an arena, or -1 when none has room.
    std::int64_t cut(Pool& pool, std::uint8_t c, std::size_t only_arena = SIZE_MAX) {
        const std::uint64_t bytes = pool.classes[c].bytes;
        for (std::size_t a = 0; a < pool.arenas.size(); ++a) {
            if (only_arena != SIZE_MAX && a != only_arena) { continue; }
            Arena& arena = pool.arenas[a];
            if (arena.high - arena.low < bytes) { continue; }
            // Class 0 (the only class, or the smaller) grows upward from the start, class 1
            // downward from the end.
            const bool up          = c == 0;
            const std::uint64_t at = up ? arena.low : arena.high - bytes;
            const bool fresh       = at >= arena.low_reach && at + bytes <= arena.high_reach;
            if (up) {
                arena.low       = at + bytes;
                arena.low_reach = std::max(arena.low_reach, arena.low);
            } else {
                arena.high       = at;
                arena.high_reach = std::min(arena.high_reach, arena.high);
            }
            std::uint32_t index;
            if (!pool.dead.empty()) {
                index = pool.dead.back();
                pool.dead.pop_back();
            } else {
                index = static_cast<std::uint32_t>(pool.slots.size());
                pool.slots.emplace_back();
            }
            Slot& slot        = pool.slots[index];
            slot              = Slot{};
            slot.alive        = true;
            slot.cls          = c;
            slot.arena        = static_cast<std::uint8_t>(a);
            slot.base         = arena.base + at;
            slot.down_written = fresh ? 0 : bytes - pool.classes[c].offset[2];
            arena.stack[up ? 0 : 1].push_back(index);
            ++pool.classes[c].count;
            ++stats.slots;
            return index;
        }
        return -1;
    }

    // Gives the empty slot nearest the line of its arena back to the free bytes.
    void give_back(Pool& pool, std::uint32_t index) {
        Slot& slot   = pool.slots[index];
        Arena& arena = pool.arenas[slot.arena];
        const bool up = slot.cls == 0;
        auto& stack   = arena.stack[up ? 0 : 1];
        if (stack.empty() || stack.back() != index || slot.expert >= 0) {
            throw std::logic_error("expert stream: only an empty slot at the line goes back");
        }
        stack.pop_back();
        const std::uint64_t bytes = pool.classes[slot.cls].bytes;
        if (up) {
            arena.low -= bytes;
        } else {
            arena.high += bytes;
        }
        slot.alive    = false;
        slot.released = false;
        --pool.classes[slot.cls].count;
        --stats.slots;
        pool.dead.push_back(index);
    }

    ~Impl() {
        if (lent_ssd.active) {
            try {
                ssd_reads->finish();
            } catch (...) {}
        }
        if (lent_stream != nullptr) {
            RankBinding bind(device, lent_rank);
            cudaStreamSynchronize(lent_stream);
            cudaStreamDestroy(lent_stream);
            cudaEventDestroy(lent_mark);
            for (const LentFill& fill : lent_fills) { cudaEventDestroy(fill.done); }
        }
        if (ssd_job.active) {
            try {
                ssd_reads->finish();
            } catch (...) {}
        }
        for (cudaEvent_t event : ssd_half_done) {
            if (event != nullptr) { cudaEventDestroy(event); }
        }
        for (std::size_t rank = 0; rank < copy_streams.size(); ++rank) {
            if (copy_streams[rank] == nullptr) { continue; }
            RankBinding bind(device, rank);
            cudaStreamSynchronize(copy_streams[rank]);
            cudaStreamDestroy(copy_streams[rank]);
            if (compute_marks[rank] != nullptr) { cudaEventDestroy(compute_marks[rank]); }
        }
        for (std::size_t l = 0; l < promotions.size(); ++l) {
            Promotion& promotion = promotions[l];
            if (promotion.start == nullptr) { continue; }
            RankBinding bind(device, layers[l].spec.rank);
            cudaEventDestroy(promotion.start);
            cudaEventDestroy(promotion.end);
        }
        for (const Writeback& w : writebacks) { cudaEventDestroy(w.done); }
        for (cudaEvent_t event : spare_events) { cudaEventDestroy(event); }
        for (std::size_t rank = 0; rank < half_done.size(); ++rank) {
            for (auto& event : half_done[rank]) {
                if (event == nullptr) { continue; }
                RankBinding bind(device, rank);
                cudaEventDestroy(event);
            }
        }
    }

    // Closes the half being filled behind the copies queued from it and starts the other one,
    // once the copies that last read it have finished (an event never recorded is complete). With
    // windows the half is a rank's own, and stage_direct() waits for that rank's copies.
    void switch_half() {
        if (half_stream != nullptr) {
            RankBinding bind(device, half_rank[half]);
            CUDA_CHECK(cudaEventRecord(half_done.at(half_rank[half])[half], half_stream));
        }
        half   = 1 - half;
        cursor = 0;
        if (windows.empty()) {
            CUDA_CHECK(ninfer::wait_for_event(half_done.at(half_rank[half])[half]));
        }
    }

    // Forgets every resident expert: after a failed read some slot holds an expert it was never
    // given, and the slots do not record which. Later calls read what they route to again. The
    // half being filled keeps its cursor, so no staged byte a queued copy still reads is reused.
    void forget_residents() {
        lent_ssd_abandon();
        // The lent copies' RAM entries are forgotten below; the workspace stays lent, empty.
        if (lent_active) {
            RankBinding bind(device, lent_rank);
            cudaStreamSynchronize(lent_stream);
            for (const LentFill& fill : lent_fills) { spare_events.push_back(fill.done); }
            lent_fills.clear();
            lent_wanted.clear();
            for (auto& cold : lent_cold) { cold.clear(); }
            for (auto& free : lent_free) { free.clear(); }
            for (std::size_t s = lent_slots.size(); s-- > 0;) {
                LentSlot& slot = lent_slots[s];
                if (slot.expert >= 0) { layers[std::size_t(slot.layer)].lent_of[std::size_t(slot.expert)] = -1; }
                slot.layer = slot.expert = -1;
                slot.fill  = 0;
                lent_free[slot.cls].push_back(static_cast<std::uint32_t>(s));
            }
        }
        // The SSD prefetch's reads fill a buffer whose copies are never queued now.
        if (ssd_job.active) {
            ssd_job.active = false;
            try {
                ssd_reads->finish();
            } catch (...) {}
            ssd_job.reads.clear();
            ssd_job.copies.clear();
        }
        // Promotion copies still read RAM entries and write slots that are about to be reused.
        for (std::size_t rank = 0; rank < copy_streams.size(); ++rank) {
            if (copy_streams[rank] == nullptr) { continue; }
            RankBinding bind(device, rank);
            cudaStreamSynchronize(copy_streams[rank]);
        }
        promotion_due.reset();
        for (Promotion& promotion : promotions) {
            promotion.items.clear();
            promotion.writes.clear();
            promotion.seq   = 0;
            promotion.bytes = 0;
            promotion.ssd   = false;
        }
        ram_settle(); // every copy stream is idle: all write-backs have landed
        for (auto& pool : pools) {
            for (Slot& slot : pool.slots) {
                if (!slot.alive) { continue; }
                slot.pending    = false;
                slot.layer      = -1;
                slot.expert     = -1;
                slot.call       = 0;
                slot.referenced = false;
                slot.released   = false;
            }
            for (auto& slot_class : pool.classes) {
                slot_class.released.clear();
                slot_class.empty.clear();
            }
            for (std::size_t index = 0; index < pool.slots.size(); ++index) {
                if (pool.slots[index].alive) {
                    pool.classes[pool.slots[index].cls].empty.push_back(
                        static_cast<std::uint32_t>(index));
                }
            }
        }
        for (Layer& layer : layers) { std::fill(layer.slot_of.begin(), layer.slot_of.end(), -1); }
        // Entries whose copies were queued in the dropped batch never received their bytes.
        ram_forget();
        batch_reads.clear();
        direct_batch.clear();
        batch_copies.clear();
    }

    // Reads the staged batch in parallel and queues its copies on `stream`.
    void flush(cudaStream_t stream) {
        try {
            if (!windows.empty()) {
                if (!direct_batch.empty()) { windows.at(half_rank[half])->read(direct_batch); }
            } else {
                reads.run(batch_reads.size(), [&](std::size_t i) {
                    const Read& read = batch_reads[i];
                    read.file->read(read.offset, read.destination, read.bytes);
                });
            }
        } catch (const FileReadError&) {
            forget_residents();
            throw;
        }
        for (const Copy& copy : batch_copies) {
            if (copy.source == nullptr) {
                CUDA_CHECK(cudaMemsetAsync(copy.target, 0, copy.bytes, stream));
            } else {
                // Default: staged host bytes, a direct window's, or a relocation within the device.
                CUDA_CHECK(cudaMemcpyAsync(copy.target, copy.source, copy.bytes, cudaMemcpyDefault,
                                           stream));
            }
        }
        batch_reads.clear();
        direct_batch.clear();
        batch_copies.clear();
    }

    // Direct reads: `cover` window bytes (whole blocks) in the half being filled of `rank`'s
    // window, after that half's last copies on the rank have finished; their window offset.
    std::uint64_t stage_direct(std::uint64_t cover, std::size_t rank, cudaStream_t stream) {
        if (cover > kStagingHalf) {
            throw std::logic_error("expert stream: an expert exceeds the staging half");
        }
        if (cursor + cover > kStagingHalf || (half_stream != nullptr && half_stream != stream)) {
            flush(half_stream != nullptr ? half_stream : stream);
            switch_half();
        }
        if (cursor == 0) { CUDA_CHECK(ninfer::wait_for_event(half_done.at(rank)[half])); }
        half_stream            = stream;
        half_rank[half]        = rank;
        const std::uint64_t at = half * kStagingHalf + cursor;
        cursor += static_cast<std::size_t>(cover);
        return at;
    }

    std::byte* stage(std::size_t bytes, std::size_t rank, cudaStream_t stream) {
        if (bytes > kStagingHalf) {
            throw std::logic_error("expert stream: an expert exceeds the staging half");
        }
        if (cursor + bytes > kStagingHalf || (half_stream != nullptr && half_stream != stream)) {
            // The half closes behind the batch staged in it.
            flush(half_stream != nullptr ? half_stream : stream);
            switch_half();
        }
        half_stream     = stream;
        half_rank[half] = rank;
        std::byte* out  = static_cast<std::byte*>(staging->data()) + half * kStagingHalf + cursor;
        cursor += aligned(bytes);
        return out;
    }

    // ---- The RAM tier ----------------------------------------------------------------------

    // The decayed use count that `score` stands for at the current call.
    [[nodiscard]] double count_of(double score) const {
        if (std::isinf(score)) { return 0.0; }
        return std::exp(std::min(score + double(call) * log_decay, 700.0));
    }

    // A new entry of size `c` from the free bytes, or -1 when they are too few.
    std::int64_t ram_cut(std::uint8_t c) {
        const std::uint64_t bytes = tier.slot_bytes[c];
        if (tier.high - tier.low < bytes) { return -1; }
        const bool up          = c == 0;
        const std::uint64_t at = up ? tier.low : tier.high - bytes;
        if (up) {
            tier.low = at + bytes;
        } else {
            tier.high = at;
        }
        std::uint32_t index;
        if (!tier.dead.empty()) {
            index = tier.dead.back();
            tier.dead.pop_back();
        } else {
            index = static_cast<std::uint32_t>(tier.slots.size());
            tier.slots.emplace_back();
        }
        RamSlot& slot = tier.slots[index];
        slot          = RamSlot{};
        slot.alive    = true;
        slot.cls      = c;
        slot.layer    = -2;
        slot.base     = tier.base + at;
        tier.stack[c].push_back(index);
        return index;
    }

    [[nodiscard]] bool ram_is_hole(std::uint32_t index, std::uint8_t c) const {
        const RamSlot& slot = tier.slots[index];
        return slot.alive && slot.cls == c && slot.layer == -1;
    }

    // Whether entry `index` lies among the `n` entries of its size nearest the line.
    [[nodiscard]] bool ram_near_line(std::uint32_t index, std::size_t n) const {
        const RamSlot& slot      = tier.slots[index];
        const std::uint64_t at   = static_cast<std::uint64_t>(slot.base - tier.base);
        const std::uint64_t span = n * tier.slot_bytes[slot.cls];
        return slot.cls == 0 ? at + span >= tier.low : at < tier.high + span;
    }

    // A hole of size `c` that is not among its `skip` entries nearest the line, taken; or -1.
    std::int64_t ram_take_hole(std::uint8_t c, std::size_t skip = 0) {
        auto& list = tier.holes[c];
        std::vector<std::uint32_t> skipped;
        std::int64_t found = -1;
        while (!list.empty()) {
            const std::uint32_t index = list.back();
            list.pop_back();
            if (!ram_is_hole(index, c)) { continue; } // stale
            if (skip > 0 && ram_near_line(index, skip)) {
                skipped.push_back(index);
                continue;
            }
            tier.slots[index].layer = -2;
            --tier.hole_count[c];
            found = index;
            break;
        }
        list.insert(list.end(), skipped.begin(), skipped.end());
        return found;
    }

    // Entry `index` becomes a hole: its expert, if any, is no longer in the tier. Holes at the
    // line go back to the free bytes.
    void ram_hole(std::uint32_t index) {
        RamSlot& slot = tier.slots[index];
        if (slot.layer >= 0) {
            Layer& owner = layers[std::size_t(slot.layer)];
            owner.ram_of[std::size_t(slot.expert)] = -1;
            tier.cold[slot.cls].erase({slot.score, index});
            tier.held -= owner.ram_entry_bytes;
        }
        slot.layer  = -1;
        slot.expert = -1;
        slot.score  = -std::numeric_limits<double>::infinity();
        tier.holes[slot.cls].push_back(index);
        ++tier.hole_count[slot.cls];
        auto& stack = tier.stack[slot.cls];
        while (!stack.empty() && ram_is_hole(stack.back(), tier.slots[stack.back()].cls)) {
            RamSlot& back = tier.slots[stack.back()];
            if (back.cls == 0) {
                tier.low -= tier.slot_bytes[0];
            } else {
                tier.high += tier.slot_bytes[1];
            }
            back.alive = false;
            --tier.hole_count[back.cls];
            tier.dead.push_back(stack.back());
            stack.pop_back();
        }
    }

    // Moves the expert of entry `from` into hole `to` of the same size; `from` becomes a hole.
    // The copy goes into the batch after any copy that is still filling `from`.
    void ram_relocate(std::uint32_t from, std::uint32_t to) {
        RamSlot& source = tier.slots[from];
        if (source.pinned) { throw std::logic_error("ram tier: an entry the CPU reads would move"); }
        demote_reserved();
        RamSlot& target = tier.slots[to];
        Layer& owner    = layers[std::size_t(source.layer)];
        ram_ready(from, batch_stream);
        ram_ready(to, batch_stream);
        batch_copies.push_back(
            {target.base, source.base, static_cast<std::size_t>(owner.ram_entry_bytes)});
        target.layer  = source.layer;
        target.expert = source.expert;
        target.score  = source.score;
        // A protected entry (see prepare) is outside the order, and stays outside it.
        if (tier.cold[source.cls].erase({source.score, from}) > 0) {
            tier.cold[target.cls].insert({target.score, to});
        }
        owner.ram_of[std::size_t(source.expert)] = static_cast<std::int32_t>(to);
        if (ram_protected == std::int64_t(from)) { ram_protected = to; }
        source.layer = -1; // the bytes moved with the expert; ram_hole must not release them
        source.expert = -1;
        ++ram_relocations;
        ram_hole(from);
    }

    struct RamConversion {
        std::size_t line  = 0; // entries of the other size that go back
        std::size_t evict = 0; // its coldest held experts that leave
        double cost       = 0.0;
    };

    // What it costs to give the other size's entries nearest the line back until an entry of
    // size `c` fits: those holding experts move into the other size's holes, and where too few
    // holes remain, its coldest experts leave. nullopt when even all its entries are too few.
    [[nodiscard]] std::optional<RamConversion> ram_plan(std::uint8_t c) const {
        if (tier.classes < 2) { return std::nullopt; }
        const std::uint8_t d     = 1 - c;
        const auto& stack        = tier.stack[d];
        std::uint64_t gap        = tier.high - tier.low;
        std::size_t line = 0, held = 0, holes_there = 0;
        while (gap < tier.slot_bytes[c]) {
            if (line == stack.size()) { return std::nullopt; }
            const std::uint32_t index = stack[stack.size() - 1 - line];
            if (tier.slots[index].pinned) { return std::nullopt; } // the CPU reads it now
            (tier.slots[index].layer >= 0 ? held : holes_there) += 1;
            gap += tier.slot_bytes[d];
            ++line;
        }
        RamConversion plan;
        plan.line                  = line;
        const std::size_t elsewhere = tier.hole_count[d] - holes_there;
        plan.evict                 = held > elsewhere ? held - elsewhere : 0;
        if (plan.evict > tier.cold[d].size()) { return std::nullopt; }
        auto it = tier.cold[d].begin();
        for (std::size_t k = 0; k < plan.evict; ++k, ++it) { plan.cost += count_of(it->first); }
        return plan;
    }

    // Carries out `plan`, then cuts an entry of size `c` from the bytes it freed.
    std::int64_t ram_convert(std::uint8_t c, const RamConversion& plan) {
        const std::uint8_t d = 1 - c;
        for (std::size_t k = 0; k < plan.evict; ++k) {
            ++ram_dropped;
            ram_hole(tier.cold[d].begin()->second);
        }
        while (tier.high - tier.low < tier.slot_bytes[c]) {
            if (tier.stack[d].empty()) { throw std::logic_error("ram tier: nothing left to convert"); }
            // Holes at the line went back already; the entry at the line holds an expert.
            const std::uint32_t back   = tier.stack[d].back();
            const std::uint64_t short_by = tier.slot_bytes[c] - (tier.high - tier.low);
            const std::size_t remaining =
                static_cast<std::size_t>((short_by + tier.slot_bytes[d] - 1) / tier.slot_bytes[d]);
            std::int64_t to = ram_take_hole(d, remaining);
            if (to < 0) { to = ram_take_hole(d); }
            if (to < 0) {
                // Fewer holes than planned (the evictions moved the line): one more leaves.
                if (tier.cold[d].empty() && tier.slots[back].pinned) {
                    throw std::logic_error("ram tier: a conversion reached an entry the CPU reads");
                }
                ++ram_dropped;
                ram_hole(tier.cold[d].empty() ? back : tier.cold[d].begin()->second);
                continue;
            }
            ram_relocate(back, static_cast<std::uint32_t>(to));
        }
        ++ram_conversions;
        ++stats.ram_conversions;
        return ram_cut(c);
    }

    // The write-backs reserve_promotions() or prefetch_next() has collected so far go into the
    // batch, ahead of a batch copy that may read or overwrite their entries. Their entries' marks
    // then name a write-back that never starts, which ram_ready() treats as landed: the batch runs
    // on the compute stream before any later reader there, and the host reads only after it.
    void demote_reserved() {
        if (reserving == nullptr || reserving->empty()) { return; }
        batch_copies.insert(batch_copies.end(), reserving->begin(), reserving->end());
        reserving->clear();
        if (reserving_seq != nullptr) { *reserving_seq = 0; }
    }

    // Collects write-backs into `writes` (seq `seq`) until destroyed.
    struct Reserving {
        Impl& impl;
        Reserving(Impl& owner, std::vector<Copy>& writes, std::uint64_t& seq) : impl(owner) {
            impl.reserving     = &writes;
            impl.reserving_seq = &seq;
        }
        ~Reserving() {
            impl.reserving     = nullptr;
            impl.reserving_seq = nullptr;
        }
        Reserving(const Reserving&)            = delete;
        Reserving& operator=(const Reserving&) = delete;
    };

    // Expert `expert` of layer `layer_index` leaves its device slot: its
    // bytes are copied from the slot into an entry, ahead of any copy that overwrites the slot.
    // When no entry is free, it takes the room of colder experts, or is dropped if it is the
    // coldest.
    // With `out`, the copy goes there instead of into the batch (see reserve_promotions).
    void ram_keep(std::int32_t layer_index, std::int32_t expert, std::vector<Copy>* out = nullptr) {
        if (!ram) { return; }
        if (out == nullptr) { demote_reserved(); }
        Layer& owner       = layers[std::size_t(layer_index)];
        const double score = owner.score[std::size_t(expert)];
        if (owner.ram_of[std::size_t(expert)] >= 0) { return; }
        const std::uint8_t c = owner.ram_cls;
        std::int64_t index   = ram_take_hole(c);
        if (index < 0) { index = ram_cut(c); }
        if (index < 0) {
            const double incoming = count_of(score);
            std::optional<double> own;
            if (!tier.cold[c].empty()) { own = count_of(tier.cold[c].begin()->first); }
            const auto plan = ram_plan(c);
            const bool convert =
                plan && (!own || (convert_gain > 0.0 && plan->cost * convert_gain < *own));
            const double cost = convert ? plan->cost : own.value_or(0.0);
            if ((!convert && !own) || incoming <= cost) {
                ++ram_skipped;
                return;
            }
            if (convert) {
                index = ram_convert(c, *plan);
            } else {
                ++ram_dropped;
                ram_hole(tier.cold[c].begin()->second);
                index = ram_take_hole(c);
                if (index < 0) { index = ram_cut(c); }
            }
            if (index < 0) { throw std::logic_error("ram tier: no entry after making room"); }
        }
        RamSlot& entry = tier.slots[std::size_t(index)];
        if (out == nullptr) { ram_ready(static_cast<std::uint32_t>(index), batch_stream); }
        for (int k = 0; k < 3; ++k) {
            (out != nullptr ? *out : batch_copies).push_back(
                {entry.base + owner.ram_offset[k],
                 static_cast<const std::byte*>(owner.mirror[k][std::size_t(expert)]),
                 static_cast<std::size_t>(owner.spec.experts[k][std::size_t(expert)].bytes)});
        }
        entry.layer  = layer_index;
        entry.expert = expert;
        entry.score  = score;
        tier.cold[c].insert({score, static_cast<std::uint32_t>(index)});
        owner.ram_of[std::size_t(expert)] = static_cast<std::int32_t>(index);
        tier.held += owner.ram_entry_bytes;
        ++ram_kept;
        if (verify) {
            verify_kept.push_back({layer_index, expert, static_cast<std::uint32_t>(index),
                                   out ? "kept entry (prefetch)" : "kept entry (miss)",
                                   keep_note_layer, keep_note_expert});
        }
        ram_check("keep");
    }

    // Debug (NINFER_RAM_CHECK): the entries tile both ends of the tier, and the counts agree.
    void ram_check(const char* where) const {
        if (!ram_checks || !ram) { return; }
        const auto fail = [&](const std::string& what) {
            throw std::logic_error(std::string("ram check at ") + where + ": " + what);
        };
        std::array<std::uint64_t, 2> edge = {0, tier.bytes};
        std::array<std::size_t, 2> holes{}, held{}, pinned{};
        std::uint64_t held_bytes = 0;
        for (std::uint8_t c = 0; c < 2; ++c) {
            for (const std::uint32_t index : tier.stack[c]) {
                const RamSlot& slot    = tier.slots[index];
                const std::uint64_t at = static_cast<std::uint64_t>(slot.base - tier.base);
                if (!slot.alive || slot.cls != c) { fail("a stacked entry is not live"); }
                if (c == 0 ? at != edge[0] : at + tier.slot_bytes[1] != edge[1]) {
                    fail("entries do not tile their end");
                }
                edge[c] = c == 0 ? at + tier.slot_bytes[0] : at;
                if (slot.layer == -1) { ++holes[c]; }
                if (slot.pinned) { ++pinned[c]; }
                if (slot.layer >= 0) {
                    ++held[c];
                    held_bytes += layers[std::size_t(slot.layer)].ram_entry_bytes;
                    if (layers[std::size_t(slot.layer)].ram_of[std::size_t(slot.expert)] !=
                        static_cast<std::int32_t>(index)) {
                        fail("an expert does not name its entry");
                    }
                }
            }
            if (holes[c] != tier.hole_count[c]) { fail("hole count"); }
            const bool outside = ram_protected >= 0 && tier.slots[std::size_t(ram_protected)].cls == c;
            if (held[c] != tier.cold[c].size() + (outside ? 1 : 0) + pinned[c]) { fail("held count"); }
        }
        if (edge[0] != tier.low || edge[1] != tier.high || tier.low > tier.high) { fail("line"); }
        if (held_bytes != tier.held) { fail("held bytes"); }
    }

    void ram_forget() {
        ram_protected = -1;
        cpu_jobs.clear();
        cpu_pair_count = 0;
        tier.low  = 0;
        tier.high = tier.bytes;
        for (std::uint8_t c = 0; c < 2; ++c) {
            tier.stack[c].clear();
            tier.holes[c].clear();
            tier.cold[c].clear();
            tier.hole_count[c] = 0;
        }
        tier.slots.clear();
        tier.dead.clear();
        tier.held = 0;
        for (Layer& layer : layers) { std::fill(layer.ram_of.begin(), layer.ram_of.end(), -1); }
    }

    // Zeroes the tail after a down of `bytes` written at `down` in `slot` where an earlier, larger
    // down (or another slot's bytes) may have left nonzero bytes.
    void zero_tail(Slot& slot, std::byte* down, std::uint64_t bytes, std::vector<Copy>* out = nullptr) {
        if (slot.down_written > bytes) {
            (out != nullptr ? *out : batch_copies).push_back(
                {down + bytes, nullptr,
                 static_cast<std::size_t>(std::min(slot.down_written - bytes, kTail))});
        }
        slot.down_written = std::max(slot.down_written, bytes);
    }

    // CLOCK over class `c`'s slots: a slot used since the hand last passed gets another round, a
    // slot this call needs is never taken. -1 when every slot of the class is this call's.
    std::int64_t clock_victim(Pool& pool, std::uint8_t c) {
        SlotClass& own      = pool.classes[c];
        const std::size_t n = pool.slots.size();
        if (own.count == 0 || n == 0) { return -1; }
        for (std::size_t step = 0; step < 2 * n + 1; ++step) {
            const std::size_t index = own.hand % n;
            own.hand                = (index + 1) % n;
            Slot& slot              = pool.slots[index];
            if (!slot.alive || slot.cls != c) { continue; }
            if (slot.call == call && slot.expert >= 0) { continue; }
            if (slot.pending) { continue; }
            if (slot.expert >= 0 && layers[std::size_t(slot.layer)].locked) { continue; }
            if (slot.referenced) {
                slot.referenced = false;
                continue;
            }
            return static_cast<std::int64_t>(index);
        }
        return -1;
    }

    // Room one class takes from the other: the other class's slots nearest the line in one arena
    // go back to its free bytes, and the experts that leave are the coldest among them and a
    // sample of the other class's slots; the line's experts that stay move into the slots the
    // sampled ones leave.
    struct Conversion {
        std::size_t arena = 0;
        std::vector<std::uint32_t> line;  // the donor's slots to give back, the last at the line
        std::vector<std::uint32_t> evict; // donor slots whose experts leave
        double cost = 0.0;                // the evicted experts' decayed use counts
    };

    std::uint64_t next_random() {
        random_state ^= random_state << 13U;
        random_state ^= random_state >> 7U;
        random_state ^= random_state << 17U;
        return random_state;
    }

    // The cheapest conversion that gives class `c` one slot, if the other class can spare the room
    // and, unless no `victim` of class `c` exists, the experts it evicts are worth noticeably less
    // than the victim. Evicting two small experts to fit one large one weighs both.
    std::optional<Conversion> plan_conversion(Pool& pool, std::uint8_t c, std::int64_t victim) {
        constexpr std::size_t kSamples = 32;
        const std::uint8_t d           = static_cast<std::uint8_t>(1 - c);
        const SlotClass& donor         = pool.classes[d];
        const std::uint64_t need       = pool.classes[c].bytes;
        double worth = 0.0;
        if (victim >= 0) {
            const Slot& slot = pool.slots[std::size_t(victim)];
            if (slot.expert < 0) { return std::nullopt; } // a free slot of its own
            worth = count_now(slot);
        }
        std::vector<std::uint32_t> sample;
        const std::size_t n = pool.slots.size();
        for (std::size_t i = 0; i < 4 * kSamples && sample.size() < kSamples && n > 0; ++i) {
            const auto index = static_cast<std::uint32_t>(next_random() % n);
            const Slot& slot = pool.slots[index];
            if (!slot.alive || slot.cls != d) { continue; }
            if (std::find(sample.begin(), sample.end(), index) == sample.end()) {
                sample.push_back(index);
            }
        }
        // Locked experts, the current call's and pending slots never leave.
        const auto locked = [&](std::uint32_t index) {
            const Slot& slot = pool.slots[index];
            return slot.pending ||
                   (slot.expert >= 0 && (layers[std::size_t(slot.layer)].locked || slot.call == call));
        };
        const auto key = [&](std::uint32_t index) {
            const Slot& slot = pool.slots[index];
            return slot.expert < 0 ? -std::numeric_limits<double>::infinity()
                                   : layers[std::size_t(slot.layer)].score[std::size_t(slot.expert)];
        };
        std::optional<Conversion> best;
        for (std::size_t a = 0; a < pool.arenas.size(); ++a) {
            const Arena& arena      = pool.arenas[a];
            const std::uint64_t gap = arena.high - arena.low;
            if (gap >= need) { continue; }
            const std::size_t r = static_cast<std::size_t>((need - gap + donor.bytes - 1) / donor.bytes);
            const auto& stack   = arena.stack[d == 0 ? 0 : 1];
            if (r > stack.size() || donor.count < donor.minimum + r) { continue; }
            Conversion plan;
            plan.arena = a;
            plan.line.assign(stack.end() - std::ptrdiff_t(r), stack.end());
            // A pending slot's copy is in flight: it cannot move.
            if (std::any_of(plan.line.begin(), plan.line.end(),
                            [&](std::uint32_t index) { return pool.slots[index].pending; })) {
                continue;
            }
            std::vector<std::uint32_t> candidates = plan.line;
            for (const std::uint32_t index : sample) {
                if (std::find(plan.line.begin(), plan.line.end(), index) == plan.line.end()) {
                    candidates.push_back(index);
                }
            }
            // Locked experts never leave; those at the line move into the evicted slots.
            std::erase_if(candidates, locked);
            if (candidates.size() < r) { continue; }
            std::sort(candidates.begin(), candidates.end(),
                      [&](std::uint32_t x, std::uint32_t y) { return key(x) < key(y); });
            plan.evict.assign(candidates.begin(), candidates.begin() + std::ptrdiff_t(r));
            for (const std::uint32_t index : plan.evict) { plan.cost += count_now(pool.slots[index]); }
            if (!best || plan.cost < best->cost) { best = std::move(plan); }
        }
        if (!best) { return std::nullopt; }
        if (victim >= 0 && (convert_gain <= 0.0 || !(convert_gain * best->cost < worth))) {
            return std::nullopt;
        }
        return best;
    }

    // Moves slot `from_index`'s expert into the empty slot `to_index` of the same class: a copy
    // within the device, then its layer's tables point at the new place.
    void relocate(Pool& pool, std::uint32_t from_index, std::uint32_t to_index) {
        Slot& from         = pool.slots[from_index];
        Slot& to           = pool.slots[to_index];
        Layer& owner       = layers[std::size_t(from.layer)];
        const auto& offset = pool.classes[to.cls].offset;
        for (int k = 0; k < 3; ++k) {
            const ExpertLocation& location = owner.spec.experts[k][std::size_t(from.expert)];
            std::byte* target              = to.base + offset[k];
            batch_copies.push_back(
                {target, static_cast<const std::byte*>(owner.mirror[k][std::size_t(from.expert)]),
                 static_cast<std::size_t>(location.bytes)});
            if (k == 2) { zero_tail(to, target, location.bytes); }
            owner.mirror[k][std::size_t(from.expert)] = target;
        }
        owner.dirty                                 = true;
        owner.slot_of[std::size_t(from.expert)]     = static_cast<std::int32_t>(to_index);
        to.layer      = from.layer;
        to.expert     = from.expert;
        to.call       = from.call;
        to.referenced = from.referenced;
        to.released   = false;
        from.layer      = -1;
        from.expert     = -1;
        from.referenced = false;
        ++stats.relocations;
    }

    // Carries out `plan` for class `c` and returns the slot it gains.
    std::size_t convert(Pool& pool, std::uint8_t c, const Conversion& plan) {
        for (const std::uint32_t index : plan.evict) {
            Slot& slot = pool.slots[index];
            if (slot.expert >= 0) {
                ram_keep(slot.layer, slot.expert);
                layers[std::size_t(slot.layer)].slot_of[std::size_t(slot.expert)] = -1;
                ++evictions;
            }
            slot.layer      = -1;
            slot.expert     = -1;
            slot.referenced = false;
            slot.released   = false;
        }
        std::vector<std::uint32_t> targets;
        for (const std::uint32_t index : plan.evict) {
            if (std::find(plan.line.begin(), plan.line.end(), index) == plan.line.end()) {
                targets.push_back(index);
            }
        }
        std::size_t next = 0;
        for (const std::uint32_t index : plan.line) {
            if (pool.slots[index].expert < 0) { continue; }
            relocate(pool, index, targets.at(next++));
        }
        for (; next < targets.size(); ++next) {
            pool.classes[pool.slots[targets[next]].cls].empty.push_back(targets[next]);
        }
        for (auto it = plan.line.rbegin(); it != plan.line.rend(); ++it) { give_back(pool, *it); }
        ++stats.conversions;
        const std::int64_t index = cut(pool, c, plan.arena);
        if (index < 0) { throw std::logic_error("expert stream: a conversion freed too little"); }
        return std::size_t(index);
    }

    // A slot of class `c` for a missing expert of the current call: a released one, free bytes,
    // the class's CLOCK victim, or room the other class gives up when that is worth more.
    // With `admit` (an incoming expert's count), a slot whose expert would be evicted is taken only
    // if the count beats the victim's by the admission rule; otherwise kNoSlot.
    static constexpr std::size_t kNoSlot = SIZE_MAX;
    std::size_t acquire(Pool& pool, std::uint8_t c, double admit = -1.0) {
        SlotClass& own = pool.classes[c];
        if (const std::int64_t index = cut(pool, c); index >= 0) { return std::size_t(index); }
        while (!own.empty.empty()) {
            const std::uint32_t index = own.empty.front();
            own.empty.pop_front();
            const Slot& slot = pool.slots[index];
            if (slot.alive && slot.cls == c && slot.expert < 0 && !slot.released) { return index; }
        }
        while (!own.released.empty()) {
            const std::uint32_t index = own.released.front();
            own.released.pop_front();
            Slot& slot = pool.slots[index];
            if (slot.alive && slot.released && slot.cls == c) {
                slot.released = false;
                return index;
            }
        }
        const std::int64_t victim = clock_victim(pool, c);
        if (admit >= 0.0 && admit_factor > 0.0 && victim >= 0 &&
            admit < admit_factor * count_now(pool.slots[std::size_t(victim)]) + admit_margin) {
            ++stats.promotions_refused;
            return kNoSlot;
        }
        if (pool.classes.size() > 1) {
            if (auto plan = plan_conversion(pool, c, victim)) { return convert(pool, c, *plan); }
        }
        if (victim < 0) {
            throw std::runtime_error("expert stream: one call routes to more experts than the "
                                     "device slots of their size hold");
        }
        return std::size_t(victim);
    }

    void dump() {
        const auto now = std::chrono::steady_clock::now();
        if (now - dumped < std::chrono::seconds(5)) { return; }
        dumped = now;
        std::vector<std::uint64_t> resident(layers.size(), 0);
        for (const Pool& pool : pools) {
            for (const Slot& slot : pool.slots) {
                if (slot.alive && slot.expert >= 0 && slot.layer >= 0) {
                    ++resident[std::size_t(slot.layer)];
                }
            }
        }
        const std::string tmp = dump_path + ".tmp";
        {
            std::ofstream out(tmp, std::ios::trunc);
            out << "# gain " << convert_gain << " half_life " << half_life
                << " conversions " << stats.conversions << " relocations " << stats.relocations
                << " evictions " << evictions << " slots " << stats.slots << "\n";
            out << "# ram bytes " << tier.bytes << " entry_bytes " << tier.slot_bytes[0] << ' '
                << tier.slot_bytes[1] << " entries " << tier.stack[0].size() << ' '
                << tier.stack[1].size() << " holes " << tier.hole_count[0] << ' '
                << tier.hole_count[1] << " free " << tier.high - tier.low << " held " << tier.held
                << " hits " << stats.ram_hits << " kept " << ram_kept << " dropped " << ram_dropped
                << " skipped " << ram_skipped << " conversions " << ram_conversions
                << " relocations " << ram_relocations << "\n";
            out << "# preloaded " << stats.preloaded << " prefetched " << stats.prefetched
                << " of them from the files " << stats.prefetched_ssd << " skipped "
                << stats.prefetch_ssd_skipped << "\n";
            out << "# lent slots " << stats.lent_slots << " hits " << stats.lent_hits << " fills "
                << stats.lent_fills << " active " << lent_active << "\n";
            out << "# cpu share " << (cpu_auto ? std::string("auto") : std::to_string(cpu_share))
                << " experts " << stats.cpu_experts << " pairs " << stats.cpu_pairs << " promoted "
                << stats.promotions << " refused " << stats.promotions_refused
                << " writeback_waits " << stats.writeback_waits
                << " cpu_us_per_expert " << cpu_seconds_per_expert * 1e6
                << " copy_us_per_2mb " << copy_seconds_per_byte * 2.0e6 * 1e6 << "\n";
            if (cpu_calls > 0) {
                const double c = double(cpu_calls);
                out << "# cpu calls " << cpu_calls << " experts_per_call " << double(cpu_call_experts) / c
                    << " us_per_call prep " << cpu_phase[0] / c * 1e6 << " gate_up " << cpu_phase[1] / c * 1e6
                    << " middle " << cpu_phase[2] / c * 1e6 << " down " << cpu_phase[3] / c * 1e6
                    << " calls_by_experts";
                for (const auto n : cpu_calls_by_size) { out << ' ' << n; }
                out << "\n";
            }
            for (std::size_t p = 0; p < pools.size(); ++p) {
                const Pool& pool = pools[p];
                for (std::size_t c = 0; c < pool.classes.size(); ++c) {
                    std::size_t empty = 0;
                    for (const Slot& slot : pool.slots) {
                        if (slot.alive && slot.cls == c && slot.expert < 0) { ++empty; }
                    }
                    out << "# pool " << p << " class " << c << " slot_bytes "
                        << pool.classes[c].bytes << " slots " << pool.classes[c].count
                        << " empty " << empty << "\n";
                }
                for (std::size_t a = 0; a < pool.arenas.size(); ++a) {
                    const Arena& arena = pool.arenas[a];
                    out << "# pool " << p << " arena " << a << " bytes " << arena.bytes
                        << " free " << (arena.high - arena.low) << "\n";
                }
            }
            out << "layer class resident expert_bytes routes hits\n";
            for (std::size_t i = 0; i < layers.size(); ++i) {
                std::uint64_t bytes = 0;
                for (int k = 0; k < 3; ++k) {
                    if (!layers[i].spec.experts[k].empty()) {
                        bytes += layers[i].spec.experts[k][0].bytes;
                    }
                }
                out << i << ' ' << int(layers[i].cls) << ' ' << resident[i] << ' ' << bytes << ' '
                    << layer_routes[i] << ' ' << layer_hits[i] << '\n';
            }
            if (!out) { return; }
        }
        std::rename(tmp.c_str(), dump_path.c_str());
    }

    // The most slots class `c` of `pool` can hold for one call: its own, and those the free bytes
    // and the other class's slots past its minimum would give.
    [[nodiscard]] std::size_t capacity(const Pool& pool, std::uint8_t c) const {
        std::uint64_t bytes = 0;
        for (const Arena& arena : pool.arenas) { bytes += arena.high - arena.low; }
        if (pool.classes.size() > 1) {
            const SlotClass& donor = pool.classes[1 - c];
            if (donor.count > donor.minimum) { bytes += (donor.count - donor.minimum) * donor.bytes; }
        }
        return pool.classes[c].count + static_cast<std::size_t>(bytes / pool.classes[c].bytes);
    }

    // A damped running estimate: a sample counts 5%, and is first limited to a third to three
    // times the estimate, so one outlier moves it little.
    static void smooth(double& estimate, double sample) {
        if (!(sample > 0.0) || !std::isfinite(sample)) { return; }
        if (estimate <= 0.0) {
            estimate = sample;
            return;
        }
        estimate += 0.05 * (std::clamp(sample, estimate / 3.0, estimate * 3.0) - estimate);
    }

    // A pending slot for each of the call's CPU experts, taken like a miss's. Their victims'
    // copies to the RAM tier run on the copy stream ahead of the promotion copies, so the layer's
    // kernels never wait for them; the entries they fill are marked until they land (ram_ready).
    // Stops when every slot of the size is the current call's.
    void reserve_promotions(std::size_t index, Pool& pool) {
        Layer& layer         = layers[index];
        Promotion& promotion = promotions[index];
        const Reserving reserving_scope(*this, promotion.writes, promotion.seq);
        for (CpuJob& job : cpu_jobs) {
            std::size_t s = 0;
            try {
                // This call's use is counted after the products: one more than its count now.
                s = acquire(pool, layer.cls, count_of(layer.score[std::size_t(job.expert)]) + 1.0);
            } catch (const std::runtime_error&) {
                break;
            }
            if (s == kNoSlot) { continue; } // not hot enough to evict for: the CPU serves it
            Slot& slot = pool.slots[s];
            if (slot.expert >= 0) {
                Layer& owner = layers[std::size_t(slot.layer)];
                ram_keep(slot.layer, slot.expert, &promotion.writes);
                // Kept: its copy is the list's last (a demotion inside may have emptied the rest).
                if (const std::int32_t kept = owner.ram_of[std::size_t(slot.expert)]; kept >= 0) {
                    if (promotion.seq == 0) { promotion.seq = ++writeback_seq; }
                    tier.slots[std::size_t(kept)].written = promotion.seq;
                }
                owner.slot_of[std::size_t(slot.expert)] = -1;
                ++evictions;
            }
            const auto& offset = pool.classes[slot.cls].offset;
            zero_tail(slot, slot.base + offset[2], layer.spec.experts[2][job.expert].bytes,
                      &promotion.writes);
            slot.layer      = static_cast<std::int32_t>(index);
            slot.expert     = job.expert;
            slot.call       = call;
            slot.referenced = true;
            slot.released   = false;
            slot.pending    = true;
            promotion.items.push_back({job.expert, static_cast<std::uint32_t>(s), job.entry});
            for (int k = 0; k < 3; ++k) { promotion.bytes += layer.spec.experts[k][job.expert].bytes; }
            job.promote = true;
        }
    }

    // Queues the promotion copies of layer `index` on its rank's copy stream, behind everything
    // queued on the compute stream `stream` so far: the evicted experts' copies out of the slots
    // and the kernels that read them.
    void start_promotion(std::size_t index, cudaStream_t stream) {
        Layer& layer         = layers[index];
        Pool& pool           = pools[layer.pool];
        Promotion& promotion = promotions[index];
        const std::size_t rank = layer.spec.rank;
        if (copy_streams.size() <= rank) {
            copy_streams.resize(rank + 1, nullptr);
            compute_marks.resize(rank + 1, nullptr);
        }
        if (copy_streams[rank] == nullptr) {
            CUDA_CHECK(cudaStreamCreateWithFlags(&copy_streams[rank], cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&compute_marks[rank], cudaEventDisableTiming));
        }
        if (promotion.start == nullptr) {
            CUDA_CHECK(cudaEventCreate(&promotion.start));
            CUDA_CHECK(cudaEventCreate(&promotion.end));
        }
        const cudaStream_t copies = copy_streams[rank];
        CUDA_CHECK(cudaEventRecord(compute_marks[rank], stream));
        CUDA_CHECK(cudaStreamWaitEvent(copies, compute_marks[rank], 0));
        // The start covers the write-backs too: the copy rate is then what a copied miss costs,
        // which evicts as well.
        CUDA_CHECK(cudaEventRecord(promotion.start, copies));
        for (const Copy& copy : promotion.writes) {
            if (copy.source == nullptr) {
                CUDA_CHECK(cudaMemsetAsync(copy.target, 0, copy.bytes, copies));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(copy.target, copy.source, copy.bytes, cudaMemcpyDefault, copies));
            }
        }
        promotion.writes.clear();
        if (promotion.seq != 0) {
            cudaEvent_t done = nullptr;
            if (!spare_events.empty()) {
                done = spare_events.back();
                spare_events.pop_back();
            } else {
                CUDA_CHECK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(done, copies));
            writebacks.push_back({promotion.seq, done});
            promotion.seq = 0;
        }
        for (const auto& item : promotion.items) {
            if (item.entry == kNoEntry) { continue; } // ssd_finish() queues it
            const Slot& slot     = pool.slots[item.slot];
            const RamSlot& entry = tier.slots[item.entry];
            const auto& offset   = pool.classes[slot.cls].offset;
            for (int k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(slot.base + offset[k], entry.base + layer.ram_offset[k],
                                           static_cast<std::size_t>(layer.spec.experts[k][item.expert].bytes),
                                           cudaMemcpyHostToDevice, copies));
            }
        }
        CUDA_CHECK(cudaEventRecord(promotion.end, copies));
    }

    // ---- Workspace lending -------------------------------------------------------------

    void set_lendable(std::size_t rank, std::span<const std::pair<void*, std::uint64_t>> regions,
                      std::function<void(bool)> notify) {
        if (lendable || !ram || regions.empty()) { return; }
        std::size_t found = pools.size();
        for (std::size_t p = 0; p < pools.size(); ++p) {
            if (pools[p].rank == rank && !pools[p].own) { found = p; }
        }
        if (found == pools.size()) { return; }
        lent_pool = found;
        lent_rank = rank;
        const Pool& pool = pools[found];
        // Each size gets the share of the room its slots have of the pool, cut from the regions
        // in turn.
        std::uint64_t room = 0;
        for (const auto& [base, bytes] : regions) { room += bytes; }
        std::array<double, 2> weight{};
        double total = 0.0;
        for (std::size_t c = 0; c < pool.classes.size(); ++c) {
            weight[c] = double(pool.classes[c].count) * double(pool.classes[c].bytes);
            total += weight[c];
        }
        std::size_t region = 0;
        std::byte* at      = nullptr;
        std::byte* end     = nullptr;
        const auto next_region = [&] {
            if (region >= regions.size()) { return false; }
            const auto [base, bytes] = regions[region++];
            at  = reinterpret_cast<std::byte*>(aligned(reinterpret_cast<std::uintptr_t>(base)));
            end = static_cast<std::byte*>(base) + bytes;
            return true;
        };
        next_region();
        for (std::size_t c = 0; c < pool.classes.size(); ++c) {
            const SlotClass& cls      = pool.classes[c];
            const std::uint64_t share = total > 0.0
                ? static_cast<std::uint64_t>(double(room) * weight[c] / total)
                : room / pool.classes.size();
            const std::uint64_t size = aligned(cls.bytes);
            for (std::uint64_t n = share / size; n > 0;) {
                if (at == nullptr || at + size > end) {
                    if (!next_region()) { break; }
                    continue;
                }
                LentSlot slot;
                slot.cls          = static_cast<std::uint8_t>(c);
                slot.base         = at;
                slot.down_written = cls.bytes - cls.offset[2];
                lent_slots.push_back(slot);
                at += size;
                --n;
            }
        }
        if (lent_slots.empty()) { return; }
        for (const Layer& layer : layers) {
            if (layer.pool == found) { lent_compute = layer.spec.stream; }
        }
        RankBinding bind(device, rank);
        CUDA_CHECK(cudaStreamCreateWithFlags(&lent_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&lent_mark, cudaEventDisableTiming));
        lent_notify      = std::move(notify);
        lendable         = true;
        stats.lent_slots = lent_slots.size();
    }

    [[nodiscard]] bool lent_eligible(std::size_t index) const {
        const Layer& layer = layers[index];
        return lendable && !layer.spec.own_pool && layer.pool == lent_pool &&
               layer.spec.rank == lent_rank;
    }

    // The first decode pass after a prompt: the region starts holding the hottest experts held in
    // the RAM tier, copied behind the prompt's kernels, which used it last.
    void lend() {
        if (!lendable || lent_active) { return; }
        lent_active = true;
        for (auto& free : lent_free) { free.clear(); }
        for (std::size_t s = lent_slots.size(); s-- > 0;) {
            LentSlot& slot    = lent_slots[s];
            const SlotClass& cls = pools[lent_pool].classes[slot.cls];
            slot.layer = slot.expert = -1;
            slot.fill         = 0;
            slot.down_written = cls.bytes - cls.offset[2]; // the prompt wrote over it
            lent_free[slot.cls].push_back(static_cast<std::uint32_t>(s));
        }
        if (lent_notify) { lent_notify(true); }
        std::vector<std::pair<double, std::pair<std::int32_t, std::int32_t>>> held;
        for (std::size_t c = 0; c < tier.classes; ++c) {
            for (const auto& [score, index] : tier.cold[c]) {
                const RamSlot& entry = tier.slots[index];
                if (entry.layer >= 0 && lent_eligible(std::size_t(entry.layer))) {
                    held.push_back({score, {entry.layer, entry.expert}});
                }
            }
        }
        std::sort(held.begin(), held.end(), std::greater<>());
        std::vector<std::pair<std::int32_t, std::int32_t>> wanted;
        wanted.reserve(held.size());
        for (const auto& item : held) { wanted.push_back(item.second); }
        lent_fill(wanted, false);
        // The rest from the files, hottest first.
        lent_ssd.queue.clear();
        lent_ssd.next = 0;
        if (ssd_half_bytes == 0 || !windows.empty() ||
            (lent_free[0].empty() && lent_free[1].empty())) {
            return;
        }
        std::vector<std::pair<double, std::pair<std::int32_t, std::int32_t>>> files_only;
        for (std::size_t l = 0; l < layers.size(); ++l) {
            if (!lent_eligible(l)) { continue; }
            const Layer& layer = layers[l];
            for (std::size_t e = 0; e < layer.slot_of.size(); ++e) {
                if (layer.slot_of[e] < 0 && layer.ram_of[e] < 0 && layer.lent_of[e] < 0 &&
                    std::isfinite(layer.score[e]) && layer.spec.experts[0][e].pinned == nullptr) {
                    files_only.push_back({layer.score[e], {std::int32_t(l), std::int32_t(e)}});
                }
            }
        }
        std::sort(files_only.begin(), files_only.end(), std::greater<>());
        for (const auto& item : files_only) { lent_ssd.queue.push_back(item.second); }
        lent_ssd_step();
    }

    void ssd_ensure() {
        if (ssd_buffer) { return; }
        ssd_buffer = std::make_unique<PinnedHostBuffer>(2 * ssd_half_bytes);
        ssd_reads  = std::make_unique<ReadPool>(kSsdReadThreads, "expert prefetch");
        for (auto& event : ssd_half_done) {
            CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        }
    }

    // Moves the SSD fill along without waiting: reads that have finished get their copies queued,
    // and the next buffer half's worth of the queue starts reading.
    void lent_ssd_step() {
        if (!lent_active) { return; }
        if (lent_ssd.active) {
            if (lent_ssd.left.load(std::memory_order_acquire) != 0) { return; }
            lent_ssd.active = false;
            bool failed     = false;
            try {
                ssd_reads->finish();
            } catch (const FileReadError& error) {
                std::fprintf(stderr, "[expert-stream] lent fill read failed: %s\n", error.what());
                failed = true;
            }
            RankBinding bind(device, lent_rank);
            const Pool& pool = pools[lent_pool];
            LentFill fill;
            fill.seq    = lent_seq + 1;
            bool marked = false;
            for (const auto& item : lent_ssd.items) {
                Layer& layer      = layers[std::size_t(item.layer)];
                const auto expert = std::size_t(item.expert);
                LentSlot& slot    = lent_slots[item.slot];
                // Loaded into a device slot meanwhile, or the read failed: the slot goes back.
                if (failed || layer.slot_of[expert] >= 0 || layer.lent_of[expert] >= 0) {
                    lent_free[slot.cls].push_back(item.slot);
                    continue;
                }
                if (!marked) {
                    CUDA_CHECK(cudaEventRecord(lent_mark, lent_compute));
                    CUDA_CHECK(cudaStreamWaitEvent(lent_stream, lent_mark, 0));
                    marked = true;
                }
                const SlotClass& cls = pool.classes[slot.cls];
                std::uint64_t at     = 0;
                for (int k = 0; k < 3; ++k) {
                    const std::uint64_t bytes = layer.spec.experts[k][expert].bytes;
                    CUDA_CHECK(cudaMemcpyAsync(slot.base + cls.offset[k], item.source + at,
                                               static_cast<std::size_t>(bytes),
                                               cudaMemcpyHostToDevice, lent_stream));
                    at += aligned(bytes);
                }
                const std::uint64_t down = layer.spec.experts[2][expert].bytes;
                if (slot.down_written > down) {
                    CUDA_CHECK(cudaMemsetAsync(slot.base + cls.offset[2] + down, 0,
                                               static_cast<std::size_t>(std::min(slot.down_written - down, kTail)),
                                               lent_stream));
                }
                slot.down_written     = std::max(slot.down_written, down);
                slot.layer            = item.layer;
                slot.expert           = item.expert;
                slot.fill             = fill.seq;
                layer.lent_of[expert] = static_cast<std::int32_t>(item.slot);
                fill.slots.push_back(item.slot);
                ++stats.lent_fills;
            }
            lent_ssd.items.clear();
            lent_ssd.reads.clear();
            CUDA_CHECK(cudaEventRecord(ssd_half_done[lent_ssd.half], lent_stream));
            if (!fill.slots.empty()) {
                lent_seq = fill.seq;
                if (!spare_events.empty()) {
                    fill.done = spare_events.back();
                    spare_events.pop_back();
                } else {
                    CUDA_CHECK(cudaEventCreateWithFlags(&fill.done, cudaEventDisableTiming));
                }
                CUDA_CHECK(cudaEventRecord(fill.done, lent_stream));
                lent_fills.push_back(std::move(fill));
            }
        }
        if (lent_ssd.next >= lent_ssd.queue.size() || ssd_job.active ||
            (lent_free[0].empty() && lent_free[1].empty())) {
            return;
        }
        ssd_ensure();
        RankBinding bind(device, lent_rank);
        const std::size_t half = ssd_half;
        const cudaError_t done = cudaEventQuery(ssd_half_done[half]);
        if (done == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return; // its copies are still running: next time
        }
        CUDA_CHECK(done);
        ssd_half        = 1 - ssd_half;
        lent_ssd.half   = half;
        std::byte* base = static_cast<std::byte*>(ssd_buffer->data()) + half * ssd_half_bytes;
        std::uint64_t used = 0;
        while (lent_ssd.next < lent_ssd.queue.size()) {
            const auto [l, e]  = lent_ssd.queue[lent_ssd.next];
            const Layer& layer = layers[std::size_t(l)];
            const auto expert  = std::size_t(e);
            if (layer.slot_of[expert] >= 0 || layer.ram_of[expert] >= 0 || layer.lent_of[expert] >= 0) {
                ++lent_ssd.next;
                continue;
            }
            std::uint64_t bytes = 0;
            for (int k = 0; k < 3; ++k) { bytes += aligned(layer.spec.experts[k][expert].bytes); }
            if (used + bytes > ssd_half_bytes) { break; }
            auto& free = lent_free[layer.cls];
            if (free.empty()) {
                ++lent_ssd.next; // its size is full; the other may not be
                continue;
            }
            ++lent_ssd.next;
            const std::uint32_t s = free.back();
            free.pop_back();
            std::byte* source = base + used;
            std::uint64_t at  = 0;
            for (int k = 0; k < 3; ++k) {
                const ExpertLocation& location = layer.spec.experts[k][expert];
                std::uint64_t run_at           = 0;
                for (const auto& run : location.runs) {
                    if (run.bytes == 0) { continue; }
                    const auto& copies = mirror_files.empty() || expert_mirror_copy(run.offset) == 0
                                             ? files
                                             : mirror_files;
                    lent_ssd.reads.push_back({copies.at(run.file).get(), run.offset,
                                              source + at + run_at,
                                              static_cast<std::size_t>(run.bytes)});
                    run_at += run.bytes;
                }
                stats.read_bytes += location.bytes;
                at += aligned(location.bytes);
            }
            lent_ssd.items.push_back({l, e, s, source});
            used += bytes;
        }
        if (lent_ssd.reads.empty()) {
            lent_ssd.items.clear();
            return;
        }
        lent_ssd.active = true;
        lent_ssd.left.store(lent_ssd.reads.size(), std::memory_order_relaxed);
        ssd_reads->start(lent_ssd.reads.size(), [this](std::size_t i) {
            const Read& read = lent_ssd.reads[i];
            read.file->read(read.offset, read.destination, read.bytes);
            lent_ssd.left.fetch_sub(1, std::memory_order_release);
        });
    }

    // Stops the SSD fill: its reads finish, and their slots stay free.
    void lent_ssd_abandon() {
        lent_ssd.queue.clear();
        lent_ssd.next = 0;
        if (!lent_ssd.active) { return; }
        lent_ssd.active = false;
        try {
            ssd_reads->finish();
        } catch (...) {}
        for (const auto& item : lent_ssd.items) { lent_free[lent_slots[item.slot].cls].push_back(item.slot); }
        lent_ssd.items.clear();
        lent_ssd.reads.clear();
    }

    // Copies `wanted` (layer, expert) into lent slots on the lent stream, in order, behind the work
    // queued on the compute stream so far: the kernels that read the slots' earlier copies. With
    // `replace`, a size without a free slot gives up its coldest copy for a hotter expert. Each
    // kLentBatch copies end in an event of their own, so a route that needs a copy still in flight
    // waits for its batch, not for the whole fill.
    static constexpr std::size_t kLentBatch = 32;
    void lent_fill(std::span<const std::pair<std::int32_t, std::int32_t>> wanted, bool replace) {
        if (wanted.empty()) { return; }
        RankBinding bind(device, lent_rank);
        const Pool& pool = pools[lent_pool];
        LentFill fill;
        fill.seq    = lent_seq + 1;
        bool marked = false;
        const auto close = [&] {
            lent_seq = fill.seq;
            if (!spare_events.empty()) {
                fill.done = spare_events.back();
                spare_events.pop_back();
            } else {
                CUDA_CHECK(cudaEventCreateWithFlags(&fill.done, cudaEventDisableTiming));
            }
            CUDA_CHECK(cudaEventRecord(fill.done, lent_stream));
            lent_fills.push_back(std::move(fill));
            fill       = LentFill{};
            fill.seq   = lent_seq + 1;
        };
        for (const auto& [l, e] : wanted) {
            Layer& layer = layers[std::size_t(l)];
            const auto expert = std::size_t(e);
            if (layer.slot_of[expert] >= 0 || layer.lent_of[expert] >= 0) { continue; }
            const std::int32_t held = layer.ram_of[expert];
            if (held < 0 || ram_protected == held) { continue; }
            RamSlot& entry = tier.slots[std::size_t(held)];
            if (entry.pinned) { continue; }
            const std::uint8_t c = layer.cls;
            if (lent_free[c].empty()) {
                if (!replace || lent_cold[c].empty() ||
                    lent_cold[c].begin()->first >= layer.score[expert]) {
                    continue;
                }
                lent_drop(lent_cold[c].begin()->second);
            }
            const std::uint32_t s = lent_free[c].back();
            lent_free[c].pop_back();
            if (!marked) {
                CUDA_CHECK(cudaEventRecord(lent_mark, lent_compute));
                CUDA_CHECK(cudaStreamWaitEvent(lent_stream, lent_mark, 0));
                marked = true;
            }
            ram_ready(static_cast<std::uint32_t>(held), lent_stream);
            // Pinned while the copy reads it: neither moved nor dropped.
            tier.cold[entry.cls].erase({entry.score, static_cast<std::uint32_t>(held)});
            entry.pinned         = true;
            LentSlot& slot       = lent_slots[s];
            const SlotClass& cls = pool.classes[slot.cls];
            for (int k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaMemcpyAsync(slot.base + cls.offset[k], entry.base + layer.ram_offset[k],
                                           static_cast<std::size_t>(layer.spec.experts[k][expert].bytes),
                                           cudaMemcpyHostToDevice, lent_stream));
            }
            const std::uint64_t down = layer.spec.experts[2][expert].bytes;
            if (slot.down_written > down) {
                CUDA_CHECK(cudaMemsetAsync(slot.base + cls.offset[2] + down, 0,
                                           static_cast<std::size_t>(std::min(slot.down_written - down, kTail)),
                                           lent_stream));
            }
            slot.down_written = std::max(slot.down_written, down);
            slot.layer        = l;
            slot.expert       = e;
            slot.fill         = fill.seq;
            layer.lent_of[expert] = static_cast<std::int32_t>(s);
            fill.slots.push_back(s);
            ++stats.lent_fills;
            if (fill.slots.size() == kLentBatch) { close(); }
        }
        if (!fill.slots.empty()) { close(); }
    }

    // Lent slot `s`'s copy has landed (or the compute stream waits for it): its entry is free to
    // move again, and its layer's tables point at it.
    void lent_ready(std::uint32_t s) {
        LentSlot& slot = lent_slots[s];
        Layer& layer   = layers[std::size_t(slot.layer)];
        const auto expert = std::size_t(slot.expert);
        slot.fill = 0;
        if (const std::int32_t held = layer.ram_of[expert]; held >= 0) {
            RamSlot& entry = tier.slots[std::size_t(held)];
            entry.pinned   = false;
            tier.cold[entry.cls].insert({entry.score, static_cast<std::uint32_t>(held)});
        }
        const SlotClass& cls = pools[lent_pool].classes[slot.cls];
        for (int k = 0; k < 3; ++k) { layer.mirror[k][expert] = slot.base + cls.offset[k]; }
        layer.dirty = true;
        slot.key    = layer.score[expert];
        lent_cold[slot.cls].insert({slot.key, s});
    }

    // The fills known to have landed become ready.
    void lent_settle() {
        if (lent_fills.empty()) { return; }
        RankBinding bind(device, lent_rank);
        while (!lent_fills.empty()) {
            LentFill& fill         = lent_fills.front();
            const cudaError_t done = cudaEventQuery(fill.done);
            if (done == cudaErrorNotReady) {
                (void)cudaGetLastError();
                break;
            }
            CUDA_CHECK(done);
            for (const std::uint32_t s : fill.slots) {
                if (lent_slots[s].fill == fill.seq) { lent_ready(s); }
            }
            spare_events.push_back(fill.done);
            lent_fills.pop_front();
        }
    }

    // A route to expert `expert` of layer `index` that its lent copy serves: a copy still in flight
    // makes `stream` wait for it. With `count`, a decode call's use.
    void lent_use(std::size_t index, std::int32_t expert, cudaStream_t stream, bool count) {
        Layer& layer          = layers[index];
        const auto s          = static_cast<std::uint32_t>(layer.lent_of[std::size_t(expert)]);
        LentSlot& slot        = lent_slots[s];
        if (slot.fill != 0) {
            for (const LentFill& fill : lent_fills) {
                if (fill.seq != slot.fill) { continue; }
                RankBinding bind(device, lent_rank);
                CUDA_CHECK(cudaStreamWaitEvent(stream, fill.done, 0));
                break;
            }
            lent_ready(s);
        }
        ++stats.lent_hits;
        if (verify) {
            for (int k = 0; k < 3; ++k) {
                verify_expert("lent", index, expert, k, layer.mirror[k][std::size_t(expert)], true);
            }
        }
        if (!count) { return; }
        count_use(static_cast<std::int32_t>(index), expert);
        const double score = layer.score[std::size_t(expert)];
        lent_cold[slot.cls].erase({slot.key, s});
        slot.key = score;
        lent_cold[slot.cls].insert({score, s});
        // The entry's key follows: the tier would otherwise take a hot expert for a cold one.
        if (const std::int32_t held = layer.ram_of[std::size_t(expert)]; held >= 0) {
            RamSlot& entry = tier.slots[std::size_t(held)];
            if (tier.cold[entry.cls].erase({entry.score, static_cast<std::uint32_t>(held)}) > 0) {
                entry.score = score;
                tier.cold[entry.cls].insert({score, static_cast<std::uint32_t>(held)});
            }
        }
    }

    // Lent slot `s` gives its copy up; a later fill copies into it behind the kernels queued by
    // then, so those that read the copy finish first.
    void lent_drop(std::uint32_t s) {
        LentSlot& slot = lent_slots[s];
        if (slot.expert < 0) { return; }
        if (slot.fill != 0) {
            throw std::logic_error("expert stream: a lent copy still in flight would be dropped");
        }
        layers[std::size_t(slot.layer)].lent_of[std::size_t(slot.expert)] = -1;
        lent_cold[slot.cls].erase({slot.key, s});
        slot.layer = slot.expert = -1;
        lent_free[slot.cls].push_back(s);
    }

    // A prompt pass needs the workspace: work queued on the compute stream from now on runs after
    // every copy into it, and the copies are forgotten (their entries stay in the RAM tier).
    void lent_reclaim() {
        if (!lent_active) { return; }
        lent_ssd_abandon();
        RankBinding bind(device, lent_rank);
        CUDA_CHECK(cudaEventRecord(lent_mark, lent_stream));
        CUDA_CHECK(cudaStreamWaitEvent(lent_compute, lent_mark, 0));
        for (LentSlot& slot : lent_slots) {
            if (slot.expert < 0) { continue; }
            Layer& layer      = layers[std::size_t(slot.layer)];
            const auto expert = std::size_t(slot.expert);
            if (slot.fill != 0) {
                if (const std::int32_t held = layer.ram_of[expert]; held >= 0) {
                    RamSlot& entry = tier.slots[std::size_t(held)];
                    entry.pinned   = false;
                    tier.cold[entry.cls].insert({entry.score, static_cast<std::uint32_t>(held)});
                }
            }
            layer.lent_of[expert] = -1;
            slot.layer = slot.expert = -1;
            slot.fill  = 0;
        }
        for (const LentFill& fill : lent_fills) { spare_events.push_back(fill.done); }
        lent_fills.clear();
        for (auto& cold : lent_cold) { cold.clear(); }
        lent_wanted.clear();
        lent_active = false;
        if (lent_notify) { lent_notify(false); }
    }

    void stop_lending() {
        lent_reclaim();
        lendable         = false;
        stats.lent_slots = 0;
    }

    // Queues the SSD prefetch's copies on the copy stream once its reads have finished (with
    // `wait`, after waiting for them), behind its promotion's write-backs; the promotion's end
    // then covers them.
    void ssd_finish(bool wait) {
        if (!ssd_job.active) { return; }
        if (!wait && ssd_job.left.load(std::memory_order_acquire) != 0) { return; }
        ssd_job.active = false;
        try {
            ssd_reads->finish();
        } catch (const FileReadError&) {
            forget_residents();
            throw;
        }
        const Layer& target  = layers[ssd_job.layer];
        Promotion& promotion = promotions[ssd_job.layer];
        RankBinding bind(device, target.spec.rank);
        const cudaStream_t copies = copy_streams[target.spec.rank];
        for (const Copy& copy : ssd_job.copies) {
            CUDA_CHECK(cudaMemcpyAsync(copy.target, copy.source, copy.bytes, cudaMemcpyHostToDevice,
                                       copies));
        }
        CUDA_CHECK(cudaEventRecord(ssd_half_done[ssd_job.half], copies));
        CUDA_CHECK(cudaEventRecord(promotion.end, copies));
        ssd_job.reads.clear();
        ssd_job.copies.clear();
    }

    // Makes layer `index`'s promoted experts resident: the compute stream waits for their copies
    // (long done, one pass later), the tables point at their slots, and their RAM entries become
    // holes. The copies' duration, when already known, updates the copy rate.
    void commit_promotion(std::size_t index) {
        if (ssd_job.active && ssd_job.layer == index) { ssd_finish(true); }
        Promotion& promotion = promotions[index];
        if (promotion.items.empty()) { return; }
        Layer& layer = layers[index];
        Pool& pool   = pools[layer.pool];
        RankBinding bind(device, layer.spec.rank);
        CUDA_CHECK(cudaStreamWaitEvent(layer.spec.stream, promotion.end, 0));
        const cudaError_t done = cudaEventQuery(promotion.end);
        if (done == cudaSuccess && !promotion.ssd) {
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, promotion.start, promotion.end) == cudaSuccess &&
                promotion.bytes > 0) {
                smooth(copy_seconds_per_byte, double(ms) / 1000.0 / double(promotion.bytes));
            }
        } else if (done == cudaErrorNotReady) {
            (void)cudaGetLastError();
        } else {
            CUDA_CHECK(done);
        }
        for (const auto& item : promotion.items) {
            Slot& slot         = pool.slots[item.slot];
            const auto& offset = pool.classes[slot.cls].offset;
            slot.pending       = false;
            for (int k = 0; k < 3; ++k) { layer.mirror[k][std::size_t(item.expert)] = slot.base + offset[k]; }
            layer.slot_of[std::size_t(item.expert)] = static_cast<std::int32_t>(item.slot);
            for (int k = 0; k < 3; ++k) {
                verify_expert("commit", index, item.expert, k, layer.mirror[k][std::size_t(item.expert)], true);
            }
            if (item.entry != kNoEntry) {
                tier.slots[item.entry].pinned = false;
                ram_hole(item.entry);
            }
            ++stats.promotions;
        }
        layer.dirty = true;
        promotion.items.clear();
        promotion.bytes = 0;
        promotion.ssd   = false;
        ram_check("promote");
    }

    // Moves the coldest share of `missing`'s experts held in the RAM tier into cpu_jobs: they stay
    // pinned in RAM, and the routes the device reads drop their pairs.
    void leave_to_cpu(std::size_t index, std::span<const std::int32_t> ids,
                      std::vector<std::int32_t>& missing) {
        Layer& layer = layers[index];
        std::vector<std::pair<double, std::int32_t>> held;
        for (const std::int32_t expert : missing) {
            if (layer.ram_of[std::size_t(expert)] >= 0) {
                held.push_back({layer.score[std::size_t(expert)], expert});
            }
        }
        if (held.empty()) { return; }
        std::sort(held.begin(), held.end());
        auto take = static_cast<std::size_t>(std::ceil(cpu_share * double(held.size()) - 1e-9));
        if (cpu_auto && cpu_seconds_per_expert > 0.0 && copy_seconds_per_byte > 0.0) {
            const double g = copy_seconds_per_byte * double(layer.ram_entry_bytes);
            const double c = cpu_seconds_per_expert;
            take = std::min(held.size(),
                            static_cast<std::size_t>(std::lround(double(held.size()) * g / (c + g))));
        }
        if (take == 0) { return; }
        held.resize(take);
        cpu_layer       = index;
        cpu_route_count = static_cast<std::int32_t>(ids.size());
        auto* routes    = static_cast<std::int32_t*>(cpu_routes->data());
        std::copy(ids.begin(), ids.end(), routes);
        for (const auto& [score, expert] : held) {
            CpuJob job;
            job.expert = expert;
            job.entry  = static_cast<std::uint32_t>(layer.ram_of[std::size_t(expert)]);
            ram_ready(job.entry, nullptr);
            RamSlot& entry = tier.slots[job.entry];
            for (int k = 0; k < 3; ++k) {
                verify_expert("cpu entry", index, expert, k, entry.base + layer.ram_offset[k], false);
            }
            tier.cold[entry.cls].erase({entry.score, job.entry});
            entry.pinned = true;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (ids[i] != expert) { continue; }
                job.pairs.push_back(static_cast<std::int32_t>(i));
                routes[i] = -1;
            }
            cpu_pair_count += static_cast<std::int32_t>(job.pairs.size());
            ++stats.cpu_experts;
            stats.cpu_pairs += job.pairs.size();
            cpu_jobs.push_back(std::move(job));
            missing.erase(std::find(missing.begin(), missing.end(), expert));
        }
    }

    void compute_cpu(const std::uint16_t* m, std::int32_t tokens) {
        if (cpu_jobs.empty()) { return; }
        const auto started   = std::chrono::steady_clock::now();
        Layer& layer         = layers[cpu_layer];
        const auto& gate_p   = layer.spec.cpu[0];
        const auto& up_p     = layer.spec.cpu[1];
        const auto& down_p   = layer.spec.cpu[2];
        const bool own_up    = up_p.format != gate_p.format;
        const int hidden     = down_p.rows;
        const int width      = gate_p.rows;
        const int top        = cpu_route_count / std::max(tokens, 1);
        auto* products       = static_cast<float*>(cpu_products->data());
        auto* product_pairs  = static_cast<std::int32_t*>(cpu_product_pairs->data());
        using clock = std::chrono::steady_clock;
        // The activations as the GPU's vector kernels quantize them, once for every token.
        // In pieces of 8 groups on every thread: one thread took ~27 us for two tokens.
        cpu_shared.fit(tokens, hidden);
        cpu_shared.reset(gate_p.format, tokens);
        if (own_up) {
            cpu_shared_up.fit(tokens, hidden);
            cpu_shared_up.reset(up_p.format, tokens);
        }
        {
            const int groups = hidden / 32, pieces = (groups + 7) / 8, forms = own_up ? 2 : 1;
            cpu_pool->run(std::size_t(tokens * pieces * forms), [&](std::size_t i) {
                const int piece = int(i) % pieces, t = int(i) / pieces % tokens, form = int(i) / pieces / tokens;
                (form == 0 ? cpu_shared : cpu_shared_up)
                    .quantize_bf16(t, m + std::size_t(t) * hidden, 8 * piece, std::min(groups, 8 * piece + 8));
            }, [] {}, false);
        }
        std::int32_t first = 0;
        for (CpuJob& job : cpu_jobs) {
            const int n = static_cast<int>(job.pairs.size());
            job.tokens.clear();
            for (const std::int32_t pair : job.pairs) { job.tokens.push_back(pair / top); }
            job.every_token = n == tokens;
            for (int j = 0; j < n && job.every_token; ++j) { job.every_token = job.tokens[std::size_t(j)] == j; }
            if (!job.every_token) {
                job.input.fit(n, hidden);
                job.input.reset(gate_p.format, n);
                if (own_up) {
                    job.input_up.fit(n, hidden);
                    job.input_up.reset(up_p.format, n);
                }
                for (int j = 0; j < n; ++j) {
                    job.input.copy_token(j, cpu_shared, job.tokens[std::size_t(j)]);
                    if (own_up) { job.input_up.copy_token(j, cpu_shared_up, job.tokens[std::size_t(j)]); }
                }
            }
            job.middle.fit(n, width);
            job.middle.reset(down_p.format, n);
            job.gate.resize(std::size_t(n) * width);
            job.up.resize(std::size_t(n) * width);
            job.middle_bf16.resize(std::size_t(n) * width);
            job.first = first;
            for (int j = 0; j < n; ++j) { product_pairs[first + j] = job.pairs[std::size_t(j)]; }
            first += n;
        }
        const auto t_prep = clock::now();
        const auto matrix = [&](const CpuJob& job, int k) {
            const auto& p = layer.spec.cpu[std::size_t(k)];
            return ops::GgufCpuMatrix{p.format,
                                      reinterpret_cast<const std::uint8_t*>(
                                          tier.slots[job.entry].base + layer.ram_offset[std::size_t(k)]),
                                      p.row_bytes, p.rows, p.k};
        };
        // Gate and up rows in pieces of kRows, then the middles, then the down rows.
        constexpr int kRows = 64;
        struct Task {
            std::uint32_t job;
            int k, begin, end;
        };
        std::vector<Task> tasks;
        for (std::uint32_t j = 0; j < cpu_jobs.size(); ++j) {
            for (int k = 0; k < 2; ++k) {
                for (int r = 0; r < width; r += kRows) { tasks.push_back({j, k, r, std::min(width, r + kRows)}); }
            }
        }
        cpu_pool->run(tasks.size(), [&](std::size_t i) {
            const Task& task = tasks[i];
            CpuJob& job      = cpu_jobs[task.job];
            const bool is_up = task.k == 1;
            const auto& x    = is_up && own_up ? (job.every_token ? cpu_shared_up : job.input_up)
                                               : (job.every_token ? cpu_shared : job.input);
            ops::gguf_cpu_rows(matrix(job, task.k), x, task.begin, task.end,
                               (is_up ? job.up : job.gate).data(), std::size_t(width), cpu_backend);
        }, [] {}, false);
        const auto t_gateup = clock::now();
        for (CpuJob& job : cpu_jobs) {
            for (std::size_t t = 0; t < job.pairs.size(); ++t) {
                const std::size_t at = t * std::size_t(width);
                ops::gguf_cpu_swiglu_bf16(job.gate.data() + at, job.up.data() + at, std::size_t(width),
                                          job.middle_bf16.data() + at, cpu_backend);
                job.middle.quantize_bf16(int(t), job.middle_bf16.data() + at, 0, width / 32);
            }
        }
        const auto t_middle = clock::now();
        tasks.clear();
        for (std::uint32_t j = 0; j < cpu_jobs.size(); ++j) {
            for (int r = 0; r < hidden; r += kRows) { tasks.push_back({j, 2, r, std::min(hidden, r + kRows)}); }
        }
        cpu_pool->run(tasks.size(), [&](std::size_t i) {
            const Task& task = tasks[i];
            const CpuJob& job = cpu_jobs[task.job];
            ops::gguf_cpu_rows(matrix(job, 2), job.middle, task.begin, task.end,
                               products + std::size_t(job.first) * std::size_t(hidden),
                               std::size_t(hidden), cpu_backend);
        }, [] {}, false);
        *static_cast<std::int32_t*>(cpu_count->data()) = first;
        {
            const auto t_down = clock::now();
            const auto sec = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
            cpu_phase[0] += sec(started, t_prep);
            cpu_phase[1] += sec(t_prep, t_gateup);
            cpu_phase[2] += sec(t_gateup, t_middle);
            cpu_phase[3] += sec(t_middle, t_down);
            ++cpu_calls;
            cpu_call_experts += cpu_jobs.size();
            ++cpu_calls_by_size[std::min<std::size_t>(cpu_jobs.size(), 5) - 1];
        }
        smooth(cpu_seconds_per_expert,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() /
                   double(cpu_jobs.size()));
        // The experts return to the RAM tier's order with this use counted, except those whose
        // promotion copy still reads the entry.
        for (const CpuJob& job : cpu_jobs) {
            RamSlot& entry = tier.slots[job.entry];
            count_use(entry.layer, entry.expert);
            entry.score = layer.score[std::size_t(entry.expert)];
            if (job.promote) { continue; }
            entry.pinned = false;
            tier.cold[entry.cls].insert({entry.score, job.entry});
        }
        cpu_jobs.clear();
        if (cpu_spin.count() > 0) { cpu_pool->spin_for(cpu_spin); }
        start_due_promotion();
        ram_check("cpu");
    }

    // Forgets the write-backs that have landed.
    void ram_settle() {
        while (!writebacks.empty()) {
            const cudaError_t state = cudaEventQuery(writebacks.front().done);
            if (state == cudaErrorNotReady) {
                (void)cudaGetLastError();
                return;
            }
            CUDA_CHECK(state);
            writeback_done = writebacks.front().seq;
            spare_events.push_back(writebacks.front().done);
            writebacks.pop_front();
        }
    }

    // Entry `index` may be the target of a write-back still running on a copy stream: later work
    // on `stream` (the host, when null) waits until it has landed. Rarely waits: a write-back
    // takes a cold expert, which the next few calls seldom route to.
    void ram_ready(std::uint32_t index, cudaStream_t stream) {
        RamSlot& entry = tier.slots[index];
        if (entry.written == 0) { return; }
        if (entry.written > writeback_done) { ram_settle(); }
        if (entry.written > writeback_done &&
            (writebacks.empty() || writebacks.back().seq < entry.written)) {
            start_due_promotion(); // reserved but not started yet
        }
        if (entry.written <= writeback_done || writebacks.empty() ||
            writebacks.back().seq < entry.written) {
            entry.written = 0; // landed, or dropped with its promotion
            return;
        }
        for (const Writeback& w : writebacks) {
            if (w.seq < entry.written) { continue; }
            if (stream != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, w.done, 0));
            } else {
                CUDA_CHECK(cudaEventSynchronize(w.done));
                entry.written = 0;
            }
            ++stats.writeback_waits;
            return;
        }
    }

    // After a wide prompt call of layer `index`: the next layer's experts that are held in the RAM
    // tier and not in device slots become a promotion of that layer, started at once on the copy
    // stream. Their slots are pending, so no miss of this layer's later calls takes them, and
    // their entries are pinned; the next layer's prepare() switches its tables to them.
    void prefetch_next(std::size_t index, std::span<const std::int32_t> ids, bool cpu) {
        if (!prefetch || cpu || !pass_prompt || preloading) { return; }
        const Layer& layer = layers.at(index);
        const std::size_t next = index + 1;
        if (layer.spec.own_pool || layer.spec.top <= 0 ||
            ids.size() / std::size_t(layer.spec.top) < kPrefetchTokens || next >= layers.size()) {
            return;
        }
        Layer& target        = layers[next];
        Promotion& promotion = promotions[next];
        if (target.spec.own_pool || target.spec.rank != layer.spec.rank || target.pool != layer.pool ||
            !promotion.items.empty() || !promotion.writes.empty()) {
            return;
        }
        Pool& pool = pools[target.pool];
        RankBinding bind(device, target.spec.rank);
        const auto experts = static_cast<std::int32_t>(target.slot_of.size());
        // An earlier prefetch whose layer never ran: its copies go before its slots are reused.
        ssd_finish(true);
        lent_ssd_abandon(); // the reader threads are the prompt's now
        std::optional<Reserving> reserving_scope(std::in_place, *this, promotion.writes, promotion.seq);
        // A pending slot for `expert` of the next layer, its victim's write-back reserved; -1 when
        // the pool has none to give.
        auto take = [&](std::int32_t expert) -> std::int64_t {
            std::size_t s = 0;
            try {
                s = acquire(pool, target.cls);
            } catch (const std::runtime_error&) { return -1; }
            Slot& slot = pool.slots[s];
            if (slot.expert >= 0) {
                Layer& owner             = layers[std::size_t(slot.layer)];
                keep_note_layer  = static_cast<std::int32_t>(next);
                keep_note_expert = expert;
                ram_keep(slot.layer, slot.expert, &promotion.writes);
                keep_note_layer = keep_note_expert = -1;
                // Kept: its copy is the list's last (a demotion inside may have emptied the rest).
                if (const std::int32_t kept = owner.ram_of[std::size_t(slot.expert)]; kept >= 0) {
                    if (promotion.seq == 0) { promotion.seq = ++writeback_seq; }
                    tier.slots[std::size_t(kept)].written = promotion.seq;
                }
                owner.slot_of[std::size_t(slot.expert)] = -1;
                ++evictions;
            }
            const auto& offset = pool.classes[slot.cls].offset;
            zero_tail(slot, slot.base + offset[2], target.spec.experts[2][expert].bytes,
                      &promotion.writes);
            slot.layer      = static_cast<std::int32_t>(next);
            slot.expert     = expert;
            slot.call       = call;
            slot.referenced = true;
            slot.released   = false;
            slot.pending    = true;
            return static_cast<std::int64_t>(s);
        };
        for (std::int32_t expert = 0; expert < experts; ++expert) {
            if (target.slot_of[std::size_t(expert)] >= 0) { continue; }
            const std::int32_t held = target.ram_of[std::size_t(expert)];
            if (held < 0 || tier.slots[std::size_t(held)].pinned) { continue; }
            // Out of the coldest-first order while room is made, as a miss's entry is. Making
            // room moves nothing pinned, so the entry stays where it is.
            RamSlot& entry = tier.slots[std::size_t(held)];
            tier.cold[entry.cls].erase({entry.score, static_cast<std::uint32_t>(held)});
            entry.pinned = true;
            const std::int64_t s = take(expert);
            if (s < 0) {
                entry.pinned = false;
                tier.cold[entry.cls].insert({entry.score, static_cast<std::uint32_t>(held)});
                break;
            }
            promotion.items.push_back({expert, static_cast<std::uint32_t>(s), static_cast<std::uint32_t>(held)});
            for (int k = 0; k < 3; ++k) { promotion.bytes += target.spec.experts[k][expert].bytes; }
            ++stats.prefetched;
        }
        // The experts only in the files, hottest first, as many as a buffer half holds.
        std::size_t ssd_used = 0;
        if (ssd_half_bytes > 0 && windows.empty()) {
            std::vector<std::pair<double, std::int32_t>> wanted;
            for (std::int32_t expert = 0; expert < experts; ++expert) {
                if (target.slot_of[std::size_t(expert)] < 0 && target.ram_of[std::size_t(expert)] < 0 &&
                    target.spec.experts[0][std::size_t(expert)].pinned == nullptr) {
                    wanted.push_back({target.score[std::size_t(expert)], expert});
                }
            }
            if (!wanted.empty()) { ssd_ensure(); }
            const std::size_t half = ssd_half;
            bool free_half         = !wanted.empty();
            if (free_half) {
                // Two layers back its copies were queued: normally long done, else skip a turn.
                const cudaError_t done = cudaEventQuery(ssd_half_done[half]);
                if (done == cudaErrorNotReady) {
                    (void)cudaGetLastError();
                    free_half = false;
                    stats.prefetch_ssd_skipped += wanted.size();
                } else {
                    CUDA_CHECK(done);
                }
            }
            if (free_half) {
                ssd_half = 1 - ssd_half;
                std::sort(wanted.begin(), wanted.end(), std::greater<>());
                std::byte* base = static_cast<std::byte*>(ssd_buffer->data()) + half * ssd_half_bytes;
                ssd_job.reads.clear();
                ssd_job.copies.clear();
                for (const auto& [score, expert] : wanted) {
                    std::uint64_t bytes = 0;
                    for (int k = 0; k < 3; ++k) { bytes += aligned(target.spec.experts[k][expert].bytes); }
                    if (ssd_used + bytes > ssd_half_bytes) {
                        ++stats.prefetch_ssd_skipped;
                        continue;
                    }
                    const std::int64_t s = take(expert);
                    if (s < 0) { break; }
                    const Slot& slot   = pool.slots[std::size_t(s)];
                    const auto& offset = pool.classes[slot.cls].offset;
                    for (int k = 0; k < 3; ++k) {
                        const ExpertLocation& location = target.spec.experts[k][expert];
                        std::byte* buffer              = base + ssd_used;
                        std::uint64_t at               = 0;
                        for (const auto& run : location.runs) {
                            if (run.bytes == 0) { continue; }
                            const auto& copies =
                                mirror_files.empty() || expert_mirror_copy(run.offset) == 0
                                    ? files
                                    : mirror_files;
                            ssd_job.reads.push_back({copies.at(run.file).get(), run.offset, buffer + at,
                                                     static_cast<std::size_t>(run.bytes)});
                            at += run.bytes;
                        }
                        ssd_job.copies.push_back({slot.base + offset[k], buffer,
                                                  static_cast<std::size_t>(location.bytes)});
                        ssd_used += aligned(location.bytes);
                        stats.read_bytes += location.bytes;
                    }
                    promotion.items.push_back({expert, static_cast<std::uint32_t>(s), kNoEntry});
                    promotion.ssd = true;
                    ++stats.prefetched;
                    ++stats.prefetched_ssd;
                }
                ssd_job.half = half;
            }
        }
        reserving_scope.reset();
        if (prefetch_batch && !promotion.writes.empty()) {
            batch_copies.insert(batch_copies.end(), promotion.writes.begin(), promotion.writes.end());
            promotion.writes.clear();
            promotion.seq = 0;
        }
        // Making room in the RAM tier may have queued relocations in the batch, which prepare()
        // has already sent: they go now, ahead of the compute mark the copies wait for.
        if (!batch_copies.empty() || !batch_reads.empty() || !direct_batch.empty()) {
            flush(layer.spec.stream);
        }
        // A conversion may have moved this layer's experts after prepare() sent its tables, and
        // its kernels are not queued yet: they must read the new places.
        if (layer.dirty) { upload_tables(layers[index], layer.spec.stream); }
        if (!promotion.items.empty() || !promotion.writes.empty()) {
            if (verify) {
                CUDA_CHECK(cudaDeviceSynchronize());
                for (const auto& item : promotion.items) {
                    if (item.entry == kNoEntry) { continue; }
                    for (int k = 0; k < 3; ++k) {
                        verify_expert("prefetch source", next, item.expert, k,
                                      tier.slots[item.entry].base + target.ram_offset[k], false);
                    }
                }
            }
            start_promotion(next, layer.spec.stream);
            if (!ssd_job.reads.empty()) {
                ssd_job.layer  = next;
                ssd_job.active = true;
                ssd_job.left.store(ssd_job.reads.size(), std::memory_order_relaxed);
                ssd_reads->start(ssd_job.reads.size(), [this](std::size_t i) {
                    const Read& read = ssd_job.reads[i];
                    read.file->read(read.offset, read.destination, read.bytes);
                    ssd_job.left.fetch_sub(1, std::memory_order_release);
                });
            }
            if (prefetch_sync) {
                ssd_finish(true);
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            verify_kept_entries();
            if (verify) {
                ssd_finish(true);
                const auto& items = promotion.items;
                for (const auto& item : items) {
                    const Slot& slot   = pool.slots[item.slot];
                    const auto& offset = pool.classes[slot.cls].offset;
                    for (int k = 0; k < 3; ++k) {
                        verify_expert("prefetch copied", next, item.expert, k, slot.base + offset[k], true);
                    }
                }
            }
        }
        ram_check("prefetch");
    }

    // Debugging: `got` (on the host, or with `device` on the device) against the artifact's bytes
    // of projection `k` of `expert` of layer `index`.
    void verify_expert(const char* where, std::size_t index, std::int32_t expert, int k,
                       const void* got, bool device) {
        if (!verify || verify_failures > 20) { return; }
        const ExpertLocation& location = layers[index].spec.experts[k][std::size_t(expert)];
        std::vector<std::byte> want(location.bytes), have(location.bytes);
        std::uint64_t at = 0;
        for (const auto& run : location.runs) {
            if (run.bytes == 0) { continue; }
            files.at(run.file)->read(run.offset, want.data() + at, run.bytes);
            at += run.bytes;
        }
        if (device) {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(have.data(), got, location.bytes, cudaMemcpyDeviceToHost));
        } else {
            std::memcpy(have.data(), got, location.bytes);
        }
        if (std::memcmp(want.data(), have.data(), location.bytes) != 0) {
            ++verify_failures;
            std::size_t first = 0;
            while (first < location.bytes && want[first] == have[first]) { ++first; }
            std::fprintf(stderr, "[expert-verify] %s: layer %zu expert %d proj %d differs at byte %zu of %llu (call %llu)\n",
                         where, index, expert, k, first, static_cast<unsigned long long>(location.bytes),
                         static_cast<unsigned long long>(call));
        }
    }

    // Sends `layer`'s tables to the device on `stream`. A copy still queued from the same staging
    // may then read the new tables, which is as good: the kernels queued after see them either way.
    void upload_tables(Layer& layer, cudaStream_t stream) {
        layer.dirty  = false;
        auto* tables = static_cast<std::byte*>(layer.table_staging->data());
        for (int k = 0; k < 3; ++k) {
            const std::size_t bytes = layer.mirror[k].size() * sizeof(void*);
            std::memcpy(tables + k * bytes, layer.mirror[k].data(), bytes);
            CUDA_CHECK(cudaMemcpyAsync(layer.spec.tables[k], tables + k * bytes, bytes,
                                       cudaMemcpyHostToDevice, stream));
        }
    }

    void start_due_promotion() {
        if (!promotion_due) { return; }
        const auto [index, stream] = *promotion_due;
        promotion_due.reset();
        start_promotion(index, stream);
    }

    // Loads the experts a routing profile ranks highest, coldest first, so the hottest end in the
    // device slots and those evicted to make room for them end in the RAM tier.
    void preload(const std::vector<std::vector<std::uint64_t>>& counts) {
        struct Item {
            std::uint64_t count;
            std::uint32_t layer, expert;
        };
        std::vector<Item> items;
        for (std::size_t l = 0; l < layers.size() && l < counts.size(); ++l) {
            Layer& layer = layers[l];
            if (counts[l].size() != layer.slot_of.size()) { continue; }
            for (std::size_t e = 0; e < counts[l].size(); ++e) {
                layer.totals[e] += counts[l][e] / 2;
                if (counts[l][e] > 0) {
                    items.push_back({counts[l][e], std::uint32_t(l), std::uint32_t(e)});
                }
            }
        }
        std::sort(items.begin(), items.end(),
                  [](const Item& a, const Item& b) { return a.count > b.count; });
        std::uint64_t budget = tier.bytes;
        for (const Pool& pool : pools) { budget += pool.storage.bytes + pool.grown.bytes; }
        std::size_t take = 0;
        for (std::uint64_t used = 0; take < items.size(); ++take) {
            const auto& spec = layers[items[take].layer].spec;
            std::uint64_t bytes = 0;
            for (int k = 0; k < 3; ++k) { bytes += spec.experts[k][items[take].expert].bytes; }
            if (used + bytes > budget) { break; }
            used += bytes;
        }
        items.resize(take);
        std::reverse(items.begin(), items.end());
        constexpr std::size_t kChunk = 512;
        std::vector<std::vector<std::int32_t>> by_layer(layers.size());
        for (std::size_t start = 0; start < items.size(); start += kChunk) {
            for (auto& ids : by_layer) { ids.clear(); }
            for (std::size_t i = start; i < std::min(items.size(), start + kChunk); ++i) {
                by_layer[items[i].layer].push_back(std::int32_t(items[i].expert));
            }
            for (std::size_t l = 0; l < layers.size(); ++l) {
                if (by_layer[l].empty()) { continue; }
                preloading = true;
                prepare(l, by_layer[l], false, false);
                preloading = false;
                // The next call reuses the layer's pinned table staging.
                RankBinding bind(device, layers[l].spec.rank);
                CUDA_CHECK(cudaStreamSynchronize(layers[l].spec.stream));
            }
        }
        stats.preloaded = items.size();
        // The profile's ranking becomes the counts: each layer's counts shared out as steady
        // decoding would, where an expert used by every pass settles at 1 / (1 - decay per pass).
        const double steady = 1.0 / (1.0 - std::exp(log_decay * double(std::max<std::size_t>(layers.size(), 1))));
        for (std::size_t l = 0; l < layers.size() && l < counts.size(); ++l) {
            Layer& layer = layers[l];
            if (counts[l].size() != layer.slot_of.size()) { continue; }
            double sum = 0.0;
            for (const std::uint64_t c : counts[l]) { sum += double(c); }
            if (!(sum > 0.0)) { continue; }
            const double per_pass = double(std::max(layer.spec.top, 1)); // experts a pass routes to
            const double now      = double(call) * log_decay;
            for (std::size_t e = 0; e < counts[l].size(); ++e) {
                const double count = steady * per_pass * double(counts[l][e]) / sum;
                layer.score[e] = count > 0.0 ? std::log(count) - now : -std::numeric_limits<double>::infinity();
            }
        }
        // The RAM tier's order is keyed by the scores the entries had: rekey it.
        for (std::uint8_t c = 0; c < 2; ++c) { tier.cold[c].clear(); }
        for (std::uint32_t i = 0; i < tier.slots.size(); ++i) {
            RamSlot& entry = tier.slots[i];
            if (!entry.alive || entry.layer < 0 || entry.pinned) { continue; }
            entry.score = layers[std::size_t(entry.layer)].score[std::size_t(entry.expert)];
            tier.cold[entry.cls].insert({entry.score, i});
        }
    }

    [[nodiscard]] std::vector<std::vector<std::uint64_t>> totals() const {
        std::vector<std::vector<std::uint64_t>> out;
        for (const Layer& layer : layers) { out.push_back(layer.totals); }
        return out;
    }

    void prepare(std::size_t index, std::span<const std::int32_t> ids, bool release_others,
                 bool cpu) {
        // A call that left no CPU products (compute_cpu not called) still starts its copies.
        start_due_promotion();
        ssd_finish(false);
        if (lent_active) {
            lent_settle();
            lent_ssd_step();
            if (!lent_wanted.empty()) {
                const auto wanted = std::exchange(lent_wanted, {});
                lent_fill(wanted, true);
            }
        }
        Layer& layer = layers.at(index);
        Pool& pool   = pools.at(layer.pool);
        batch_stream = layer.spec.stream;
        ++call;
        if (!cpu_jobs.empty()) { throw std::logic_error("expert stream: compute_cpu was not called"); }
        commit_promotion(index);
        cpu_pair_count = 0;
        if (!dump_path.empty()) { dump(); }
        std::vector<std::int32_t> needed;
        needed.reserve(ids.size());
        const auto experts = static_cast<std::int32_t>(layer.slot_of.size());
        for (const std::int32_t id : ids) {
            if (id >= 0 && id < experts) { needed.push_back(id); }
        }
        std::sort(needed.begin(), needed.end());
        // A wide (prompt) call counts each expert by the tokens that route to it, weighted, not
        // once: otherwise a long prompt raises nearly every expert alike and flattens the counts.
        // The MTP block's calls are draft steps, outside begin_pass's passes.
        const std::size_t top = std::size_t(std::max(layer.spec.top, 1));
        const bool wide = pass_prompt && !layer.spec.own_pool && layer.spec.top > 0 &&
                          prompt_weight >= 0.0;
        if (wide && !preloading) { count_prompt(index, ids, top); }
        needed.erase(std::unique(needed.begin(), needed.end()), needed.end());
        if (const std::size_t most = capacity(pool, layer.cls); needed.size() > most) {
            throw std::runtime_error("expert stream: one layer routes to " +
                                     std::to_string(needed.size()) +
                                     " experts but its device slots hold " + std::to_string(most));
        }
        std::vector<std::int32_t> missing;
        for (const std::int32_t expert : needed) {
            ++stats.routes;
            ++layer_routes[index];
            ++layer.totals[std::size_t(expert)];
            const std::int32_t slot = layer.slot_of[expert];
            if (slot >= 0) {
                ++stats.hits;
                ++layer_hits[index];
                Slot& resident     = pool.slots[std::size_t(slot)];
                resident.call       = call;
                resident.referenced = true;
                resident.released   = false;
                if (!wide && !preloading) { count_use(resident); }
            } else if (layer.lent_of[std::size_t(expert)] >= 0) {
                ++stats.hits;
                ++layer_hits[index];
                lent_use(index, expert, layer.spec.stream, !wide && !preloading);
            } else {
                missing.push_back(expert);
            }
        }
        if (lent_active && !wide && lent_eligible(index)) {
            for (const std::int32_t expert : missing) {
                if (layer.ram_of[std::size_t(expert)] >= 0) {
                    lent_wanted.push_back({static_cast<std::int32_t>(index), expert});
                }
            }
        }
        if (cpu && cpu_share > 0.0 && layer.spec.cpu[0].rows > 0 && !missing.empty() &&
            ids.size() <= std::size_t(cpu_pair_capacity)) {
            leave_to_cpu(index, ids, missing);
        }
        if (release_others) {
            for (const std::int32_t s : layer.slot_of) {
                if (s < 0) { continue; }
                Slot& slot = pool.slots[s];
                if (slot.call == call || slot.released) { continue; }
                slot.released   = true;
                slot.referenced = false;
                pool.classes[slot.cls].released.push_back(static_cast<std::uint32_t>(s));
            }
        }
        if (missing.empty() && !layer.dirty && (!promote || cpu_jobs.empty())) { return; }
        RankBinding bind(device, layer.spec.rank);
        const cudaStream_t stream = layer.spec.stream;
        const auto start          = std::chrono::steady_clock::now();
        try {
            for (const std::int32_t expert : missing) {
                // An expert held in the RAM tier leaves the coldest-first order while room is
                // made for this miss, so that making room never drops the expert being loaded.
                if (const std::int32_t held = layer.ram_of[std::size_t(expert)]; held >= 0) {
                    const RamSlot& entry = tier.slots[std::size_t(held)];
                    tier.cold[entry.cls].erase({entry.score, static_cast<std::uint32_t>(held)});
                    ram_protected = held;
                }
                const std::size_t s = acquire(pool, layer.cls);
                Slot& slot          = pool.slots[s];
                if (slot.expert >= 0) {
                    ram_keep(slot.layer, slot.expert);
                    layers[std::size_t(slot.layer)].slot_of[std::size_t(slot.expert)] = -1;
                    ++evictions;
                }
                auto* base          = slot.base;
                const auto& offset  = pool.classes[slot.cls].offset;
                // Read after making room, which may have moved the entry.
                const std::int32_t kept = layer.ram_of[std::size_t(expert)];
                for (int k = 0; k < 3; ++k) {
                    const ExpertLocation& location = layer.spec.experts[k][expert];
                    std::byte* target              = base + offset[k];
                    if (kept >= 0) {
                        // Kept in the RAM tier since it left a slot: it crosses the bus from there.
                        if (k == 0) { ram_ready(static_cast<std::uint32_t>(kept), stream); }
                        batch_copies.push_back(
                            {target, tier.slots[std::size_t(kept)].base + layer.ram_offset[k],
                             static_cast<std::size_t>(location.bytes)});
                    } else if (location.pinned != nullptr) {
                        // A host expert in the pinned block crosses the bus from there.
                        batch_copies.push_back(
                            {target, location.pinned, static_cast<std::size_t>(location.bytes)});
                    } else if (!windows.empty()) {
                        // Each run's cover in the rank's window, and its copy out of it.
                        const DirectExpertWindow& window = *windows.at(layer.spec.rank);
                        std::uint64_t at                 = 0;
                        for (const auto& run : location.runs) {
                            if (run.bytes == 0) { continue; }
                            const std::uint64_t window_at = stage_direct(
                                direct_cover(run.offset, run.bytes), layer.spec.rank, stream);
                            const bool mirrored =
                                !mirror_files.empty() && expert_mirror_copy(run.offset) == 1;
                            direct_batch.push_back({run.file + (mirrored ? files.size() : 0),
                                                    run.offset, run.bytes, window_at});
                            batch_copies.push_back({target + at,
                                                    window.data() + window_at + direct_lead(run.offset),
                                                    static_cast<std::size_t>(run.bytes)});
                            at += run.bytes;
                        }
                    } else {
                        std::byte* buffer = stage(location.bytes, layer.spec.rank, stream);
                        std::uint64_t at  = 0;
                        for (const auto& run : location.runs) {
                            if (run.bytes == 0) { continue; }
                            const auto& copies =
                                mirror_files.empty() || expert_mirror_copy(run.offset) == 0
                                    ? files
                                    : mirror_files;
                            batch_reads.push_back({copies.at(run.file).get(), run.offset, buffer + at,
                                                   static_cast<std::size_t>(run.bytes)});
                            at += run.bytes;
                        }
                        batch_copies.push_back(
                            {target, buffer, static_cast<std::size_t>(location.bytes)});
                    }
                    if (k == 2) { zero_tail(slot, target, location.bytes); }
                    layer.mirror[k][expert] = target;
                    if (kept < 0) { stats.read_bytes += location.bytes; }
                }
                if (kept >= 0) {
                    // Exclusive: back in a slot, it gives its entry up. A later copy into the
                    // entry is queued after this one reads it.
                    ram_protected = -1;
                    ram_hole(static_cast<std::uint32_t>(kept));
                    ram_check("hit");
                    ++stats.ram_hits;
                }
                slot.layer            = static_cast<std::int32_t>(index);
                slot.expert           = expert;
                slot.call             = call;
                slot.referenced       = true;
                slot.released         = false;
                if (!wide && !preloading) { count_use(slot); }
                layer.slot_of[expert] = static_cast<std::int32_t>(s);
            }
            if (promote) { reserve_promotions(index, pool); }
        } catch (...) {
            // Slots taken for experts whose copies never ran: forget every resident.
            forget_residents();
            throw;
        }
        flush(stream);
        verify_kept_entries();
        // The copies start once the CPU has read these experts, which then come from the L3 cache
        // instead of competing with the CPU for RAM bandwidth.
        if (!promotions[index].items.empty()) { promotion_due = {index, stream}; }
        upload_tables(layer, stream);
        if (verify) {
            // Decode calls: every routed expert; prompt calls: only this call's misses.
            for (const std::int32_t expert : needed.size() <= 64 ? needed : missing) {
                if (layer.slot_of[std::size_t(expert)] < 0) { continue; } // left to the CPU
                for (int k = 0; k < 3; ++k) {
                    verify_expert(missing.empty() ? "hit" : "prepare", index, expert, k,
                                  layer.mirror[k][std::size_t(expert)], true);
                }
            }
        }
        stats.read_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

ExpertStream::ExpertStream(DeviceContext& device, const std::vector<std::filesystem::path>& files,
                           std::vector<ExpertStreamLayer> layers,
                           std::span<const std::uint64_t> bytes_by_rank, bool grows,
                           const ExpertDiskReads& disk)
    : impl_(std::make_unique<Impl>(device, files, std::move(layers), bytes_by_rank, grows, disk)) {}

ExpertStream::~ExpertStream() = default;

void ExpertStream::begin_pass(bool prompt, std::span<const PassSpan> spans) {
    impl_->begin_pass(prompt, spans);
}

void ExpertStream::prepare(std::size_t layer, std::span<const std::int32_t> ids,
                           bool release_others, bool cpu) {
    impl_->prepare(layer, ids, release_others, cpu);
    impl_->prefetch_next(layer, ids, cpu);
}

void ExpertStream::set_lendable(std::size_t rank,
                                std::span<const std::pair<void*, std::uint64_t>> regions,
                                std::function<void(bool)> lent) {
    impl_->set_lendable(rank, regions, std::move(lent));
}

void ExpertStream::reclaim_workspace() { impl_->lent_reclaim(); }

void ExpertStream::stop_lending() { impl_->stop_lending(); }

bool ExpertStream::cpu_enabled() const noexcept { return impl_->cpu_share > 0.0; }

std::int32_t ExpertStream::cpu_pairs() const noexcept { return impl_->cpu_pair_count; }

const std::int32_t* ExpertStream::cpu_ids() const noexcept {
    return impl_->cpu_routes ? static_cast<const std::int32_t*>(impl_->cpu_routes->data()) : nullptr;
}

void ExpertStream::compute_cpu(const std::uint16_t* m, std::int32_t tokens) {
    impl_->compute_cpu(m, tokens);
}

const float* ExpertStream::products() const noexcept {
    return impl_->cpu_products ? static_cast<const float*>(impl_->cpu_products->data()) : nullptr;
}

const std::int32_t* ExpertStream::product_pairs() const noexcept {
    return impl_->cpu_product_pairs ? static_cast<const std::int32_t*>(impl_->cpu_product_pairs->data())
                                    : nullptr;
}

const std::int32_t* ExpertStream::product_count() const noexcept {
    return impl_->cpu_count ? static_cast<const std::int32_t*>(impl_->cpu_count->data()) : nullptr;
}

ExpertStreamStats ExpertStream::stats() const noexcept { return impl_->stats; }

ExpertStream::Ranges ExpertStream::storage(std::size_t layer) const {
    const auto& pool  = impl_->pools.at(impl_->layers.at(layer).pool);
    const auto range = [](const DeviceBuffer& block) {
        const auto begin = reinterpret_cast<std::uintptr_t>(block.p);
        return std::pair<std::uintptr_t, std::uintptr_t>{begin, begin + block.bytes};
    };
    return {range(pool.storage), range(pool.grown)};
}

std::vector<std::uint64_t> ExpertStream::grow(std::span<const std::uint64_t> bytes_by_rank) {
    return impl_->grow(bytes_by_rank);
}

void ExpertStream::preload(const std::vector<std::vector<std::uint64_t>>& counts) {
    impl_->preload(counts);
}

std::vector<std::vector<std::uint64_t>> ExpertStream::totals() const { return impl_->totals(); }

std::uint64_t ExpertStream::pool_bytes(std::size_t rank) const {
    std::uint64_t bytes = 0;
    for (const auto& pool : impl_->pools) {
        if (pool.rank == rank) { bytes += pool.storage.bytes + pool.grown.bytes; }
    }
    return bytes;
}

} // namespace ninfer::models::qwen4_exp
