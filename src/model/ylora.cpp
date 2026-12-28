#include "model/ylora.hpp"

#include "model/compute_pool.hpp"
#include "model/quant_avx2.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace yaver {
namespace {

std::string to_lower(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string bounded_cstr(const char* buf, size_t max_len) {
    size_t len = 0;
    while (len < max_len && buf[len] != '\0') ++len;
    return std::string(buf, len);
}

bool parse_lora_tensor_name(std::string_view name, uint32_t& layer, LoraProjId& proj, bool& is_b) {
    // Format: L{i}.{proj}.A or L{i}.{proj}.B
    if (name.size() < 6 || name[0] != 'L') return false;
    size_t dot1 = name.find('.');
    if (dot1 == std::string_view::npos || dot1 <= 1) return false;
    uint32_t l = 0;
    for (size_t i = 1; i < dot1; ++i) {
        const char c = name[i];
        if (c < '0' || c > '9') return false;
        l = l * 10u + static_cast<uint32_t>(c - '0');
        if (l > 4096u) return false;
    }
    size_t dot2 = name.find('.', dot1 + 1);
    if (dot2 == std::string_view::npos || dot2 + 2 != name.size()) return false;
    const char ab = name[dot2 + 1];
    if (ab == 'A') is_b = false;
    else if (ab == 'B') is_b = true;
    else return false;

    const std::string_view p = name.substr(dot1 + 1, dot2 - (dot1 + 1));
    if (p == "q_proj") proj = LoraProjId::Q;
    else if (p == "k_proj") proj = LoraProjId::K;
    else if (p == "v_proj") proj = LoraProjId::V;
    else if (p == "o_proj") proj = LoraProjId::O;
    else if (p == "gate_proj") proj = LoraProjId::GATE;
    else if (p == "up_proj") proj = LoraProjId::UP;
    else if (p == "down_proj") proj = LoraProjId::DOWN;
    else return false;

    layer = l;
    return true;
}

float clamp_weight(float w) noexcept {
    if (!std::isfinite(w)) return 0.0f;
    return std::clamp(w, -4.0f, 4.0f);
}

} // namespace

YloraAdapter::~YloraAdapter() {
    unload();
}

YloraAdapter::YloraAdapter(YloraAdapter&& other) noexcept
    : path_(std::move(other.path_)),
      name_(std::move(other.name_)),
      description_(std::move(other.description_)),
      mmap_ptr_(other.mmap_ptr_),
      mmap_size_(other.mmap_size_),
      rank_(other.rank_),
      alpha_(other.alpha_),
      num_layers_(other.num_layers_),
      tensor_count_(other.tensor_count_),
      table_(std::move(other.table_)) {
    other.mmap_ptr_ = nullptr;
    other.mmap_size_ = 0;
    other.rank_ = 0;
    other.alpha_ = 0.0f;
    other.num_layers_ = 0;
    other.tensor_count_ = 0;
}

YloraAdapter& YloraAdapter::operator=(YloraAdapter&& other) noexcept {
    if (this != &other) {
        unload();
        path_ = std::move(other.path_);
        name_ = std::move(other.name_);
        description_ = std::move(other.description_);
        mmap_ptr_ = other.mmap_ptr_;
        mmap_size_ = other.mmap_size_;
        rank_ = other.rank_;
        alpha_ = other.alpha_;
        num_layers_ = other.num_layers_;
        tensor_count_ = other.tensor_count_;
        table_ = std::move(other.table_);
        other.mmap_ptr_ = nullptr;
        other.mmap_size_ = 0;
        other.rank_ = 0;
        other.alpha_ = 0.0f;
        other.num_layers_ = 0;
        other.tensor_count_ = 0;
    }
    return *this;
}

void YloraAdapter::unload() noexcept {
    if (mmap_ptr_) {
        ::munmap(mmap_ptr_, mmap_size_);
        mmap_ptr_ = nullptr;
        mmap_size_ = 0;
    }
    path_.clear();
    name_.clear();
    description_.clear();
    rank_ = 0;
    alpha_ = 0.0f;
    num_layers_ = 0;
    tensor_count_ = 0;
    table_.clear();
}

bool YloraAdapter::load(const std::string& path, std::string* err) {
    unload();
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        if (err) *err = "Cannot open .ylora file: " + path;
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(YloraHeader))) {
        ::close(fd);
        if (err) *err = "Invalid or truncated .ylora file: " + path;
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) {
        if (err) *err = "mmap failed for .ylora file: " + path;
        return false;
    }

    auto* bytes = static_cast<uint8_t*>(map);
    YloraHeader hdr{};
    std::memcpy(&hdr, bytes, sizeof(hdr));
    if (std::memcmp(hdr.magic, YVR_LORA_MAGIC, sizeof(YVR_LORA_MAGIC)) != 0 ||
        hdr.version != YVR_VERSION) {
        ::munmap(map, file_size);
        if (err) *err = "Invalid .ylora magic/version: " + path;
        return false;
    }
    if (hdr.rank == 0 || hdr.rank > 1024 || hdr.num_layers == 0 || hdr.num_layers > 256 ||
        !std::isfinite(hdr.alpha)) {
        ::munmap(map, file_size);
        if (err) *err = "Invalid .ylora rank/layers/alpha: " + path;
        return false;
    }

    uint64_t idx_bytes = 0;
    if (!yvr_checked_mul_u64(hdr.tensor_count, sizeof(YvrTensorEntry), idx_bytes) ||
        !yvr_range_in_bounds(hdr.tensor_index_offset, idx_bytes, file_size) ||
        hdr.tensor_data_offset > file_size) {
        ::munmap(map, file_size);
        if (err) *err = "Corrupt .ylora tensor index bounds: " + path;
        return false;
    }

    const size_t table_size = static_cast<size_t>(hdr.num_layers) * static_cast<size_t>(LoraProjId::COUNT);
    std::vector<LoraProjPair> table(table_size);

    for (uint32_t i = 0; i < hdr.tensor_count; ++i) {
        YvrTensorEntry entry{};
        std::memcpy(&entry, bytes + hdr.tensor_index_offset + static_cast<size_t>(i) * sizeof(YvrTensorEntry),
                    sizeof(entry));
        if (entry.ndim != 2 || entry.shape[0] == 0 || entry.shape[1] == 0) {
            continue;
        }
        if (!yvr_range_in_bounds(entry.offset, entry.nbytes, file_size)) {
            ::munmap(map, file_size);
            if (err) *err = "Out-of-bounds .ylora tensor payload: " + path;
            return false;
        }

        const std::string tname = bounded_cstr(entry.name, sizeof(entry.name));
        uint32_t layer = 0;
        LoraProjId proj = LoraProjId::Q;
        bool is_b = false;
        if (!parse_lora_tensor_name(tname, layer, proj, is_b) || layer >= hdr.num_layers) {
            continue;
        }

        const uint32_t rows = entry.shape[0];
        const uint32_t cols = entry.shape[1];
        uint32_t padded_cols = cols;
        uint64_t expected_bytes = 0;

        if (entry.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
            // Support both exact multiples of 32 and padded partial last blocks (e.g. rank=16).
            const uint32_t nb = (cols + 31u) / 32u;
            padded_cols = nb * 32u;
            uint64_t total_blocks = 0;
            if (!yvr_checked_mul_u64(rows, nb, total_blocks) ||
                !yvr_checked_mul_u64(total_blocks, sizeof(BlockQ8_0), expected_bytes) ||
                entry.nbytes < expected_bytes) {
                ::munmap(map, file_size);
                if (err) *err = "Mismatched Q8_0 payload size in .ylora tensor: " + tname;
                return false;
            }
        } else if (entry.dtype == static_cast<uint32_t>(YvrDType::F32)) {
            uint64_t elems = 0;
            if (!yvr_checked_mul_u64(rows, cols, elems) ||
                !yvr_checked_mul_u64(elems, 4u, expected_bytes) ||
                entry.nbytes < expected_bytes) {
                ::munmap(map, file_size);
                if (err) *err = "Mismatched F32 payload size in .ylora tensor: " + tname;
                return false;
            }
        } else {
            ::munmap(map, file_size);
            if (err) *err = "Unsupported .ylora tensor dtype in: " + tname;
            return false;
        }

        LoraProjPair& pair = table[static_cast<size_t>(layer) * static_cast<size_t>(LoraProjId::COUNT) +
                                   static_cast<size_t>(proj)];
        LoraMatrixRef& mat = is_b ? pair.B : pair.A;
        mat.data = bytes + entry.offset;
        mat.dtype = entry.dtype;
        mat.rows = rows;
        mat.cols = cols;
        mat.padded_cols = padded_cols;
    }

    mmap_ptr_ = bytes;
    mmap_size_ = file_size;
    path_ = path;
    name_ = bounded_cstr(hdr.name, sizeof(hdr.name));
    if (name_.empty()) {
        name_ = std::filesystem::path(path).stem().string();
    }
    description_ = bounded_cstr(hdr.description, sizeof(hdr.description));
    rank_ = hdr.rank;
    alpha_ = hdr.alpha;
    num_layers_ = hdr.num_layers;
    tensor_count_ = hdr.tensor_count;
    table_ = std::move(table);
    return true;
}

const LoraProjPair* YloraAdapter::get(uint32_t layer, LoraProjId proj) const noexcept {
    if (!mmap_ptr_ || layer >= num_layers_) return nullptr;
    const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(LoraProjId::COUNT) +
                       static_cast<size_t>(proj);
    const LoraProjPair& pair = table_[idx];
    return pair.present() ? &pair : nullptr;
}

int DynamicLoraBank::classify_router_slot(std::string_view name) noexcept {
    const std::string low = to_lower(name);
    if (low.find("tool") != std::string::npos || low.find("agent") != std::string::npos ||
        low.find("json") != std::string::npos) {
        return 0;
    }
    if (low.find("code") != std::string::npos || low.find("cpp") != std::string::npos ||
        low.find("prog") != std::string::npos) {
        return 1;
    }
    if (low.find("multi") != std::string::npos || low.find("tr") != std::string::npos ||
        low.find("turk") != std::string::npos || low.find("lang") != std::string::npos) {
        return 2;
    }
    if (low.find("verif") != std::string::npos || low.find("reason") != std::string::npos ||
        low.find("math") != std::string::npos || low.find("logic") != std::string::npos) {
        return 3;
    }
    return -1;
}

bool DynamicLoraBank::load_adapter(const std::string& path, std::string* err) {
    auto adapter = std::make_unique<YloraAdapter>();
    if (!adapter->load(path, err)) return false;

    std::lock_guard<std::mutex> lock(mu_);
    const std::string ad_name = adapter->name();
    const int slot_id = classify_router_slot(ad_name);
    for (auto& existing : slots_) {
        if (existing.adapter && existing.adapter->name() == ad_name) {
            existing.adapter = std::move(adapter);
            existing.router_slot = slot_id;
            return true;
        }
    }
    Slot s;
    s.adapter = std::move(adapter);
    s.auto_weight = 0.0f;
    s.override_weight = 0.0f;
    s.overridden = false;
    s.router_slot = slot_id;
    slots_.push_back(std::move(s));
    return true;
}

size_t DynamicLoraBank::load_directory(const std::string& dir_path, std::vector<std::string>* errors) {
    std::error_code ec;
    if (!std::filesystem::exists(dir_path, ec) || !std::filesystem::is_directory(dir_path, ec)) {
        return 0;
    }
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(dir_path, ec)) {
        if (entry.is_regular_file(ec) && entry.path().extension() == ".ylora") {
            paths.push_back(entry.path().string());
        }
    }
    std::sort(paths.begin(), paths.end());
    size_t loaded = 0;
    for (const auto& p : paths) {
        std::string err;
        if (load_adapter(p, &err)) {
            ++loaded;
        } else if (errors) {
            errors->push_back(std::move(err));
        }
    }
    return loaded;
}

bool DynamicLoraBank::unload_adapter(std::string_view name) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = slots_.begin(); it != slots_.end(); ++it) {
        if (it->adapter && it->adapter->name() == name) {
            slots_.erase(it);
            return true;
        }
    }
    return false;
}

void DynamicLoraBank::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    slots_.clear();
}

bool DynamicLoraBank::set_override(std::string_view name, float weight) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& s : slots_) {
        if (s.adapter && s.adapter->name() == name) {
            s.override_weight = clamp_weight(weight);
            s.overridden = true;
            return true;
        }
    }
    return false;
}

bool DynamicLoraBank::clear_override(std::string_view name) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& s : slots_) {
        if (s.adapter && s.adapter->name() == name) {
            s.overridden = false;
            return true;
        }
    }
    return false;
}

void DynamicLoraBank::clear_all_overrides() {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& s : slots_) s.overridden = false;
}

bool DynamicLoraBank::set_weight(std::string_view name, float weight) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& s : slots_) {
        if (s.adapter && s.adapter->name() == name) {
            s.auto_weight = clamp_weight(weight);
            return true;
        }
    }
    return false;
}

void DynamicLoraBank::set_auto_weights(const std::array<float, 4>& router_weights) {
    std::lock_guard<std::mutex> lock(mu_);
    for (auto& s : slots_) {
        if (s.router_slot >= 0 && s.router_slot < 4) {
            s.auto_weight = clamp_weight(router_weights[static_cast<size_t>(s.router_slot)]);
        }
    }
}

std::vector<LoraStatus> DynamicLoraBank::snapshot() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<LoraStatus> out;
    out.reserve(slots_.size());
    for (const auto& s : slots_) {
        if (!s.adapter) continue;
        LoraStatus st;
        st.name = s.adapter->name();
        st.description = s.adapter->description();
        st.path = s.adapter->path();
        st.rank = s.adapter->rank();
        st.alpha = s.adapter->alpha();
        st.scale = s.adapter->scale();
        st.auto_weight = s.auto_weight;
        st.weight = s.effective_weight();
        st.overridden = s.overridden;
        out.push_back(std::move(st));
    }
    return out;
}

size_t DynamicLoraBank::adapter_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return slots_.size();
}

float DynamicLoraBank::get_weight(std::string_view name) const {
    std::lock_guard<std::mutex> lock(mu_);
    for (const auto& s : slots_) {
        if (s.adapter && s.adapter->name() == name) {
            return s.effective_weight();
        }
    }
    return 0.0f;
}

std::array<float, 4> DynamicLoraBank::get_router_slot_weights() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::array<float, 4> w{};
    for (const auto& s : slots_) {
        if (s.router_slot >= 0 && s.router_slot < 4) {
            w[static_cast<size_t>(s.router_slot)] = s.effective_weight();
        }
    }
    return w;
}

ActiveLoraView DynamicLoraBank::prepare_active_view(float min_weight) const {
    ActiveLoraView view;
    std::lock_guard<std::mutex> lock(mu_);
    view.reserve(slots_.size());

    const Slot* best_fallback = nullptr;
    float best_abs_w = 0.0f;

    for (const auto& s : slots_) {
        if (!s.adapter) continue;
        const float w = s.effective_weight();
        const float aw = std::fabs(w);
        if (aw < 1e-6f) continue;

        const float eff_scale = w * s.adapter->scale();
        if (std::fabs(eff_scale) < 1e-8f) continue;

        // Always keep explicit user overrides; apply sparse threshold to auto-routed adapters.
        if (s.overridden || aw >= min_weight) {
            view.push_back(ActiveLoraItem{s.adapter.get(), eff_scale});
        } else if (aw > best_abs_w) {
            best_abs_w = aw;
            best_fallback = &s;
        }
    }

    // If auto weights were all nonzero but below threshold, retain the top-1 adapter.
    if (view.empty() && best_fallback && best_fallback->adapter) {
        const float eff = best_fallback->effective_weight() * best_fallback->adapter->scale();
        if (std::fabs(eff) >= 1e-8f) {
            view.push_back(ActiveLoraItem{best_fallback->adapter.get(), eff});
        }
    }
    return view;
}

void DynamicLoraBank::apply_delta_view(const ActiveLoraView& view, uint32_t layer, LoraProjId proj,
                                       const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                                       float* y, int out_dim,
                                       float* scratch_mid, int scratch_cap,
                                       BlockQ8_0* scratch_mid_q8, int scratch_q8_cap,
                                       int num_threads) const {
    if (view.empty() || !y || in_dim <= 0 || out_dim <= 0 || !scratch_mid || !scratch_mid_q8) return;
    const int threads = yvr_clamp_threads(num_threads);

    for (const auto& item : view) {
        if (!item.adapter) continue;
        const LoraProjPair* pair = item.adapter->get(layer, proj);
        if (!pair) continue;

        const auto& A = pair->A;
        const auto& B = pair->B;
        const uint32_t rank = A.rows;
        if (rank == 0 || B.cols != rank || A.cols != static_cast<uint32_t>(in_dim) ||
            B.rows != static_cast<uint32_t>(out_dim)) {
            continue;
        }
        const int padded_rank = static_cast<int>(B.padded_cols);
        if (padded_rank > scratch_cap || (padded_rank / 32) > scratch_q8_cap) continue;

        const float eff_scale = item.eff_scale;

        // Step 1: mid = A * x  (rank is small, e.g. 16)
        if (A.dtype == static_cast<uint32_t>(YvrDType::Q8_0) && x_q8) {
            const auto* a_blocks = static_cast<const BlockQ8_0*>(A.data);
            const int nb_in = static_cast<int>(A.padded_cols / 32u);
            const int a_dot_cols = static_cast<int>(A.padded_cols);
            for (uint32_t r = 0; r < rank; ++r) {
                scratch_mid[r] = quant::vec_dot_q8_0_q8_0(
                    a_blocks + static_cast<size_t>(r) * nb_in, x_q8, a_dot_cols);
            }
        } else if (A.dtype == static_cast<uint32_t>(YvrDType::F32) && x_f32) {
            const auto* a_f32 = static_cast<const float*>(A.data);
            for (uint32_t r = 0; r < rank; ++r) {
                scratch_mid[r] = quant::vec_dot_f32_avx2(
                    a_f32 + static_cast<size_t>(r) * in_dim, x_f32, in_dim);
            }
        } else {
            continue;
        }

        // Step 2: y += eff_scale * B * mid (ComputePool parallel across out_dim)
        const int eff_threads = (out_dim >= 256) ? threads : 1;
        if (B.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
            for (int r = static_cast<int>(rank); r < padded_rank; ++r) {
                scratch_mid[r] = 0.0f;
            }
            quant::quantize_row_q8_0(scratch_mid, scratch_mid_q8, padded_rank);
            const auto* b_blocks = static_cast<const BlockQ8_0*>(B.data);
            const int nb_r = padded_rank / 32;
            ComputePool::global().parallel_for(out_dim, eff_threads, [&](int o_begin, int o_end) noexcept {
                for (int o = o_begin; o < o_end; ++o) {
                    y[o] += eff_scale * quant::vec_dot_q8_0_q8_0(
                        b_blocks + static_cast<size_t>(o) * nb_r, scratch_mid_q8, padded_rank);
                }
            });
        } else if (B.dtype == static_cast<uint32_t>(YvrDType::F32)) {
            const auto* b_f32 = static_cast<const float*>(B.data);
            ComputePool::global().parallel_for(out_dim, eff_threads, [&](int o_begin, int o_end) noexcept {
                for (int o = o_begin; o < o_end; ++o) {
                    y[o] += eff_scale * quant::vec_dot_f32_avx2(
                        b_f32 + static_cast<size_t>(o) * rank, scratch_mid, static_cast<int>(rank));
                }
            });
        }
    }
}

void DynamicLoraBank::apply_delta_view_batch(const ActiveLoraView& view, uint32_t layer, LoraProjId proj,
                                             const BlockQ8_0* x_q8_batch, const float* x_f32_batch,
                                             int batch_size, int in_dim,
                                             float* y_batch, int out_dim,
                                             int num_threads) const {
    if (view.empty() || !y_batch || batch_size <= 0 || in_dim <= 0 || out_dim <= 0) return;
    const int threads = yvr_clamp_threads(num_threads);

    for (const auto& item : view) {
        if (!item.adapter) continue;
        const LoraProjPair* pair = item.adapter->get(layer, proj);
        if (!pair) continue;

        const auto& A = pair->A;
        const auto& B = pair->B;
        const uint32_t rank = A.rows;
        if (rank == 0 || B.cols != rank || A.cols != static_cast<uint32_t>(in_dim) ||
            B.rows != static_cast<uint32_t>(out_dim)) {
            continue;
        }
        const int padded_rank = static_cast<int>(B.padded_cols);
        const int nb_r = padded_rank / 32;
        if (padded_rank <= 0 || padded_rank > 1024) continue;

        const float eff_scale = item.eff_scale;
        const size_t mid_elems = static_cast<size_t>(batch_size) * padded_rank;
        thread_local std::vector<float> tl_mid;
        thread_local std::vector<BlockQ8_0> tl_mid_q8;
        if (tl_mid.size() < mid_elems) tl_mid.resize(mid_elems);
        std::fill_n(tl_mid.data(), mid_elems, 0.0f);

        // Step 1: mid[b, r] = A[r] . x[b] (shares A row across all batch_size tokens)
        if (A.dtype == static_cast<uint32_t>(YvrDType::Q8_0) && x_q8_batch) {
            const auto* a_blocks = static_cast<const BlockQ8_0*>(A.data);
            const int nb_in = static_cast<int>(A.padded_cols / 32u);
            const int a_dot_cols = static_cast<int>(A.padded_cols);
            for (uint32_t r = 0; r < rank; ++r) {
                const BlockQ8_0* a_row = a_blocks + static_cast<size_t>(r) * nb_in;
                for (int b = 0; b < batch_size; ++b) {
                    tl_mid[static_cast<size_t>(b) * padded_rank + r] =
                        quant::vec_dot_q8_0_q8_0(a_row, x_q8_batch + static_cast<size_t>(b) * nb_in, a_dot_cols);
                }
            }
        } else if (A.dtype == static_cast<uint32_t>(YvrDType::F32) && x_f32_batch) {
            const auto* a_f32 = static_cast<const float*>(A.data);
            for (uint32_t r = 0; r < rank; ++r) {
                const float* a_row = a_f32 + static_cast<size_t>(r) * in_dim;
                for (int b = 0; b < batch_size; ++b) {
                    tl_mid[static_cast<size_t>(b) * padded_rank + r] =
                        quant::vec_dot_f32_avx2(a_row, x_f32_batch + static_cast<size_t>(b) * in_dim, in_dim);
                }
            }
        } else {
            continue;
        }

        // Step 2: y[b, o] += eff_scale * B[o] . mid[b] (shares B[o] across all batch_size tokens, ComputePool over o)
        const int eff_threads = (out_dim >= 256) ? threads : 1;
        if (B.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
            const size_t q8_elems = static_cast<size_t>(batch_size) * nb_r;
            if (tl_mid_q8.size() < q8_elems) tl_mid_q8.resize(q8_elems);
            for (int b = 0; b < batch_size; ++b) {
                quant::quantize_row_q8_0(tl_mid.data() + static_cast<size_t>(b) * padded_rank,
                                         tl_mid_q8.data() + static_cast<size_t>(b) * nb_r,
                                         padded_rank);
            }
            // Resolve TLS on the caller. Workers have their own (empty) scratch.
            const auto* b_blocks = static_cast<const BlockQ8_0*>(B.data);
            ComputePool::global().parallel_for(out_dim, eff_threads,
                [&, mid = tl_mid_q8.data()](int o_begin, int o_end) noexcept {
                for (int o = o_begin; o < o_end; ++o) {
                    const BlockQ8_0* b_row = b_blocks + static_cast<size_t>(o) * nb_r;
                    for (int b = 0; b < batch_size; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + o] +=
                            eff_scale * quant::vec_dot_q8_0_q8_0(
                                            b_row, mid + static_cast<size_t>(b) * nb_r, padded_rank);
                    }
                }
            });
        } else if (B.dtype == static_cast<uint32_t>(YvrDType::F32)) {
            const auto* b_f32 = static_cast<const float*>(B.data);
            ComputePool::global().parallel_for(out_dim, eff_threads,
                [&, mid = tl_mid.data()](int o_begin, int o_end) noexcept {
                for (int o = o_begin; o < o_end; ++o) {
                    const float* b_row = b_f32 + static_cast<size_t>(o) * rank;
                    for (int b = 0; b < batch_size; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + o] +=
                            eff_scale * quant::vec_dot_f32_avx2(
                                            b_row, mid + static_cast<size_t>(b) * padded_rank,
                                            static_cast<int>(rank));
                    }
                }
            });
        }
    }
}

void DynamicLoraBank::apply_delta(uint32_t layer, LoraProjId proj,
                                  const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                                  float* y, int out_dim,
                                  float* scratch_mid, int scratch_cap,
                                  BlockQ8_0* scratch_mid_q8, int scratch_q8_cap,
                                  int num_threads) const {
    const ActiveLoraView view = prepare_active_view(1e-6f);
    apply_delta_view(view, layer, proj, x_q8, x_f32, in_dim, y, out_dim,
                     scratch_mid, scratch_cap, scratch_mid_q8, scratch_q8_cap, num_threads);
}

} // namespace yaver
