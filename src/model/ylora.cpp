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

inline bool is_router_delim(char c) noexcept {
    return c == '_' || c == '-' || c == '.' || c == '/' || c == ' ';
}

// Local exact Q8_0 x F32 prefix dot product (avoids F32 mid requantization and
// skips zero-padded trailing columns, e.g. rank=16 inside a 32-col Q8_0 block).
inline float dot_q8_f32_prefix_avx2(const BlockQ8_0* b_blocks, const float* x_f32,
                                    int active_cols) noexcept {
    if (!b_blocks || !x_f32 || active_cols <= 0) return 0.0f;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    const int full_blocks = active_cols >> 5;
    const int rem = active_cols & 31;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int bi = 0; bi < full_blocks; ++bi) {
        const __m256 vd = _mm256_set1_ps(_cvtsh_ss(b_blocks[bi].d));
        const int8_t* qs = b_blocks[bi].qs;
        const float* xp = x_f32 + (bi << 5);

        const __m256 q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs))));
        const __m256 q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8))));
        const __m256 q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16))));
        const __m256 q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24))));

        const __m256 bsum0 = _mm256_fmadd_ps(
            q0, _mm256_loadu_ps(xp),
            _mm256_mul_ps(q1, _mm256_loadu_ps(xp + 8)));
        const __m256 bsum1 = _mm256_fmadd_ps(
            q2, _mm256_loadu_ps(xp + 16),
            _mm256_mul_ps(q3, _mm256_loadu_ps(xp + 24)));
        acc0 = _mm256_fmadd_ps(vd, bsum0, acc0);
        acc1 = _mm256_fmadd_ps(vd, bsum1, acc1);
    }

    __m256 sum_v = _mm256_add_ps(acc0, acc1);
    float tail = 0.0f;
    if (rem > 0) {
        const BlockQ8_0& blk = b_blocks[full_blocks];
        const float d = _cvtsh_ss(blk.d);
        const __m256 vd = _mm256_set1_ps(d);
        const int8_t* qs = blk.qs;
        const float* xp = x_f32 + (full_blocks << 5);
        __m256 racc = _mm256_setzero_ps();
        int i = 0;
        for (; i + 8 <= rem; i += 8) {
            const __m256 qv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + i))));
            racc = _mm256_fmadd_ps(qv, _mm256_loadu_ps(xp + i), racc);
        }
        if (i < rem) {
            float tsum = 0.0f;
            for (; i < rem; ++i) {
                tsum += static_cast<float>(qs[i]) * xp[i];
            }
            tail = d * tsum;
        }
        sum_v = _mm256_fmadd_ps(vd, racc, sum_v);
    }

    const __m128 hi = _mm256_extractf128_ps(sum_v, 1);
    const __m128 lo = _mm256_castps256_ps128(sum_v);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s) + tail;
#else
    float total = 0.0f;
    int col = 0;
    while (col < active_cols) {
        const BlockQ8_0& blk = b_blocks[col >> 5];
        const float d = yvr_f16_to_f32(blk.d);
        const int end = std::min(active_cols - col, 32);
        float bsum = 0.0f;
        for (int i = 0; i < end; ++i) {
            bsum += static_cast<float>(blk.qs[i]) * x_f32[col + i];
        }
        total += d * bsum;
        col += 32;
    }
    return total;
#endif
}

struct PreparedLoraProj {
    const LoraMatrixRef* A = nullptr;
    const void* b_data = nullptr;
    uint32_t b_dtype = 0;
    uint32_t rank = 0;
    int nb_r = 0;
    float eff_scale = 0.0f;
    size_t mid_offset = 0;
};

inline bool prepare_lora_proj(const ActiveLoraItem& item, uint32_t layer, LoraProjId proj,
                              const BlockQ8_0* x_q8, const float* x_f32,
                              int in_dim, int out_dim, size_t max_rank,
                              PreparedLoraProj& out) noexcept {
    if (!item.adapter || out_dim <= 0) return false;
    const LoraProjPair* pair = item.adapter->get(layer, proj);
    if (!pair) return false;
    const auto& A = pair->A;
    const auto& B = pair->B;
    const uint32_t rank = A.rows;
    if (rank == 0 || (max_rank > 0 && rank > max_rank) ||
        B.cols != rank ||
        A.cols != static_cast<uint32_t>(in_dim) ||
        B.rows != static_cast<uint32_t>(out_dim)) {
        return false;
    }
    const bool a_ok = (A.dtype == static_cast<uint32_t>(YvrDType::Q8_0) && x_q8 != nullptr &&
                       A.padded_cols >= A.cols && (A.padded_cols / 32u) > 0u) ||
                      (A.dtype == static_cast<uint32_t>(YvrDType::F32) && x_f32 != nullptr);
    if (!a_ok) return false;

    int nb_r = 0;
    if (B.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
        nb_r = static_cast<int>(B.padded_cols / 32u);
        if (nb_r <= 0 || B.padded_cols < rank) return false;
    } else if (B.dtype != static_cast<uint32_t>(YvrDType::F32)) {
        return false;
    }

    out.A = &A;
    out.b_data = B.data;
    out.b_dtype = B.dtype;
    out.rank = rank;
    out.nb_r = nb_r;
    out.eff_scale = item.eff_scale;
    out.mid_offset = 0;
    return true;
}

inline void compute_scaled_mid(const PreparedLoraProj& p,
                               const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                               float* mid_base) noexcept {
    const auto& A = *p.A;
    const uint32_t rank = p.rank;
    const float eff_scale = p.eff_scale;
    float* out_mid = mid_base + p.mid_offset;
    if (A.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
        const auto* a_blocks = static_cast<const BlockQ8_0*>(A.data);
        const int nb_in = static_cast<int>(A.padded_cols / 32u);
        const int a_dot_cols = static_cast<int>(A.padded_cols);
        for (uint32_t r = 0; r < rank; ++r) {
            out_mid[r] = eff_scale * quant::vec_dot_q8_0_q8_0(
                a_blocks + static_cast<size_t>(r) * nb_in, x_q8, a_dot_cols);
        }
    } else {
        const auto* a_f32 = static_cast<const float*>(A.data);
        for (uint32_t r = 0; r < rank; ++r) {
            out_mid[r] = eff_scale * quant::vec_dot_f32_avx2(
                a_f32 + static_cast<size_t>(r) * in_dim, x_f32, in_dim);
        }
    }
}

inline float dot_b_row(const PreparedLoraProj& p, int o, const float* mid_base) noexcept {
    const float* mid = mid_base + p.mid_offset;
    if (p.b_dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
        const auto* b_blocks = static_cast<const BlockQ8_0*>(p.b_data);
        return dot_q8_f32_prefix_avx2(
            b_blocks + static_cast<size_t>(o) * p.nb_r, mid, static_cast<int>(p.rank));
    }
    const auto* b_f32 = static_cast<const float*>(p.b_data);
    return quant::vec_dot_f32_avx2(
        b_f32 + static_cast<size_t>(o) * p.rank, mid, static_cast<int>(p.rank));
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
    bool s0 = false;
    bool s1 = false;
    bool s2 = false;
    bool s3 = false;

    const std::string low = to_lower(name);
    size_t i = 0;
    while (i < low.size()) {
        while (i < low.size() && is_router_delim(low[i])) ++i;
        const size_t start = i;
        while (i < low.size() && !is_router_delim(low[i])) ++i;
        if (i == start) continue;

        const std::string_view tok(low.data() + start, i - start);
        if (tok == "tools" || tok == "tool" || tok == "agent" || tok == "json") {
            s0 = true;
        } else if (tok == "code" || tok == "coding" || tok == "cpp") {
            s1 = true;
        } else if (tok == "tr" || tok == "turkish" || tok == "multilingual" || tok == "lang") {
            s2 = true;
        } else if (tok == "verify" || tok == "logic" || tok == "math" || tok == "reasoning") {
            s3 = true;
        }
    }

    if (s0) return 0;
    if (s1) return 1;
    if (s2) return 2;
    if (s3) return 3;
    return -1;
}

bool DynamicLoraBank::load_adapter(const std::string& path, std::string* err) {
    auto adapter = std::make_shared<YloraAdapter>();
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
    std::array<int, 4> counts{};
    for (const auto& s : slots_) {
        if (s.adapter && s.router_slot >= 0 && s.router_slot < 4) {
            ++counts[static_cast<size_t>(s.router_slot)];
        }
    }
    for (auto& s : slots_) {
        if (s.adapter && s.router_slot >= 0 && s.router_slot < 4) {
            const size_t idx = static_cast<size_t>(s.router_slot);
            const int cnt = counts[idx];
            if (cnt > 0) {
                s.auto_weight = clamp_weight(router_weights[idx] / static_cast<float>(cnt));
            }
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
            view.push_back(ActiveLoraItem{s.adapter, eff_scale});
        } else if (aw > best_abs_w) {
            best_abs_w = aw;
            best_fallback = &s;
        }
    }

    // If auto weights were all nonzero but below threshold, retain the top-1 adapter.
    if (view.empty() && best_fallback && best_fallback->adapter) {
        const float eff = best_fallback->effective_weight() * best_fallback->adapter->scale();
        if (std::fabs(eff) >= 1e-8f) {
            view.push_back(ActiveLoraItem{best_fallback->adapter, eff});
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
    (void)scratch_mid;
    (void)scratch_cap;
    (void)scratch_mid_q8;
    (void)scratch_q8_cap;
    if (view.empty() || !y || in_dim <= 0 || out_dim <= 0) return;

    constexpr size_t kInlineAdapters = 8;
    constexpr size_t kInlineMidFloats = 256;

    std::array<PreparedLoraProj, kInlineAdapters> stack_projs{};
    std::vector<PreparedLoraProj> heap_projs;
    size_t n_projs = 0;
    size_t total_mid = 0;

    for (const auto& item : view) {
        PreparedLoraProj p{};
        if (!prepare_lora_proj(item, layer, proj, x_q8, x_f32, in_dim, out_dim, 0, p)) {
            continue;
        }
        p.mid_offset = total_mid;
        total_mid += p.rank;
        if (heap_projs.empty() && n_projs < kInlineAdapters) {
            stack_projs[n_projs++] = p;
        } else {
            if (heap_projs.empty()) {
                heap_projs.reserve(view.size());
                heap_projs.insert(heap_projs.end(), stack_projs.begin(), stack_projs.begin() + n_projs);
            }
            heap_projs.push_back(p);
            ++n_projs;
        }
    }
    if (n_projs == 0) return;

    PreparedLoraProj* projs = heap_projs.empty() ? stack_projs.data() : heap_projs.data();

    std::array<float, kInlineMidFloats> stack_mid{};
    std::vector<float> heap_mid;
    float* mid_base = stack_mid.data();
    if (total_mid > kInlineMidFloats) {
        heap_mid.resize(total_mid);
        mid_base = heap_mid.data();
    }

    for (size_t i = 0; i < n_projs; ++i) {
        compute_scaled_mid(projs[i], x_q8, x_f32, in_dim, mid_base);
    }

    const int threads = yvr_clamp_threads(num_threads);
    const int eff_threads = (out_dim >= 256) ? threads : 1;
    ComputePool::global().parallel_for(out_dim, eff_threads,
        [projs, n_projs, mid_base, y](int o_begin, int o_end) noexcept {
        for (int o = o_begin; o < o_end; ++o) {
            float acc = 0.0f;
            for (size_t i = 0; i < n_projs; ++i) {
                acc += dot_b_row(projs[i], o, mid_base);
            }
            y[o] += acc;
        }
    });
}

void DynamicLoraBank::apply_delta_view_qkv(const ActiveLoraView& view, uint32_t layer,
                                           const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                                           float* q, int q_dim, float* k, int kv_dim,
                                           float* v, int kv_dim2,
                                           int num_threads) const {
    if (view.empty() || in_dim <= 0) return;
    const bool q_ok = (q != nullptr && q_dim > 0);
    const bool k_ok = (k != nullptr && kv_dim > 0);
    const bool v_ok = (v != nullptr && kv_dim2 > 0);
    if (!q_ok && !k_ok && !v_ok) return;

    constexpr size_t kInlineAdapters = 8;
    constexpr size_t kInlineMidFloats = 384;

    std::array<PreparedLoraProj, kInlineAdapters> sq{}, sk{}, sv{};
    std::vector<PreparedLoraProj> hq, hk, hv;
    size_t n_q = 0, n_k = 0, n_v = 0;
    size_t total_mid = 0;

    auto push_proj = [&](std::array<PreparedLoraProj, kInlineAdapters>& sarr,
                         std::vector<PreparedLoraProj>& hvec,
                         size_t& count,
                         const ActiveLoraItem& item,
                         LoraProjId pid,
                         int odim) {
        PreparedLoraProj p{};
        if (!prepare_lora_proj(item, layer, pid, x_q8, x_f32, in_dim, odim, 0, p)) return;
        p.mid_offset = total_mid;
        total_mid += p.rank;
        if (hvec.empty() && count < kInlineAdapters) {
            sarr[count++] = p;
        } else {
            if (hvec.empty()) {
                hvec.reserve(view.size());
                hvec.insert(hvec.end(), sarr.begin(), sarr.begin() + count);
            }
            hvec.push_back(p);
            ++count;
        }
    };

    for (const auto& item : view) {
        if (q_ok) push_proj(sq, hq, n_q, item, LoraProjId::Q, q_dim);
        if (k_ok) push_proj(sk, hk, n_k, item, LoraProjId::K, kv_dim);
        if (v_ok) push_proj(sv, hv, n_v, item, LoraProjId::V, kv_dim2);
    }
    if (n_q == 0 && n_k == 0 && n_v == 0) return;

    PreparedLoraProj* qp = hq.empty() ? sq.data() : hq.data();
    PreparedLoraProj* kp = hk.empty() ? sk.data() : hk.data();
    PreparedLoraProj* vp = hv.empty() ? sv.data() : hv.data();

    std::array<float, kInlineMidFloats> stack_mid{};
    std::vector<float> heap_mid;
    float* mid_base = stack_mid.data();
    if (total_mid > kInlineMidFloats) {
        heap_mid.resize(total_mid);
        mid_base = heap_mid.data();
    }

    for (size_t i = 0; i < n_q; ++i) compute_scaled_mid(qp[i], x_q8, x_f32, in_dim, mid_base);
    for (size_t i = 0; i < n_k; ++i) compute_scaled_mid(kp[i], x_q8, x_f32, in_dim, mid_base);
    for (size_t i = 0; i < n_v; ++i) compute_scaled_mid(vp[i], x_q8, x_f32, in_dim, mid_base);

    const int q_len = q_ok ? q_dim : 0;
    const int k_len = k_ok ? kv_dim : 0;
    const int v_len = v_ok ? kv_dim2 : 0;
    const int q_end = q_len;
    const int k_end = q_len + k_len;
    const int total_out = q_len + k_len + v_len;
    const int threads = yvr_clamp_threads(num_threads);
    const int eff_threads = (total_out >= 256) ? threads : 1;

    ComputePool::global().parallel_for(total_out, eff_threads,
        [qp, n_q, kp, n_k, vp, n_v, mid_base, q, k, v, q_end, k_end](int idx_begin, int idx_end) noexcept {
        if (n_q > 0 && idx_begin < q_end) {
            const int end = std::min(idx_end, q_end);
            for (int o = idx_begin; o < end; ++o) {
                float acc = 0.0f;
                for (size_t i = 0; i < n_q; ++i) acc += dot_b_row(qp[i], o, mid_base);
                q[o] += acc;
            }
        }
        if (n_k > 0 && idx_begin < k_end && idx_end > q_end) {
            const int begin = std::max(idx_begin, q_end) - q_end;
            const int end = std::min(idx_end, k_end) - q_end;
            for (int o = begin; o < end; ++o) {
                float acc = 0.0f;
                for (size_t i = 0; i < n_k; ++i) acc += dot_b_row(kp[i], o, mid_base);
                k[o] += acc;
            }
        }
        if (n_v > 0 && idx_end > k_end) {
            const int begin = std::max(idx_begin, k_end) - k_end;
            const int end = idx_end - k_end;
            for (int o = begin; o < end; ++o) {
                float acc = 0.0f;
                for (size_t i = 0; i < n_v; ++i) acc += dot_b_row(vp[i], o, mid_base);
                v[o] += acc;
            }
        }
    });
}

void DynamicLoraBank::apply_delta_view_gate_up(const ActiveLoraView& view, uint32_t layer,
                                               const BlockQ8_0* x_q8, const float* x_f32, int in_dim,
                                               float* gate, float* up, int ffn_dim,
                                               int num_threads) const {
    if (view.empty() || in_dim <= 0 || ffn_dim <= 0) return;
    const bool g_ok = (gate != nullptr);
    const bool u_ok = (up != nullptr);
    if (!g_ok && !u_ok) return;

    constexpr size_t kInlineAdapters = 8;
    constexpr size_t kInlineMidFloats = 256;

    std::array<PreparedLoraProj, kInlineAdapters> sg{}, su{};
    std::vector<PreparedLoraProj> hg, hu;
    size_t n_g = 0, n_u = 0;
    size_t total_mid = 0;

    auto push_proj = [&](std::array<PreparedLoraProj, kInlineAdapters>& sarr,
                         std::vector<PreparedLoraProj>& hvec,
                         size_t& count,
                         const ActiveLoraItem& item,
                         LoraProjId pid) {
        PreparedLoraProj p{};
        if (!prepare_lora_proj(item, layer, pid, x_q8, x_f32, in_dim, ffn_dim, 0, p)) return;
        p.mid_offset = total_mid;
        total_mid += p.rank;
        if (hvec.empty() && count < kInlineAdapters) {
            sarr[count++] = p;
        } else {
            if (hvec.empty()) {
                hvec.reserve(view.size());
                hvec.insert(hvec.end(), sarr.begin(), sarr.begin() + count);
            }
            hvec.push_back(p);
            ++count;
        }
    };

    for (const auto& item : view) {
        if (g_ok) push_proj(sg, hg, n_g, item, LoraProjId::GATE);
        if (u_ok) push_proj(su, hu, n_u, item, LoraProjId::UP);
    }
    if (n_g == 0 && n_u == 0) return;

    PreparedLoraProj* gp = hg.empty() ? sg.data() : hg.data();
    PreparedLoraProj* up_p = hu.empty() ? su.data() : hu.data();

    std::array<float, kInlineMidFloats> stack_mid{};
    std::vector<float> heap_mid;
    float* mid_base = stack_mid.data();
    if (total_mid > kInlineMidFloats) {
        heap_mid.resize(total_mid);
        mid_base = heap_mid.data();
    }

    for (size_t i = 0; i < n_g; ++i) compute_scaled_mid(gp[i], x_q8, x_f32, in_dim, mid_base);
    for (size_t i = 0; i < n_u; ++i) compute_scaled_mid(up_p[i], x_q8, x_f32, in_dim, mid_base);

    const int threads = yvr_clamp_threads(num_threads);
    const int eff_threads = (ffn_dim >= 256) ? threads : 1;
    ComputePool::global().parallel_for(ffn_dim, eff_threads,
        [gp, n_g, up_p, n_u, mid_base, gate, up](int o_begin, int o_end) noexcept {
        for (int o = o_begin; o < o_end; ++o) {
            if (n_g > 0) {
                float acc = 0.0f;
                for (size_t i = 0; i < n_g; ++i) acc += dot_b_row(gp[i], o, mid_base);
                gate[o] += acc;
            }
            if (n_u > 0) {
                float acc = 0.0f;
                for (size_t i = 0; i < n_u; ++i) acc += dot_b_row(up_p[i], o, mid_base);
                up[o] += acc;
            }
        }
    });
}

void DynamicLoraBank::apply_delta_view_batch(const ActiveLoraView& view, uint32_t layer, LoraProjId proj,
                                             const BlockQ8_0* x_q8_batch, const float* x_f32_batch,
                                             int batch_size, int in_dim,
                                             float* y_batch, int out_dim,
                                             int num_threads) const {
    if (view.empty() || !y_batch || batch_size <= 0 || in_dim <= 0 || out_dim <= 0) return;

    constexpr size_t kInlineAdapters = 8;
    std::array<PreparedLoraProj, kInlineAdapters> stack_projs{};
    std::vector<PreparedLoraProj> heap_projs;
    size_t n_projs = 0;
    size_t total_mid = 0;

    for (const auto& item : view) {
        PreparedLoraProj p{};
        if (!prepare_lora_proj(item, layer, proj, x_q8_batch, x_f32_batch, in_dim, out_dim, 1024, p)) {
            continue;
        }
        uint64_t a_mid_elems = 0;
        if (!yvr_checked_mul_u64(static_cast<uint64_t>(batch_size), p.rank, a_mid_elems)) {
            continue;
        }
        uint64_t new_total = 0;
        if (!yvr_checked_add_u64(static_cast<uint64_t>(total_mid), a_mid_elems, new_total) ||
            new_total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            continue;
        }
        p.mid_offset = total_mid;
        total_mid = static_cast<size_t>(new_total);
        if (heap_projs.empty() && n_projs < kInlineAdapters) {
            stack_projs[n_projs++] = p;
        } else {
            if (heap_projs.empty()) {
                heap_projs.reserve(view.size());
                heap_projs.insert(heap_projs.end(), stack_projs.begin(), stack_projs.begin() + n_projs);
            }
            heap_projs.push_back(p);
            ++n_projs;
        }
    }
    if (n_projs == 0) return;

    PreparedLoraProj* projs = heap_projs.empty() ? stack_projs.data() : heap_projs.data();

    // Resolve TLS on the caller. Workers have their own (empty) scratch.
    thread_local std::vector<float> tl_mid;
    if (tl_mid.size() < total_mid) tl_mid.resize(total_mid);
    float* mid_base = tl_mid.data();

    // Step 1: scaled_mid[a][b, r] = eff_scale_a * (A_a[r] . x[b]) in exact F32
    for (size_t ai = 0; ai < n_projs; ++ai) {
        const PreparedLoraProj& p = projs[ai];
        const auto& A = *p.A;
        const uint32_t rank = p.rank;
        const float eff_scale = p.eff_scale;
        float* a_mid = mid_base + p.mid_offset;
        if (A.dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
            const auto* a_blocks = static_cast<const BlockQ8_0*>(A.data);
            const int nb_in = static_cast<int>(A.padded_cols / 32u);
            const int a_dot_cols = static_cast<int>(A.padded_cols);
            for (uint32_t r = 0; r < rank; ++r) {
                const BlockQ8_0* a_row = a_blocks + static_cast<size_t>(r) * nb_in;
                for (int b = 0; b < batch_size; ++b) {
                    a_mid[static_cast<size_t>(b) * rank + r] =
                        eff_scale * quant::vec_dot_q8_0_q8_0(
                            a_row, x_q8_batch + static_cast<size_t>(b) * nb_in, a_dot_cols);
                }
            }
        } else {
            const auto* a_f32 = static_cast<const float*>(A.data);
            for (uint32_t r = 0; r < rank; ++r) {
                const float* a_row = a_f32 + static_cast<size_t>(r) * in_dim;
                for (int b = 0; b < batch_size; ++b) {
                    a_mid[static_cast<size_t>(b) * rank + r] =
                        eff_scale * quant::vec_dot_f32_avx2(
                            a_row, x_f32_batch + static_cast<size_t>(b) * in_dim, in_dim);
                }
            }
        }
    }

    // Step 2: Single fused parallel_for over out_dim across ALL active adapters x ALL batch tokens
    const int threads = yvr_clamp_threads(num_threads);
    const int eff_threads = (out_dim >= 256) ? threads : 1;
    ComputePool::global().parallel_for(out_dim, eff_threads,
        [projs, n_projs, mid_base, batch_size, out_dim, y_batch](int o_begin, int o_end) noexcept {
        for (int o = o_begin; o < o_end; ++o) {
            for (size_t ai = 0; ai < n_projs; ++ai) {
                const PreparedLoraProj& p = projs[ai];
                const int rank = static_cast<int>(p.rank);
                const float* a_mid = mid_base + p.mid_offset;
                if (p.b_dtype == static_cast<uint32_t>(YvrDType::Q8_0)) {
                    const BlockQ8_0* b_row = static_cast<const BlockQ8_0*>(p.b_data) +
                                             static_cast<size_t>(o) * p.nb_r;
                    for (int b = 0; b < batch_size; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + o] +=
                            dot_q8_f32_prefix_avx2(b_row, a_mid + static_cast<size_t>(b) * rank, rank);
                    }
                } else {
                    const float* b_row = static_cast<const float*>(p.b_data) +
                                         static_cast<size_t>(o) * rank;
                    for (int b = 0; b < batch_size; ++b) {
                        y_batch[static_cast<size_t>(b) * out_dim + o] +=
                            quant::vec_dot_f32_avx2(b_row, a_mid + static_cast<size_t>(b) * rank, rank);
                    }
                }
            }
        }
    });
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
