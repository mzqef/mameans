#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

extern "C" {

void plan_neyman_only_batch(
    int32_t P,
    int32_t B_tiles,
    float eps_u,
    uint64_t seed,
    const float* grad_norm,
    int64_t* out_tile_ids,
    float* out_tile_weights
) {
    int32_t take = std::min(B_tiles, P);
    if (take <= 0) return;

    double sum_g = 0.0;
    #pragma omp parallel for reduction(+:sum_g) if(P >= 2048)
    for (int32_t p = 0; p < P; ++p) {
        float g = grad_norm[p];
        if (g > 0.0f) sum_g += static_cast<double>(g);
    }
    const bool use_uniform = (sum_g <= 1e-4);
    const double inv_sum_g = use_uniform ? 0.0 : (1.0 / sum_g);
    const double inv_P = 1.0 / static_cast<double>(P);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double u0 = u01(rng);

    // Permute 8-tile cluster blocks randomly to eliminate deterministic inter-cluster phase locking
    // while keeping shells of the same cluster contiguous for zero clumping!
    const int32_t blk = 8;
    const int32_t n_blks = (P + blk - 1) / blk;
    std::vector<int32_t> blk_ord(n_blks);
    std::iota(blk_ord.begin(), blk_ord.end(), 0);
    std::shuffle(blk_ord.begin(), blk_ord.end(), rng);

    std::vector<int32_t> perm_p;
    perm_p.reserve(P);
    for (int32_t b_id : blk_ord) {
        int32_t p0 = b_id * blk;
        int32_t p1 = std::min(P, p0 + blk);
        for (int32_t p = p0; p < p1; ++p) perm_p.push_back(p);
    }

    std::vector<double> pi(P);
    double sum_pi = 0.0;
    for (int32_t i = 0; i < P; ++i) {
        int32_t p = perm_p[i];
        float g = grad_norm[p] > 0.0f ? grad_norm[p] : 0.0f;
        double qp = use_uniform ? inv_P : ((1.0 - eps_u) * (g * inv_sum_g) + eps_u * inv_P);
        double v = std::min(0.999, static_cast<double>(take) * qp);
        pi[i] = v;
        sum_pi += v;
    }
    const double scale_pi = static_cast<double>(take) / (sum_pi > 1e-12 ? sum_pi : 1.0);

    std::vector<int32_t> chosen;
    chosen.reserve(take + 2);
    std::vector<float> q_eff(P);
    double cum = u0;
    int64_t prev_fl = 0;
    for (int32_t i = 0; i < P; ++i) {
        int32_t p = perm_p[i];
        double pi_i = std::min(0.9999, pi[i] * scale_pi);
        q_eff[p] = static_cast<float>(pi_i / static_cast<double>(take));
        cum += pi_i;
        int64_t cur_fl = static_cast<int64_t>(std::floor(cum));
        if (cur_fl > prev_fl && static_cast<int32_t>(chosen.size()) < take) {
            chosen.push_back(p);
            prev_fl = cur_fl;
        }
    }
    for (int32_t i = 0; static_cast<int32_t>(chosen.size()) < take && i < P; ++i) {
        chosen.push_back(perm_p[i]);
    }

    std::sort(chosen.begin(), chosen.begin() + take);
    for (int32_t i = 0; i < take; ++i) {
        int32_t p = chosen[i];
        out_tile_ids[i] = static_cast<int64_t>(p);
        out_tile_weights[i] = 1.0f / (static_cast<float>(P) * std::max(q_eff[p], 1e-12f));
    }
}

// GIL-free C++17 heterogeneous planner:
// 1) Computes exact Neyman variance-minimizing distribution q_p = (1 - eps_u) * (g_p / sum_g) + eps_u / P
// 2) Samples B_tiles without replacement via Gumbel-Max keys
// 3) Computes exact unbiased importance weights w_p = 1 / (P * q_p)
// 4) Screens Theorem 3.1 Condition 1 (gamma_p > delta_{s, j_p} + delta_smooth_s) from bounded memory tables
void plan_neyman_and_bypass_batch(
    int32_t P,
    int32_t B_tiles,
    int32_t K,
    int32_t num_ckpts,
    float eps_u,
    uint64_t seed,
    const float* grad_norm,
    const int64_t* pure_owner,
    const float* min_margin,
    const int32_t* ckpt_slot,
    const int32_t* ckpt_gen,
    const int32_t* table_ckpt_gen,
    const float* ckpt_deltas,      // [num_ckpts * K]
    const float* ckpt_smooth_max,  // [num_ckpts]
    int64_t* out_tile_ids,         // [B_tiles]
    float* out_tile_weights,       // [B_tiles]
    uint8_t* out_cond1_pass        // [B_tiles]
) {
    double sum_g = 0.0;
    #pragma omp parallel for reduction(+:sum_g) if(P >= 2048)
    for (int32_t p = 0; p < P; ++p) {
        float g = grad_norm[p];
        sum_g += (g > 1e-8f ? static_cast<double>(g) : 1e-8);
    }
    const double inv_sum_g = 1.0 / (sum_g > 1e-12 ? sum_g : 1.0);
    const double inv_P = 1.0 / static_cast<double>(P);

    std::vector<float> q_prob(P);
    std::vector<std::pair<float, int32_t>> keys(P);
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> udist(1e-20f, 1.0f);

    for (int32_t p = 0; p < P; ++p) {
        float g = grad_norm[p] > 1e-8f ? grad_norm[p] : 1e-8f;
        float qp = static_cast<float>((1.0 - eps_u) * (g * inv_sum_g) + eps_u * inv_P);
        q_prob[p] = qp;
        float u = udist(rng);
        float key = std::log(qp) - std::log(-std::log(u));
        keys[p] = {key, p};
    }

    int32_t take = std::min(B_tiles, P);
    std::partial_sort(
        keys.begin(),
        keys.begin() + take,
        keys.end(),
        [](const auto& a, const auto& b) { return a.first > b.first; }
    );

    // Sort chosen tile IDs ascending for coalesced GPU memory reads!
    std::vector<int32_t> chosen(take);
    for (int32_t i = 0; i < take; ++i) {
        chosen[i] = keys[i].second;
    }
    std::sort(chosen.begin(), chosen.end());

    #pragma omp parallel for if(take >= 512)
    for (int32_t i = 0; i < take; ++i) {
        int32_t p = chosen[i];
        out_tile_ids[i] = static_cast<int64_t>(p);
        out_tile_weights[i] = 1.0f / (static_cast<float>(P) * q_prob[p]);

        uint8_t pass = 0;
        int64_t jp = pure_owner[p];
        int32_t s = ckpt_slot[p];
        if (jp >= 0 && jp < K && s >= 0 && s < num_ckpts) {
            if (ckpt_gen[p] >= 0 && ckpt_gen[p] == table_ckpt_gen[s]) {
                float d_owner = ckpt_deltas[s * K + jp];
                float d_smooth = ckpt_smooth_max[s];
                if (min_margin[p] > (d_owner + d_smooth + 1e-5f)) {
                    pass = 1;
                }
            }
        }
        out_cond1_pass[i] = pass;
    }
}

// Disjoint O(K log K) Huygens-Ward merge-split matcher:
// Separates dead-cluster revival (ranked by revival_score = ema_sse) from
// live twin merge-split (gated by Lemma 1.2 Fisher-Hartigan bimodality tp_gain > eta_conf * ward_cost).
int32_t match_ward_surgery(
    int32_t K,
    int32_t max_teleports,
    float eta_conf,
    const uint8_t* dead_mask,
    const int32_t* cooldown,
    const int32_t* competitor,
    const float* ward_cost,
    const float* tp_gain,
    const float* revival_score,
    const int32_t* raw_counts,
    const float* usage,
    float min_donor_usage,
    int64_t* out_donors,
    int64_t* out_freed,
    int64_t* out_partners,
    float* out_ward_costs,
    int32_t* out_n_splits,
    int32_t* out_n_teleports
) {
    std::vector<uint8_t> used(K, 0);
    std::vector<int32_t> dead_victims;
    dead_victims.reserve(64);

    for (int32_t j = 0; j < K; ++j) {
        if (dead_mask[j]) {
            dead_victims.push_back(j);
            used[j] = 1;
        }
    }

    int32_t n_matched = 0;
    int32_t n_sp = 0;
    int32_t n_tp = 0;
    const int32_t max_total = std::max(1, K / 4);

    // Phase A: Revive genuinely dead slots using highest-distortion healthy donors
    // Prefer donors not in cooldown, then fall back to any healthy donor if dead_victims is large
    if (!dead_victims.empty()) {
        std::vector<int32_t> rev_donors;
        rev_donors.reserve(K);
        for (int32_t j = 0; j < K; ++j) {
            if (!used[j] && usage[j] > 0.0f) {
                rev_donors.push_back(j);
            }
        }
        auto cmp_rev = [&](int32_t a, int32_t b) { return revival_score[a] > revival_score[b]; };
        std::sort(rev_donors.begin(), rev_donors.end(), cmp_rev);
        size_t take_sp = std::min(dead_victims.size(), rev_donors.size());
        for (size_t i = 0; i < take_sp && n_matched < max_total; ++i) {
            int32_t d_id = rev_donors[i];
            int32_t f_id = dead_victims[i];
            used[d_id] = 1;
            out_donors[n_matched] = d_id;
            out_freed[n_matched] = f_id;
            out_partners[n_matched] = -1;
            out_ward_costs[n_matched] = 0.0f;
            ++n_matched;
            ++n_sp;
        }
    }

    // Phase B: Certified Bimodal Live Merge-Split (Theorem 1 + Lemma 1.2)
    if (max_teleports > 0 && n_matched < max_total) {
        std::vector<int32_t> tp_donors;
        tp_donors.reserve(K);
        for (int32_t j = 0; j < K; ++j) {
            if (!used[j] && cooldown[j] == 0 && usage[j] >= min_donor_usage && raw_counts[j] >= 8 && tp_gain[j] > 0.0f) {
                tp_donors.push_back(j);
            }
        }
        if (!tp_donors.empty()) {
            std::sort(tp_donors.begin(), tp_donors.end(), [&](int32_t a, int32_t b) {
                return tp_gain[a] > tp_gain[b];
            });

            std::vector<int32_t> cand_j;
            cand_j.reserve(K);
            for (int32_t j = 0; j < K; ++j) {
                int32_t q = competitor[j];
                if (!used[j] && cooldown[j] == 0 && q >= 0 && q < K && q != j && !used[q] && cooldown[q] == 0) {
                    if (std::isfinite(ward_cost[j])) {
                        cand_j.push_back(j);
                    }
                }
            }
            std::sort(cand_j.begin(), cand_j.end(), [&](int32_t a, int32_t b) {
                return ward_cost[a] < ward_cost[b];
            });

            struct TwinVictim {
                int32_t freed;
                int32_t partner;
                float cost;
            };
            std::vector<TwinVictim> twin_victims;
            twin_victims.reserve(max_teleports);
            for (int32_t j : cand_j) {
                if (static_cast<int32_t>(twin_victims.size()) >= max_teleports) break;
                int32_t q = competitor[j];
                if (used[j] || used[q]) continue;
                twin_victims.push_back({j, q, ward_cost[j]});
                used[j] = 1;
                used[q] = 1;
            }

            size_t v_idx = 0;
            for (int32_t d_id : tp_donors) {
                if (v_idx >= twin_victims.size() || n_matched >= max_total) break;
                if (used[d_id]) continue;  // in case d_id was claimed as a twin victim!
                const auto& v = twin_victims[v_idx];
                if (tp_gain[d_id] <= eta_conf * std::max(v.cost, 1e-8f)) {
                    break;
                }
                used[d_id] = 1;
                out_donors[n_matched] = d_id;
                out_freed[n_matched] = v.freed;
                out_partners[n_matched] = v.partner;
                out_ward_costs[n_matched] = v.cost;
                ++n_matched;
                ++n_tp;
                ++v_idx;
            }
        }
    }

    *out_n_splits = n_sp;
    *out_n_teleports = n_tp;
    return n_matched;
}

// =============================================================================
// OUT-OF-CORE HETEROGENEOUS HOST-RAM ENGINE (Zero-PCIe Theorem 3 Tile Bypass)
// =============================================================================
// Runs on multi-core CPU directly over host-resident tile storage xt_host [P, S, D]:
//   1. Verifies Theorem 3 Condition 1 + Condition 2a/2b (exact zero-error!) per tile in parallel OpenMP;
//   2. For certified bypassed tiles: aggregates EXACT Huygens-Steiner sufficient statistics
//      (counts, raw_counts, sums, SSE, excess grad_norm) directly on host RAM -> ZERO PCIe transfer!
//   3. For active unbypassed tiles ONLY: packs contiguous rows into pinned host staging buffer
//      out_act_xb [m_act * S, D] for async H2D DMA to GPU Tensor Cores.
void out_of_core_filter_and_pack(
    int32_t m_tiles,
    int32_t tile_s,
    int32_t D,
    int32_t K,
    int32_t n_act_ck,
    const int64_t* tile_ids,         // [m_tiles]
    const float* tile_weights,       // [m_tiles] or nullptr (uniform 1.0)
    const float* xt_host,            // [P, tile_s, D] contiguous float32 in Host RAM
    const float* centroids_host,     // [K, D] current exact centroids on Host
    const int64_t* pure_owner,       // [P]
    const float* min_margin,         // [P]
    const float* max_ub,             // [P]
    const float* tile_radii,         // [P]
    const float* tile_var_sum,       // [P]
    const float* noise_floor,        // [P]
    const int32_t* ckpt_slot,        // [P]
    const int32_t* ckpt_gen,         // [P]
    const int32_t* table_ckpt_gen,   // [n_act_ck]
    const float* ck_deltas,          // [n_act_ck, K]
    const uint8_t* ck_is_jump,       // [n_act_ck, K]
    const float* ck_smooth_max,      // [n_act_ck]
    float* grad_norm_host,           // [P] updated in-place for bypassed tiles
    float* out_byp_counts,           // [K] zeroed & filled
    int32_t* out_byp_raw_counts,     // [K] zeroed & filled
    float* out_byp_sums,             // [K, D] zeroed & filled
    float* out_byp_sse,              // [K] zeroed & filled
    float* out_act_xb,               // [m_tiles * tile_s, D] pinned staging output (first m_act*tile_s rows filled)
    int64_t* out_act_tids,           // [m_tiles] (first m_act filled)
    float* out_act_weights,          // [m_tiles] (first m_act filled)
    int32_t* out_m_cert,
    int32_t* out_m_act,
    int64_t* out_extra_evals
) {
    std::memset(out_byp_counts, 0, sizeof(float) * static_cast<size_t>(K));
    std::memset(out_byp_raw_counts, 0, sizeof(int32_t) * static_cast<size_t>(K));
    std::memset(out_byp_sums, 0, sizeof(float) * static_cast<size_t>(K) * static_cast<size_t>(D));
    std::memset(out_byp_sse, 0, sizeof(float) * static_cast<size_t>(K));

    // Pre-extract jumped centroid lists per active checkpoint slot (tiny: ~0..2% of K)
    std::vector<std::vector<int32_t>> jump_lists(std::max(0, n_act_ck));
    for (int32_t s = 0; s < n_act_ck; ++s) {
        const uint8_t* row_j = ck_is_jump + static_cast<size_t>(s) * K;
        for (int32_t k_i = 0; k_i < K; ++k_i) {
            if (row_j[k_i]) jump_lists[s].push_back(k_i);
        }
    }

    std::vector<uint8_t> is_cert(m_tiles, 0);
    std::vector<float> cert_means;
    if (n_act_ck > 0) {
        cert_means.resize(static_cast<size_t>(m_tiles) * D);
    }

    int64_t total_extra = 0;
    const size_t tile_stride = static_cast<size_t>(tile_s) * static_cast<size_t>(D);
    const float inv_s = 1.0f / static_cast<float>(tile_s);

    // Phase 1: Parallel exact Theorem 3 verification + tile-mean computation for Condition-1 survivors
    if (n_act_ck > 0) {
        #pragma omp parallel for schedule(dynamic, 16) reduction(+:total_extra)
        for (int32_t idx = 0; idx < m_tiles; ++idx) {
            int64_t tid = tile_ids[idx];
            int64_t jp = pure_owner[tid];
            int32_t s = ckpt_slot[tid];
            if (jp < 0 || jp >= K || s < 0 || s >= n_act_ck) continue;
            if (ckpt_gen[tid] < 0 || ckpt_gen[tid] != table_ckpt_gen[s]) continue;
            if (ck_is_jump[static_cast<size_t>(s) * K + jp]) continue;

            float d_own = ck_deltas[static_cast<size_t>(s) * K + jp];
            float d_sm = ck_smooth_max[s];
            if (!(min_margin[tid] > (d_own + d_sm + 1e-4f))) continue;

            // Compute exact tile mean mu_p in L1 cache from host RAM
            const float* tile_ptr = xt_host + static_cast<size_t>(tid) * tile_stride;
            float* mu = cert_means.data() + static_cast<size_t>(idx) * D;
            std::memset(mu, 0, sizeof(float) * static_cast<size_t>(D));
            for (int32_t r = 0; r < tile_s; ++r) {
                const float* xr = tile_ptr + static_cast<size_t>(r) * D;
                for (int32_t d_i = 0; d_i < D; ++d_i) {
                    mu[d_i] += xr[d_i];
                }
            }
            for (int32_t d_i = 0; d_i < D; ++d_i) {
                mu[d_i] *= inv_s;
            }

            const auto& jlist = jump_lists[s];
            if (jlist.empty()) {
                is_cert[idx] = 1;
                continue;
            }

            // Condition 2a: ball-radius check against all jumped centroids
            float req_ub = max_ub[tid] + d_own + 1e-4f;
            float min_d_sq = 1e30f;
            for (int32_t jk : jlist) {
                const float* cj = centroids_host + static_cast<size_t>(jk) * D;
                float sq = 0.0f;
                for (int32_t d_i = 0; d_i < D; ++d_i) {
                    float diff = mu[d_i] - cj[d_i];
                    sq += diff * diff;
                }
                if (sq < min_d_sq) min_d_sq = sq;
            }
            total_extra += static_cast<int64_t>(jlist.size());
            float lb_jump = std::sqrt(std::max(0.0f, min_d_sq)) - tile_radii[tid];
            if (lb_jump > req_ub) {
                is_cert[idx] = 1;
                continue;
            }

            // Condition 2b: exact pointwise jump screen in host cache when |J_s| <= K / 8
            if (static_cast<int32_t>(jlist.size()) * 8 <= K) {
                float req_sq = req_ub * req_ub;
                bool ok = true;
                for (int32_t r = 0; r < tile_s && ok; ++r) {
                    const float* xr = tile_ptr + static_cast<size_t>(r) * D;
                    for (int32_t jk : jlist) {
                        const float* cj = centroids_host + static_cast<size_t>(jk) * D;
                        float sq = 0.0f;
                        for (int32_t d_i = 0; d_i < D; ++d_i) {
                            float diff = xr[d_i] - cj[d_i];
                            sq += diff * diff;
                        }
                        if (sq <= req_sq) {
                            ok = false;
                            break;
                        }
                    }
                }
                total_extra += static_cast<int64_t>(tile_s) * static_cast<int64_t>(jlist.size());
                if (ok) {
                    is_cert[idx] = 1;
                }
            }
        }
    }

    // Phase 2: Partition into bypassed vs active indices
    std::vector<int32_t> cert_idxs;
    std::vector<int32_t> act_idxs;
    cert_idxs.reserve(m_tiles);
    act_idxs.reserve(m_tiles);
    for (int32_t idx = 0; idx < m_tiles; ++idx) {
        if (is_cert[idx]) {
            cert_idxs.push_back(idx);
        } else {
            act_idxs.push_back(idx);
        }
    }
    const int32_t m_cert = static_cast<int32_t>(cert_idxs.size());
    const int32_t m_act = static_cast<int32_t>(act_idxs.size());

    // Phase 3a: Parallel OpenMP aggregation of EXACT Huygens-Steiner stats for bypassed tiles (ZERO PCIe!)
    if (m_cert > 0) {
        const size_t kd = static_cast<size_t>(K) * static_cast<size_t>(D);
        int n_threads = 1;
        #ifdef _OPENMP
        n_threads = (m_cert >= 64) ? std::min(omp_get_max_threads(), 8) : 1;
        #endif
        if (n_threads <= 1) {
            for (int32_t ci = 0; ci < m_cert; ++ci) {
                int32_t idx = cert_idxs[ci];
                int64_t tid = tile_ids[idx];
                int64_t jp = pure_owner[tid];
                float w_sc = (tile_weights != nullptr) ? tile_weights[idx] : 1.0f;
                float wc_pts = w_sc * static_cast<float>(tile_s);
                const float* mu = cert_means.data() + static_cast<size_t>(idx) * D;
                const float* c_own = centroids_host + static_cast<size_t>(jp) * D;
                float* sum_row = out_byp_sums + static_cast<size_t>(jp) * D;
                float sq_mc = 0.0f;
                for (int32_t d_i = 0; d_i < D; ++d_i) {
                    float diff = mu[d_i] - c_own[d_i];
                    sq_mc += diff * diff;
                    sum_row[d_i] += wc_pts * mu[d_i];
                }
                out_byp_counts[jp] += wc_pts;
                out_byp_raw_counts[jp] += tile_s;
                out_byp_sse[jp] += w_sc * (tile_var_sum[tid] + static_cast<float>(tile_s) * sq_mc);
                float exc_gn = static_cast<float>(tile_s) * std::sqrt(std::max(0.0f, sq_mc)) - 1.25f * noise_floor[tid];
                grad_norm_host[tid] = exc_gn > 0.0f ? exc_gn : 0.0f;
            }
        } else {
            std::vector<std::vector<float>> tl_cnt(n_threads, std::vector<float>(K, 0.0f));
            std::vector<std::vector<int32_t>> tl_raw(n_threads, std::vector<int32_t>(K, 0));
            std::vector<std::vector<float>> tl_sse(n_threads, std::vector<float>(K, 0.0f));
            std::vector<std::vector<float>> tl_sum(n_threads, std::vector<float>(kd, 0.0f));
            #pragma omp parallel num_threads(n_threads)
            {
                int tid_omp = 0;
                #ifdef _OPENMP
                tid_omp = omp_get_thread_num();
                #endif
                float* l_cnt = tl_cnt[tid_omp].data();
                int32_t* l_raw = tl_raw[tid_omp].data();
                float* l_sse = tl_sse[tid_omp].data();
                float* l_sum = tl_sum[tid_omp].data();
                #pragma omp for schedule(static)
                for (int32_t ci = 0; ci < m_cert; ++ci) {
                    int32_t idx = cert_idxs[ci];
                    int64_t tid = tile_ids[idx];
                    int64_t jp = pure_owner[tid];
                    float w_sc = (tile_weights != nullptr) ? tile_weights[idx] : 1.0f;
                    float wc_pts = w_sc * static_cast<float>(tile_s);
                    const float* mu = cert_means.data() + static_cast<size_t>(idx) * D;
                    const float* c_own = centroids_host + static_cast<size_t>(jp) * D;
                    float* sum_row = l_sum + static_cast<size_t>(jp) * D;
                    float sq_mc = 0.0f;
                    for (int32_t d_i = 0; d_i < D; ++d_i) {
                        float diff = mu[d_i] - c_own[d_i];
                        sq_mc += diff * diff;
                        sum_row[d_i] += wc_pts * mu[d_i];
                    }
                    l_cnt[jp] += wc_pts;
                    l_raw[jp] += tile_s;
                    l_sse[jp] += w_sc * (tile_var_sum[tid] + static_cast<float>(tile_s) * sq_mc);
                    float exc_gn = static_cast<float>(tile_s) * std::sqrt(std::max(0.0f, sq_mc)) - 1.25f * noise_floor[tid];
                    grad_norm_host[tid] = exc_gn > 0.0f ? exc_gn : 0.0f;
                }
            }
            #pragma omp parallel for schedule(static) num_threads(n_threads)
            for (int32_t j = 0; j < K; ++j) {
                float c_acc = 0.0f, s_acc = 0.0f;
                int32_t r_acc = 0;
                float* dst_row = out_byp_sums + static_cast<size_t>(j) * D;
                for (int t = 0; t < n_threads; ++t) {
                    if (tl_raw[t][j] == 0) continue;
                    c_acc += tl_cnt[t][j];
                    r_acc += tl_raw[t][j];
                    s_acc += tl_sse[t][j];
                    const float* src_row = tl_sum[t].data() + static_cast<size_t>(j) * D;
                    for (int32_t d_i = 0; d_i < D; ++d_i) dst_row[d_i] += src_row[d_i];
                }
                out_byp_counts[j] = c_acc;
                out_byp_raw_counts[j] = r_acc;
                out_byp_sse[j] = s_acc;
            }
        }
    }
    total_extra += static_cast<int64_t>(m_cert);

    // Phase 3b: Parallel memcpy of ONLY active unbypassed tiles into pinned staging buffer!
    const size_t tile_bytes = tile_stride * sizeof(float);
    #pragma omp parallel for schedule(static) if(m_act >= 16)
    for (int32_t ai = 0; ai < m_act; ++ai) {
        int32_t idx = act_idxs[ai];
        int64_t tid = tile_ids[idx];
        out_act_tids[ai] = tid;
        out_act_weights[ai] = (tile_weights != nullptr) ? tile_weights[idx] : 1.0f;
        std::memcpy(
            out_act_xb + static_cast<size_t>(ai) * tile_stride,
            xt_host + static_cast<size_t>(tid) * tile_stride,
            tile_bytes
        );
    }

    *out_m_cert = m_cert;
    *out_m_act = m_act;
    *out_extra_evals = total_extra;
}

// Parallel 24-core OpenMP host tile builder:
// Single DDR5-bandwidth pass that gathers x_cpu[order] into contiguous xt_host [P, S, D]
// while simultaneously computing exact tile_means [P, D], tile_var_sum [P], and tile_radii [P]!
void build_host_tiles_omp(
    int32_t P,
    int32_t tile_s,
    int32_t D,
    const float* x_cpu,          // [n, D]
    const int64_t* order,        // [P * tile_s]
    float* out_xt_host,          // [P, tile_s, D]
    float* out_tile_means,       // [P, D]
    float* out_tile_var_sum,     // [P]
    float* out_tile_radii        // [P]
) {
    const size_t tile_stride = static_cast<size_t>(tile_s) * static_cast<size_t>(D);
    const size_t row_bytes = static_cast<size_t>(D) * sizeof(float);
    const float inv_s = 1.0f / static_cast<float>(tile_s);

    #pragma omp parallel for schedule(static)
    for (int32_t p = 0; p < P; ++p) {
        float* dst_tile = out_xt_host + static_cast<size_t>(p) * tile_stride;
        float* mu = out_tile_means + static_cast<size_t>(p) * D;
        std::memset(mu, 0, row_bytes);

        const int64_t* ord_p = order + static_cast<size_t>(p) * tile_s;
        for (int32_t r = 0; r < tile_s; ++r) {
            const float* src_row = x_cpu + static_cast<size_t>(ord_p[r]) * D;
            float* dst_row = dst_tile + static_cast<size_t>(r) * D;
            std::memcpy(dst_row, src_row, row_bytes);
            for (int32_t d_i = 0; d_i < D; ++d_i) {
                mu[d_i] += src_row[d_i];
            }
        }
        for (int32_t d_i = 0; d_i < D; ++d_i) {
            mu[d_i] *= inv_s;
        }

        float var_sum = 0.0f;
        float max_sq = 0.0f;
        for (int32_t r = 0; r < tile_s; ++r) {
            const float* dst_row = dst_tile + static_cast<size_t>(r) * D;
            float sq = 0.0f;
            for (int32_t d_i = 0; d_i < D; ++d_i) {
                float diff = dst_row[d_i] - mu[d_i];
                sq += diff * diff;
            }
            var_sum += sq;
            if (sq > max_sq) max_sq = sq;
        }
        out_tile_var_sum[p] = var_sum;
        out_tile_radii[p] = std::sqrt(std::max(0.0f, max_sq));
    }
}

}  // extern "C"
