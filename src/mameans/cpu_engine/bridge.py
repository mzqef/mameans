from __future__ import annotations

import ctypes
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np


class HeteroCPUEngine:
    """GIL-free C++17 / OpenMP heterogeneous control engine for MA-Means.

    Compiles `_hetero_core.cpp` once with `-O3 -march=native -fopenmp` and executes
    memory-table lookups, Neyman importance sampling, Drift-Certificate screening,
    and Huygens-Ward matching on a background OS thread concurrently with GPU kernels.
    """

    def __init__(self) -> None:
        src_dir = Path(__file__).resolve().parent
        cpp_path = src_dir / "_hetero_core.cpp"
        so_path = src_dir / "_hetero_core.so"

        if not so_path.exists() or cpp_path.stat().st_mtime > so_path.stat().st_mtime:
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-march=native",
                    "-fopenmp",
                    "-shared",
                    "-fPIC",
                    "-std=c++17",
                    str(cpp_path),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )

        self.lib = ctypes.CDLL(str(so_path))  # Releases Python GIL automatically on call!

        self.lib.plan_neyman_only_batch.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.plan_neyman_only_batch.restype = None

        self.lib.plan_neyman_and_bypass_batch.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        self.lib.plan_neyman_and_bypass_batch.restype = None

        self.lib.match_ward_surgery.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.match_ward_surgery.restype = ctypes.c_int32

        self.lib.out_of_core_filter_and_pack.argtypes = [
            ctypes.c_int32,  # m_tiles
            ctypes.c_int32,  # tile_s
            ctypes.c_int32,  # D
            ctypes.c_int32,  # K
            ctypes.c_int32,  # n_act_ck
            ctypes.c_void_p,  # tile_ids
            ctypes.c_void_p,  # tile_weights (or 0)
            ctypes.c_void_p,  # xt_host
            ctypes.c_void_p,  # centroids_host
            ctypes.c_void_p,  # pure_owner
            ctypes.c_void_p,  # min_margin
            ctypes.c_void_p,  # max_ub
            ctypes.c_void_p,  # tile_radii
            ctypes.c_void_p,  # tile_var_sum
            ctypes.c_void_p,  # noise_floor
            ctypes.c_void_p,  # ckpt_slot
            ctypes.c_void_p,  # ckpt_gen
            ctypes.c_void_p,  # table_ckpt_gen
            ctypes.c_void_p,  # ck_deltas
            ctypes.c_void_p,  # ck_is_jump
            ctypes.c_void_p,  # ck_smooth_max
            ctypes.c_void_p,  # grad_norm_host
            ctypes.c_void_p,  # out_byp_counts
            ctypes.c_void_p,  # out_byp_raw_counts
            ctypes.c_void_p,  # out_byp_sums
            ctypes.c_void_p,  # out_byp_sse
            ctypes.c_void_p,  # out_act_xb
            ctypes.c_void_p,  # out_act_tids
            ctypes.c_void_p,  # out_act_weights
            ctypes.POINTER(ctypes.c_int32),  # out_m_cert
            ctypes.POINTER(ctypes.c_int32),  # out_m_act
            ctypes.POINTER(ctypes.c_int64),  # out_extra_evals
        ]
        self.lib.out_of_core_filter_and_pack.restype = None

        self.lib.build_host_tiles_omp.argtypes = [
            ctypes.c_int32,  # P
            ctypes.c_int32,  # tile_s
            ctypes.c_int32,  # D
            ctypes.c_void_p,  # x_cpu
            ctypes.c_void_p,  # order
            ctypes.c_void_p,  # out_xt_host
            ctypes.c_void_p,  # out_tile_means
            ctypes.c_void_p,  # out_tile_var_sum
            ctypes.c_void_p,  # out_tile_radii
        ]
        self.lib.build_host_tiles_omp.restype = None

        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mameans-cpu-ctrl")

    def plan_batch_sync(
        self,
        grad_norm: np.ndarray,
        pure_owner: np.ndarray,
        min_margin: np.ndarray,
        ckpt_slot: np.ndarray,
        ckpt_gen: np.ndarray,
        table_ckpt_gen: np.ndarray,
        ckpt_deltas: np.ndarray,
        ckpt_smooth_max: np.ndarray,
        b_tiles: int,
        eps_u: float,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = grad_norm.shape[0]
        num_ckpts, k = ckpt_deltas.shape
        take = min(b_tiles, p)
        out_ids = np.empty(take, dtype=np.int64)
        out_w = np.empty(take, dtype=np.float32)
        out_pass = np.empty(take, dtype=np.uint8)

        self.lib.plan_neyman_and_bypass_batch(
            p,
            take,
            k,
            num_ckpts,
            float(eps_u),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            grad_norm.ctypes.data,
            pure_owner.ctypes.data,
            min_margin.ctypes.data,
            ckpt_slot.ctypes.data,
            ckpt_gen.ctypes.data,
            table_ckpt_gen.ctypes.data,
            ckpt_deltas.ctypes.data,
            ckpt_smooth_max.ctypes.data,
            out_ids.ctypes.data,
            out_w.ctypes.data,
            out_pass.ctypes.data,
        )
        return out_ids, out_w, out_pass

    def submit_plan_batch_async(self, *args) -> Future:
        return self._executor.submit(self.plan_batch_sync, *args)

    def plan_neyman_only_sync(
        self,
        grad_norm: np.ndarray,
        b_tiles: int,
        eps_u: float,
        seed: int,
        copy_event=None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if copy_event is not None:
            copy_event.synchronize()
        p = grad_norm.shape[0]
        take = min(b_tiles, p)
        out_ids = np.empty(take, dtype=np.int64)
        out_w = np.empty(take, dtype=np.float32)
        self.lib.plan_neyman_only_batch(
            p,
            take,
            float(eps_u),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            grad_norm.ctypes.data,
            out_ids.ctypes.data,
            out_w.ctypes.data,
        )
        return out_ids, out_w

    def submit_plan_neyman_async(self, *args) -> Future:
        return self._executor.submit(self.plan_neyman_only_sync, *args)

    def match_surgery(
        self,
        dead_mask: np.ndarray,
        cooldown: np.ndarray,
        competitor: np.ndarray,
        ward_cost: np.ndarray,
        tp_gain: np.ndarray,
        revival_score: np.ndarray,
        raw_counts: np.ndarray,
        usage: np.ndarray,
        max_teleports: int,
        eta_conf: float,
        min_donor_usage: float,
        copy_event=None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
        if copy_event is not None:
            copy_event.synchronize()
        k = dead_mask.shape[0]
        cap = max(1, k // 4)
        out_donors = np.empty(cap, dtype=np.int64)
        out_freed = np.empty(cap, dtype=np.int64)
        out_partners = np.empty(cap, dtype=np.int64)
        out_costs = np.empty(cap, dtype=np.float32)
        n_sp = ctypes.c_int32(0)
        n_tp = ctypes.c_int32(0)

        n_m = self.lib.match_ward_surgery(
            k,
            int(max_teleports),
            float(eta_conf),
            dead_mask.ctypes.data,
            cooldown.ctypes.data,
            competitor.ctypes.data,
            ward_cost.ctypes.data,
            tp_gain.ctypes.data,
            revival_score.ctypes.data,
            raw_counts.ctypes.data,
            usage.ctypes.data,
            float(min_donor_usage),
            out_donors.ctypes.data,
            out_freed.ctypes.data,
            out_partners.ctypes.data,
            out_costs.ctypes.data,
            ctypes.byref(n_sp),
            ctypes.byref(n_tp),
        )
        return (
            out_donors[:n_m],
            out_freed[:n_m],
            out_partners[:n_m],
            out_costs[:n_m],
            int(n_sp.value),
            int(n_tp.value),
        )

    def submit_match_surgery_from_packs_async(
        self,
        f_pack: np.ndarray,
        i_pack: np.ndarray,
        allow_teleport: bool,
        max_teleports: int,
        eta_conf: float,
        copy_event=None,
    ) -> Future:
        def _worker():
            if copy_event is not None:
                copy_event.synchronize()
            mean_u = float(f_pack[0].mean())
            dead_u8 = np.ascontiguousarray(i_pack[3].astype(np.uint8))
            if dead_u8.sum() == 0 and not (allow_teleport and max_teleports > 0):
                empty_i = np.empty(0, dtype=np.int64)
                empty_f = np.empty(0, dtype=np.float32)
                return empty_i, empty_i, empty_i, empty_f, 0, 0
            return self.match_surgery(
                dead_mask=dead_u8,
                cooldown=np.ascontiguousarray(i_pack[0]),
                competitor=np.ascontiguousarray(i_pack[1]),
                ward_cost=np.ascontiguousarray(f_pack[1]),
                tp_gain=np.ascontiguousarray(f_pack[2]),
                revival_score=np.ascontiguousarray(f_pack[3]),
                raw_counts=np.ascontiguousarray(i_pack[2]),
                usage=np.ascontiguousarray(f_pack[0]),
                max_teleports=max_teleports if allow_teleport else 0,
                eta_conf=eta_conf,
                min_donor_usage=0.15 * mean_u,
            )

        return self._executor.submit(_worker)

    def out_of_core_filter_and_pack(
        self,
        tile_ids: np.ndarray,
        tile_weights: np.ndarray | None,
        xt_host: np.ndarray,
        centroids_host: np.ndarray,
        pure_owner: np.ndarray,
        min_margin: np.ndarray,
        max_ub: np.ndarray,
        tile_radii: np.ndarray,
        tile_var_sum: np.ndarray,
        noise_floor: np.ndarray,
        ckpt_slot: np.ndarray,
        ckpt_gen: np.ndarray,
        table_ckpt_gen: np.ndarray,
        ck_deltas: np.ndarray,
        ck_is_jump: np.ndarray,
        ck_smooth_max: np.ndarray,
        grad_norm_host: np.ndarray,
        out_byp_counts: np.ndarray,
        out_byp_raw_counts: np.ndarray,
        out_byp_sums: np.ndarray,
        out_byp_sse: np.ndarray,
        out_act_xb: np.ndarray,
        out_act_tids: np.ndarray,
        out_act_weights: np.ndarray,
    ) -> tuple[int, int, int]:
        m_tiles = int(tile_ids.shape[0])
        _, tile_s, d = xt_host.shape
        k = int(centroids_host.shape[0])
        n_act_ck = int(ck_deltas.shape[0]) if ck_deltas.size > 0 else 0
        m_cert = ctypes.c_int32(0)
        m_act = ctypes.c_int32(0)
        extra_evals = ctypes.c_int64(0)
        w_ptr = 0 if tile_weights is None else tile_weights.ctypes.data
        self.lib.out_of_core_filter_and_pack(
            m_tiles,
            int(tile_s),
            int(d),
            k,
            n_act_ck,
            tile_ids.ctypes.data,
            w_ptr,
            xt_host.ctypes.data,
            centroids_host.ctypes.data,
            pure_owner.ctypes.data,
            min_margin.ctypes.data,
            max_ub.ctypes.data,
            tile_radii.ctypes.data,
            tile_var_sum.ctypes.data,
            noise_floor.ctypes.data,
            ckpt_slot.ctypes.data,
            ckpt_gen.ctypes.data,
            table_ckpt_gen.ctypes.data if n_act_ck > 0 else 0,
            ck_deltas.ctypes.data if n_act_ck > 0 else 0,
            ck_is_jump.ctypes.data if n_act_ck > 0 else 0,
            ck_smooth_max.ctypes.data if n_act_ck > 0 else 0,
            grad_norm_host.ctypes.data,
            out_byp_counts.ctypes.data,
            out_byp_raw_counts.ctypes.data,
            out_byp_sums.ctypes.data,
            out_byp_sse.ctypes.data,
            out_act_xb.ctypes.data,
            out_act_tids.ctypes.data,
            out_act_weights.ctypes.data,
            ctypes.byref(m_cert),
            ctypes.byref(m_act),
            ctypes.byref(extra_evals),
        )
        return int(m_cert.value), int(m_act.value), int(extra_evals.value)

    def build_host_tiles_omp(
        self,
        x_cpu: np.ndarray,
        order: np.ndarray,
        num_p: int,
        tile_s: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d = int(x_cpu.shape[1])
        out_xt = np.empty((num_p, tile_s, d), dtype=np.float32)
        out_means = np.empty((num_p, d), dtype=np.float32)
        out_vars = np.empty(num_p, dtype=np.float32)
        out_rads = np.empty(num_p, dtype=np.float32)
        self.lib.build_host_tiles_omp(
            int(num_p),
            int(tile_s),
            d,
            x_cpu.ctypes.data,
            order.ctypes.data,
            out_xt.ctypes.data,
            out_means.ctypes.data,
            out_vars.ctypes.data,
            out_rads.ctypes.data,
        )
        return out_xt, out_means, out_vars, out_rads


_GLOBAL_ENGINE: HeteroCPUEngine | None = None


def get_cpu_engine() -> HeteroCPUEngine:
    global _GLOBAL_ENGINE
    if _GLOBAL_ENGINE is None:
        _GLOBAL_ENGINE = HeteroCPUEngine()
    return _GLOBAL_ENGINE
