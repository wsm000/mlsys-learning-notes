"""Task5 experiment: FP8 (e4m3) KV-cache with an *unfused* dequantization read path.

Storage path : k/v -> per-(token, kv_head) dynamic scale -> torch.float8_e4m3fn pool
Read    path : gather the pages referenced by this step -> dequant to a single-layer
               bf16 "staging" pool -> rebuild a page table pointing at the staging
               pool -> call the original bf16 attention kernel.

The staging pool is allocated once and reused by every transformer layer, which is
exactly the per-layer read amplification of an unfused dequantization: the bf16
attention kernel still streams num_layers x context bytes out of the staging
buffer each step, on top of the fp8 stream.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.env import ENV
from minisgl.kvcache.mha_pool import FP8MHAKVCache, MHAKVCache
from minisgl.utils import init_logger

from .base import BaseAttnBackend, BaseAttnMetadata, HybridBackend

if TYPE_CHECKING:
    pass

logger = init_logger(__name__)


class StagingKVCachePool(MHAKVCache):
    """Single-layer bf16 scratch pool that the *original* attention kernel reads.

    store_kv is a no-op: FP8KVBackend writes the dequantized values itself.
    layer_id is ignored on purpose (one scratch region shared by all layers).
    """

    def __init__(self, num_kv_heads: int, head_dim: int, num_slots: int, device: torch.device):
        super().__init__(
            num_kv_heads=num_kv_heads,
            num_layers=1,
            head_dim=head_dim,
            num_pages=num_slots,
            page_size=1,
            dtype=torch.bfloat16,
            device=device,
        )
        self._num_slots = num_slots
        self._local_heads = self._kv_buffer.shape[-2]
        self._head_dim = head_dim
        self._slot_shape = (num_slots, self._local_heads, head_dim)

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[0]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[0]

    def k_slots(self) -> torch.Tensor:
        return self._k_buffer[0].view(self._slot_shape)

    def v_slots(self) -> torch.Tensor:
        return self._v_buffer[0].view(self._slot_shape)

    def store_kv(self, k, v, out_loc, layer_id) -> None:
        return None


def _leaf_backends(backend: BaseAttnBackend):
    if isinstance(backend, HybridBackend):
        yield from _leaf_backends(backend.prefill_backend)
        yield from _leaf_backends(backend.decode_backend)
    else:
        yield backend


class FP8KVBackend(BaseAttnBackend):
    """Wraps any bf16 attention backend and serves it from an FP8 KV cache."""

    def __init__(self, inner: BaseAttnBackend, qpool: FP8MHAKVCache) -> None:
        ctx = get_global_ctx()
        self.inner = inner
        self.qpool = qpool
        self.native = bool(ENV.KV_FP8_NATIVE.value)
        self.real_page_table = ctx.page_table
        self.num_slots_total = qpool.num_pages * qpool.page_size
        self.remap = torch.zeros(self.num_slots_total + 2, dtype=torch.int32, device=qpool.device)
        self.staging = None
        self.staging_page_table = None
        self.live_src = None
        self.live_dst = None
        self.max_staging = 0
        self.dequant_calls = 0
        if not self.native:
            self.max_staging = int(ENV.KV_FP8_STAGING_TOKENS.value)
            self.staging = StagingKVCachePool(
                num_kv_heads=qpool.num_kv_heads_total,
                head_dim=qpool.head_dim,
                num_slots=self.max_staging,
                device=qpool.device,
            )
            self.staging_page_table = torch.zeros_like(self.real_page_table)
            for leaf in _leaf_backends(inner):
                leaf.kvcache = self.staging
        else:
            for leaf in _leaf_backends(inner):
                leaf.kvcache = qpool
        logger.info_rank0(
            "FP8 KV cache enabled: native=%s staging_slots=%d kv_pages=%d"
            % (self.native, self.max_staging, qpool.num_pages)
        )
        if self.staging is not None:
            s_bytes = self.staging.k_slots().numel() * 2 * 2  # K + V, bf16
            logger.info_rank0(
                "FP8 KV staging pool: %.1f MiB bf16 (one layer, reused by all layers)"
                % (s_bytes / (1 << 20))
            )


    def prepare_metadata(self, batch: Batch) -> None:
        if self.native:
            self.inner.prepare_metadata(batch)
            return
        assert self.staging is not None and self.staging_page_table is not None
        rt = self.real_page_table
        phys = torch.cat([rt[req.table_idx, : req.device_len] for req in batch.padded_reqs])
        uniq = torch.unique(phys)
        n = int(uniq.numel())
        if n > self.max_staging:
            raise RuntimeError(
                "FP8 KV staging pool too small: need %d slots, have %d; "
                "raise MINISGL_KV_FP8_STAGING_TOKENS" % (n, self.max_staging)
            )
        dst = torch.arange(n, dtype=torch.int32, device=self.qpool.device)
        self.remap.zero_()
        self.remap[uniq] = dst
        for req in batch.padded_reqs:
            dl = req.device_len
            self.staging_page_table[req.table_idx, :dl] = self.remap[rt[req.table_idx, :dl]]
        self.live_src, self.live_dst = uniq, dst
        ctx = get_global_ctx()
        real = ctx.page_table
        ctx.page_table = self.staging_page_table
        try:
            self.inner.prepare_metadata(batch)
        finally:
            ctx.page_table = real


    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        self.qpool.store_kv(k, v, batch.out_loc, layer_id)
        if not self.native:
            self._dequant_layer(layer_id)
        return self.inner.forward(q, k, v, layer_id, batch)

    def _dequant_layer(self, layer_id: int) -> None:
        assert self.staging is not None
        if self.live_src is None or self.live_dst is None:
            return
        self.qpool.dequant_to(
            layer_id,
            src=self.live_src,
            dst=self.live_dst,
            dst_k=self.staging.k_slots(),
            dst_v=self.staging.v_slots(),
        )
        self.dequant_calls += 1


    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        raise RuntimeError(
            "FP8KVBackend: the unfused gather/dequant/remap path rewrites the page table "
            "and the flashinfer plan every step, so it cannot be captured into a CUDA graph; "
            "re-run with --cuda-graph-max-bs 0"
        )

    def prepare_for_capture(self, batch: Batch) -> None:
        raise RuntimeError("FP8KVBackend: CUDA graph capture unsupported (unfused dequant)")

    def prepare_for_replay(self, batch: Batch) -> None:
        raise RuntimeError("FP8KVBackend: CUDA graph replay unsupported (unfused dequant)")


def wrap_fp8kv_backend(inner: BaseAttnBackend) -> BaseAttnBackend:
    qpool = get_global_ctx().kv_cache
    if not isinstance(qpool, FP8MHAKVCache):
        raise RuntimeError(
            "MINISGL_KV_FP8=1 needs the FP8 KV pool; create_kvcache_pool dispatch is wrong"
        )
    return FP8KVBackend(inner, qpool)
