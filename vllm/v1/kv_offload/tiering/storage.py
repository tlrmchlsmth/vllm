# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable
from typing import TYPE_CHECKING, ClassVar

from vllm.logger import init_logger
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentContext,
    SecondaryTierManager,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)


class StorageTier(SecondaryTierManager):
    """Filesystem and object storage share lookup verdicts and store events."""

    medium: ClassVar[Medium | None] = Medium.STORAGE
    supports_kv_regions: ClassVar[bool] = True
    _lookup_manager: AsyncLookupManager

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: ParentContext,
        tier_type: str,
        backpressure_detector: BackpressureDetector | None,
        access_mode: OffloadAccessMode | str,
        enable_kv_events: bool,
        locality: str | None,
        root_dir: str,
    ) -> None:
        super().__init__(
            offloading_spec, parent_ctx, tier_type, backpressure_detector, access_mode
        )
        self.locality = Locality(locality) if locality is not None else None

        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )
        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )
        self._store_jobs: dict[JobId, TransferJob] = {}
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    def _finish_job(self, result: JobResult) -> None:
        job = self._store_jobs.pop(result.job_id, None)
        if result.success and job is not None:
            self._lookup_manager.mark_present(job.keys)
            if self.events is not None and job.keys:
                keys = list(job.keys)
                self.events.append(
                    OffloadingEvent(
                        keys=keys,
                        medium=Medium.STORAGE,
                        removed=False,
                        locality=self.locality,
                        req_id=job.req_context.req_id,
                        positions=[
                            job.req_context.get_offload_key_position(k) for k in keys
                        ],
                    )
                )
        load_keys = self._load_job_keys.pop(result.job_id, None)
        if load_keys is not None and not result.success:
            successful = set(result.successful_keys or ())
            failed = [k for k in load_keys if k not in successful]
            self._lookup_manager.mark_miss(failed)

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()
