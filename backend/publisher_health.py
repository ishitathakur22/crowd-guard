"""Small public projection of a publisher's metric-depth worker health."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


Counter = Annotated[int, Field(strict=True, ge=0, le=2**31 - 1)]
Device = Annotated[str, Field(pattern=r"^(cpu|cuda:[0-9]{1,9})$")]


class PublisherDepthHealth(BaseModel):
    """Allow only known states, device labels, and bounded numeric diagnostics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["compare", "screen", "fuse"]
    status: Literal["pending", "ready", "degraded", "unavailable"]
    device: Device | None = None
    frames_sampled: Counter = 0
    frames_timed_out: Counter = 0
    worker_restarts: Counter = 0
    worker_recoveries: Counter = 0
    worker_timeouts: Counter = 0
    worker_failures: Counter = 0
    worker_retry_in_sec: FiniteFloat = Field(default=0, strict=True, ge=0, le=8)

    @classmethod
    def from_capture_status(cls, status):
        return cls.model_validate({name: status[name] for name in cls.model_fields if name in status})
