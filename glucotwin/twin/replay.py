"""Deterministic replay of a patient's stored readings through the twin.

The simulated clock advances in fixed steps (default 5 minutes). On each step,
every stored reading with a timestamp at or before the clock is fed to the twin
in time order, then the twin's freshness is recomputed at the clock. Gaps in the
stored data therefore show up as stale periods, exactly as they would live.

Playback speed is a number of steps per tick; how often ticks happen (wall-clock
pacing) is up to the UI and does not affect results. The same sequence of calls
always produces the same twin states and forecasts.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal

import pandas as pd

from glucotwin import repository
from glucotwin.config import CGM_SAMPLE_INTERVAL_MIN
from glucotwin.db import connect
from glucotwin.twin.service import IngestOutcome, TwinService

ReplayStatus = Literal["ready", "playing", "paused", "finished"]


@dataclass
class StepResult:
    clock: datetime
    outcomes: list[IngestOutcome]
    freshness: str


class ReplaySession:
    def __init__(
        self,
        service: TwinService,
        patient_id: str,
        *,
        step_minutes: int = CGM_SAMPLE_INTERVAL_MIN,
        speed: int = 1,
        restore: bool = True,
    ) -> None:
        if step_minutes < 1:
            raise ValueError("step_minutes must be at least 1")
        self.service = service
        self.patient_id = patient_id
        self.step_minutes = step_minutes
        self.speed = max(1, int(speed))
        conn = connect(service.db_path)
        try:
            frame = repository.get_observations(conn, patient_id)
        finally:
            conn.close()
        self.timeline: pd.DataFrame = frame[["timestamp", "glucose_mg_dl", "original_unit"]].reset_index(drop=True)
        self.status: ReplayStatus = "ready" if len(self.timeline) else "finished"
        self.position = 0
        self.clock: datetime | None = self._start_clock()
        self.last_outcomes: list[IngestOutcome] = []
        self._lock = threading.RLock()
        if restore:
            self._restore_from_twin_state()

    def _restore_from_twin_state(self) -> None:
        """Continue from a persisted twin state instead of re-feeding processed readings."""
        conn = connect(self.service.db_path)
        try:
            saved = repository.get_twin_state(conn, self.patient_id)
        finally:
            conn.close()
        if saved is None or saved["head_timestamp"] is None or self.timeline.empty:
            return
        head = pd.Timestamp(saved["head_timestamp"])
        self.position = int((self.timeline["timestamp"] <= head).sum())
        self.clock = max(saved["twin_clock"], saved["head_timestamp"])
        self.status = "finished" if self.position >= self.total else "paused"

    # -- helpers --------------------------------------------------------------------

    def _start_clock(self) -> datetime | None:
        if self.timeline.empty:
            return None
        return self.timeline["timestamp"].iloc[0].to_pydatetime() - timedelta(minutes=self.step_minutes)

    @property
    def start(self) -> datetime | None:
        return None if self.timeline.empty else self.timeline["timestamp"].iloc[0].to_pydatetime()

    @property
    def end(self) -> datetime | None:
        return None if self.timeline.empty else self.timeline["timestamp"].iloc[-1].to_pydatetime()

    @property
    def total(self) -> int:
        return len(self.timeline)

    @property
    def progress(self) -> float:
        return self.position / self.total if self.total else 1.0

    # -- controls ---------------------------------------------------------------------

    def play(self) -> None:
        if self.status != "finished":
            self.status = "playing"

    def pause(self) -> None:
        if self.status == "playing":
            self.status = "paused"

    def resume(self) -> None:
        if self.status == "paused":
            self.status = "playing"

    def reset(self, *, clear_predictions: bool = False) -> None:
        with self._lock:
            self._reset(clear_predictions)

    def _reset(self, clear_predictions: bool) -> None:
        self.service.reset(self.patient_id, clear_predictions=clear_predictions)
        self.position = 0
        self.clock = self._start_clock()
        self.status = "ready" if self.total else "finished"
        self.last_outcomes = []

    def set_speed(self, speed: int) -> None:
        self.speed = max(1, int(speed))

    def step(self, n_steps: int = 1) -> list[StepResult]:
        """Advance the simulated clock by n_steps * step_minutes, feeding due readings."""
        with self._lock:
            return self._step(n_steps)

    def _step(self, n_steps: int) -> list[StepResult]:
        results: list[StepResult] = []
        for _ in range(max(0, int(n_steps))):
            if self.position >= self.total or self.clock is None:
                self.status = "finished"
                break
            self.clock = self.clock + timedelta(minutes=self.step_minutes)
            outcomes: list[IngestOutcome] = []
            while self.position < self.total:
                row = self.timeline.iloc[self.position]
                ts = row["timestamp"].to_pydatetime()
                if ts > self.clock:
                    break
                outcomes.append(
                    self.service.ingest_reading(
                        self.patient_id, ts, float(row["glucose_mg_dl"]), now=self.clock,
                        original_unit=str(row["original_unit"]), source="twin:replay",
                    )
                )
                self.position += 1
            freshness = self.service.advance_clock(self.patient_id, self.clock)
            results.append(StepResult(self.clock, outcomes, freshness))
            self.last_outcomes = outcomes or self.last_outcomes
        if self.position >= self.total:
            self.status = "finished"
        return results

    def tick(self) -> list[StepResult]:
        """One playback tick: `speed` steps if playing, nothing otherwise."""
        if self.status != "playing":
            return []
        return self.step(self.speed)

    def seek_to(self, target: datetime) -> list[StepResult]:
        """Fast-forward (processing every reading on the way) until the clock reaches target."""
        if self.clock is None or target <= self.clock:
            return []
        n = int((target - self.clock) / timedelta(minutes=self.step_minutes))
        return self.step(n)
