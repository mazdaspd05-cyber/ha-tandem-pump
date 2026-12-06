"""Pump-reported reservoir readings and the delivery accounting behind the re-anchored estimate.

Pure helpers (no Home Assistant imports) so every fail-safe branch is unit-testable.

Background: Pumping Suspended (event 11) and Pumping Resumed (event 12) carry the insulin
left in the reservoir *as the pump itself reports it*, in whole units. That is the same
figure the pump screen shows. The coordinator uses the newest such reading as an anchor and
subtracts what the pump delivered after it, instead of counting down from the (nominal)
cartridge fill volume for the whole life of the cartridge.

Safety stance (ADR-008, null-not-guess): every helper here returns "no answer" (``None`` or
an error code) rather than a plausible-looking wrong number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from typing import Any, Iterable

# Physical bounds of a t:slim / Mobi cartridge. A reading outside this range is a decode
# fault, never a reservoir level.
RESERVOIR_MIN_UNITS = 0.0
RESERVOIR_MAX_UNITS = 300.0

# The estimate carries a little rounding error (whole-unit readings, 5-minute basal
# segments). A result between -CLAMP_TOLERANCE_UNITS and 0 is reported as 0.0 with
# ``clamped: true`` and the raw value as an attribute. Anything lower is an accounting
# error and is shown as unavailable rather than as a believable "0".
CLAMP_TOLERANCE_UNITS = 1.0

# Highest basal rate the pump can be programmed to (U/hr). Anything above is a decode fault.
MAX_BASAL_RATE_UNITS_PER_HOUR = 30.0

# The first Pumping Resumed after a cartridge load reports the pump's own provisional
# post-load figure. The pump fills that figure in automatically (nobody keys it in), and it
# equals the volume of the Cartridge Filled event; the pump corrects it at the next
# suspend/resume. A first reading inside this window whose value matches the fill volume is
# therefore provisional: it is not used as an anchor.
PROVISIONAL_WINDOW = timedelta(minutes=15)

# Readings are whole units and the fill volume can carry a fraction, so "equals the fill
# volume" means within half a unit.
PROVISIONAL_MATCH_TOLERANCE_UNITS = 0.5

# Estimate status codes (the ``status`` attribute).
STATUS_ANCHORED = "pump_reading"
STATUS_FALLBACK = "cartridge_fill"
STATUS_AWAITING_READING = "awaiting_pump_reading"  # only the provisional post-load figure exists
STATUS_NO_ANCHOR = "no_reading_or_fill"
STATUS_MIXED = "mixed_uploads"
STATUS_MALFORMED = "malformed_events"
STATUS_OUT_OF_RANGE = "out_of_range"

# Reservoir sensor ``status`` while its value is the provisional post-load figure.
STATUS_PROVISIONAL_AFTER_LOAD = "provisional_after_load"


def valid_units(value: Any, *, maximum: float = RESERVOIR_MAX_UNITS) -> float | None:
    """Return ``value`` as a float if it is a finite number in ``[0, maximum]``, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or number < RESERVOIR_MIN_UNITS or number > maximum:
        return None
    return number


MAX_EVENT_SEQ = 0xFFFFFFFF  # the pump's sequence counter is a uint32


def event_seq(evt: dict[str, Any]) -> int | None:
    """Return the event's sequence number if it is a usable uint32, else ``None``."""
    seq = evt.get("seq")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0 or seq > MAX_EVENT_SEQ:
        return None
    return seq


@dataclass(frozen=True)
class ReservoirReading:
    """One pump-reported reservoir level (from a Suspended/Resumed event)."""

    units: float
    seq: int
    timestamp: datetime  # naive pump-local time, as everywhere else in the coordinator
    event_name: str
    sequence_group: Any


@dataclass(frozen=True)
class ReadingSelection:
    """Result of picking the newest usable reading."""

    reading: ReservoirReading | None
    skipped_invalid: int  # newer events that carried an unusable value and were ignored


def _parse_reading(evt: dict[str, Any]) -> ReservoirReading | None:
    """Return the event as a reading, or ``None`` if its sequence number, time or value is unusable."""
    seq = event_seq(evt)
    units = valid_units(evt.get("insulin_amount"))
    timestamp = evt.get("timestamp")
    if seq is None or units is None or not isinstance(timestamp, datetime):
        return None
    return ReservoirReading(
        units=units,
        seq=seq,
        timestamp=timestamp,
        event_name=str(evt.get("event_name", "")),
        sequence_group=evt.get("sequence_group"),
    )


def select_reading(events: Iterable[dict[str, Any]], min_seq: int, exclude_seq: int | None = None) -> ReadingSelection:
    """Pick the newest valid reading with ``seq > min_seq`` (never the one at ``exclude_seq``).

    An event is skipped (and counted) when its sequence number, timestamp or
    ``insulin_amount`` is missing, non-numeric, below 0 or above ``RESERVOIR_MAX_UNITS``.
    A skipped event never produces a number; an older valid reading may be used instead,
    and its own timestamp tells the user how old it is. ``exclude_seq`` keeps the
    provisional post-load reading out of the running.
    """
    best: ReservoirReading | None = None
    skipped = 0
    for evt in events:
        seq = event_seq(evt)
        if seq is not None and (seq <= min_seq or seq == exclude_seq):
            continue
        reading = _parse_reading(evt)
        if reading is None:
            skipped += 1
            continue
        if best is None or reading.seq > best.seq:
            best = reading
    return ReadingSelection(best, skipped)


def first_reading_after_fill(events: Iterable[dict[str, Any]], fill_seq: int) -> ReservoirReading | None:
    """Return the first valid reading (lowest sequence number) after the fill at ``fill_seq``."""
    first: ReservoirReading | None = None
    for evt in events:
        reading = _parse_reading(evt)
        if reading is None or reading.seq <= fill_seq:
            continue
        if first is None or reading.seq < first.seq:
            first = reading
    return first


def is_provisional(first: ReservoirReading | None, fill_time: Any, fill_volume: float) -> bool:
    """True if ``first`` (the first reading after a fill) is the pump's provisional post-load figure.

    It is provisional when

    * it happened ``0 .. PROVISIONAL_WINDOW`` after the fill, and
    * its value equals ``fill_volume`` (within ``PROVISIONAL_MATCH_TOLERANCE_UNITS``), or the
      fill volume is unknown (``<= 0``), in which case "equals the fill" cannot be ruled out
      and the reading is treated as provisional rather than trusted.

    Any later reading is real, including one that happens to equal the fill amount. Without a
    usable fill time nothing is classified (and nothing is provisional).
    """
    if first is None or not isinstance(fill_time, datetime):
        return False
    age = first.timestamp - fill_time
    if age < timedelta(0) or age > PROVISIONAL_WINDOW:
        return False
    return fill_volume <= 0 or abs(first.units - fill_volume) <= PROVISIONAL_MATCH_TOLERANCE_UNITS


def find_provisional_reading(
    events: Iterable[dict[str, Any]],
    fill_seq: int,
    fill_time: Any,
    fill_volume: float,
) -> ReservoirReading | None:
    """Return the provisional post-load reading of the cartridge filled at ``fill_seq``, if any."""
    first = first_reading_after_fill(events, fill_seq)
    return first if is_provisional(first, fill_time, fill_volume) else None


@dataclass(frozen=True)
class Deliveries:
    """Insulin that left the reservoir after a given sequence number."""

    bolus: float = 0.0
    basal: float = 0.0
    prime: float = 0.0
    max_seq: int = 0
    error: str | None = None  # set => the totals must not be used

    @property
    def total(self) -> float:
        """Bolus + basal + prime."""
        return self.bolus + self.basal + self.prime


def _bad(after_seq: int, error: str) -> Deliveries:
    return Deliveries(max_seq=after_seq, error=error)


def _sum_bolus(events: Iterable[dict[str, Any]], after_seq: int) -> tuple[float, int] | str:
    total = 0.0
    max_seq = after_seq
    for evt in events:
        seq = event_seq(evt)
        if seq is None:
            return "bolus_missing_seq"
        if seq <= after_seq:
            continue
        delivered = valid_units(evt.get("insulin_delivered"))
        if delivered is None:
            return "bolus_bad_insulin_delivered"
        total += delivered
        max_seq = max(max_seq, seq)
    return total, max_seq


def _sum_primes(events: Iterable[dict[str, Any]], after_seq: int) -> tuple[float, int] | str:
    total = 0.0
    max_seq = after_seq
    for evt in events:
        seq = event_seq(evt)
        if seq is None:
            return "prime_missing_seq"
        if seq <= after_seq:
            continue
        size = valid_units(evt.get("prime_size"))
        if size is None:
            return "prime_bad_size"
        total += size
        max_seq = max(max_seq, seq)
    return total, max_seq


def _sum_basal(events: Iterable[dict[str, Any]], after_seq: int) -> tuple[float, int] | str:
    """Basal accounting: each rate runs until the next event (capped at 1 h); the last one counts 5 min."""
    fresh: list[dict[str, Any]] = []
    for evt in events:
        seq = event_seq(evt)
        if seq is None:
            return "basal_missing_seq"
        if seq > after_seq:
            fresh.append(evt)
    if not fresh:
        return 0.0, after_seq
    fresh.sort(key=lambda e: int(e["seq"]))
    rates: list[float] = []
    for evt in fresh:
        rate = valid_units(evt.get("commanded_rate"), maximum=MAX_BASAL_RATE_UNITS_PER_HOUR)
        if rate is None:
            return "basal_bad_rate"
        if not isinstance(evt.get("timestamp"), datetime):
            return "basal_bad_timestamp"
        rates.append(rate)
    total = 0.0
    for i in range(len(fresh) - 1):
        dt_hours = (fresh[i + 1]["timestamp"] - fresh[i]["timestamp"]).total_seconds() / 3600.0
        total += rates[i] * max(0.0, min(dt_hours, 1.0))
    total += rates[-1] * (5.0 / 60.0)
    return total, int(fresh[-1]["seq"])


def sum_deliveries(
    bolus_events: Iterable[dict[str, Any]],
    basal_events: Iterable[dict[str, Any]],
    prime_events: Iterable[dict[str, Any]],
    after_seq: int,
) -> Deliveries:
    """Total the bolus, basal and prime insulin with ``seq > after_seq``.

    Any malformed event in range (missing sequence number, missing or out-of-range amount
    or rate) sets ``error`` instead of being counted as zero: a silently skipped delivery
    would make the estimate look better than it is.
    """
    bolus = _sum_bolus(bolus_events, after_seq)
    if isinstance(bolus, str):
        return _bad(after_seq, bolus)
    basal = _sum_basal(basal_events, after_seq)
    if isinstance(basal, str):
        return _bad(after_seq, basal)
    prime = _sum_primes(prime_events, after_seq)
    if isinstance(prime, str):
        return _bad(after_seq, prime)
    return Deliveries(
        bolus=bolus[0],
        basal=basal[0],
        prime=prime[0],
        max_seq=max(bolus[1], basal[1], prime[1]),
    )


def has_mixed_sequence_groups(events: Iterable[dict[str, Any]], extra_groups: Iterable[Any] = ()) -> bool:
    """True if the events (plus ``extra_groups``) come from more than one sequence group.

    Sequence numbers are only ordered inside one ``sequenceGroup`` (the API de-duplicates
    on the (group, number) pair). Comparing numbers across groups would put events in the
    wrong order, so the estimate refuses to answer.
    """
    groups = {evt.get("sequence_group") for evt in events}
    groups.update(extra_groups)
    return len(groups) > 1


@dataclass(frozen=True)
class Anchor:
    """The reading the estimate counts down from, plus what was delivered since."""

    reading: ReservoirReading
    insulin: float = 0.0  # bolus + basal delivered after the reading
    prime: float = 0.0  # tubing / cannula prime after the reading
    last_seq: int = 0  # highest event already counted

    def with_deliveries(self, deliveries: Deliveries, *, add: bool) -> Anchor:
        """Return a copy that includes ``deliveries`` (added to, or replacing, what was counted)."""
        insulin = deliveries.bolus + deliveries.basal
        if add:
            return replace(
                self,
                insulin=self.insulin + insulin,
                prime=self.prime + deliveries.prime,
                last_seq=deliveries.max_seq,
            )
        return replace(self, insulin=insulin, prime=deliveries.prime, last_seq=deliveries.max_seq)


@dataclass(frozen=True)
class Estimate:
    """Outcome of turning a base level and a delivered total into a sensor value."""

    units: float | None
    status: str
    clamped: bool
    unclamped: float | None


def finish_estimate(base_units: float, delivered: float, ok_status: str) -> Estimate:
    """Subtract ``delivered`` from ``base_units`` without hiding a bad result.

    * ``0 <= result <= 300``: reported as is (rounded to 0.1 U).
    * ``-CLAMP_TOLERANCE_UNITS <= result < 0``: reported as 0.0, flagged ``clamped``.
    * anything else: ``None`` (unavailable), with the raw value kept for the attributes.
    """
    raw = base_units - delivered
    if raw > RESERVOIR_MAX_UNITS or raw < -CLAMP_TOLERANCE_UNITS or not math.isfinite(raw):
        return Estimate(None, STATUS_OUT_OF_RANGE, False, raw if math.isfinite(raw) else None)
    if raw < 0:
        return Estimate(0.0, ok_status, True, round(raw, 2))
    return Estimate(round(raw, 1), ok_status, False, round(raw, 2))
