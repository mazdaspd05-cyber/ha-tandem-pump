"""Pump-reported reservoir sensor and the re-anchored "estimated insulin remaining".

All numbers are synthetic. The decoder tests build records in the layouts documented by
pumpx2 (pump / BLE, little-endian) and tconnectsync (Source upload, big-endian words) and
check that both give the same reservoir value at payload offset 6.
"""

from __future__ import annotations

import base64
import struct
from datetime import datetime, timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant

from conftest import make_tandem_coordinator

from custom_components.tandem.const import (
    UNAVAILABLE,
    TANDEM_SENSOR_KEY_ESTIMATED_INSULIN_REMAINING as EST,
    TANDEM_SENSOR_KEY_PUMP_REPORTED_RESERVOIR as RES,
)
from custom_components.tandem.reservoir import (
    CLAMP_TOLERANCE_UNITS,
    RESERVOIR_MAX_UNITS,
    Anchor,
    ReservoirReading,
    finish_estimate,
    has_mixed_sequence_groups,
    select_reading,
    sum_deliveries,
    valid_units,
)
from custom_components.tandem.sensor_types import TANDEM_SENSORS
from custom_components.tandem.tandem_api import decode_pump_events, map_pump_log_event

_BASE = datetime(2026, 3, 1, 12, 0, 0)


# ── Event builders ───────────────────────────────────────────────────


def _ts(minutes_ago: int) -> datetime:
    return _BASE - timedelta(minutes=minutes_ago)


def _evt(event_id: int, name: str, seq: int | None, minutes_ago: int, group: Any = 0, **fields: Any) -> dict[str, Any]:
    return {
        "event_id": event_id,
        "event_name": name,
        "seq": seq,
        "timestamp": _ts(minutes_ago),
        "sequence_group": group,
        **fields,
    }


def _fill(seq: int | None, volume: Any, minutes_ago: int = 600, group: Any = 0) -> dict[str, Any]:
    return _evt(33, "CartridgeFilled", seq, minutes_ago, group, insulin_volume=volume)


def _resume(seq: int | None, units: Any, minutes_ago: int = 300, group: Any = 0) -> dict[str, Any]:
    return _evt(12, "PumpingResumed", seq, minutes_ago, group, pre_resume_state=100, insulin_amount=units)


def _suspend(seq: int | None, units: Any, minutes_ago: int = 300, group: Any = 0) -> dict[str, Any]:
    return _evt(11, "PumpingSuspended", seq, minutes_ago, group, suspend_reason_id=0, insulin_amount=units)


def _bolus(seq: int | None, delivered: Any, minutes_ago: int = 120, group: Any = 0) -> dict[str, Any]:
    return _evt(20, "BolusCompleted", seq, minutes_ago, group, insulin_delivered=delivered, iob=1.0)


def _basal(seq: int | None, rate: Any, minutes_ago: int, group: Any = 0) -> dict[str, Any]:
    return _evt(279, "BasalDelivery", seq, minutes_ago, group, commanded_rate=rate)


def _tubing(seq: int | None, prime: Any, minutes_ago: int = 200, group: Any = 0) -> dict[str, Any]:
    return _evt(63, "TubingFilled", seq, minutes_ago, group, prime_size=prime, completion_status=3)


def _cannula(seq: int | None, prime: Any, minutes_ago: int = 190, group: Any = 0) -> dict[str, Any]:
    return _evt(61, "CannulaFilled", seq, minutes_ago, group, prime_size=prime, completion_status=3)


def _cgm(seq: int = 1) -> dict[str, Any]:
    return _evt(256, "CGM", seq, 0, glucose_mgdl=120, rate_of_change=0.0, status=0)


async def _run(hass: HomeAssistant, events: list[dict[str, Any]]):
    return await make_tandem_coordinator(hass, [_cgm(), *events])


def _poll(coordinator: Any, events: list[dict[str, Any]]) -> dict[str, Any]:
    """Feed another window of events to an existing coordinator (a later poll)."""
    data: dict[str, Any] = {}
    coordinator._parse_pump_events([_cgm(900), *events], data)
    return data


# ── Binary decoding ──────────────────────────────────────────────────


def _binary_record(event_id: int, payload: bytes, seq: int = 7) -> str:
    raw = struct.pack(">H", event_id) + struct.pack(">I", 500000000) + struct.pack(">I", seq) + payload.ljust(16, b"\0")
    return base64.b64encode(raw).decode()


def _source_suspended_payload(units: int, reason: int = 0, rpa: int = 15) -> bytes:
    # tconnectsync LidPumpingSuspended: state u32 BE @0, rpaTimeout u8 @4, reason u8 @5, insulin u16 BE @6
    return struct.pack(">I", 106) + bytes([rpa, reason]) + struct.pack(">H", units)


def _source_resumed_payload(units: int) -> bytes:
    # tconnectsync LidPumpingResumed: state u32 BE @0, insulin u16 BE @6
    return struct.pack(">I", 100) + b"\0\0" + struct.pack(">H", units)


def _le_words_to_be(payload: bytes) -> bytes:
    """The Source upload stores each 32-bit word big-endian; the pump's own record is little-endian."""
    return b"".join(payload[i : i + 4][::-1] for i in range(0, len(payload), 4))


class TestBinaryDecoding:
    @pytest.mark.parametrize("units", [0, 1, 87, 142, 300])
    def test_suspended_reads_uint16_at_payload_offset_6(self, units: int):
        (evt,) = decode_pump_events(_binary_record(11, _source_suspended_payload(units)))
        assert evt["event_name"] == "PumpingSuspended"
        assert evt["insulin_amount"] == units

    @pytest.mark.parametrize("units", [0, 1, 87, 142, 300])
    def test_resumed_reads_uint16_at_payload_offset_6(self, units: int):
        (evt,) = decode_pump_events(_binary_record(12, _source_resumed_payload(units)))
        assert evt["event_name"] == "PumpingResumed"
        assert evt["insulin_amount"] == units

    def test_other_suspend_bytes_do_not_leak_into_the_value(self):
        # An alarm suspend with a 15-minute RPA timeout used to corrupt the old float read at offset 4.
        (evt,) = decode_pump_events(_binary_record(11, _source_suspended_payload(88, reason=1, rpa=15)))
        assert evt["insulin_amount"] == 88

    def test_pumpx2_little_endian_layout_gives_the_same_value(self):
        # pumpx2 PumpingSuspendedHistoryLog: state u32 LE @0, insulin u16 LE @4, reason @6, rpa @7
        le_suspended = struct.pack("<I", 106) + struct.pack("<H", 119) + bytes([0, 15])
        # pumpx2 PumpingResumedHistoryLog: state u32 LE @0, insulin u16 LE @4
        le_resumed = struct.pack("<I", 100) + struct.pack("<H", 119)
        (susp,) = decode_pump_events(_binary_record(11, _le_words_to_be(le_suspended.ljust(16, b"\0"))))
        (res,) = decode_pump_events(_binary_record(12, _le_words_to_be(le_resumed.ljust(16, b"\0"))))
        assert susp["insulin_amount"] == 119
        assert res["insulin_amount"] == 119

    def test_garbage_value_is_decoded_verbatim_and_rejected_later(self):
        (evt,) = decode_pump_events(_binary_record(12, _source_resumed_payload(65535)))
        assert evt["insulin_amount"] == 65535
        assert valid_units(evt["insulin_amount"]) is None


class TestBffMapping:
    def _raw(self, code: int, props: dict[str, Any]) -> dict[str, Any]:
        return {
            "eventCode": code,
            "sequenceGroup": 0,
            "sequenceNumber": 4242,
            "pumpDateTime": "2026-03-01T10:00:00",
            "eventProperties": props,
        }

    def test_suspended_and_resumed_expose_insulin_amount_and_sequence_group(self):
        susp = map_pump_log_event(self._raw(11, {"preSuspendState": 106, "insulinAmount": 94, "suspendReason": 0}))
        res = map_pump_log_event(self._raw(12, {"preResumeState": 100, "insulinAmount": 94}))
        assert susp is not None and res is not None
        assert susp["insulin_amount"] == 94 and res["insulin_amount"] == 94
        assert susp["sequence_group"] == 0 and res["sequence_group"] == 0

    def test_missing_insulin_amount_maps_to_none(self):
        res = map_pump_log_event(self._raw(12, {"preResumeState": 100}))
        assert res is not None
        assert res["insulin_amount"] is None


# ── Pure helpers ─────────────────────────────────────────────────────


class TestValidUnits:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [(0, 0.0), (87, 87.0), (87.5, 87.5), (300, 300.0)],
    )
    def test_accepts_in_range(self, value: Any, expected: float):
        assert valid_units(value) == expected

    @pytest.mark.parametrize(
        "value",
        [-1, -0.01, 300.01, 65535, True, False, None, "87", float("nan"), float("inf"), float("-inf"), [87]],
    )
    def test_rejects_everything_else(self, value: Any):
        assert valid_units(value) is None


class TestSelectReading:
    def test_newest_valid_reading_wins(self):
        sel = select_reading([_suspend(10, 150), _resume(12, 142), _suspend(11, 148)], min_seq=0)
        assert sel.reading is not None
        assert (sel.reading.seq, sel.reading.units, sel.reading.event_name) == (12, 142.0, "PumpingResumed")
        assert sel.skipped_invalid == 0

    def test_invalid_newer_reading_is_skipped_and_counted(self):
        sel = select_reading([_resume(10, 120), _resume(11, 65535), _resume(12, -3), _resume(13, None)], min_seq=0)
        assert sel.reading is not None and sel.reading.seq == 10
        assert sel.skipped_invalid == 3

    def test_readings_at_or_below_min_seq_are_ignored_silently(self):
        sel = select_reading([_resume(10, 120), _resume(11, 65535)], min_seq=11)
        assert sel.reading is None
        assert sel.skipped_invalid == 0

    def test_missing_seq_or_timestamp_is_invalid(self):
        no_ts = _resume(20, 100)
        no_ts["timestamp"] = None
        sel = select_reading([_resume(None, 100), no_ts], min_seq=0)
        assert sel.reading is None and sel.skipped_invalid == 2


class TestSumDeliveries:
    def test_counts_only_events_after_the_sequence_number(self):
        d = sum_deliveries([_bolus(5, 9.0), _bolus(15, 2.0)], [], [], after_seq=10)
        assert d.error is None and d.bolus == 2.0 and d.max_seq == 15

    def test_basal_runs_to_next_event_then_five_minutes(self):
        d = sum_deliveries([], [_basal(20, 1.2, 60), _basal(21, 0.6, 0)], [], after_seq=10)
        assert d.basal == pytest.approx(1.2 * 1.0 + 0.6 * 5 / 60)

    def test_basal_gap_is_capped_at_one_hour(self):
        d = sum_deliveries([], [_basal(20, 1.0, 600), _basal(21, 1.0, 0)], [], after_seq=10)
        assert d.basal == pytest.approx(1.0 + 5 / 60)

    def test_primes_are_summed(self):
        d = sum_deliveries([], [], [_tubing(20, 12.5), _cannula(21, 0.3)], after_seq=10)
        assert d.prime == pytest.approx(12.8)

    @pytest.mark.parametrize(
        ("bolus", "basal", "prime", "error"),
        [
            ([_bolus(None, 1.0)], [], [], "bolus_missing_seq"),
            ([_bolus(20, None)], [], [], "bolus_bad_insulin_delivered"),
            ([_bolus(20, -1.0)], [], [], "bolus_bad_insulin_delivered"),
            ([_bolus(20, 400.0)], [], [], "bolus_bad_insulin_delivered"),
            ([], [_basal(None, 1.0, 5)], [], "basal_missing_seq"),
            ([], [_basal(20, None, 5)], [], "basal_bad_rate"),
            ([], [_basal(20, 99.0, 5)], [], "basal_bad_rate"),
            ([], [], [_tubing(None, 10.0)], "prime_missing_seq"),
            ([], [], [_tubing(20, None)], "prime_bad_size"),
            ([], [], [_cannula(20, -0.3)], "prime_bad_size"),
        ],
    )
    def test_malformed_event_in_range_is_an_error_not_zero(self, bolus, basal, prime, error):
        d = sum_deliveries(bolus, basal, prime, after_seq=10)
        assert d.error == error

    def test_malformed_event_before_the_anchor_is_ignored(self):
        assert sum_deliveries([_bolus(5, None)], [], [], after_seq=10).error is None


class TestFinishEstimate:
    def test_plain_result(self):
        est = finish_estimate(100.0, 12.34, "pump_reading")
        assert (est.units, est.clamped, est.unclamped) == (87.7, False, 87.66)

    def test_small_shortfall_is_clamped_but_flagged(self):
        est = finish_estimate(5.0, 5.5, "pump_reading")
        assert est.units == 0.0 and est.clamped is True and est.unclamped == -0.5

    def test_exactly_at_tolerance_is_still_clamped(self):
        est = finish_estimate(5.0, 5.0 + CLAMP_TOLERANCE_UNITS, "pump_reading")
        assert est.units == 0.0 and est.clamped is True

    def test_large_shortfall_is_unavailable_with_the_raw_value_kept(self):
        est = finish_estimate(5.0, 9.0, "pump_reading")
        assert est.units is None and est.status == "out_of_range" and est.unclamped == -4.0

    def test_result_above_cartridge_capacity_is_unavailable(self):
        est = finish_estimate(RESERVOIR_MAX_UNITS + 5, 0.0, "cartridge_fill")
        assert est.units is None and est.status == "out_of_range"


class TestMixedGroups:
    def test_single_group_is_fine(self):
        assert not has_mixed_sequence_groups([_bolus(1, 1.0), _resume(2, 90)])

    def test_two_groups_are_mixed(self):
        assert has_mixed_sequence_groups([_bolus(1, 1.0, group=0), _resume(2, 90, group=1)])

    def test_persisted_anchor_group_counts(self):
        assert has_mixed_sequence_groups([_bolus(1, 1.0, group=1)], extra_groups=[0])

    def test_anchor_dataclass_accumulates(self):
        reading = ReservoirReading(100.0, 5, _BASE, "PumpingResumed", 0)
        anchor = Anchor(reading, last_seq=5)
        later = anchor.with_deliveries(sum_deliveries([_bolus(6, 2.0)], [], [_tubing(7, 8.0)], 5), add=False)
        assert (later.insulin, later.prime, later.last_seq) == (2.0, 8.0, 7)
        more = later.with_deliveries(sum_deliveries([_bolus(8, 1.0)], [], [], 7), add=True)
        assert (more.insulin, more.prime, more.last_seq) == (3.0, 8.0, 8)


# ── Sensor wiring ────────────────────────────────────────────────────


def test_reservoir_sensor_description_is_registered():
    (desc,) = [d for d in TANDEM_SENSORS if d.key == RES]
    assert desc.native_unit_of_measurement == "units"
    assert desc.name == "Pump reported reservoir"


# ── Coordinator: reservoir sensor ────────────────────────────────────


class TestReservoirSensor:
    async def test_latest_reading_with_timestamp(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _suspend(20, 150, 400), _resume(21, 142, 300)])
        assert c.data[RES] == 142.0
        attrs = c.data[f"{RES}_attributes"]
        assert attrs["source_event"] == "PumpingResumed"
        assert attrs["reading_time"].startswith("2026-03-01T07:00:00")
        assert attrs["skipped_invalid_readings"] == 0

    async def test_no_readings_is_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0)])
        assert c.data[RES] is UNAVAILABLE
        assert c.data[f"{RES}_attributes"]["status"] == "no_reading_for_current_cartridge"

    async def test_reading_older_than_latest_cartridge_change_is_not_used(self, hass: HomeAssistant):
        # Suspend reads 8 U on the old cartridge, then the cartridge is replaced.
        c = await _run(hass, [_suspend(5, 8, 700), _fill(10, 275.0, 600)])
        assert c.data[RES] is UNAVAILABLE

    async def test_reading_after_cartridge_change_is_used(self, hass: HomeAssistant):
        c = await _run(hass, [_suspend(5, 8, 700), _fill(10, 275.0, 600), _resume(12, 185, 590)])
        assert c.data[RES] == 185.0

    @pytest.mark.parametrize("bad", [-1, 301, 65535, None, "90", True])
    async def test_invalid_readings_never_become_a_number(self, hass: HomeAssistant, bad: Any):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, bad)])
        assert c.data[RES] is UNAVAILABLE
        assert c.data[f"{RES}_attributes"]["skipped_invalid_readings"] == 1

    async def test_invalid_newest_reading_falls_back_to_the_previous_valid_one(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 120, 300), _resume(21, 65535, 100)])
        assert c.data[RES] == 120.0
        assert c.data[f"{RES}_attributes"]["skipped_invalid_readings"] == 1

    async def test_zero_is_a_legitimate_reading(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _suspend(20, 0)])
        assert c.data[RES] == 0.0


# ── Coordinator: re-anchored estimate ────────────────────────────────


class TestAnchoredEstimate:
    async def test_estimate_is_reading_minus_delivered_after_it(self, hass: HomeAssistant):
        c = await _run(
            hass,
            [
                _fill(10, 275.0),
                _bolus(15, 50.0, 500),  # before the reading: already reflected in it
                _resume(20, 100, 300),
                _bolus(25, 3.0, 200),
                _bolus(26, 1.5, 100),
            ],
        )
        assert c.data[EST] == 95.5
        attrs = c.data[f"{EST}_attributes"]
        assert attrs["status"] == "pump_reading"
        assert attrs["method"] == "pump_reading"
        assert attrs["anchor_units"] == 100.0
        assert attrs["delivered_since_anchor"] == 4.5
        assert attrs["clamped"] is False

    async def test_fill_minus_delivered_is_not_used_when_a_reading_exists(self, hass: HomeAssistant):
        # The reported bug: counting down from a nominal fill ran ~50 U low. The pump says 100 U.
        c = await _run(hass, [_fill(10, 275.0), _bolus(15, 140.0, 500), _resume(20, 100, 300)])
        assert c.data[EST] == 100.0

    async def test_basal_after_the_reading_is_subtracted(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300), _basal(30, 1.2, 120), _basal(31, 1.2, 60)])
        assert c.data[EST] == round(100 - 1.2 - 1.2 * 5 / 60, 1)

    async def test_prime_after_the_reading_is_subtracted_and_before_it_is_not(self, hass: HomeAssistant):
        c = await _run(
            hass,
            [
                _fill(10, 275.0),
                _tubing(12, 18.0, 400),  # before the reading: already in it
                _resume(20, 100, 300),
                _tubing(25, 10.0, 200),
                _cannula(26, 0.3, 190),
            ],
        )
        assert c.data[EST] == 89.7
        assert c.data[f"{EST}_attributes"]["prime_since_anchor"] == 10.3

    async def test_newer_reading_re_anchors_and_discards_drift(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300), _bolus(25, 10.0, 250)])
        assert c.data[EST] == 90.0
        data = _poll(c, [_suspend(40, 84, 10)])  # pump says 84 although we counted 90
        assert data[EST] == 84.0
        assert data[RES] == 84.0

    async def test_state_survives_events_aging_out_of_the_window(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300), _bolus(25, 10.0, 250)])
        data = _poll(c, [_bolus(31, 2.0, 5)])  # fill, reading and first bolus are gone from this window
        assert data[EST] == 88.0
        assert data[RES] == 100.0

    async def test_new_cartridge_drops_the_old_anchor(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300)])
        data = _poll(c, [_fill(40, 210.0, 30), _bolus(41, 2.0, 10)])
        assert data[RES] is UNAVAILABLE
        assert data[EST] == 208.0  # fallback: fill - delivered
        assert data[f"{EST}_attributes"]["status"] == "cartridge_fill"

    async def test_slightly_negative_result_is_clamped_and_flagged(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 5, 300), _bolus(25, 5.5, 100)])
        assert c.data[EST] == 0.0
        attrs = c.data[f"{EST}_attributes"]
        assert attrs["clamped"] is True
        assert attrs["unclamped_estimate"] == -0.5

    async def test_large_shortfall_is_unavailable_not_zero(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 5, 300), _bolus(25, 9.0, 100)])
        assert c.data[EST] is UNAVAILABLE
        attrs = c.data[f"{EST}_attributes"]
        assert attrs["status"] == "out_of_range"
        assert attrs["unclamped_estimate"] == -4.0
        assert c.data[RES] == 5.0  # the pump's own number is still shown


# ── Coordinator: fallback ────────────────────────────────────────────


class TestFallbackEstimate:
    async def test_no_reading_uses_fill_minus_delivered(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0), _bolus(20, 5.0)])
        assert c.data[EST] == 195.0
        attrs = c.data[f"{EST}_attributes"]
        assert (attrs["status"], attrs["method"], attrs["fill_units"]) == ("cartridge_fill", "cartridge_fill", 200.0)

    async def test_prime_after_the_fill_is_subtracted(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0), _tubing(12, 10.0), _cannula(13, 0.3), _bolus(20, 5.0)])
        assert c.data[EST] == 184.7

    async def test_reading_from_before_the_cartridge_change_falls_back(self, hass: HomeAssistant):
        c = await _run(hass, [_resume(5, 40, 700), _fill(10, 210.0, 600), _bolus(20, 5.0, 100)])
        assert c.data[RES] is UNAVAILABLE
        assert c.data[EST] == 205.0

    async def test_only_invalid_readings_fall_back_to_the_fill(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0), _resume(20, 65535), _bolus(25, 5.0)])
        assert c.data[RES] is UNAVAILABLE
        assert c.data[EST] == 195.0
        assert c.data[f"{EST}_attributes"]["status"] == "cartridge_fill"

    async def test_fallback_overshoot_is_unavailable_not_zero(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 10.0), _bolus(20, 15.0)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["status"] == "out_of_range"

    async def test_fill_over_capacity_is_not_trusted(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 1200.0), _bolus(20, 5.0)])
        assert c.data[EST] is UNAVAILABLE

    async def test_new_cartridge_with_unusable_volume_never_shows_the_old_cartridge(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0), _bolus(20, 5.0, 300)])
        assert c.data[EST] == 195.0
        data = _poll(c, [_fill(40, 0.0, 30), _bolus(41, 1.0, 10)])
        assert data[EST] is UNAVAILABLE

    async def test_no_fill_and_no_reading_is_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_bolus(20, 5.0)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["status"] == "no_reading_or_fill"


# ── Coordinator: fail-safe ───────────────────────────────────────────


class TestFailSafe:
    @pytest.mark.parametrize(
        "bad_event",
        [
            _bolus(25, None, 100),
            _bolus(25, -2.0, 100),
            _bolus(None, 2.0, 100),
            _basal(25, None, 100),
            _basal(25, 80.0, 100),
            _tubing(25, None, 100),
            _cannula(None, 0.3, 100),
        ],
    )
    async def test_malformed_delivery_after_the_reading_makes_the_estimate_unavailable(
        self, hass: HomeAssistant, bad_event: dict[str, Any]
    ):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300), bad_event])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["status"] == "malformed_events"
        assert c.data[RES] == 100.0

    async def test_malformed_delivery_before_the_reading_is_irrelevant(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _bolus(15, None, 500), _resume(20, 100, 300)])
        assert c.data[EST] == 100.0

    async def test_malformed_delivery_blocks_the_fallback_too(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0), _bolus(20, None)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["status"] == "malformed_events"

    async def test_malformed_delivery_recovers_after_the_next_reading(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300), _bolus(25, None, 100)])
        assert c.data[EST] is UNAVAILABLE
        data = _poll(c, [_bolus(25, None, 100), _suspend(40, 90, 5)])
        assert data[EST] == 90.0

    async def test_fill_without_sequence_number_is_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(None, 275.0), _resume(20, 100, 300)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[RES] is UNAVAILABLE

    async def test_fills_whose_time_and_sequence_order_disagree_are_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(174, 275.0, 600), _fill(0, 200.0, 100), _resume(172, 168, 300)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[RES] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["detail"] == "fill_sequence_unusable"

    @pytest.mark.parametrize("seq", [2**32, 10**30, 1.5, True, -1])
    async def test_implausible_sequence_numbers_are_not_trusted(self, hass: HomeAssistant, seq: Any):
        c = await _run(hass, [_fill(10, 275.0), _resume(seq, 150)])
        assert c.data[RES] is UNAVAILABLE

    async def test_mixed_sequence_groups_are_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300, group=1), _bolus(25, 3.0, 100, group=0)])
        assert c.data[EST] is UNAVAILABLE
        assert c.data[RES] is UNAVAILABLE
        assert c.data[f"{EST}_attributes"]["status"] == "mixed_uploads"

    async def test_other_group_before_the_cartridge_change_is_ignored(self, hass: HomeAssistant):
        c = await _run(hass, [_bolus(3, 9.0, 900, group=7), _fill(10, 275.0), _resume(20, 100, 300)])
        assert c.data[EST] == 100.0

    async def test_group_change_against_a_persisted_anchor_is_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _resume(20, 100, 300)])
        data = _poll(c, [_bolus(31, 2.0, 5, group=3)])
        assert data[EST] is UNAVAILABLE
        assert data[f"{EST}_attributes"]["status"] == "mixed_uploads"

    async def test_sequence_restart_discards_stale_state(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(1000, 275.0, 3000), _resume(1010, 100, 2900), _bolus(1020, 5.0, 2800)])
        assert c.data[EST] == 95.0
        # Later poll: sequence numbers start over (new pump), time keeps moving forward.
        data = _poll(c, [_fill(3, 210.0, 60), _bolus(5, 4.0, 30)])
        assert data[EST] == 206.0
        assert data[RES] is UNAVAILABLE

    async def test_older_window_with_lower_sequence_numbers_keeps_state(self, hass: HomeAssistant):
        # "Last known day" fallback fetch after a long sync gap: lower seq AND older timestamps.
        c = await _run(hass, [_fill(1000, 275.0), _resume(1010, 100), _bolus(1020, 5.0)])
        data = _poll(c, [_bolus(900, 1.0, 2000)])
        assert data[EST] == 95.0
        assert data[RES] == 100.0

    async def test_reading_above_300_is_never_published(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 275.0), _suspend(20, 301)])
        assert c.data[RES] is UNAVAILABLE
        assert c.data[EST] != 301
