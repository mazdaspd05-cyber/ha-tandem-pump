"""Provisional post-load reading: the first resume after a cartridge load.

The pump reports its own provisional post-load figure in the first Pumping Resumed after a
cartridge fill (it equals the fill volume and is filled in automatically); the next
suspend/resume corrects it. That figure must never anchor the estimate.

Every number and timestamp here is synthetic. The four load sequences mimic the patterns seen
on a real pump, with made-up volumes and a made-up calendar date.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from homeassistant.core import HomeAssistant


from custom_components.tandem.const import (
    UNAVAILABLE,
    TANDEM_SENSOR_KEY_ESTIMATED_INSULIN_REMAINING as EST,
    TANDEM_SENSOR_KEY_PUMP_REPORTED_RESERVOIR as RES,
)
from custom_components.tandem.reservoir import (
    PROVISIONAL_MATCH_TOLERANCE_UNITS,
    PROVISIONAL_WINDOW,
    find_provisional_reading,
    select_reading,
)

# Reuse the event builders of the main reservoir tests.
from test_pump_reservoir import (  # type: ignore[import-not-found]
    _BASE,
    _bolus,
    _cannula,
    _cgm,
    _fill,
    _poll,
    _resume,
    _run,
    _suspend,
    _ts,
    _tubing,
)

WINDOW_MINUTES = int(PROVISIONAL_WINDOW.total_seconds() // 60)


def _est(c: Any) -> dict[str, Any]:
    return c.data[f"{EST}_attributes"]


def _res(c: Any) -> dict[str, Any]:
    return c.data[f"{RES}_attributes"]


def test_window_is_about_fifteen_minutes():
    assert PROVISIONAL_WINDOW == timedelta(minutes=15)
    assert PROVISIONAL_MATCH_TOLERANCE_UNITS == 0.5


# ── The four load sequences ──────────────────────────────────────────


class TestLoadSequences:
    async def test_provisional_value_later_corrected_upward(self, hass: HomeAssistant):
        """Load A: provisional equals the fill (190), the next reading says 226."""
        load = [_fill(10, 190.0, 600), _resume(11, 190, 597)]
        c = await _run(hass, load)
        # Before the correction: fill-based estimate, reservoir shown but flagged.
        assert c.data[EST] == 190.0
        assert _est(c)["status"] == "awaiting_pump_reading"
        assert _est(c)["method"] == "cartridge_fill"
        assert c.data[RES] == 190.0
        assert _res(c)["provisional"] is True
        assert _res(c)["status"] == "provisional_after_load"

        data = _poll(c, [*load, _bolus(12, 4.0, 400), _suspend(13, 226, 300), _bolus(14, 2.5, 200)])
        assert data[RES] == 226.0
        assert data[f"{RES}_attributes"]["provisional"] is False
        assert data[EST] == 223.5  # 226 - 2.5 delivered after the real reading
        attrs = data[f"{EST}_attributes"]
        assert attrs["status"] == "pump_reading" and attrs["anchor_units"] == 226.0
        assert attrs["delivered_since_anchor"] == 2.5

    async def test_provisional_equal_to_a_later_real_reading(self, hass: HomeAssistant):
        """Load B: provisional 205 and a later reading that is also 205 is a real reading."""
        load = [_fill(10, 205.0, 600), _resume(11, 205, 598)]
        c = await _run(hass, [*load, _suspend(12, 205, 300)])
        assert c.data[RES] == 205.0
        assert _res(c)["provisional"] is False
        assert _res(c)["source_event"] == "PumpingSuspended"
        assert c.data[EST] == 205.0
        assert _est(c)["status"] == "pump_reading"

    async def test_provisional_with_no_later_reading(self, hass: HomeAssistant):
        """Load C: only the provisional figure exists; the estimate stays fill minus delivered."""
        c = await _run(
            hass,
            [_fill(10, 170.0, 600), _resume(11, 170, 596), _bolus(12, 6.0, 500), _tubing(13, 2.0, 450)],
        )
        assert c.data[EST] == 162.0
        attrs = _est(c)
        assert attrs["status"] == "awaiting_pump_reading"
        assert attrs["fill_units"] == 170.0 and attrs["delivered_since_fill"] == 8.0
        assert attrs["provisional_reading_units"] == 170.0
        assert attrs["provisional_reading_time"].startswith("2026-03-01")
        assert c.data[RES] == 170.0 and _res(c)["provisional"] is True
        # Still the same story on later polls with more delivery and no new reading.
        data = _poll(c, [_fill(10, 170.0, 600), _resume(11, 170, 596), _bolus(12, 6.0, 500), _bolus(14, 3.0, 100)])
        assert data[f"{EST}_attributes"]["status"] == "awaiting_pump_reading"
        assert data[f"{RES}_attributes"]["provisional"] is True

    async def test_real_reading_arrives_after_some_delivery(self, hass: HomeAssistant):
        """Load D: delivery happens before the first real reading, which then re-anchors."""
        load = [_fill(10, 215.0, 600), _resume(11, 215, 599), _bolus(12, 12.0, 500), _cannula(13, 0.4, 480)]
        c = await _run(hass, load)
        assert c.data[EST] == 202.6  # 215 - 12 - 0.4
        assert _est(c)["status"] == "awaiting_pump_reading"
        data = _poll(c, [*load, _suspend(14, 196, 300)])
        assert data[RES] == 196.0 and data[f"{RES}_attributes"]["provisional"] is False
        assert data[EST] == 196.0
        assert data[f"{EST}_attributes"]["status"] == "pump_reading"


# ── Window and value edges ───────────────────────────────────────────


class TestClassification:
    async def test_reading_at_the_window_edge_is_provisional(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 600 - WINDOW_MINUTES)])
        assert _res(c)["provisional"] is True

    async def test_reading_after_the_window_is_real_even_if_equal(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 600 - WINDOW_MINUTES - 1)])
        assert c.data[RES] == 188.0
        assert _res(c)["provisional"] is False
        assert _est(c)["status"] == "pump_reading"

    async def test_first_reading_that_differs_from_the_fill_is_real(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 177, 598)])
        assert _res(c)["provisional"] is False
        assert c.data[EST] == 177.0

    async def test_fraction_in_the_fill_volume_still_matches(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 190.4, 600), _resume(11, 190, 598)])
        assert _res(c)["provisional"] is True
        assert c.data[EST] == 190.4

    async def test_second_reading_in_the_window_is_real_even_if_equal(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 599), _suspend(12, 188, 597)])
        assert c.data[RES] == 188.0
        assert _res(c)["provisional"] is False
        assert _res(c)["source_event"] == "PumpingSuspended"
        assert _est(c)["status"] == "pump_reading"

    async def test_first_reading_may_be_a_suspend_event(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _suspend(11, 188, 599)])
        assert _res(c)["provisional"] is True

    async def test_reading_from_before_the_fill_is_not_the_post_load_figure(self, hass: HomeAssistant):
        c = await _run(hass, [_suspend(5, 20, 605), _fill(10, 188.0, 600), _resume(11, 188, 598)])
        assert _res(c)["provisional"] is True  # the pre-fill suspend does not count as "first after fill"
        assert c.data[EST] == 188.0

    async def test_malformed_first_reading_does_not_promote_the_next_to_real(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 65535, 599), _resume(12, 188, 598)])
        assert _res(c)["provisional"] is True
        assert _est(c)["status"] == "awaiting_pump_reading"

    async def test_unknown_fill_volume_cannot_rule_out_provisional(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, None, 600), _resume(11, 150, 598)])
        assert _res(c)["provisional"] is True
        assert c.data[EST] is UNAVAILABLE  # no fill volume, no real reading: no number
        assert _est(c)["status"] == "no_reading_or_fill"

    async def test_no_known_fill_means_no_classification(self, hass: HomeAssistant):
        # After a restart with the fill already out of the window nothing marks a reading provisional.
        c = await _run(hass, [_resume(11, 188, 300)])
        assert c.data[RES] == 188.0 and _res(c)["provisional"] is False


# ── Multiple fills and no later reading for a whole cartridge ────────


class TestMultipleFills:
    async def test_new_fill_drops_the_previous_provisional_reading(self, hass: HomeAssistant):
        c = await _run(
            hass,
            [_fill(10, 190.0, 900), _resume(11, 190, 897), _fill(20, 230.0, 500)],
        )
        assert c.data[RES] is UNAVAILABLE
        assert c.data[EST] == 230.0
        assert _est(c)["status"] == "cartridge_fill"  # no provisional for this cartridge yet

    async def test_each_fill_is_classified_against_its_own_volume(self, hass: HomeAssistant):
        events = [_fill(10, 190.0, 900), _resume(11, 190, 897), _fill(20, 230.0, 500), _resume(21, 230, 497)]
        c = await _run(hass, events)
        assert c.data[RES] == 230.0 and _res(c)["provisional"] is True
        assert c.data[EST] == 230.0 and _est(c)["fill_units"] == 230.0

    async def test_reading_equal_to_an_older_fill_is_real(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 190.0, 900), _fill(20, 230.0, 500), _resume(21, 190, 497)])
        assert _res(c)["provisional"] is False
        assert c.data[EST] == 190.0

    async def test_stays_awaiting_for_the_whole_cartridge_without_a_later_reading(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 200.0, 900), _resume(11, 200, 897)])
        total = 0.0
        events = [_fill(10, 200.0, 900), _resume(11, 200, 897)]
        for i, units in enumerate([30.0, 40.0, 50.0, 60.0]):
            total += units
            events.append(_bolus(12 + i, units, 800 - i * 100))
            data = _poll(c, events)
            assert data[EST] == round(200.0 - total, 1)
            assert data[f"{EST}_attributes"]["status"] == "awaiting_pump_reading"
            assert data[f"{RES}_attributes"]["provisional"] is True
        # Over-delivery relative to the nominal fill is unavailable, not a believable 0.
        data = _poll(c, [*events, _bolus(40, 50.0, 50)])
        assert data[EST] is UNAVAILABLE
        assert data[f"{EST}_attributes"]["status"] == "out_of_range"


# ── State carried between polls ──────────────────────────────────────


class TestAcrossPolls:
    async def test_provisional_survives_the_fill_aging_out_of_the_window(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 598), _bolus(12, 3.0, 500)])
        later = _poll(c, [_resume(11, 188, 598), _bolus(12, 3.0, 500), _bolus(13, 2.0, 100)])  # fill gone
        assert later[EST] == 183.0
        assert later[f"{EST}_attributes"]["status"] == "awaiting_pump_reading"
        assert later[f"{RES}_attributes"]["provisional"] is True

    async def test_real_reading_after_the_fill_aged_out_anchors(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 598)])
        later = _poll(c, [_resume(11, 188, 598), _suspend(15, 171, 100), _bolus(16, 1.0, 50)])
        assert later[RES] == 171.0 and later[f"{RES}_attributes"]["provisional"] is False
        assert later[EST] == 170.0

    async def test_first_reading_arriving_after_the_fill_aged_out_is_still_classified(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600)])
        later = _poll(c, [_resume(11, 188, 598), _bolus(12, 3.0, 500)])  # fill no longer in the window
        assert later[f"{RES}_attributes"]["provisional"] is True
        assert later[EST] == 185.0
        assert later[f"{EST}_attributes"]["status"] == "awaiting_pump_reading"

    async def test_a_reading_after_the_first_one_aged_out_is_still_real(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 598)])
        later = _poll(c, [_resume(12, 188, 597)])  # first reading and fill both gone, second equals the fill
        assert later[f"{RES}_attributes"]["provisional"] is False
        assert later[EST] == 188.0
        assert later[f"{EST}_attributes"]["status"] == "pump_reading"

    async def test_fresh_coordinator_sees_the_same_classification(self, hass: HomeAssistant):
        events = [_fill(10, 188.0, 600), _resume(11, 188, 598), _bolus(12, 3.0, 500)]
        a = await _run(hass, events)
        b = await _run(hass, events)
        assert a.data[EST] == b.data[EST] == 185.0
        assert _est(a) == _est(b)


# ── Fail-safe interplay ──────────────────────────────────────────────


class TestFailSafe:
    async def test_provisional_in_another_sequence_group_is_unavailable(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600, group=0), _resume(11, 188, 598, group=1)])
        assert c.data[EST] is UNAVAILABLE and _est(c)["status"] == "mixed_uploads"
        assert c.data[RES] is UNAVAILABLE

    async def test_malformed_delivery_still_blocks_the_awaiting_estimate(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(10, 188.0, 600), _resume(11, 188, 598), _bolus(12, None, 500)])
        assert c.data[EST] is UNAVAILABLE
        assert _est(c)["status"] == "malformed_events"

    async def test_sequence_restart_forgets_the_provisional_reading(self, hass: HomeAssistant):
        c = await _run(hass, [_fill(1000, 188.0, 600), _resume(1001, 188, 598)])
        # A different pump / upload: numbers go down while time goes up, no fill in view.
        data = _poll(c, [_bolus(3, 1.0, 5)])
        assert data[f"{RES}_attributes"].get("provisional") is not True
        assert data[RES] is UNAVAILABLE


# ── Pure helpers ─────────────────────────────────────────────────────


class TestFindProvisionalReading:
    def test_matches_first_reading_inside_window(self):
        r = find_provisional_reading([_resume(11, 188, 598), _resume(12, 188, 590)], 10, _ts(600), 188.0)
        assert r is not None and r.seq == 11

    @pytest.mark.parametrize("fill_time", [None, "yesterday", 12345])
    def test_unusable_fill_time_classifies_nothing(self, fill_time):
        assert find_provisional_reading([_resume(11, 188, 598)], 10, fill_time, 188.0) is None

    def test_reading_before_the_fill_time_is_not_provisional(self):
        assert find_provisional_reading([_resume(11, 188, 601)], 10, _ts(600), 188.0) is None

    def test_events_at_or_before_the_fill_are_ignored(self):
        assert find_provisional_reading([_resume(10, 188, 598)], 10, _ts(600), 188.0) is None

    def test_value_one_unit_off_is_not_provisional(self):
        assert find_provisional_reading([_resume(11, 181, 598)], 10, _ts(600), 188.0) is None

    def test_no_readings(self):
        assert find_provisional_reading([], 10, _ts(600), 188.0) is None

    def test_exclude_seq_keeps_the_reading_out_of_selection(self):
        events = [_resume(11, 188, 598), _suspend(12, 170, 300)]
        assert select_reading(events, 10, exclude_seq=12).reading.seq == 11  # type: ignore[union-attr]
        assert select_reading(events[:1], 10, exclude_seq=11).reading is None
        assert select_reading(events[:1], 10, exclude_seq=11).skipped_invalid == 0


def test_base_timestamp_is_synthetic():
    assert _BASE.year == 2026 and _BASE.month == 3 and _cgm()["event_id"] == 256
