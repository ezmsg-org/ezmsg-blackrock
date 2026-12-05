"""The signal producer follows a sample group whose membership changes while it runs. No hardware needed."""

import asyncio
import threading

import numpy as np
import pytest

import ezmsg.blackrock.cerelink as cerelink
from ezmsg.blackrock.cerelink import CereLinkSignalProducer, CereLinkSignalSettings, DeviceType

CHANREPSMP = 0x48
T0_NS = 1_700_000_000_000_000_000


class FakeSession:
    """Just enough of a pycbsdk Session: a mutable group and the callbacks registered on it."""

    def __init__(self, channels: list[int]):
        self.channels = list(channels)
        self.batch_cb = None
        self.config_cbs: dict[int, object] = {}

    def get_group_channels(self, group_id: int) -> list[int]:
        return list(self.channels)

    def on_group_batch(self, rate):
        def deco(fn):
            self.batch_cb = fn
            return fn

        return deco

    def on_config(self, packet_type: int):
        def deco(fn):
            self.config_cbs[packet_type] = fn
            return fn

        return deco

    def get_channel_label(self, ch_id: int) -> str:
        return f"ch{ch_id}"

    def get_channel_conversion(self, ch_id: int, source: str) -> dict:
        return {"scale": 0.25, "offset": 0.0, "unit": "uV"}

    def reply(self, packet_type: int = CHANREPSMP) -> None:
        """A channel-config reply, delivered from pycbsdk's thread as the real one is."""
        t = threading.Thread(target=self.config_cbs[packet_type], args=(None, None))
        t.start()
        t.join()

    def batch(self, width: int, n: int = 30) -> None:
        ts = (T0_NS + np.arange(n) * 33_333).astype(np.uint64)
        t = threading.Thread(target=self.batch_cb, args=(np.ones((n, width), dtype=np.int16), ts))
        t.start()
        t.join()


@pytest.fixture(autouse=True)
def _fast_debounce(monkeypatch):
    monkeypatch.setattr(cerelink, "_GROUP_CHECK_QUIET", 0.02)
    monkeypatch.setattr(cerelink, "_GROUP_CHECK_MAX", 0.1)


def _open(session: FakeSession) -> CereLinkSignalProducer:
    """Subscribe as _open_and_configure would, minus the device; call inside a running loop."""
    producer = CereLinkSignalProducer(
        settings=CereLinkSignalSettings(device_type=DeviceType.NPLAY, cbtime=True, microvolts=False)
    )
    producer.state.session = session
    producer.state.ch_positions = {}
    producer._setup_subscription(asyncio.get_running_loop())
    producer._segment = 0
    return producer


async def _settle() -> None:
    await asyncio.sleep(0.15)  # past the debounce cap


def _labels(msg) -> list[str]:
    return list(msg.axes["ch"].data["label"])


@pytest.mark.parametrize(("before", "after"), [(4, 8), (8, 4)])
def test_group_resize_rebuilds_the_stream(before, after):
    async def go():
        sess = FakeSession(list(range(1, before + 1)))
        producer = _open(sess)
        sess.batch(before)
        first = await producer._produce()

        sess.channels = list(range(1, after + 1))
        sess.batch(after)  # arrives before the rebuild: dropped
        sess.reply()
        await _settle()
        sess.batch(after)
        second = await producer._produce()
        return first, second

    first, second = asyncio.run(go())
    assert first.data.shape[1] == before and len(_labels(first)) == before
    assert second.data.shape[1] == after and _labels(second) == [f"ch{i}" for i in range(1, after + 1)]
    assert second.segment == first.segment + 1
    assert second.config_id != first.config_id


def test_same_count_swap_relabels_the_stream():
    async def go():
        sess = FakeSession([1, 2, 3, 4])
        producer = _open(sess)
        sess.batch(4)
        first = await producer._produce()
        sess.channels = [5, 6, 7, 8]
        sess.reply()
        await _settle()
        sess.batch(4)
        return first, await producer._produce()

    first, second = asyncio.run(go())
    assert _labels(first) == ["ch1", "ch2", "ch3", "ch4"]
    assert _labels(second) == ["ch5", "ch6", "ch7", "ch8"]
    assert second.segment == first.segment + 1


def test_unrelated_config_reply_changes_nothing():
    async def go():
        sess = FakeSession([1, 2, 3, 4])
        producer = _open(sess)
        sess.batch(4)
        first = await producer._produce()
        sess.reply(0x40)
        await _settle()
        sess.batch(4)
        return first, await producer._produce()

    first, second = asyncio.run(go())
    assert second.segment == first.segment
    assert second.config_id == first.config_id


def test_a_burst_of_replies_rebuilds_once():
    async def go():
        sess = FakeSession([1, 2])
        producer = _open(sess)
        for ch in range(3, 40):  # one reply per channel, as a reconfig sends them
            sess.channels.append(ch)
            sess.reply()
        await _settle()
        return producer._segment, producer.state.n_channels

    assert asyncio.run(go()) == (1, 39)


def test_batches_are_held_back_from_the_first_membership_change():
    """A swap passes back through the old width before the debounced rebuild
    (seen on hardware): those batches carry the new channels and must not go
    out under the old labels."""

    async def go():
        sess = FakeSession([1, 2, 3, 4])
        producer = _open(sess)
        sess.channels = [5, 6, 7, 8]
        sess.reply()
        sess.batch(4)  # new channels at the old width, before the rebuild
        pending = producer.state.write_idx
        await _settle()
        return pending, producer.state.write_idx, producer._segment

    assert asyncio.run(go()) == (0, 0, 1)


def test_a_reply_that_changes_nothing_drops_nothing():
    async def go():
        sess = FakeSession([1, 2, 3, 4])
        producer = _open(sess)
        sess.reply(0x40)  # e.g. a config dump requested by another client
        sess.batch(4)
        return producer.state.write_idx

    assert asyncio.run(go()) == 30


def test_group_emptied_then_refilled():
    async def go():
        sess = FakeSession([1, 2])
        producer = _open(sess)
        sess.channels = []
        sess.reply()
        await _settle()
        idle = await producer._produce()
        sess.channels = [3, 4, 5]
        sess.reply()
        await _settle()
        sess.batch(3)
        return idle, await producer._produce()

    idle, msg = asyncio.run(go())
    assert idle is None
    assert _labels(msg) == ["ch3", "ch4", "ch5"]


def test_emptying_the_group_wakes_a_waiting_produce():
    """Seen on hardware: _produce waiting for data when the group empties got no
    more batches to wake it, and hung."""

    async def go():
        sess = FakeSession([1, 2])
        producer = _open(sess)
        waiting = asyncio.create_task(producer._produce())
        await asyncio.sleep(0.01)
        sess.channels = []
        sess.reply()
        return await asyncio.wait_for(waiting, timeout=1.0)

    assert asyncio.run(go()) is None


def test_a_group_empty_at_open_starts_streaming_when_filled():
    async def go():
        sess = FakeSession([])
        producer = _open(sess)
        sess.channels = [1, 2]
        sess.reply()
        await _settle()
        sess.batch(2)
        return await producer._produce()

    assert asyncio.run(go()).data.shape == (30, 2)


def test_teardown_cancels_a_pending_check():
    async def go():
        sess = FakeSession([1, 2])
        producer = _open(sess)
        sess.channels = [1, 2, 3]
        sess.reply()
        await asyncio.sleep(0)  # let the threadsafe call schedule the check
        assert producer._group_check is not None
        producer._on_teardown_pre_close()
        await _settle()
        return producer.state.n_channels

    assert asyncio.run(go()) == 2
