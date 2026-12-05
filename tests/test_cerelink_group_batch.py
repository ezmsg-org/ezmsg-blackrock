"""``_handle_group_batch`` against batches whose width doesn't match the subscription (#57). No hardware needed."""

import asyncio
import logging

import numpy as np
import pytest

from ezmsg.blackrock.cerelink import CereLinkSignalProducer, CereLinkSignalSettings, DeviceType


def _producer(n_ch: int) -> CereLinkSignalProducer:
    producer = CereLinkSignalProducer(settings=CereLinkSignalSettings(device_type=DeviceType.NPLAY))
    st = producer.state
    st.n_channels = n_ch
    st.buffer_data = np.zeros((100, n_ch), dtype=np.int16)
    st.buffer_timestamps = np.zeros(100, dtype=np.uint64)
    st.data_event = asyncio.Event()
    return producer


def _feed(producer, width: int, n: int = 3) -> None:
    samples = np.arange(n * width, dtype=np.int16).reshape(n, width)
    loop = asyncio.new_event_loop()  # not running: the handler sets the event directly
    try:
        producer._handle_group_batch(samples, np.arange(n, dtype=np.uint64), loop)
    finally:
        loop.close()


@pytest.mark.parametrize(("n_ch", "width"), [(256, 254), (254, 256), (3, 6)])
def test_mismatched_batch_is_dropped_with_one_warning(n_ch, width, caplog):
    producer = _producer(n_ch)
    with caplog.at_level(logging.WARNING, logger="ezmsg.blackrock.cerelink"):
        _feed(producer, width)
        _feed(producer, width)
    assert producer.state.write_idx == 0  # nothing written
    assert len([r for r in caplog.records if "dropping" in r.message]) == 1
    _feed(producer, n_ch)  # the right width still goes through afterwards
    assert producer.state.write_idx == 3


def test_odd_channel_count_drops_the_padding_column():
    producer = _producer(3)
    _feed(producer, 4)
    assert producer.state.write_idx == 3
    np.testing.assert_array_equal(producer.state.buffer_data[:3], np.arange(12).reshape(3, 4)[:, :3])
