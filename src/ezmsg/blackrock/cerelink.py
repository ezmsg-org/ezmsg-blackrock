"""CereLink-based source for ezmsg — streams continuous and spike data from Blackrock devices."""

from __future__ import annotations

import asyncio
import enum
import logging
import math
import threading
import time
import typing
from dataclasses import dataclass

import ezmsg.core as ez
import numpy as np
from ezmsg.baseproc import processor_state
from ezmsg.baseproc.stateful import BaseStatefulProducer
from ezmsg.baseproc.units import BaseProducerUnit
from ezmsg.util.messages.axisarray import AxisArray, chain_config_id, compute_config_id, replace
from pycbsdk import ChanInfoField, ChannelType, DeviceType, SampleRate, Session

from .channel_map import CHANNEL_DTYPE, ChannelMapSettings, _array_identity
from .clock import device_to_monotonic_batch_offsets

logger = logging.getLogger(__name__)


def _device_label(device_type: DeviceType | None) -> str:
    """Human-readable name for a device, or ``"None"`` for the idle case."""
    return device_type.name if device_type is not None else "None"


@dataclass
class DeviceStatus:
    """Result of a settings-driven device switch.

    Emitted on ``CereLinkSignalSource.OUTPUT_DEVICE_STATUS`` (and the
    corresponding spike-source output) after each ``_areset_state`` attempt.
    The GUI consumes this to confirm or revert its device selection — the
    snapshot's settings_changed event fires before the open completes and
    so cannot distinguish success from failure.
    """

    device_type: DeviceType | None
    success: bool
    error: str = ""


# --- Device-configuration types ------------------------------------------


@dataclass
class CcfConfig:
    """Load a CCF file. Device-wide configuration — at most one source per
    graph should carry this. Other sources targeting the same device set
    ``configure=None`` (pure subscriber)."""

    path: str


class ChannelSelection(enum.Enum):
    """Sentinel selections for :attr:`SliceConfig.channels` (the cases an
    explicit channel-ID list can't express)."""

    ALL = "all"
    """Every channel matching ``channel_type``; the others are disabled."""

    ENABLED = "enabled"
    """Only the channels the device **already** has enabled for this stream; the
    enabled set is left unchanged. What counts as "enabled" is stream-specific:
    continuous sample-group membership for the signal source (channels are
    retuned to its rate/coupling but never enabled/disabled), and spike-extraction
    state for the spike source (extraction is left exactly as-is, and the source
    subscribes to whatever already has it on)."""


@dataclass
class SliceConfig:
    """Programmatic per-slice device configuration owned by this source.

    The source applies the device state needed to make its subscribed stream
    produce data on ``channels``: ``set_sample_group`` for signal sources,
    ``set_spike_extraction`` for spike sources, plus AC coupling.

    Multiple sources can carry disjoint slices for the same device; pycbsdk
    handles the merge. Overlap with incompatible settings is the user's
    responsibility.
    """

    channels: list[int] | ChannelSelection = ChannelSelection.ALL
    """Which channels this slice targets — one field, three intents:

    - ``list[int]`` — enable exactly these 1-based channel IDs; the other
      channels of ``channel_type`` are disabled. A provided list is always
      respected.
    - :attr:`ChannelSelection.ALL` (default) — enable every channel matching
      ``channel_type``; others disabled.
    - :attr:`ChannelSelection.ENABLED` — leave the device's enabled set as-is and
      only consume it. Signal source: retune the already-streaming channels
      (``disable_others=False``, so an unused front-end bank stays off). Spike
      source: leave spike extraction untouched and subscribe to whatever already
      has it on (``enable_spiking`` is ignored in this mode). An empty enabled
      set yields nothing and warns.
    """

    channel_type: ChannelType = ChannelType.FRONTEND

    ac_input_coupling: bool = False
    """Enable (True) or disable (False) AC coupling (highpass filter) on this slice.
    Note: This is applied unconditionally to CereLinkSignalProducer.
    """

    enable_spiking: bool = False
    """Enable spike extraction on the selected channels (FRONTEND only). Honored
    by :class:`CereLinkSpikeSource`; ignored by signal sources, and ignored when
    ``channels`` is :attr:`ChannelSelection.ENABLED` (which leaves extraction
    exactly as the device has it)."""

    def __post_init__(self):
        if not isinstance(self.channels, (list, ChannelSelection)):
            raise TypeError(
                "SliceConfig.channels must be a list of 1-based channel IDs or a "
                f"ChannelSelection member, not {type(self.channels).__name__}. "
                "Did you mean ChannelSelection.ALL or ChannelSelection.ENABLED?"
            )


DeviceConfig = CcfConfig | SliceConfig | None
"""Device-configuration mode for one source. ``None`` means another source
or component owns the device config; this source only subscribes."""


class CereLinkSignalSettings(ez.Settings):
    """Settings for :class:`CereLinkSignalSource` — emits one continuous
    sample-group as :class:`AxisArray`."""

    device_type: DeviceType | None = None
    """Device to connect to. ``None`` = idle (no Session opened)."""

    subscribe_rate: SampleRate = SampleRate.SR_RAW
    """The sample-group rate this source streams. Defaults to ``SR_RAW``.
    Explicit ``SampleRate.NONE`` is rejected — a Source must subscribe to
    something."""

    configure: DeviceConfig = None
    """Device configuration this source applies on open."""

    cbtime: bool = False
    """True = raw device nanoseconds/1e9; False = ``time.monotonic()`` via clock sync."""

    microvolts: bool = True
    """Convert int16 → µV using each channel's physical scaling from the device
    (pycbsdk's ``Session.get_channel_conversion``).

    ``False`` emits the raw int16 samples, with ``attrs["conversion"]`` and
    ``attrs["offset"]`` recording how to recover microvolts
    (``uV = sample * conversion + offset``, the convention ezmsg-sigproc's
    ``Digitize`` uses and an ezmsg-lsl outlet publishes). ``attrs["unit"]`` is
    ``"uV"`` either way: it names the unit of the values, after conversion."""

    compensate_filter_delay: bool = True
    """Subtract the DC group delay of the low-pass filters in the signal path (the
    analog front end of a hub, and the digital filter of any non-RAW group) from the
    time axis, so each sample is stamped when its voltage occurred at the electrode.
    The applied value, in seconds, is ``attrs["filter_delay"]`` when non-zero. The
    fixed non-filter device latency is not part of this."""

    cont_buffer_dur: float = 0.5
    """Ring buffer duration in seconds."""

    gap_tolerance: float = 0.010
    """The smallest margin, in seconds, above one sample period that the interval
    between two samples' device timestamps must exceed to count as a gap. The
    margin is never less than one period. A step backward is a gap too.

    A batch is cut at a gap, so every message stays regularly sampled, and the
    first message after one starts a new
    :attr:`~ezmsg.util.messages.axisarray.AxisArray.segment`, on which stateful
    processors downstream reset. Device time is used whatever ``cbtime`` is. The
    default matches ezmsg-nwb's, so a recording segments on replay as it did live.
    ``float("inf")`` turns gap detection off. Can be changed while running."""

    cmp_configs: tuple[ChannelMapSettings, ...] = ()
    """One :class:`ChannelMapSettings` per headstage applied after connection."""

    def __post_init__(self):
        if self.subscribe_rate == SampleRate.NONE:
            raise ValueError(
                "subscribe_rate=SampleRate.NONE is not allowed; pass a real "
                "SampleRate (SR_500, SR_1kHz, SR_2kHz, SR_10kHz, SR_30kHz, or "
                "SR_RAW), or omit the argument to use the SR_RAW default."
            )


class CereLinkSpikeSettings(ez.Settings):
    """Settings for :class:`CereLinkSpikeSource` — emits sparse spike events
    as :class:`AxisArray` of shape ``[time, ch, unit=7]`` at the 30 kHz
    spike clock. Unit indices follow the device convention:
    ``0=unsorted, 1..5=sorted, 6=noise (header.type > 5)``."""

    device_type: DeviceType | None = None
    """Device to connect to. ``None`` = idle."""

    configure: DeviceConfig = None
    """Device configuration this source applies on open."""

    cbtime: bool = False
    """True = raw device nanoseconds/1e9; False = ``time.monotonic()`` via clock sync."""

    microvolts: bool = True
    """Reserved for future spike-waveform emission — int16 → µV scaling."""

    spike_buffer_dur: float = 0.5
    """Ring buffer duration in seconds (at the 30 kHz spike clock)."""

    cmp_configs: tuple[ChannelMapSettings, ...] = ()
    """One :class:`ChannelMapSettings` per headstage applied after connection."""

    def __post_init__(self):
        # Symmetry with CereLinkSignalSettings; nothing to validate today.
        pass


# --- Shared producer base + signal/spike leaves --------------------------
#
# `_CereLinkBaseProducer` owns the pycbsdk Session lifecycle and configure
# dispatch. Concrete leaves (`CereLinkSignalProducer`, `CereLinkSpikeProducer`)
# override the stream-specific bits — callback registration, buffer shape,
# `_produce`. Each leaf has its own Source class.


_SettingsT = typing.TypeVar("_SettingsT")
_StateT = typing.TypeVar("_StateT")


@processor_state
class _CereLinkSharedState:
    """State fields common to signal and spike producers."""

    session: Session | None = None
    ch_positions: dict | None = None  # ch_id -> (x, y, size, headstage, bank_num, term)


# Microvolts per one of each unit a channel's scaling may report.
_UV_PER_UNIT = {"v": 1e6, "mv": 1e3, "uv": 1.0, "µv": 1.0, "μv": 1.0, "nv": 1e-3}


def _channel_conversion(conversion: dict | None) -> tuple[float, float]:
    """``(conversion, offset)`` taking one channel's raw samples to microvolts.

    ``conversion`` is pycbsdk's ``Session.get_channel_conversion`` result for the
    channel's physical scaling: ``physical = raw * scale + offset`` in ``unit``
    (``uV`` for a Gemini front end, ``mV`` for NSP analog inputs). Both are
    rescaled from ``unit`` to microvolts. A channel without a usable map
    (``None``, e.g. an unconfigured channel) or with a non-voltage unit passes
    its raw values through: ``(1.0, 0.0)``.
    """
    if conversion is None:
        return 1.0, 0.0
    uv_per_unit = _UV_PER_UNIT.get(conversion["unit"].strip().lower())
    if uv_per_unit is None:
        logger.warning("CereLink: channel scaling in unit %r is not a voltage; passing raw values", conversion["unit"])
        return 1.0, 0.0
    return float(conversion["scale"]) * uv_per_unit, float(conversion["offset"]) * uv_per_unit


def _with_config_id(template: AxisArray, *parts) -> AxisArray:
    """``template`` stamped with its ``config_id``: digested once per (re)build, never per message.

    ``parts`` are plain values that change what the values mean but that the layout digest
    does not cover, such as a raw stream's scaling.
    """
    config_id = compute_config_id(template)
    return replace(template, config_id=chain_config_id(config_id, *parts) if parts else config_id)


def butterworth_dc_group_delay(order: int, fc_hz: float) -> float:
    """DC group delay, in seconds, of an analog Butterworth low-pass: ``sum_k sin((2k-1)pi/2N) / (2 pi fc)``.
    No low-pass (order or corner 0) has none."""
    if order <= 0 or fc_hz <= 0:
        return 0.0
    return sum(math.sin((2 * k - 1) * math.pi / (2 * order)) for k in range(1, order + 1)) / (2 * math.pi * fc_hz)


# Hub front end: 7.5 kHz 3rd-order Butterworth, from a step-response fit, not a device query.
# An NSP's front-end corner (65-125 kHz) is negligible; nPlay replays data, so it has none of its own.
_FRONT_END_DELAY = {
    t: butterworth_dc_group_delay(3, 7500.0) for t in (DeviceType.HUB1, DeviceType.HUB2, DeviceType.HUB3)
}

# Channel-config replies that can change what the stream describes (cbproto
# types.h): the full CHANREP (e.g. a CCF load), CHANREPLABEL, CHANREPSCALE,
# CHANREPAINP (the raw-stream flag, i.e. the RAW group) and CHANREPSMP
# (smpgroup and smpfilter). pycbsdk exports no names.
_GROUP_CONFIG_PKTTYPES = (0x40, 0x41, 0x42, 0x47, 0x48)
# A reconfig sends one reply per channel, so the group is re-read once they stop
# for _GROUP_CHECK_QUIET seconds, but never later than _GROUP_CHECK_MAX after the first.
_GROUP_CHECK_QUIET = 0.2
_GROUP_CHECK_MAX = 1.0


def _per_channel_or_scalar(values: np.ndarray) -> float | np.ndarray:
    """A float when every channel shares the value, else a copy of the per-channel array.

    A scalar matches what ezmsg-sigproc's ``Digitize`` stamps and what an
    ezmsg-lsl outlet can publish in ``<desc>``; a mixed group (e.g. front-end
    and analog-input channels) needs one value per channel along ``ch``.
    """
    if values.size and np.all(values == values[0]):
        return float(values[0])
    return values.copy()


@processor_state
class CereLinkSignalProducerState(_CereLinkSharedState):
    """Signal-producer ring buffer + emission template."""

    buffer_data: np.ndarray | None = None  # int16 [N_t, n_ch]
    buffer_timestamps: np.ndarray | None = None  # uint64 [N_t]
    write_idx: int = 0
    read_idx: int = 0
    last_ts_ns: int | None = None  # device time of the last sample emitted
    channels: list[int] | None = None  # the group's channel ids the stream is built for
    n_channels: int = 0
    dropping: bool = False  # in a run of mismatched batches (warned once per run)
    group_pending: bool = False  # the group's membership changed; drop batches until the rebuild
    dropped_batches: int = 0  # batches dropped while group_pending, reported at the rebuild
    template: AxisArray | None = None
    conversion: np.ndarray | None = None  # float64 [n_ch], raw -> uV slope
    conversion_offset: np.ndarray | None = None  # float64 [n_ch], uV at raw 0 (not a time offset)
    filter_delay: float = 0.0  # seconds subtracted from the time axis offset
    data_event: asyncio.Event | None = None  # set by callback when new samples arrive


class _CereLinkBaseProducer(
    BaseStatefulProducer[_SettingsT, AxisArray, _StateT],
    typing.Generic[_SettingsT, _StateT],
):
    """Shared lifecycle/configure base for one-stream-per-source producers.

    Concrete subclasses override ``_apply_slice_configure``, ``_setup_subscription``,
    and ``_produce``. The async open/close lifecycle is driven by ``_areset_state``
    (run automatically by :class:`BaseStatefulProducer.__acall__` on first call
    and after every :meth:`_request_reset`).
    """

    NONRESET_SETTINGS_FIELDS = frozenset({"cbtime", "microvolts", "cmp_configs", "gap_tolerance"})

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._status_callback: typing.Callable[[DeviceStatus], None] | None = None
        # The output `segment`. Kept off the state so that reopening the device
        # moves it on instead of repeating a number already sent. The first open makes it 0.
        # Only a reopen (which always loses data) or a gap measured in device time moves it;
        # a change made without reopening shows in `config_id` instead.
        self._segment = -1

    def set_status_callback(self, cb: typing.Callable[[DeviceStatus], None]) -> None:
        """Inject the unit's status emitter — wired up by the Source on construct
        so the producer can publish open/close results without holding a Source ref."""
        self._status_callback = cb

    def _emit_status(self, status: DeviceStatus) -> None:
        if self._status_callback is not None:
            self._status_callback(status)

    def _reset_state(self) -> None:
        """Sync reset hook — no-op. Open/configure is async (see ``_areset_state``)."""
        pass

    async def _areset_state(self) -> None:
        """Close any prior session, open and configure a new one.

        On exception leaves state without a session so ``_produce`` returns
        None and the unit stays idle. Status is emitted on both success and
        failure so the host app can reconcile.
        """
        await self._teardown_state()
        if self.settings.device_type is None:
            return  # idle
        try:
            await self._open_and_configure()
        except Exception as exc:
            logger.exception(
                "CereLink: failed to open device=%s",
                _device_label(self.settings.device_type),
            )
            await self._teardown_state()
            self._emit_status(
                DeviceStatus(
                    device_type=self.settings.device_type,
                    success=False,
                    error=str(exc),
                )
            )
            return
        self._emit_status(DeviceStatus(device_type=self.settings.device_type, success=True))

    async def _teardown_state(self) -> None:
        """Release the Session and wake any waiters."""
        self._on_teardown_pre_close()
        if self.state.session is not None:
            try:
                await asyncio.to_thread(self.state.session.__exit__, None, None, None)
            except Exception:
                logger.exception("CereLink: error during async teardown")
            self.state.session = None

    def _on_teardown_pre_close(self) -> None:
        """Subclass hook called before the Session is closed (e.g., to wake await-ers)."""
        pass

    async def _open_and_configure(self) -> None:
        loop = asyncio.get_running_loop()
        self.state.session = await asyncio.to_thread(Session, device_type=self.settings.device_type)
        try:
            await self.state.session.wait_until_running(timeout=10.0)
            await asyncio.to_thread(self._apply_configure)
            await asyncio.to_thread(self._apply_channel_maps)
            # Sync so device responses to load_ccf / set_sample_group / load_channel_map
            # are reflected in pycbsdk's local mirror before downstream readers
            # (e.g., get_group_channels) consult it.
            await asyncio.to_thread(self.state.session.sync)
            self._cache_channel_metadata()
            self._setup_subscription(loop)
            self._segment += 1  # a (re)opened device has lost data: a known gap
        except BaseException:
            logger.exception(
                "CereLink: open_and_configure failed for device_type=%r, settings=%r",
                self.settings.device_type,
                self.settings,
            )
            # Release fds before propagating; outer ``_areset_state`` would also
            # call ``_teardown_state`` on Exception, but doing it here covers
            # BaseException too (KeyboardInterrupt, SystemExit).
            try:
                await asyncio.to_thread(self.state.session.__exit__, None, None, None)
            except Exception:
                logger.exception("CereLink: cleanup-after-failure also failed")
            self.state.session = None
            raise

    def _apply_configure(self) -> None:
        """Apply CcfConfig / SliceConfig device state. Sync — runs in a thread."""
        cfg = self.settings.configure
        if cfg is None:
            return
        if isinstance(cfg, CcfConfig):
            self.state.session.load_ccf_sync(cfg.path)
            return
        # SliceConfig
        self._apply_slice_configure(cfg)

    def _apply_slice_configure(self, cfg: SliceConfig) -> None:
        """Subclass hook: stream-specific slice config (sample-group OR spike-extract)."""
        raise NotImplementedError

    def _enabled_channels(self, channel_type: ChannelType) -> list[int]:
        """1-based IDs of *channel_type* channels the device already has enabled
        for this stream — the set :attr:`ChannelSelection.ENABLED` resolves to.

        Base implementation (the signal-stream meaning): channels currently in a
        continuous sample group, i.e. already streaming. The per-channel
        ``SMPGROUP`` field reads 0 for raw-group channels, so we union the
        membership of every continuous group (``SampleRate`` 1..6) rather than
        trust that field, then intersect with the type filter. The spike producer
        overrides this with its own meaning (spike-extraction state). Call after a
        :meth:`sync` so the device state is fresh.
        """
        sess = self.state.session
        enabled: set[int] = set()
        for sr in SampleRate:
            if sr == SampleRate.NONE:
                continue
            enabled.update(sess.get_group_channels(int(sr)))
        matching = set(sess.get_matching_channel_ids(channel_type))
        return sorted(enabled & matching)

    def _resolve_channels(self, cfg: SliceConfig) -> list[int]:
        """Concrete 1-based channel IDs this slice targets, resolving the
        :attr:`SliceConfig.channels` selection against the device's current
        state (see :class:`ChannelSelection`). ``ENABLED`` :meth:`sync`\\ s first
        so the group membership is fresh."""
        sess = self.state.session
        if cfg.channels is ChannelSelection.ALL:
            return list(sess.get_matching_channel_ids(cfg.channel_type))
        if cfg.channels is ChannelSelection.ENABLED:
            sess.sync()
            return self._enabled_channels(cfg.channel_type)
        return list(cfg.channels)

    def _apply_channel_maps(self) -> None:
        for cmp_cfg in self.settings.cmp_configs:
            if cmp_cfg.filepath:
                self.state.session.load_channel_map(cmp_cfg.filepath, cmp_cfg.start_chan, cmp_cfg.hs_id)

    def _cache_channel_metadata(self) -> None:
        # ``position[]`` carries ``(x, y, size, headstage_id)`` since CereLink
        # #184 (CerebusOSS/CereLink#184); ``bank``/``term`` come from chaninfo
        # (``ChanInfoField``) rather than position, where they were previously
        # encoded. ``x``/``y``/``size`` are in micrometers.
        sess = self.state.session
        all_ids = sess.get_matching_channel_ids(ChannelType.FRONTEND)
        all_pos = sess.get_channels_positions(ChannelType.FRONTEND)
        banks = sess.get_channels_field(ChannelType.FRONTEND, ChanInfoField.BANK)
        terms = sess.get_channels_field(ChannelType.FRONTEND, ChanInfoField.TERM)
        self.state.ch_positions = {
            cid: (pos[0], pos[1], pos[2], pos[3], bank, term)
            for cid, pos, bank, term in zip(all_ids, all_pos, banks, terms)
        }

    def _build_ch_info(self, channels: list[int]) -> np.ndarray:
        n_ch = len(channels)
        ch_info = np.zeros(n_ch, dtype=CHANNEL_DTYPE)
        for i, ch_id in enumerate(channels):
            label = self.state.session.get_channel_label(ch_id)
            ch_info[i]["label"] = label or f"ch{ch_id}"
            x, y, size, headstage, bank_num, term = self.state.ch_positions.get(ch_id, (0, 0, 0, 0, 0, 0))
            ch_info[i]["x"] = x
            ch_info[i]["y"] = y
            ch_info[i]["size"] = size
            ch_info[i]["bank"] = chr(ord("A") + bank_num - 1) if bank_num > 0 else ""
            ch_info[i]["elec"] = term
            ch_info[i]["headstage"] = headstage
            ch_info[i]["array"] = _array_identity(ch_info[i]["label"], headstage, ch_info[i]["bank"])
        return ch_info

    def _device_name(self) -> str:
        return self.settings.device_type.name.upper() if self.settings.device_type is not None else ""

    def _setup_subscription(self, loop: asyncio.AbstractEventLoop) -> None:
        """Subclass hook: register pycbsdk callback, allocate buffer, build template."""
        raise NotImplementedError

    def update_settings(self, new_settings: _SettingsT) -> None:
        """Override to apply ``cmp_configs`` in place when no other RESET field
        changed — preserves the GUI-driven hot-CMP-swap workflow without a
        Session restart."""
        old_cmp = self.settings.cmp_configs
        super().update_settings(new_settings)
        if self._hash != -1 and old_cmp != self.settings.cmp_configs and self.state.session is not None:
            self._reload_channel_maps_in_place()

    def _reload_channel_maps_in_place(self) -> None:
        """Apply current ``cmp_configs`` without restarting the Session.

        ``clear_channel_map()`` resets pycbsdk's overlay so successive applies
        don't accumulate. Subclasses rebuild their template's ``ch`` axis via
        ``_on_channel_maps_reloaded``.
        """
        self.state.session.clear_channel_map()
        for cfg in self.settings.cmp_configs:
            if cfg.filepath:
                self.state.session.load_channel_map(cfg.filepath, cfg.start_chan, cfg.hs_id)
        self._cache_channel_metadata()
        self._on_channel_maps_reloaded()  # restamps config_id; no data is lost, so no new segment

    def _on_channel_maps_reloaded(self) -> None:
        """Subclass hook: rebuild template's ``ch`` axis with refreshed positions."""
        pass

    def close(self) -> None:
        """Synchronous teardown — for ``Source.shutdown()``. Releases the
        Session and wakes any awaiters."""
        self._on_teardown_pre_close()
        if self.state.session is not None:
            try:
                self.state.session.__exit__(None, None, None)
            except Exception:
                logger.exception("CereLink: error during synchronous close")
            self.state.session = None


class CereLinkSignalProducer(_CereLinkBaseProducer[CereLinkSignalSettings, CereLinkSignalProducerState]):
    """Streams one continuous sample-group as :class:`AxisArray`.

    Follows the device's group membership while running: when another client
    (or a CCF load) changes which channels the group samples, the stream is
    rebuilt for the new channels and starts a new ``segment``.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Taken by the batch callback (pycbsdk thread) while it writes the ring,
        # and by _build_stream (loop thread) while it swaps in a new one.
        self._ring_lock = threading.Lock()
        self._group_check: asyncio.TimerHandle | None = None
        self._group_check_deadline: float | None = None

    def _apply_slice_configure(self, cfg: SliceConfig) -> None:
        sess = self.state.session
        if sess is None:
            return
        rate = self.settings.subscribe_rate
        channels = self._resolve_channels(cfg)
        if cfg.channels is ChannelSelection.ENABLED:
            # Retune only the channels the device already streams; never enable
            # or disable one (disable_others=False), so an unused bank stays off.
            if not channels:
                logger.warning(
                    "CereLink: channels=ChannelSelection.ENABLED but no %s channels are "
                    "currently enabled on the device; nothing will stream. Enable channels "
                    "upstream, or use channels=ChannelSelection.ALL to configure all of them.",
                    cfg.channel_type.name,
                )
            disable_others = False
        else:
            # Explicit list or ALL: the resolved set is authoritative; everything
            # else of this channel_type is disabled.
            disable_others = True
        sess.set_sample_group(channels, cfg.channel_type, rate, disable_others=disable_others)
        sess.set_ac_input_coupling(channels, cfg.channel_type, cfg.ac_input_coupling)

    def _setup_subscription(self, loop: asyncio.AbstractEventLoop) -> None:
        st = self.state
        rate = self.settings.subscribe_rate
        st.data_event = asyncio.Event()
        self._build_stream(st.session.get_group_channels(int(rate)))

        # Registered even for an empty group, so the stream starts if the group is
        # filled later. pycbsdk can't unregister one callback, so a rebuild swaps
        # the state behind these rather than registering new ones.
        @st.session.on_group_batch(rate)
        def _on_group_batch(samples, timestamps):
            self._handle_group_batch(samples, timestamps, loop)

        def _on_group_config(header, data):
            # Stop taking batches as soon as membership differs, not when the
            # debounced check runs: a change can pass back through the old width
            # (e.g. a same-count swap), and those batches would go out under the
            # old channels' labels. The mirror is updated before this dispatches;
            # in CLIENT mode it can lag by a packet, which the next reply catches.
            session = st.session
            if not st.group_pending and session is not None and session.get_group_channels(int(rate)) != st.channels:
                with self._ring_lock:
                    st.group_pending = True
            if not loop.is_closed():
                loop.call_soon_threadsafe(self._schedule_group_check, loop)

        for pkt_type in _GROUP_CONFIG_PKTTYPES:
            st.session.on_config(pkt_type)(_on_group_config)

    def _schedule_group_check(self, loop: asyncio.AbstractEventLoop) -> None:
        """Debounce channel-config replies into one :meth:`_check_group` (loop thread)."""
        now = loop.time()
        if self._group_check_deadline is None:
            self._group_check_deadline = now + _GROUP_CHECK_MAX
        if self._group_check is not None:
            self._group_check.cancel()
        self._group_check = loop.call_at(min(now + _GROUP_CHECK_QUIET, self._group_check_deadline), self._check_group)

    def _check_group(self) -> None:
        """Rebuild the stream if the group's channel list changed since it was built.

        The config mirror is updated before pycbsdk dispatches the reply, so it
        is current here. Batches that arrived while the change was pending were
        dropped by :meth:`_handle_group_batch`, hence the new segment.
        """
        self._group_check = self._group_check_deadline = None
        st = self.state
        if st.session is None:
            return
        channels = st.session.get_group_channels(int(self.settings.subscribe_rate))
        if channels == st.channels:
            # Membership unchanged (or changed and changed back): nothing to
            # rebuild. Any batches dropped meanwhile leave a gap in device time,
            # which starts a new segment.
            with self._ring_lock:
                st.group_pending = False
            # Labels, scaling or filters may still have changed; samples sent
            # before this ran carry the old description.
            if self._refresh_channel_metadata():
                logger.info(
                    "CereLink: %s channel labels, scaling or filters changed; updated the stream description",
                    self.settings.subscribe_rate.name,
                )
            return
        logger.info(
            "CereLink: %s group changed from %d to %d channels; rebuilding the stream (%d batches dropped)",
            self.settings.subscribe_rate.name,
            len(st.channels or ()),
            len(channels),
            st.dropped_batches,
        )
        self._build_stream(channels)
        self._segment += 1
        # Wake a _produce waiting on the old ring: an emptied group sends no more
        # batches to do it, and would leave it waiting forever.
        st.data_event.set()

    def _build_stream(self, channels: list[int]) -> None:
        """Size everything for ``channels``: ring buffer, scaling, filter delay, template.

        Only the ring fields are read by the batch callback, so only they are
        swapped under the lock; the rest is read on the loop thread, which this
        runs on.
        """
        st = self.state
        if not channels:
            with self._ring_lock:
                st.channels = []
                st.n_channels = 0
                st.group_pending = False
                st.dropped_batches = 0
            return
        rate = self.settings.subscribe_rate
        n_ch = len(channels)
        fs = rate.hz
        buff_samples = max(1, int(self.settings.cont_buffer_dur * fs))

        conversion, conversion_offset = self._compute_conversion(channels)
        ch_info = self._build_ch_info(channels)
        time_ax = AxisArray.TimeAxis(fs, offset=0.0)
        ch_ax = AxisArray.CoordinateAxis(data=ch_info, dims=["ch"], unit="struct")
        # Compute the channel fingerprint once, now. It is cached on the axis and
        # pickled with it, and every message reuses this same axis object, so one
        # checksum here covers the whole subscription. Left cold it would be
        # computed by the first stateful consumer in this process -- and, because
        # unpickling builds a new axis object per message, by the first consumer
        # in every other process, on every message, for the life of the stream.
        ch_ax.fingerprint
        template = AxisArray(
            np.zeros((0, n_ch), dtype=np.float64 if self.settings.microvolts else np.int16),
            dims=["time", "ch"],
            axes={"time": time_ax, "ch": ch_ax},
            key=rate.name,
            # Messages append along `time`; everything else describes the
            # subscription. Consumers key their cached state on that distinction.
            stream_dim="time",
        )

        st.conversion = conversion
        st.conversion_offset = conversion_offset
        st.filter_delay = self._compute_filter_delay(channels)
        st.template = _with_config_id(replace(template, attrs=self._signal_attrs()), *self._scaling())
        st.last_ts_ns = None
        buffer_data = np.zeros((buff_samples, n_ch), dtype=np.int16)
        buffer_timestamps = np.zeros(buff_samples, dtype=np.uint64)
        with self._ring_lock:
            st.channels = list(channels)
            st.buffer_data = buffer_data
            st.buffer_timestamps = buffer_timestamps
            st.write_idx = 0
            st.read_idx = 0
            st.n_channels = n_ch
            st.dropping = st.group_pending = False
            st.dropped_batches = 0

    def update_settings(self, new_settings: CereLinkSignalSettings) -> None:
        """Also relabel the template when ``microvolts`` changes in place (it is non-reset)."""
        old_microvolts = self.settings.microvolts
        super().update_settings(new_settings)
        if self.state.template is not None and self.settings.microvolts != old_microvolts:
            old = self.state.template
            dtype = np.float64 if self.settings.microvolts else np.int16
            # A new dtype, so a new config_id; no data is lost, so no new segment.
            self.state.template = _with_config_id(
                replace(old, data=old.data.astype(dtype), attrs=self._signal_attrs()), *self._scaling()
            )

    def _scaling(self) -> tuple:
        """A raw stream's per-channel ``(conversion, offset)``, folded into ``config_id``:
        the layout digest leaves out ``attrs``, so a new scaling at the same dtype would
        otherwise keep the id. Microvolt values are already scaled."""
        parts = (self.state.filter_delay,) if self.state.filter_delay else ()
        if self.settings.microvolts:
            return parts
        return (tuple(self.state.conversion.tolist()), tuple(self.state.conversion_offset.tolist())) + parts

    def _signal_attrs(self) -> dict:
        """Stream-level attrs for the current ``microvolts`` setting.

        ``unit`` names the values after conversion, so it is ``"uV"`` either
        way; raw messages add ``conversion`` / ``offset`` to get there.
        """
        attrs = {"unit": "uV", "manufacturer": "CereLink", "device": self._device_name()}
        if not self.settings.microvolts:
            attrs["conversion"] = _per_channel_or_scalar(self.state.conversion)
            attrs["offset"] = _per_channel_or_scalar(self.state.conversion_offset)
        if self.state.filter_delay:
            attrs["filter_delay"] = self.state.filter_delay
        return attrs

    def _compute_filter_delay(self, channels: list[int]) -> float:
        """Seconds of low-pass group delay to subtract from the time axis (0 if not compensating)."""
        if not self.settings.compensate_filter_delay:
            return 0.0
        delay = _FRONT_END_DELAY.get(self.settings.device_type, 0.0)
        if self.settings.subscribe_rate != SampleRate.SR_RAW:  # RAW bypasses the digital filter
            session = self.state.session
            delays = set()
            for ch_id in channels:
                info = session.get_filter_info(session.get_channel_smpfilter(ch_id))
                # mHz -> Hz
                delays.add(butterworth_dc_group_delay(info["lporder"], info["lpfreq"] / 1000) if info else 0.0)
            if len(delays) > 1:
                logger.warning("CereLink: channels in the group have different filters; using the shortest delay")
            delay += min(delays, default=0.0)
        return delay

    def _compute_conversion(self, channels: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Per-channel ``(conversion, offset)`` with ``uV = raw * conversion + offset``."""
        session = self.state.session
        pairs = [_channel_conversion(session.get_channel_conversion(ch_id, source="physical")) for ch_id in channels]
        conversion = np.array([c for c, _ in pairs], dtype=np.float64)
        offset = np.array([o for _, o in pairs], dtype=np.float64)
        return conversion, offset

    def _handle_group_batch(
        self,
        samples: np.ndarray,
        timestamps: np.ndarray,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        with self._ring_lock:
            self._write_ring(samples, timestamps, loop)

    def _write_ring(self, samples: np.ndarray, timestamps: np.ndarray, loop: asyncio.AbstractEventLoop) -> None:
        st = self.state
        if st.group_pending:  # membership changed; _check_group is about to rebuild
            st.dropped_batches += 1
            return
        n_ch = st.n_channels
        width = samples.shape[1]
        if width == n_ch + 1 and n_ch % 2:
            samples = samples[:, :n_ch]  # the batch is dlen*2 wide: one dword-padding column
        elif width != n_ch:
            # Sized for a different group, e.g. still in flight across
            # set_sample_group (#57). Narrower can't be written; wider would put
            # samples on the wrong channels. Drop it, warning once per run.
            if not st.dropping:
                st.dropping = True
                logger.warning(
                    "CereLink: dropping %d-channel batch(es) on a %d-channel subscription (group changing?)",
                    width,
                    n_ch,
                )
            return
        st.dropping = False
        w = st.write_idx
        n = len(timestamps)
        buff_len = len(st.buffer_timestamps)
        end = w + n
        if end <= buff_len:
            st.buffer_data[w:end, :] = samples
            st.buffer_timestamps[w:end] = timestamps
        else:
            first = buff_len - w
            st.buffer_data[w:buff_len, :] = samples[:first]
            st.buffer_timestamps[w:buff_len] = timestamps[:first]
            rest = n - first
            st.buffer_data[:rest, :] = samples[first:]
            st.buffer_timestamps[:rest] = timestamps[first:]
        st.write_idx = end % buff_len
        if loop.is_running():
            loop.call_soon_threadsafe(st.data_event.set)
        else:
            st.data_event.set()

    def _on_teardown_pre_close(self) -> None:
        if self._group_check is not None:
            self._group_check.cancel()
            self._group_check = self._group_check_deadline = None
        if self.state.data_event is not None:
            self.state.data_event.set()

    def _on_channel_maps_reloaded(self) -> None:
        self._refresh_channel_metadata()

    def _refresh_channel_metadata(self) -> bool:
        """Re-read the stream's channel labels/positions, scaling and filter delay,
        and restamp the template if any changed. Returns whether it did.

        Uses the channels the stream is built for, not a fresh query: a group
        change not yet picked up by _check_group must not resize the ch axis
        alone. No data is lost, so no new segment; the new ``config_id`` tells
        consumers the description changed.
        """
        st = self.state
        channels = st.channels
        if not channels or st.template is None:
            return False
        ch_info = self._build_ch_info(channels)
        conversion, conversion_offset = self._compute_conversion(channels)
        filter_delay = self._compute_filter_delay(channels)
        old = st.template
        if (
            np.array_equal(ch_info, old.axes["ch"].data)
            and np.array_equal(conversion, st.conversion)
            and np.array_equal(conversion_offset, st.conversion_offset)
            and filter_delay == st.filter_delay
        ):
            return False
        new_ch_ax = AxisArray.CoordinateAxis(data=ch_info, dims=["ch"], unit="struct")
        new_ch_ax.fingerprint
        st.conversion = conversion
        st.conversion_offset = conversion_offset
        st.filter_delay = filter_delay
        st.template = _with_config_id(
            replace(old, axes={**old.axes, "ch": new_ch_ax}, attrs=self._signal_attrs()), *self._scaling()
        )
        return True

    async def _produce(self) -> AxisArray | None:
        st = self.state
        if st.session is None or st.n_channels == 0:
            await asyncio.sleep(0.1)
            return None
        while True:
            read_idx = st.read_idx
            write_idx = st.write_idx
            buff_len = len(st.buffer_timestamps)
            read_term = write_idx if write_idx >= read_idx else buff_len
            if read_idx == read_term:
                st.data_event.clear()
                await st.data_event.wait()
                if st.session is None or st.n_channels == 0:  # closed, or group emptied, while waiting
                    return None
                continue

            # Gaps are judged on device time, in integer ns, whatever clock the
            # offsets are given in. Cut the batch at the first one; the rest goes
            # out on the next call, where it is seen as starting a new segment.
            period_ns = 1e9 * st.template.axes["time"].gain
            margin_ns = max(self.settings.gap_tolerance * 1e9, period_ns)
            ts_ns = st.buffer_timestamps[read_idx:read_term].astype(np.int64)
            breaks = np.flatnonzero(np.abs(np.diff(ts_ns) - period_ns) > margin_ns)
            if breaks.size:
                read_term = read_idx + int(breaks[0]) + 1
            if st.last_ts_ns is not None and abs(int(ts_ns[0]) - st.last_ts_ns - period_ns) > margin_ns:
                self._segment += 1
            st.last_ts_ns = int(ts_ns[read_term - read_idx - 1])

            read_slice = slice(read_idx, read_term)
            out_dat = st.buffer_data[read_slice].copy()
            if self.settings.microvolts:
                out_dat = out_dat * st.conversion[None, :]
                if np.any(st.conversion_offset):
                    out_dat += st.conversion_offset[None, :]

            ts_batch = st.buffer_timestamps[read_slice]
            if self.settings.cbtime:
                new_offset = int(ts_batch[0]) / 1e9
            else:
                # Must convert entire batch for monotonicity.
                offsets = device_to_monotonic_batch_offsets(
                    st.session, ts_batch, stream_id=int(self.settings.subscribe_rate)
                )
                if offsets is not None:
                    new_offset = offsets[0]
                else:
                    new_offset = time.monotonic() - st.template.axes["time"].gain * max(0, len(out_dat) - 1)
            new_offset -= st.filter_delay

            template = st.template
            new_time_ax = replace(template.axes["time"], offset=new_offset)
            result = replace(
                template,
                data=out_dat,
                axes={**template.axes, "time": new_time_ax},
                segment=self._segment,
            )
            st.read_idx = read_term % buff_len
            return result


class CereLinkSignalSource(BaseProducerUnit[CereLinkSignalSettings, AxisArray, CereLinkSignalProducer]):
    """ezmsg Unit that streams one continuous sample-group from a Blackrock device."""

    SETTINGS = CereLinkSignalSettings
    OUTPUT_DEVICE_STATUS = ez.OutputStream(DeviceStatus)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Init in __init__ (not initialize) so the queue exists before
        # device_status's coroutine could attach.
        self._status_queue: asyncio.Queue[DeviceStatus] = asyncio.Queue()

    def create_producer(self) -> None:
        super().create_producer()
        self.producer.set_status_callback(self._status_queue.put_nowait)

    def shutdown(self) -> None:
        self.producer.close()

    @ez.publisher(OUTPUT_DEVICE_STATUS)
    async def device_status(self) -> typing.AsyncGenerator:
        while True:
            status = await self._status_queue.get()
            yield self.OUTPUT_DEVICE_STATUS, status


# --- Spike producer/source -----------------------------------------------
#
# Spikes are emitted as `AxisArray[time, ch, unit=7]` on a regular cadence
# (`spike_buffer_dur`), with `time` at the device's 30 kHz spike clock and
# `unit` indexing the device convention: 0=unsorted, 1..5=sorted, 6=noise.


_SPIKE_FS = 30000  # device spike clock — fixed by the protocol
_NS_PER_SECOND = 1_000_000_000
_SPIKE_STREAM_ID = 100  # monotonicity stream_id, distinct from sample-rate ids (1..6)
_UNIT_LABELS = np.array(["unsorted", "1", "2", "3", "4", "5", "noise"], dtype="U8")
_SPKOPTS_EXTRACT = 1  # cbAINPSPK_EXTRACT bit in SPKOPTS — spike extraction enabled


@processor_state
class CereLinkSpikeProducerState(_CereLinkSharedState):
    """Spike-producer rolling buffer + emission template."""

    buffer: np.ndarray | None = None  # uint8 [N_t, n_ch, 7]
    n_channels: int = 0
    n_t: int = 0
    template: AxisArray | None = None
    data_event: asyncio.Event | None = None
    chid_to_buffer_idx: dict | None = None  # 1-based chid -> column index
    window_origin_ns: int = -1  # device ts (ns) at buffer[0]; -1 = not yet aligned


class CereLinkSpikeProducer(_CereLinkBaseProducer[CereLinkSpikeSettings, CereLinkSpikeProducerState]):
    """Streams spike events as :class:`AxisArray` of shape ``[time, ch, unit=7]``.

    Time axis is the device's 30 kHz spike clock; ``unit`` axis indexes the
    device convention (0=unsorted, 1..5=sorted, 6=noise — values >5 collapse
    into the noise bucket because the unit axis has fixed length 7).

    Emission cadence is regular: every ``spike_buffer_dur`` seconds, one
    window of shape ``[N_t, n_ch, 7]`` is emitted. Empty windows are emitted
    too (downstream wants a steady time axis). The window before the first
    spike is suppressed — there's no device-time anchor until then.

    Spikes whose timestamp lands beyond the current window's range are
    dropped (a downstream-backpressure failure mode); in normal operation
    ``_produce`` runs at the buffer cadence and the buffer is large enough
    to hold one window of spikes.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Guards state.buffer + state.window_origin_ns. Held by both the
        # asyncio loop (in ``_produce``'s emit-and-reset) and the receive
        # thread (in ``_handle_spike``'s sample-index compute + write).
        # Without this lock, the full-buffer copy+zero in ``_produce`` races
        # with per-spike increments — increments landing between copy and
        # zero would be silently lost.
        self._buffer_lock = threading.Lock()

    def _apply_slice_configure(self, cfg: SliceConfig) -> None:
        if cfg.channels is ChannelSelection.ENABLED:
            # Leave spike extraction exactly as the device has it; _setup_subscription
            # subscribes to whatever already has it on. (enable_spiking is ignored.)
            return
        if cfg.enable_spiking:
            channels = self._resolve_channels(cfg)
            self.state.session.set_spike_extraction(channels, cfg.channel_type, True)

    def _enabled_channels(self, channel_type: ChannelType) -> list[int]:
        """Spike-stream meaning of "enabled" (see base): channels whose spike
        extraction is currently on (the ``cbAINPSPK_EXTRACT`` bit in SPKOPTS),
        sorted ascending. Call after a :meth:`sync` so SPKOPTS is fresh."""
        sess = self.state.session
        ids = sess.get_matching_channel_ids(channel_type)
        opts = sess.get_channels_field(channel_type, ChanInfoField.SPKOPTS)
        return sorted(cid for cid, o in zip(ids, opts) if o & _SPKOPTS_EXTRACT)

    def _setup_subscription(self, loop: asyncio.AbstractEventLoop) -> None:
        cfg = self.settings.configure
        if isinstance(cfg, SliceConfig):
            channel_type = cfg.channel_type
            channels = self._resolve_channels(cfg)
        else:
            # CcfConfig or None: subscribe to all FRONTEND. The device's CCF
            # (or whatever's already configured) decides which of these
            # actually emit spikes; channels with spiking disabled simply
            # never appear in the callback stream.
            channel_type = ChannelType.FRONTEND
            channels = self.state.session.get_matching_channel_ids(channel_type)

        if not channels:
            self.state.n_channels = 0
            return

        n_ch = len(channels)
        n_t = max(1, int(self.settings.spike_buffer_dur * _SPIKE_FS))

        ch_info = self._build_ch_info(channels)
        time_ax = AxisArray.TimeAxis(float(_SPIKE_FS), offset=0.0)
        ch_ax = AxisArray.CoordinateAxis(data=ch_info, dims=["ch"], unit="struct")
        unit_ax = AxisArray.CoordinateAxis(data=_UNIT_LABELS.copy(), dims=["unit"], unit="label")
        # Primed once for the subscription -- see `_setup_subscription` above.
        ch_ax.fingerprint
        unit_ax.fingerprint
        template = AxisArray(
            np.zeros((0, n_ch, 7), dtype=np.uint8),
            dims=["time", "ch", "unit"],
            axes={"time": time_ax, "ch": ch_ax, "unit": unit_ax},
            key="SPIKES",
            stream_dim="time",
            attrs={
                "unit": "count",
                "manufacturer": "CereLink",
                "device": self._device_name(),
            },
        )

        st = self.state
        st.buffer = np.zeros((n_t, n_ch, 7), dtype=np.uint8)
        st.n_channels = n_ch
        st.n_t = n_t
        st.template = _with_config_id(template)
        st.data_event = asyncio.Event()
        st.chid_to_buffer_idx = {ch_id: i for i, ch_id in enumerate(channels)}
        st.window_origin_ns = -1

        @st.session.on_event(channel_type)
        def _on_event(header, data):
            self._handle_spike(header, loop)

    def _handle_spike(self, header, loop: asyncio.AbstractEventLoop) -> None:
        st = self.state
        ch_idx = st.chid_to_buffer_idx.get(header.chid)
        if ch_idx is None:
            return  # not subscribed to this channel (e.g., outside our slice)

        # Clamp values >5 into the noise bucket so they fit the length-7 unit axis.
        unit_idx = header.type if header.type < 6 else 6

        spike_ts = header.time  # device ns
        with self._buffer_lock:
            if st.window_origin_ns == -1:
                # Align the window to the first spike's timestamp; subsequent
                # emissions advance by integer multiples of n_t samples.
                st.window_origin_ns = spike_ts
            if spike_ts < st.window_origin_ns:
                return  # late arrival across a window boundary
            # Integer arithmetic: ``sample_idx = (elapsed_ns * 30_000) // 1e9``.
            # Avoids float truncation jitter that would push some spikes one
            # bin too early. Device-side ns/tick rounding still produces ±1
            # sample jitter, but that's intrinsic to pycbsdk's conversion.
            elapsed_ns = spike_ts - st.window_origin_ns
            sample_idx = (elapsed_ns * _SPIKE_FS) // _NS_PER_SECOND
            if sample_idx >= st.n_t:
                # Past the current window; without rotating the buffer here
                # we drop. In normal operation _produce runs at the buffer
                # cadence and this branch shouldn't hit. If it does
                # repeatedly, downstream isn't keeping up.
                return
            st.buffer[sample_idx, ch_idx, unit_idx] += 1

        if loop.is_running():
            loop.call_soon_threadsafe(st.data_event.set)
        else:
            st.data_event.set()

    def _on_teardown_pre_close(self) -> None:
        if self.state.data_event is not None:
            self.state.data_event.set()

    def _on_channel_maps_reloaded(self) -> None:
        st = self.state
        if st.chid_to_buffer_idx is None or st.template is None:
            return
        # chid_to_buffer_idx ordering is preserved across CMP reloads — only
        # positions/labels change, so we rebuild the ch axis in place.
        channels = sorted(st.chid_to_buffer_idx, key=st.chid_to_buffer_idx.get)
        ch_info = self._build_ch_info(channels)
        new_ch_ax = AxisArray.CoordinateAxis(data=ch_info, dims=["ch"], unit="struct")
        new_ch_ax.fingerprint
        old = st.template
        st.template = _with_config_id(replace(old, axes={**old.axes, "ch": new_ch_ax}))

    async def _produce(self) -> AxisArray | None:
        st = self.state
        if st.session is None or st.n_channels == 0:
            await asyncio.sleep(0.1)
            return None

        if st.window_origin_ns == -1:
            # Block until the first spike sets the window origin. The session
            # close path triggers data_event so this returns cleanly.
            await st.data_event.wait()
            if st.session is None or st.window_origin_ns == -1:
                return None

        # Regular cadence — one window per ``spike_buffer_dur``. The sleep
        # timer is independent of the device clock; window time-axis offsets
        # are computed from ``window_origin_ns`` so they remain aligned to
        # the device regardless of small drifts in _produce's schedule.
        await asyncio.sleep(self.settings.spike_buffer_dur)
        if st.session is None:
            return None

        with self._buffer_lock:
            out_data = st.buffer.copy()
            st.buffer[:] = 0
            emit_origin_ns = st.window_origin_ns
            # Advance origin by one buffer's worth of samples in integer ns.
            # ``ceil_div`` rather than floor avoids overlap between successive
            # windows: window K covers [origin, origin + advance_ns), and
            # window K+1 starts at origin + advance_ns.
            advance_ns = (st.n_t * _NS_PER_SECOND + _SPIKE_FS - 1) // _SPIKE_FS
            st.window_origin_ns += advance_ns

        if self.settings.cbtime:
            new_offset = emit_origin_ns / 1e9
        else:
            # Must convert entire batch for monotonicity.
            last_ns = emit_origin_ns + ((st.n_t - 1) * _NS_PER_SECOND) // _SPIKE_FS
            offsets = device_to_monotonic_batch_offsets(
                st.session, (emit_origin_ns, last_ns), stream_id=_SPIKE_STREAM_ID
            )
            if offsets is None:
                # We just finished accumulating one window of length `st.n_t`
                # samples at `_SPIKE_FS`, so the window's origin was one window
                # duration ago.
                new_offset = time.monotonic() - st.n_t / _SPIKE_FS
            else:
                new_offset = offsets[0]

        template = st.template
        new_time_ax = replace(template.axes["time"], offset=new_offset)
        # Sparse spikes cannot show a gap; the segment only moves on when the device is reopened.
        return replace(template, data=out_data, axes={**template.axes, "time": new_time_ax}, segment=self._segment)


class CereLinkSpikeSource(BaseProducerUnit[CereLinkSpikeSettings, AxisArray, CereLinkSpikeProducer]):
    """ezmsg Unit that streams spike events as `AxisArray[time, ch, unit=7]`."""

    SETTINGS = CereLinkSpikeSettings
    OUTPUT_DEVICE_STATUS = ez.OutputStream(DeviceStatus)

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._status_queue: asyncio.Queue[DeviceStatus] = asyncio.Queue()

    def create_producer(self) -> None:
        super().create_producer()
        self.producer.set_status_callback(self._status_queue.put_nowait)

    def shutdown(self) -> None:
        self.producer.close()

    @ez.publisher(OUTPUT_DEVICE_STATUS)
    async def device_status(self) -> typing.AsyncGenerator:
        while True:
            status = await self._status_queue.get()
            yield self.OUTPUT_DEVICE_STATUS, status
