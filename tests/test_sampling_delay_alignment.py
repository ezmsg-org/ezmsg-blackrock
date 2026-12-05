"""Tests for the per-channel sampling-delay alignment transformer.

Pins the three properties that make it useful:

* **Chunk invariance** -- streaming in any chunking reproduces the whole-buffer
  result exactly (the FIR history is carried in state).
* **Alignment** -- after alignment a ``tau_c``-misaligned common-mode collapses
  to (near) identical channels, so CAR's residual drops by orders of magnitude
  at high frequency, where un-aligned CAR fails.
* **Rail handling** -- with ``rail_threshold`` set, a clipped run is held rather
  than rung through the filter, keeping the output bounded.
* **Response** -- every within-bank slot's filter meets an explicit phase and
  magnitude tolerance over its documented passband, which is what justifies the
  default ``filter_len``.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from ezmsg.util.messages.axisarray import AxisArray, CoordinateAxis, LinearAxis, compute_config_id

import ezmsg.blackrock.sampling_delay_alignment as sda
from ezmsg.blackrock.sampling_delay_alignment import (
    SamplingDelayAlignmentSettings,
    SamplingDelayAlignmentTransformer,
)

FS = 30000.0
BANK = 32
INTERVAL = 64.0 / 66.0e6


def sampling_delay_alignment(**kwargs) -> SamplingDelayAlignmentTransformer:
    return SamplingDelayAlignmentTransformer(settings=SamplingDelayAlignmentSettings(**kwargs))


def _aa(data: np.ndarray, offset: float = 0.0) -> AxisArray:
    return AxisArray(
        data=data,
        dims=["time", "ch"],
        axes={"time": LinearAxis(offset=offset, gain=1.0 / FS)},
        key="align",
    )


def _stream(proc, data: np.ndarray, chunk_sizes: list[int]) -> np.ndarray:
    outs, start = [], 0
    for size in chunk_sizes:
        outs.append(proc(_aa(data[start : start + size], offset=start / FS)).data)
        start += size
    assert start == data.shape[0]
    return np.concatenate(outs, axis=0)


def test_streaming_is_chunk_invariant():
    """Any chunking reproduces the whole-buffer output (carried FIR history)."""
    n, nch = 6000, 64
    x = np.random.default_rng(0).standard_normal((n, nch)).astype(np.float32)
    split = [7, 13, 500] + [500] * 10 + [480]
    assert sum(split) == n

    whole = _stream(sampling_delay_alignment(), x, [n])
    chunked = _stream(sampling_delay_alignment(), x, split)
    np.testing.assert_allclose(whole, chunked, rtol=0, atol=1e-6)


def test_alignment_collapses_misaligned_common_mode():
    """A tau_c-misaligned high-frequency common-mode becomes ~identical across
    channels after alignment, so CAR removes it where un-aligned CAR can't."""
    f, n, nch = 5000.0, 10000, 128
    t = np.arange(n) / FS
    tau = (np.arange(nch) % BANK) * INTERVAL
    x = np.cos(2 * np.pi * f * (t[:, None] + tau[None, :])).astype(np.float32)
    y = _stream(sampling_delay_alignment(), x, [n])

    seg = slice(64, -64)  # skip the FIR/bulk-delay transient

    def car_resid(d):
        r = d - d.mean(axis=1, keepdims=True)
        return np.sqrt(np.mean(r[seg] ** 2)) / np.sqrt(np.mean(d[seg] ** 2))

    # Un-aligned CAR leaves a large 5 kHz residual (~0.28, i.e. ~-11 dB);
    # alignment collapses the channels so the residual nearly vanishes.
    assert car_resid(x) > 0.2
    assert car_resid(y) < 0.01
    assert car_resid(y) < 0.05 * car_resid(x)


def test_rail_handling_bounds_output():
    """A clipped run is held (not rung through the FIR) when rail_threshold is
    set; without it the filter spreads the rail."""
    n, nch = 4000, 16
    x = np.random.default_rng(1).standard_normal((n, nch)).astype(np.float32)
    xr = x.copy()
    xr[1000:1003, 5] = 1e4  # railed run on one channel

    guarded = _stream(sampling_delay_alignment(rail_threshold=8000.0), xr, [n])
    unguarded = _stream(sampling_delay_alignment(rail_threshold=None), xr, [n])

    near = slice(995, 1040)  # around the rail (after the bulk delay)
    assert np.abs(guarded[near, 5]).max() < 100.0  # bounded to signal scale
    assert np.abs(unguarded[near, 5]).max() > 1000.0  # FIR rings on the rail


def test_output_offset_accounts_for_bulk_delay():
    """The time-axis offset is shifted back by the FIR bulk delay so output
    timestamps stay physical."""
    filter_len = 33
    proc = sampling_delay_alignment(filter_len=filter_len)
    x = np.random.default_rng(2).standard_normal((100, 8)).astype(np.float32)
    out = proc(_aa(x, offset=5.0))
    m = (filter_len - 1) // 2
    assert out.axes["time"].offset == pytest.approx(5.0 - m / FS)


def _car_resid(d: np.ndarray, seg: slice = slice(64, -64)) -> float:
    r = d - d.mean(axis=1, keepdims=True)
    return float(np.sqrt(np.mean(r[seg] ** 2)) / np.sqrt(np.mean(d[seg] ** 2)))


def test_metadata_slot_overrides_acquisition_order():
    """When the ch axis carries bank/elec metadata, the sweep slot is taken from
    elec, so alignment works even with channels shuffled out of hardware order --
    where the bank_size fallback (slot = c % bank_size) mis-aligns them."""
    f, n, nch = 5000.0, 10000, 64
    t = np.arange(n) / FS
    # A shuffled layout: array position i is some physical (bank, elec), so
    # i % BANK does NOT equal the true within-bank slot (elec - 1).
    perm = np.random.default_rng(7).permutation(nch)
    elec = (perm % BANK) + 1
    bank = np.array([chr(ord("A") + b) for b in (perm // BANK)])
    tau = (elec - 1) * INTERVAL  # true per-channel sampling delay
    x = np.cos(2 * np.pi * f * (t[:, None] + tau[None, :])).astype(np.float32)

    ch_data = np.zeros(nch, dtype=np.dtype([("bank", "U1"), ("elec", "i4")]))
    ch_data["bank"] = bank
    ch_data["elec"] = elec
    ch_axis = CoordinateAxis(data=ch_data, dims=["ch"], unit="struct")
    msg = AxisArray(
        data=x,
        dims=["time", "ch"],
        axes={"time": LinearAxis(offset=0.0, gain=1.0 / FS), "ch": ch_axis},
        key="align",
    )

    # Metadata-driven slots collapse the misaligned common mode...
    y_meta = sampling_delay_alignment()(msg).data
    assert _car_resid(y_meta) < 0.01
    # ...whereas the bank_size fallback (no metadata) can't, because the shuffled
    # channel order doesn't match c % bank_size.
    y_fallback = sampling_delay_alignment()(_aa(x)).data
    assert _car_resid(y_fallback) > 0.2


def test_filter_len_zero_is_passthrough():
    """filter_len=0 disables alignment: the input is returned unchanged (same
    data, no FIR built, no bulk-delay offset shift)."""
    proc = sampling_delay_alignment(filter_len=0)
    x = np.random.default_rng(4).standard_normal((300, 32)).astype(np.float32)
    out = proc(_aa(x, offset=2.0))
    np.testing.assert_array_equal(out.data, x)
    assert out.axes["time"].offset == 2.0  # no bulk-delay shift
    assert proc.state.fir is None  # _reset_state skipped filter design


def test_rail_threshold_is_nonreset():
    """rail_threshold is in NONRESET_SETTINGS_FIELDS: changing it updates the
    rail behavior without rebuilding the (expensive) filter state."""
    proc = sampling_delay_alignment()  # rail_threshold=None
    x = np.random.default_rng(5).standard_normal((500, 16)).astype(np.float32)
    proc(_aa(x))  # builds filter state
    fir_before, hash_before = proc.state.fir, proc._hash
    assert fir_before is not None

    proc.update_settings(SamplingDelayAlignmentSettings(rail_threshold=8000.0))
    assert proc._hash == hash_before  # no reset requested
    assert proc.state.fir is fir_before  # filters not rebuilt

    # ...and the new threshold is honored on the next (same-metadata) chunk.
    xr = x.copy()
    xr[100:103, 5] = 1e4
    out = proc(_aa(xr, offset=500 / FS))
    assert np.abs(out.data[95:140, 5]).max() < 100.0  # rail held, not rung


def test_dtype_change_resets_state():
    """A declared stream switching dtype at the same shape/key/gain rebuilds the
    per-dtype state (taps, history), so the new chunk matches a fresh processor."""
    rng = np.random.default_rng(6)

    def declared(x: np.ndarray, offset: float = 0.0) -> AxisArray:
        msg = _aa(x, offset=offset)
        msg.config_id = compute_config_id(msg)
        return msg

    proc = sampling_delay_alignment()
    proc(declared((rng.standard_normal((500, 16)) * 1000).astype(np.int16)))
    x64 = rng.standard_normal((500, 16))
    out = proc(declared(x64, offset=500 / FS))
    expected = sampling_delay_alignment()(declared(x64, offset=500 / FS))
    assert out.data.dtype == np.float64
    np.testing.assert_allclose(out.data, expected.data, rtol=1e-12, atol=1e-12)


def test_passthrough_shape_and_dtype():
    proc = sampling_delay_alignment()
    x = np.random.default_rng(3).standard_normal((500, 32)).astype(np.float32)
    out = proc(_aa(x))
    assert out.data.shape == x.shape
    assert out.data.dtype == x.dtype


@pytest.mark.parametrize("backend", ["mlx", "torch"])
def test_array_api_backend_matches_numpy(backend):
    """Other Array-API backends reproduce the numpy result (output stays on the
    backend) and run the rail forward-fill on-device too."""
    mod = pytest.importorskip("mlx.core" if backend == "mlx" else "torch")
    if backend == "mlx":
        to_backend, to_numpy, arr_type = (lambda a: mod.array(a), np.array, mod.array)
    else:
        to_backend, to_numpy, arr_type = (mod.from_numpy, lambda a: a.numpy(), mod.Tensor)

    n, nch = 6000, 64
    x = np.random.default_rng(0).standard_normal((n, nch)).astype(np.float32)
    x[1000:1003, 5] = 1e4  # a railed run to exercise the on-device forward-fill
    chunks = [250] * (n // 250)

    def make():
        return sampling_delay_alignment(rail_threshold=8000.0)

    y_np = _stream(make(), x, chunks)

    proc = make()
    outs, start, last = [], 0, None
    for size in chunks:
        msg = AxisArray(
            data=to_backend(x[start : start + size]),
            dims=["time", "ch"],
            axes={"time": LinearAxis(offset=start / FS, gain=1.0 / FS)},
            key="align",
        )
        last = proc(msg).data
        outs.append(to_numpy(last))
        start += size
    y_backend = np.concatenate(outs, axis=0)

    assert isinstance(last, arr_type)
    # Explicit float32 tolerance: MLX evaluates the FIR as a depthwise
    # convolution rather than a tap-sum, so it accumulates in a different order
    # than numpy. On the held-rail samples (~1e4) that shows up as ~2e-3
    # absolute -- 1.8e-7 relative, i.e. float32 eps, not a behavior difference.
    np.testing.assert_allclose(y_backend, y_np, rtol=1e-6, atol=1e-5)


# ---------------------------------------------------------------------------
# Fractional-delay response: what sets the default filter_len
# ---------------------------------------------------------------------------

# The alignment exists to remove up to ~81 deg of cross-channel skew at 7.5 kHz.
# Residual error three orders of magnitude below that is well past the point of
# diminishing returns, so the requirement for a usable filter_len is: over the
# intended passband, across every within-bank slot, at most 0.05 deg of phase
# error and 0.01 dB of magnitude error.
MAX_PHASE_ERR_DEG = 0.05
MAX_MAG_ERR_DB = 0.01


def _response_error(filter_len: int, band_hi: float) -> tuple[float, float]:
    """Worst-case (phase error in degrees, magnitude error in dB) over
    ``0..band_hi``, across all ``BANK`` slots, for the filters the transformer
    actually designs -- read back from its state, not re-derived here."""
    proc = sampling_delay_alignment(filter_len=filter_len)
    proc(_aa(np.zeros((filter_len + 1, BANK), dtype=np.float32)))
    h = proc.state.fir  # (filter_len, BANK)
    m = proc.state.bulk_delay

    w = 2 * np.pi * np.linspace(0.0, band_hi, 2001) / FS
    resp = np.exp(-1j * w[:, None] * np.arange(filter_len)[None, :]) @ h
    ideal_delay = m + np.arange(BANK) * INTERVAL * FS  # bulk + per-slot fraction
    ideal = np.exp(-1j * w[:, None] * ideal_delay[None, :])
    phase_deg = np.abs(np.angle(resp * np.conj(ideal))) * 180.0 / np.pi
    mag_db = np.abs(20.0 * np.log10(np.abs(resp)))
    return float(phase_deg.max()), float(mag_db.max())


@pytest.mark.parametrize(
    ("filter_len", "band_hi"),
    [
        (7, 500.0),  # LFP-only pipelines
        (9, 3000.0),
        (13, 7500.0),  # the default: full broadband/spike band
        (33, 7500.0),  # the former default, still supported
    ],
)
def test_filter_response_meets_tolerance(filter_len, band_hi):
    """Each documented (filter_len, passband) pair holds the tolerance for every
    within-bank slot -- this is the table in the ``filter_len`` docstring."""
    phase_deg, mag_db = _response_error(filter_len, band_hi)
    assert phase_deg < MAX_PHASE_ERR_DEG
    assert mag_db < MAX_MAG_ERR_DB


def test_default_filter_len_is_the_shortest_that_covers_the_spike_band():
    """13 is the default because it is the shortest odd length meeting the
    broadband tolerance -- 11 misses it, so the latency can't be cut further."""
    assert SamplingDelayAlignmentSettings().filter_len == 13
    phase_deg, _ = _response_error(11, 7500.0)
    assert phase_deg > MAX_PHASE_ERR_DEG


def test_filter_len_one_is_unity_gain_and_carries_no_history():
    """A single tap normalizes to 1, so it passes the input through with no bulk
    delay -- and, unlike a longer filter, carries no inter-chunk history."""
    proc = sampling_delay_alignment(filter_len=1)
    x = np.random.default_rng(8).standard_normal((64, 32)).astype(np.float32)
    out = proc(_aa(x, offset=1.0))
    np.testing.assert_allclose(out.data, x, rtol=1e-6, atol=1e-6)
    assert out.axes["time"].offset == pytest.approx(1.0)
    assert proc.state.hist.shape[0] == 0


# ---------------------------------------------------------------------------
# Rail forward-fill: the one-pass and portable-scan formulations must agree
# ---------------------------------------------------------------------------


class _NoAccumulateNamespace:
    """numpy, but with ``maximum`` as a plain binary function.

    numpy, cupy and MLX all have a one-pass running max; torch and jax reach the
    portable Hillis-Steele scan instead. Hiding ``maximum.accumulate`` selects
    that scan so it stays covered without those backends installed.
    """

    maximum = staticmethod(lambda a, b: np.maximum(a, b))

    def __getattr__(self, name):
        return getattr(np, name)


def test_rail_fill_scan_matches_one_pass():
    """The portable scan and the one-pass running max hold the same samples."""
    fill = SamplingDelayAlignmentTransformer._fill_rails
    x = np.random.default_rng(11).standard_normal((257, 8)).astype(np.float32)
    x[0:2, 0] = 1e4  # leading rail: nothing valid to hold yet
    x[100:130, 3] = 1e4  # a long run
    x[-1, 7] = 1e4  # trailing rail

    one_pass = fill(x, 8000.0, np, False)
    scan = fill(x, 8000.0, _NoAccumulateNamespace(), False)
    np.testing.assert_array_equal(one_pass, scan)

    # ...and both hold the last valid value, falling back to the first sample
    # when a channel rails before any valid sample has been seen.
    assert np.all(one_pass[0:2, 0] == x[0, 0])
    assert np.all(one_pass[100:130, 3] == x[99, 3])
    assert one_pass[-1, 7] == x[-2, 7]


# ---------------------------------------------------------------------------
# MLX fast path
# ---------------------------------------------------------------------------


def test_mlx_conv_path_matches_tap_loop(monkeypatch):
    """The MLX depthwise-conv FIR reproduces the portable tap-sum (to float32),
    is chunk-invariant, keeps its kernel and history on-device, and builds the
    kernel once."""
    mx = pytest.importorskip("mlx.core")
    n, nch = 2000, 64
    x = np.random.default_rng(9).standard_normal((n, nch)).astype(np.float32)
    x[500:503, 7] = 1e4  # exercise the cummax rail fill on the same path
    chunks = [3, 30, 300, 1000, 667]
    assert sum(chunks) == n

    def run(proc, sizes=chunks):
        outs, start = [], 0
        for size in sizes:
            msg = AxisArray(
                data=mx.array(x[start : start + size]),
                dims=["time", "ch"],
                axes={"time": LinearAxis(offset=start / FS, gain=1.0 / FS)},
                key="align",
            )
            outs.append(np.array(proc(msg).data))
            start += size
        return np.concatenate(outs, axis=0)

    conv_proc = sampling_delay_alignment(rail_threshold=8000.0)
    y_conv = run(conv_proc)
    y_whole = run(sampling_delay_alignment(rail_threshold=8000.0), sizes=[n])
    np.testing.assert_allclose(y_conv, y_whole, rtol=1e-6, atol=1e-5)

    # Same transformer with the cached kernel suppressed -> the tap-sum fallback.
    monkeypatch.setattr(
        SamplingDelayAlignmentTransformer,
        "_mlx_conv_weight",
        staticmethod(lambda *args: None),
    )
    loop_proc = sampling_delay_alignment(rail_threshold=8000.0)
    y_loop = run(loop_proc)

    assert loop_proc.state.conv_w is None
    assert isinstance(conv_proc.state.conv_w, mx.array)
    assert isinstance(conv_proc.state.hist, mx.array)
    np.testing.assert_allclose(y_conv, y_loop, rtol=1e-6, atol=1e-5)


def test_mlx_conv_weight_is_built_once_per_state():
    """The kernel layout is cached at state reset, not rebuilt per message."""
    mx = pytest.importorskip("mlx.core")
    proc = sampling_delay_alignment()
    x = np.random.default_rng(10).standard_normal((300, 32)).astype(np.float32)

    def msg(start, size):
        return AxisArray(
            data=mx.array(x[start : start + size]),
            dims=["time", "ch"],
            axes={"time": LinearAxis(offset=start / FS, gain=1.0 / FS)},
            key="align",
        )

    proc(msg(0, 100))
    w = proc.state.conv_w
    proc(msg(100, 50))  # a different chunk length must not trigger a rebuild
    assert proc.state.conv_w is w


# ---------------------------------------------------------------------------
# numba fast path (numpy backend, optional accel extra)
# ---------------------------------------------------------------------------


@pytest.fixture
def _no_numba(monkeypatch):
    """Force the portable Array-API path by hiding the numba kernels, so a test
    can compare against it regardless of whether numba is installed."""
    monkeypatch.setattr(sda, "_nb", None)


def test_numba_path_matches_portable(_no_numba):
    """With numba installed the numpy FIR and rail fill reproduce the portable
    tap-sum + scan (to float32), and the streaming result is chunk-invariant.

    The chunk list spans the serial/parallel FIR split (one chunk exceeds
    ``PARALLEL_MIN_SAMPLES``) so both jitted kernels run."""
    nb = pytest.importorskip("ezmsg.blackrock._numba_kernels")
    assert sda._nb is None  # fixture applied; recompute the portable reference
    n, nch = 12000, 48
    x = np.random.default_rng(20).standard_normal((n, nch)).astype(np.float32)
    x[1000:1004, 6] = 1e4  # a railed run for the forward-fill
    y_portable = _stream(sampling_delay_alignment(rail_threshold=8000.0), x, [n])

    # Restore numba and run the same data, chunked across the parallel threshold.
    sda._nb = nb
    chunks = [3, 30, 300, nb.PARALLEL_MIN_SAMPLES + 5]
    chunks.append(n - sum(chunks))
    proc = sampling_delay_alignment(rail_threshold=8000.0)
    y_numba = _stream(proc, x, chunks)

    assert proc.state.nb_w is not None
    assert proc.state.nb_w.shape == (13, nch)
    np.testing.assert_allclose(y_numba, y_portable, rtol=1e-6, atol=1e-5)


def test_numba_path_preserves_float64(_no_numba):
    """The jitted FIR keeps the input dtype (float64 in -> float64 out), matching
    the portable path rather than forcing float32 like the MLX conv."""
    nb = pytest.importorskip("ezmsg.blackrock._numba_kernels")
    x = np.random.default_rng(21).standard_normal((400, 16)).astype(np.float64)
    y_portable = sampling_delay_alignment()(_aa(x)).data
    assert y_portable.dtype == np.float64

    sda._nb = nb
    proc = sampling_delay_alignment()
    out = proc(_aa(x))
    assert proc.state.nb_w.dtype == np.float64
    assert out.data.dtype == np.float64
    np.testing.assert_allclose(out.data, y_portable, rtol=1e-6, atol=1e-9)


def test_numba_rail_fill_matches_portable():
    """The jitted forward-fill reproduces the scan's held values, including a
    leading rail (falls back to the first sample) and a trailing rail."""
    nb = pytest.importorskip("ezmsg.blackrock._numba_kernels")
    x = np.random.default_rng(22).standard_normal((300, 8)).astype(np.float32)
    x[0:2, 0] = 1e4  # leading rail
    x[100:130, 3] = 1e4  # long run
    x[-1, 7] = 1e4  # trailing rail

    flat = np.ascontiguousarray(x).reshape(x.shape[0], -1)
    out = np.empty_like(flat)
    nb.fill_rails(flat, 8000.0, out)

    portable = SamplingDelayAlignmentTransformer._fill_rails(x, 8000.0, _NoAccumulateNamespace(), False)
    np.testing.assert_array_equal(out.reshape(x.shape), portable)


def test_numba_weight_absent_without_numba(_no_numba):
    """No numba -> nb_w stays None and the transformer uses the portable path
    (and still produces correct output)."""
    proc = sampling_delay_alignment()
    x = np.random.default_rng(23).standard_normal((200, 32)).astype(np.float32)
    out = proc(_aa(x))
    assert proc.state.nb_w is None
    assert out.data.shape == x.shape


def test_numba_buffer_is_reused_and_hist_views_it():
    """The numba path runs out of one reused ``[history, chunk]`` buffer: a
    message that fits reallocates nothing, ``hist`` is a view of the buffer's
    leading rows (not of a per-message temporary), and outgrowing it grows the
    buffer geometrically rather than refitting to every new chunk size."""
    pytest.importorskip("ezmsg.blackrock._numba_kernels")
    hist_len, nch = 12, 32  # filter_len - 1
    proc = sampling_delay_alignment(rail_threshold=8000.0)
    x = np.random.default_rng(25).standard_normal((900, nch)).astype(np.float32)

    proc(_aa(x[:300]))
    assert proc.state.nb_w is not None
    buf = proc.state.scratch
    assert buf.shape == (hist_len + 300, nch)
    assert proc.state.hist.shape == (hist_len, nch)
    assert np.shares_memory(proc.state.hist, buf)

    proc(_aa(x[300:500], offset=300 / FS))  # fits -> reuse, no allocation
    assert proc.state.scratch is buf

    proc(_aa(x[500:900], offset=500 / FS))  # outgrows it -> 2x, not a refit
    grown = proc.state.scratch
    assert grown is not buf
    assert grown.shape == (hist_len + 600, nch)
    assert np.shares_memory(proc.state.hist, grown)

    # A shape change resets the state, so the buffer must not be carried over.
    proc(_aa(np.zeros((64, nch // 2), dtype=np.float32)))
    assert proc.state.scratch.shape == (hist_len + 64, nch // 2)


def test_numba_history_roll_survives_chunks_shorter_than_the_history(_no_numba):
    """Carrying the history inside the buffer means rolling its tail to the
    front, and those two row ranges overlap whenever a chunk is shorter than the
    history (``n < filter_len - 1``) -- the regime a live source sits in when it
    is keeping up. Streaming such chunks must still match the whole-buffer
    result, across a grow-then-shrink sequence that also reuses a buffer sized
    for a much larger chunk."""
    nb = pytest.importorskip("ezmsg.blackrock._numba_kernels")
    assert sda._nb is None  # fixture applied; recompute the portable reference
    chunks = [1, 2, 5, 11, 12] + [7] * 60 + [150] + [1] * 10 + [3]
    n, nch = sum(chunks), 24
    x = np.random.default_rng(26).standard_normal((n, nch)).astype(np.float32)
    x[200:206, 5] = 1e4  # a railed run, so the fill writes into the buffer too
    y_portable = _stream(sampling_delay_alignment(rail_threshold=8000.0), x, [n])

    sda._nb = nb
    proc = sampling_delay_alignment(rail_threshold=8000.0)
    y_numba = _stream(proc, x, chunks)

    assert proc.state.nb_w is not None
    np.testing.assert_allclose(y_numba, y_portable, rtol=1e-6, atol=1e-5)


def test_hist_owns_its_memory_on_the_portable_path(_no_numba):
    """The portable path copies the carried history out of the concatenated
    buffer. Keeping the slice would pin that whole ``(n + filter_len - 1,
    n_cols)`` temporary -- 312 KiB holding 12 KiB of history here -- for as long
    as the state lives, and keep the allocator from reusing it."""
    proc = sampling_delay_alignment()
    x = np.random.default_rng(27).standard_normal((300, 256)).astype(np.float32)
    proc(_aa(x))

    assert proc.state.nb_w is None  # fixture applied: this is the portable path
    assert proc.state.hist.shape == (12, 256)
    assert proc.state.hist.base is None  # owns its memory; retains nothing else


def test_mlx_hist_does_not_retain_the_concat_buffer():
    """Same fix on MLX, where slicing also pins its base: after one large
    message the state must hold kilobytes of history, not the megabytes of the
    buffer it was sliced from."""
    mx = pytest.importorskip("mlx.core")
    n, nch = 20000, 256  # ~20 MB per full-chunk buffer, vs ~12 KiB of history
    x = np.random.default_rng(28).standard_normal((n, nch)).astype(np.float32)
    proc = sampling_delay_alignment()

    msg = AxisArray(
        data=mx.array(x),
        dims=["time", "ch"],
        axes={"time": LinearAxis(offset=0.0, gain=1.0 / FS)},
        key="align",
    )
    del x
    out = proc(msg)
    mx.eval(out.data, proc.state.hist)
    del msg, out
    gc.collect()
    mx.clear_cache()
    mx.synchronize()

    assert proc.state.hist.shape == (12, nch)
    # Generous threshold: the leak under test is ~20 MB, the taps are ~100 KiB.
    assert mx.get_active_memory() < 4e6


def test_numba_rail_fill_parallel_blocks_match_portable():
    """The threaded forward-fill splits over *column blocks*, so each block must
    seed its own ``last_valid`` from row 0 of its own columns.

    Exercised with a rail run straddling a block boundary and a leading rail in
    a column that is not in block 0 -- the two ways a per-block seed can go
    wrong (holding a neighbour's value, or falling back to the wrong row)."""
    nb = pytest.importorskip("ezmsg.blackrock._numba_kernels")
    n = nb.PARALLEL_MIN_SAMPLES + 137  # over the threshold -> parallel kernel
    n_cols = 200
    x = np.random.default_rng(24).standard_normal((n, n_cols)).astype(np.float32)

    block = max(nb.MIN_PARALLEL_BLOCK, -(-n_cols // nb.get_num_threads()))
    assert n_cols > block, "test needs more than one column block"
    x[100:160, block - 1 : block + 1] = 1e4  # run straddling a block boundary
    x[0:3, n_cols - 1] = 1e4  # leading rail in the last block
    x[-1, block] = 1e4  # trailing rail at a block start

    out = np.empty_like(x)
    nb.fill_rails(x, 8000.0, out)
    portable = SamplingDelayAlignmentTransformer._fill_rails(x, 8000.0, _NoAccumulateNamespace(), False)
    np.testing.assert_array_equal(out, portable)

    # ...and the block seed is the column's own first sample, not a neighbour's.
    assert np.all(out[0:3, n_cols - 1] == x[0, n_cols - 1])
    assert np.all(out[100:160, block] == x[99, block])


# --- Kernel warmup ----------------------------------------------------------
# The jitted kernels cost ~61 ms on their first execution in a process even with
# the on-disk cache warm (object-code load, threading-layer init, type binding).
# Paid on the first message of a live stream that is ~61 chunks of backlog, which
# the transformer then publishes as a burst; paid at construction it is nothing.


@pytest.mark.skipif(sda._nb is None, reason="numba not installed")
def test_warmup_compiles_every_kernel():
    """All four dispatchers, not just the ones live-sized chunks reach.

    ``fir``/``fill_rails`` pick a serial or parallel kernel by buffer size, and
    the pair a caller has not exercised yet is still cold. Live chunks are far
    below PARALLEL_MIN_SAMPLES, so the parallel kernels would otherwise compile
    on the first oversized buffer -- which is a backlog burst, exactly when the
    stall is least affordable.
    """
    nbk = sda._nb
    nbk.warmup()

    for kernel in (
        nbk._fir_serial,
        nbk._fir_parallel,
        nbk._fill_rails_serial,
        nbk._fill_rails_parallel,
    ):
        assert kernel.signatures, f"{kernel.py_func.__name__} was left cold"


@pytest.mark.skipif(sda._nb is None, reason="numba not installed")
def test_warmup_is_idempotent(monkeypatch):
    """Every transformer constructed in a process calls this; only one may work."""
    nbk = sda._nb
    nbk.warmup()

    calls = []
    monkeypatch.setattr(nbk, "_fir_serial", lambda *a: calls.append(a))
    nbk.warmup()

    assert calls == []


@pytest.mark.skipif(sda._nb is None, reason="numba not installed")
def test_warmup_failure_is_not_fatal(monkeypatch):
    """Warming is an optimization; it must never take down a working unit."""
    nbk = sda._nb

    def explode(*_args):
        raise RuntimeError("no compiler today")

    monkeypatch.setattr(nbk, "_fir_serial", explode)
    monkeypatch.setattr(nbk, "_WARMED", set())

    nbk.warmup()  # must not raise


@pytest.mark.skipif(sda._nb is None, reason="numba not installed")
def test_transformer_warms_on_construction_not_on_first_message(monkeypatch):
    """The point of the exercise: the cost lands before any data arrives."""
    warmed = []
    monkeypatch.setattr(sda._nb, "warmup", lambda *a, **k: warmed.append(True))

    SamplingDelayAlignmentTransformer(settings=SamplingDelayAlignmentSettings(filter_len=13))
    assert warmed, "an aligning transformer must warm its kernels at construction"


@pytest.mark.skipif(sda._nb is None, reason="numba not installed")
def test_passthrough_does_not_warm(monkeypatch):
    """filter_len < 1 never reaches a kernel, so it must not pay for one."""
    warmed = []
    monkeypatch.setattr(sda._nb, "warmup", lambda *a, **k: warmed.append(True))

    SamplingDelayAlignmentTransformer(settings=SamplingDelayAlignmentSettings(filter_len=0))
    assert not warmed


@pytest.mark.parametrize("backend", ["numba", "portable", "mlx", "torch"])
def test_integer_input_is_filtered_in_float(backend, monkeypatch):
    """int16 input (e.g. a recording read without its conversion factor) must
    not truncate the fractional taps to 0 (#44): the output is float32 and
    matches the float32-input result on every channel, and a -32768 sample --
    which ``abs`` can't flip positive in int16 -- is still caught as a rail."""
    if backend == "portable":
        monkeypatch.setattr(sda, "_nb", None)
    elif backend == "numba":
        pytest.importorskip("ezmsg.blackrock._numba_kernels")
    to_backend, to_numpy = lambda a: a, np.asarray
    if backend == "mlx":
        mx = pytest.importorskip("mlx.core")
        to_backend = mx.array
    elif backend == "torch":
        torch = pytest.importorskip("torch")
        to_backend, to_numpy = torch.from_numpy, lambda a: a.numpy()

    x = (np.random.default_rng(30).standard_normal((600, 64)) * 1000).astype(np.int16)
    x[200:204, 33] = -32768

    def run(data):
        proc = sampling_delay_alignment(rail_threshold=8191.0)
        return to_numpy(proc(_aa(to_backend(data))).data)

    y_int = run(x)
    y_float = run(x.astype(np.float32))
    assert y_int.dtype == np.float32
    np.testing.assert_allclose(y_int, y_float, rtol=1e-6, atol=1e-3)
    assert np.all(np.abs(y_int).max(axis=0) > 100)  # no dead channels
    assert np.abs(y_int[200:215, 33]).max() < 8191  # -32768 held, not rung
