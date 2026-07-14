"""
Tests for the refactored MUSIC DOA evaluation pipeline.

Run:  python -m pytest test_music_beamformer.py -v
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")  # headless — avoids tkinter dependency

import csv
import os
import tempfile
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from scipy.io import wavfile

from music_beamformer import (
    MusicEvalConfig,
    EvaluationSummary,
    FalseAlarmResult,
    FileDoaResult,
    FrameEvaluation,
    angular_distance_deg,
    build_search_grid,
    compute_false_alarms,
    compute_mic_center,
    find_closest_peak,
    find_top_peaks,
    generate_pdf_report,
    format_peak_angles,
    list_wav_files,
    load_config,
    load_mic_positions_from_config,
    load_multichannel_wav,
    load_telemetry,
    plot_angular_errors,
    run_music_doa,
    MusicDoaEstimator,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wav(path: str, n_channels: int = 4, n_samples: int = 16000,
              sr: int = 16000) -> str:
    """Write a short multichannel WAV for testing."""
    rng = np.random.default_rng(42)
    data = (rng.standard_normal((n_samples, n_channels)) * 1000).astype(np.int16)
    wavfile.write(path, sr, data)
    return path


def _make_telemetry_csv(path: str, filenames: list[str]) -> str:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source_index", "true_az_deg", "true_el_deg",
                     "noisy_az_deg", "noisy_el_deg"])
        for fn in filenames:
            w.writerow([fn, 1, 90.0, 30.0, 91.0, 31.0])
            w.writerow([fn, 2, 45.0, 60.0, 46.0, 61.0])
    return path


def _make_config_yaml(path: str, input_dir: str = "moving_sources_outputs") -> str:
    cfg = {
        "input_dir": input_dir,
        "nfft": 256,
        "hop": 128,
        "num_src": 2,
        "fmin": 300.0,
        "fmax": 4000.0,
        "num_peaks": 2,
        "speed_of_sound": 343.0,
        "mics": {
            "layout": "grid",
            "grid_nx": 3,
            "grid_ny": 3,
            "spacing": 0.04,
            "z": 0.0,
            "origin_xy": [0.0, 0.0],
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f)
    return path


# ===========================================================================
# Part 2 — Config / IO
# ===========================================================================

class TestLoadConfig:
    def test_reads_yaml(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("nfft: 512\nhop: 128\n", encoding="utf-8")
        d = load_config(str(p))
        assert d["nfft"] == 512
        assert d["hop"] == 128


class TestMusicEvalConfig:
    def test_from_yaml_uses_defaults_for_missing_keys(self, tmp_path):
        p = tmp_path / "minimal.yaml"
        p.write_text("mics:\n  layout: grid\n  grid_nx: 2\n  grid_ny: 2\n  spacing: 0.05\n",
                      encoding="utf-8")
        cfg = MusicEvalConfig.from_yaml(str(p))
        assert cfg.nfft == 1024
        assert cfg.num_src == 2
        assert cfg.speed_of_sound == 343.0

    def test_from_yaml_picks_up_overrides(self, tmp_path):
        p = tmp_path / "full.yaml"
        p.write_text("nfft: 512\nhop: 64\nnum_src: 3\nfmin: 200\nfmax: 5000\nnum_peaks: 4\n",
                      encoding="utf-8")
        cfg = MusicEvalConfig.from_yaml(str(p))
        assert cfg.nfft == 512
        assert cfg.hop == 64
        assert cfg.num_src == 3
        assert cfg.fmin == 200.0
        assert cfg.fmax == 5000.0
        assert cfg.num_peaks == 4


class TestLoadMultichannelWav:
    def test_int16_wav(self, tmp_path):
        p = str(tmp_path / "test.wav")
        _make_wav(p, n_channels=4, n_samples=1000)
        sr, data = load_multichannel_wav(p)
        assert sr == 16000
        assert data.ndim == 2
        assert data.shape == (1000, 4)
        assert data.dtype == np.float32
        # normalised to [-1, 1]
        assert np.max(np.abs(data)) <= 1.0 + 1e-6

    def test_float_wav(self, tmp_path):
        p = str(tmp_path / "float.wav")
        rng = np.random.default_rng(0)
        data = rng.standard_normal((800, 2)).astype(np.float32)
        wavfile.write(p, 16000, data)
        sr, loaded = load_multichannel_wav(p)
        assert loaded.dtype == np.float32
        np.testing.assert_allclose(loaded, data, atol=1e-6)

    def test_mono_raises(self, tmp_path):
        p = str(tmp_path / "mono.wav")
        wavfile.write(p, 16000, np.zeros(100, dtype=np.int16))
        with pytest.raises(ValueError, match="multichannel"):
            load_multichannel_wav(p)


class TestLoadTelemetry:
    def test_parses_csv(self, tmp_path):
        p = str(tmp_path / "tel.csv")
        _make_telemetry_csv(p, ["a.wav", "b.wav"])
        tel = load_telemetry(p)
        assert set(tel.keys()) == {"a.wav", "b.wav"}
        assert len(tel["a.wav"]) == 2
        assert tel["a.wav"][0] == (90.0, 30.0)


class TestListWavFiles:
    def test_sorted_wavs(self, tmp_path):
        for name in ["c.wav", "a.wav", "b.WAV"]:
            (tmp_path / name).write_bytes(b"dummy")
        (tmp_path / "readme.txt").write_bytes(b"skip")
        result = list_wav_files(str(tmp_path))
        assert result == ["a.wav", "b.WAV", "c.wav"]

    def test_empty_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            list_wav_files(str(tmp_path))


# ===========================================================================
# Geometry
# ===========================================================================

class TestMicPositions:
    def test_grid_layout(self):
        cfg = {
            "mics": {
                "layout": "grid",
                "grid_nx": 3,
                "grid_ny": 2,
                "spacing": 0.1,
                "z": 0.5,
                "origin_xy": [0.0, 0.0],
            }
        }
        pos = load_mic_positions_from_config(cfg)
        assert pos.shape == (6, 3)
        assert np.allclose(pos[:, 2], 0.5)  # z constant

    def test_sunflower_layout(self):
        cfg = {
            "mics": {
                "layout": "sunflower",
                "count": 10,
                "spacing": 0.05,
                "plane": "xy",
                "origin_xyz": [1.0, 2.0, 3.0],
            }
        }
        pos = load_mic_positions_from_config(cfg)
        assert pos.shape == (10, 3)
        assert np.allclose(pos[:, 2], 3.0)  # z constant for xy plane

    def test_unknown_layout_raises(self):
        with pytest.raises(ValueError, match="Unknown mic layout"):
            load_mic_positions_from_config({"mics": {"layout": "hexagon", "spacing": 0.1}})


class TestComputeMicCenter:
    def test_center(self):
        pts = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [2, 2, 0]], dtype=float)
        c = compute_mic_center(pts)
        np.testing.assert_allclose(c, [1.0, 1.0, 0.0])


class TestBuildSearchGrid:
    def test_range_and_step(self):
        az, el = build_search_grid((0.0, 90.0), (0.0, 90.0), 30.0)
        expected_deg = np.array([0, 30, 60, 90], dtype=float)
        np.testing.assert_allclose(np.rad2deg(az), expected_deg)
        np.testing.assert_allclose(np.rad2deg(el), expected_deg)


# ===========================================================================
# Peaks
# ===========================================================================

class TestFindTopPeaks:
    def test_finds_peaks_in_synthetic_spectrum(self):
        az = np.deg2rad(np.arange(0, 185, 5).astype(float))
        el = np.deg2rad(np.arange(0, 185, 5).astype(float))
        spectrum = np.zeros((len(el), len(az)))
        # plant two obvious peaks away from edges
        spectrum[10, 15] = 100.0
        spectrum[20, 25] = 50.0
        peaks = find_top_peaks(az, el, spectrum, num_peaks=2)
        assert len(peaks) == 2
        # strongest peak first
        assert peaks[0][2] > peaks[1][2]

    def test_returns_limited_peaks_for_flat_spectrum(self):
        az = np.deg2rad(np.arange(0, 185, 5).astype(float))
        el = np.deg2rad(np.arange(0, 185, 5).astype(float))
        spectrum = np.ones((len(el), len(az)))
        peaks = find_top_peaks(az, el, spectrum, num_peaks=2)
        # uniform: every interior point is a local max, but we only return num_peaks
        assert len(peaks) <= 2

    def test_num_peaks_zero(self):
        az = np.deg2rad(np.arange(0, 185, 5).astype(float))
        el = np.deg2rad(np.arange(0, 185, 5).astype(float))
        peaks = find_top_peaks(az, el, np.ones((len(el), len(az))), num_peaks=0)
        assert peaks == []


# ===========================================================================
# Metrics
# ===========================================================================

class TestAngularDistance:
    def test_zero_distance(self):
        assert angular_distance_deg((10.0, 20.0), (10.0, 20.0)) == 0.0

    def test_known_distance(self):
        d = angular_distance_deg((0.0, 0.0), (3.0, 4.0))
        assert abs(d - 5.0) < 1e-10

    def test_symmetry(self):
        a, b = (10.0, 20.0), (30.0, 50.0)
        assert abs(angular_distance_deg(a, b) - angular_distance_deg(b, a)) < 1e-12


class TestFindClosestPeak:
    def test_finds_closest(self):
        peaks = [(90.0, 30.0, -5.0), (45.0, 60.0, -10.0)]
        truth = [(90.5, 30.5)]
        result = find_closest_peak(peaks, truth)
        assert result is not None
        p_idx, t_idx, dist = result
        assert p_idx == 0
        assert t_idx == 0
        assert dist < 1.0

    def test_empty_peaks(self):
        assert find_closest_peak([], [(1.0, 2.0)]) is None

    def test_empty_truth(self):
        assert find_closest_peak([(1.0, 2.0, 0.0)], []) is None


class TestComputeFalseAlarms:
    def test_all_matched(self):
        dets = [(90.0, 30.0), (45.0, 60.0)]
        gt = [(90.5, 30.5), (44.5, 59.5)]
        fa = compute_false_alarms(dets, gt, threshold_deg=10.0)
        assert fa.count == 0
        assert fa.detection_indices == []

    def test_all_false_alarms(self):
        dets = [(0.0, 0.0), (180.0, 180.0)]
        gt = [(90.0, 90.0)]
        fa = compute_false_alarms(dets, gt, threshold_deg=5.0)
        # at most 1 can match, the other is FA; but even that one is far away
        assert fa.count >= 1

    def test_no_detections(self):
        fa = compute_false_alarms([], [(10.0, 20.0)], threshold_deg=10.0)
        assert fa.count == 0

    def test_no_ground_truth(self):
        dets = [(10.0, 20.0), (30.0, 40.0)]
        fa = compute_false_alarms(dets, [], threshold_deg=10.0)
        assert fa.count == 2

    def test_partial_match(self):
        dets = [(90.0, 30.0), (0.0, 0.0)]
        gt = [(90.5, 30.5)]
        fa = compute_false_alarms(dets, gt, threshold_deg=10.0)
        assert fa.count == 1
        assert 1 in fa.detection_indices  # the (0,0) one is the false alarm


class TestEvaluationSummary:
    def test_tp_rate(self):
        s = EvaluationSummary(frames=[], true_positive_count=7,
                              total_cases=10, false_alarm_count=3,
                              angular_errors_deg=[1.0, 2.0])
        assert abs(s.true_positive_rate - 0.7) < 1e-10

    def test_tp_rate_zero_cases(self):
        s = EvaluationSummary(frames=[], true_positive_count=0,
                              total_cases=0, false_alarm_count=0,
                              angular_errors_deg=[])
        assert s.true_positive_rate == 0.0


# ===========================================================================
# Part 3, Task 2 — Angular-error plot
# ===========================================================================

class TestPlotAngularErrors:
    def test_creates_png(self, tmp_path):
        out = str(tmp_path / "errors.png")
        result = plot_angular_errors([5.0, 12.0, 3.0, 8.0], out)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 0


# ===========================================================================
# Part 3, Task 3 — PDF report
# ===========================================================================

class TestGeneratePdfReport:
    def test_creates_pdf(self, tmp_path):
        summary = EvaluationSummary(
            frames=[
                FrameEvaluation("a.wav", [], [], None,
                                FalseAlarmResult(0), None),
            ],
            true_positive_count=1,
            total_cases=2,
            false_alarm_count=1,
            angular_errors_deg=[5.0, 12.0],
        )
        out = str(tmp_path / "report.pdf")
        result = generate_pdf_report(summary, out)
        assert result == out
        assert os.path.isfile(out)
        assert os.path.getsize(out) > 1000  # non-trivial PDF

    def test_embeds_angular_error_png(self, tmp_path):
        png = str(tmp_path / "err.png")
        plot_angular_errors([1.0, 2.0, 3.0], png)
        summary = EvaluationSummary(
            frames=[], true_positive_count=0, total_cases=0,
            false_alarm_count=0, angular_errors_deg=[1.0, 2.0],
        )
        out = str(tmp_path / "report_with_img.pdf")
        generate_pdf_report(summary, out, angular_error_png=png)
        assert os.path.isfile(out)


# ===========================================================================
# Part 3, Task 4 — MUSIC estimator (cached steering)
# ===========================================================================

class TestMusicDoaEstimator:
    @pytest.fixture
    def estimator_and_signal(self):
        """Small 4-mic grid, short signal — enough to run without blowing up."""
        mics = np.array([
            [0, 0, 0], [0.04, 0, 0],
            [0, 0.04, 0], [0.04, 0.04, 0],
        ], dtype=float)
        az = np.deg2rad(np.arange(0, 185, 10).astype(float))
        el = np.deg2rad(np.arange(0, 185, 10).astype(float))
        sr = 16000
        est = MusicDoaEstimator(
            mics, az, el, speed_of_sound=343.0,
            nfft=256, hop=128, num_src=1,
            fmin=300.0, fmax=4000.0, sample_rate=sr,
        )
        rng = np.random.default_rng(7)
        sig = rng.standard_normal((4000, 4)).astype(np.float32)
        return est, sig, sr

    def test_estimate_returns_correct_shape(self, estimator_and_signal):
        est, sig, sr = estimator_and_signal
        spectrum = est.estimate(sig, sr)
        n_el = len(np.unique(est.elevation_axis_rad))
        n_az = len(np.unique(est.azimuth_axis_rad))
        assert spectrum.shape == (n_el, n_az)

    def test_steering_cached_across_calls(self, estimator_and_signal):
        est, sig, sr = estimator_and_signal
        est.estimate(sig, sr)
        st1 = est._steering
        est.estimate(sig, sr)
        st2 = est._steering
        assert st1 is st2  # same object, no recompute

    def test_run_music_doa_wrapper(self, estimator_and_signal):
        est, sig, sr = estimator_and_signal
        az, el, P = run_music_doa(
            sig, sr, est.mics_xyz, est.azimuth_axis_rad, est.elevation_axis_rad,
            343.0, nfft=256, hop=128, num_src=1, fmin=300, fmax=4000,
            estimator=est,
        )
        assert P.ndim == 2


# ===========================================================================
# Integration — full pipeline with tiny fixtures
# ===========================================================================

class TestRunEvaluationSmoke:
    """
    Build a tiny temp dir with 2 WAVs + telemetry + config, run the whole
    pipeline, and verify it finishes and produces sane output.
    """

    @pytest.fixture
    def tiny_fixtures(self, tmp_path):
        wav_dir = tmp_path / "wavs"
        wav_dir.mkdir()
        fnames = ["test_00.wav", "test_01.wav"]
        for fn in fnames:
            _make_wav(str(wav_dir / fn), n_channels=9, n_samples=4000, sr=16000)
        _make_telemetry_csv(str(wav_dir / "telemetry.csv"), fnames)
        cfg_path = str(tmp_path / "cfg.yaml")
        _make_config_yaml(cfg_path, input_dir=str(wav_dir))
        return cfg_path, tmp_path

    def test_pipeline_runs(self, tiny_fixtures):
        from music_beamformer import run_evaluation
        cfg_path, out_dir = tiny_fixtures
        cfg = MusicEvalConfig.from_yaml(cfg_path)
        # override output paths so they land in tmp
        cfg = MusicEvalConfig(
            input_dir=cfg.input_dir,
            config_path=cfg.config_path,
            show_plot=False,
            nfft=cfg.nfft,
            hop=cfg.hop,
            num_src=cfg.num_src,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            num_peaks=cfg.num_peaks,
            speed_of_sound=cfg.speed_of_sound,
            angular_error_png=str(out_dir / "errors.png"),
            report_pdf=str(out_dir / "report.pdf"),
            use_parallel=False,
        )
        summary = run_evaluation(cfg)
        assert isinstance(summary, EvaluationSummary)
        assert len(summary.frames) == 2
        assert os.path.isfile(str(out_dir / "errors.png"))
        assert os.path.isfile(str(out_dir / "report.pdf"))


# ===========================================================================
# Part 1 — architecture.py sanity
# ===========================================================================

class TestArchitecture:
    def test_interfaces_are_abstract(self):
        from architecture import DataGatherer, MainAlgorithm, PostProcessor, Tracker
        for cls in (DataGatherer, MainAlgorithm, PostProcessor, Tracker):
            with pytest.raises(TypeError):
                cls()  # type: ignore[abstract]

    def test_run_once_works_with_stubs(self):
        from architecture import (
            DataGatherer, MainAlgorithm, PostProcessor, Tracker,
            run_once, SensorFrame, Detections, Tracks,
        )

        class StubGatherer(DataGatherer):
            def get(self) -> SensorFrame:
                return np.zeros((4, 1000))

        class StubAlgo(MainAlgorithm):
            def process(self, frame: SensorFrame) -> Detections:
                return [(1.0, 2.0), (3.0, 4.0)]

        class StubPP(PostProcessor):
            def process(self, detections: Detections) -> Detections:
                return list(detections)[:1]

        class StubTracker(Tracker):
            def update(self, detections: Detections) -> Tracks:
                return [(0, d) for d in detections]

        tracks = run_once(StubGatherer(), StubAlgo(), StubTracker(), [StubPP()])
        assert len(tracks) == 1
        assert tracks[0] == (0, (1.0, 2.0))

    def test_main_validates_cycles(self):
        from architecture import main, DataGatherer, MainAlgorithm, Tracker
        # can't easily instantiate ABCs without stubs, just check ValueError
        with pytest.raises(ValueError, match="cycles"):
            # need concrete stubs — reuse from above
            from architecture import SensorFrame, Detections, Tracks

            class G(DataGatherer):
                def get(self) -> SensorFrame:
                    return np.zeros((1, 1))

            class A(MainAlgorithm):
                def process(self, f: SensorFrame) -> Detections:
                    return []

            class T(Tracker):
                def update(self, d: Detections) -> Tracks:
                    return []

            main(G(), A(), T(), cycles=0)

    def test_main_runs_n_cycles(self):
        from architecture import (
            DataGatherer, MainAlgorithm, Tracker, main,
            SensorFrame, Detections, Tracks,
        )

        class G(DataGatherer):
            def get(self) -> SensorFrame:
                return np.zeros((1, 1))

        class A(MainAlgorithm):
            def process(self, f: SensorFrame) -> Detections:
                return [(0.0, 0.0)]

        class T(Tracker):
            def update(self, d: Detections) -> Tracks:
                return [(0, d[0])]

        result = main(G(), A(), T(), cycles=5)
        assert len(result) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
