"""
MUSIC DOA evaluation — refactored (Parts 2 & 3).

Same algorithm / fixture results as the original script.
Speedup: precompute steering vectors once (pyroomacoustics rebuilds them
per file by default) and process WAVs concurrently where it helps.
"""

from __future__ import annotations

import csv
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Optional, Sequence

logger = logging.getLogger(__name__)

import matplotlib.pyplot as plt
import numpy as np
import pyroomacoustics as pra
import yaml
from matplotlib.backends.backend_pdf import PdfPages
from numpy.typing import NDArray
from scipy.io import wavfile
from scipy.ndimage import maximum_filter

ArrayF = NDArray[np.floating]
MicPositions = NDArray[np.floating]  # (M, 3)
SensorSignals = NDArray[np.floating]  # (samples, mics)
AnglePair = tuple[float, float]  # az_deg, el_deg
Peak = tuple[float, float, float]  # az_deg, el_deg, power_db
TelemetryMap = dict[str, list[AnglePair]]


# --------------------------------------------------------------------------- #
# Config / I/O
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MusicEvalConfig:
    input_dir: str = "moving_sources_outputs"
    config_path: str = "music_config.yaml"
    show_plot: bool = False
    # Original main() hard-coded these grid values — keep them for identical TP.
    azimuth_deg_range: tuple[float, float] = (0.0, 180.0)
    elevation_deg_range: tuple[float, float] = (0.0, 180.0)
    resolution_deg: float = 5.0
    num_peaks: int = 2
    nfft: int = 1024
    hop: int = 256
    num_src: int = 2
    fmin: float = 300.0
    fmax: float = 4000.0
    speed_of_sound: float = 343.0
    match_threshold_deg: float = 10.0
    angular_error_png: str = "angular_errors.png"
    report_pdf: str = "doa_evaluation_report.pdf"
    use_parallel: bool = True
    max_workers: Optional[int] = None

    @staticmethod
    def from_yaml(path: str) -> MusicEvalConfig:
        raw = load_config(path)
        return MusicEvalConfig(
            input_dir=str(raw.get("input_dir", "moving_sources_outputs")),
            config_path=path,
            show_plot=False,
            speed_of_sound=float(raw.get("speed_of_sound", 343.0)),
            nfft=int(raw.get("nfft", 1024)),
            hop=int(raw.get("hop", 256)),
            num_src=int(raw.get("num_src", 2)),
            fmin=float(raw.get("fmin", 300.0)),
            fmax=float(raw.get("fmax", 4000.0)),
            num_peaks=int(raw.get("num_peaks", 2)),
        )


def load_config(path: str) -> dict:
    """Read a YAML file and return the raw dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_multichannel_wav(path: str) -> tuple[int, SensorSignals]:
    """Read a WAV file and return (sample_rate, float32 signal array)."""
    sample_rate, data = wavfile.read(path)
    if data.ndim != 2:
        raise ValueError("Expected multichannel WAV with shape (num_samples, num_mics).")
    if data.dtype.kind in ("i", "u"):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)
    return int(sample_rate), data


def load_telemetry(path: str) -> TelemetryMap:
    """Parse the ground-truth CSV into {filename: [(az, el), ...]}."""
    mapping: TelemetryMap = {}
    with open(path, "r", newline="", encoding="utf-8") as csvfile:
        for row in csv.DictReader(csvfile):
            mapping.setdefault(row["file"], []).append(
                (float(row["true_az_deg"]), float(row["true_el_deg"]))
            )
    return mapping


def list_wav_files(input_dir: str) -> list[str]:
    """Return sorted list of .wav filenames in the given directory."""
    files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(".wav"))
    if not files:
        raise FileNotFoundError(f"No wav files found in {input_dir}")
    return files


# --------------------------------------------------------------------------- #
# Mic geometry / search grid
# --------------------------------------------------------------------------- #


def load_mic_positions_from_config(config: dict) -> MicPositions:
    """Build mic XYZ array from the config dict. Supports 'grid' and 'sunflower' layouts."""
    mic_cfg = config["mics"]
    layout = mic_cfg.get("layout", "grid")
    spacing = float(mic_cfg["spacing"])

    if layout == "grid":
        nx, ny = int(mic_cfg["grid_nx"]), int(mic_cfg["grid_ny"])
        z = float(mic_cfg.get("z", 0.0))
        x0, y0 = mic_cfg.get("origin_xy", (0.0, 0.0))
        xs = float(x0) + np.arange(nx) * spacing
        ys = float(y0) + np.arange(ny) * spacing
        return np.array([(x, y, z) for y in ys for x in xs], dtype=np.float32)

    if layout == "sunflower":
        count = int(mic_cfg["count"])
        plane = mic_cfg.get("plane", "xz")
        ox, oy, oz = mic_cfg.get("origin_xyz", (0.0, 0.0, 0.0))
        ox, oy, oz = float(ox), float(oy), float(oz)
        golden_angle = np.pi * (3.0 - np.sqrt(5.0))
        pts = []
        for i in range(count):
            r = spacing * np.sqrt(i)
            theta = i * golden_angle
            a, b = r * np.cos(theta), r * np.sin(theta)
            if plane == "xy":
                pts.append((ox + a, oy + b, oz))
            elif plane == "xz":
                pts.append((ox + a, oy, oz + b))
            elif plane == "yz":
                pts.append((ox, oy + a, oz + b))
            else:
                raise ValueError(f"Unknown plane: {plane}")
        return np.array(pts, dtype=np.float32)

    raise ValueError(f"Unknown mic layout: {layout}")


def compute_mic_center(mics_xyz: MicPositions) -> ArrayF:
    """Centroid of the microphone array."""
    return np.mean(mics_xyz, axis=0)


def build_search_grid(
    azimuth_deg_range: tuple[float, float],
    elevation_deg_range: tuple[float, float],
    resolution_deg: float,
) -> tuple[ArrayF, ArrayF]:
    """Create azimuth and elevation search vectors in radians."""
    az = np.arange(azimuth_deg_range[0], azimuth_deg_range[1] + resolution_deg, resolution_deg)
    el = np.arange(elevation_deg_range[0], elevation_deg_range[1] + resolution_deg, resolution_deg)
    return np.deg2rad(az), np.deg2rad(el)


# --------------------------------------------------------------------------- #
# MUSIC (steering cached across files)
# --------------------------------------------------------------------------- #


class MusicDoaEstimator:
    """
    Same MUSIC math as pyroomacoustics.doa.MUSIC, but we cache the far-field
    steering matrix for the active freq bins. That was the main bottleneck —
    ModeVector was rebuilt on every locate_sources call.
    """

    def __init__(
        self,
        mics_xyz: MicPositions,
        azimuth_rad: ArrayF,
        elevation_rad: ArrayF,
        speed_of_sound: float,
        nfft: int = 1024,
        hop: int = 256,
        num_src: int = 2,
        fmin: float = 300.0,
        fmax: float = 4000.0,
        sample_rate: Optional[int] = None,
    ) -> None:
        self.mics_xyz = np.asarray(mics_xyz, dtype=np.float64)
        self.azimuth_rad = np.asarray(azimuth_rad, dtype=np.float64)
        self.elevation_rad = np.asarray(elevation_rad, dtype=np.float64)
        self.colatitude = (np.pi / 2.0) - self.elevation_rad
        self.speed_of_sound = float(speed_of_sound)
        self.nfft = int(nfft)
        self.hop = int(hop)
        self.num_src = int(num_src)
        self.fmin = float(fmin)
        self.fmax = float(fmax)
        self._window = np.hanning(self.nfft)

        # Same product grid as pra (unique + meshgrid, C-order flatten).
        az_u = np.unique(self.azimuth_rad)
        col_u = np.unique(self.colatitude)
        az_mesh, col_mesh = np.meshgrid(az_u, col_u)
        self._n_el = int(col_u.shape[0])
        self._n_az = int(az_u.shape[0])
        # Peak finder still indexes with the original (input) axes, like before.
        self._az_axis = self.azimuth_rad
        self._el_axis = self.elevation_rad

        directions = np.vstack(
            [
                (np.cos(az_mesh) * np.sin(col_mesh)).ravel(),
                (np.sin(az_mesh) * np.sin(col_mesh)).ravel(),
                np.cos(col_mesh).ravel(),
            ]
        ).astype(np.float64)
        self._tau = (self.mics_xyz @ directions) / self.speed_of_sound  # (M, G)

        self._sample_rate: Optional[int] = None
        self._freq_bins: Optional[NDArray[np.int64]] = None
        self._steering: Optional[NDArray[np.complex128]] = None
        if sample_rate is not None:
            self._prepare_steering(int(sample_rate))

    def _prepare_steering(self, sample_rate: int) -> None:
        max_bin = self.nfft // 2 + 1
        lo = int(np.round(self.fmin / sample_rate * self.nfft))
        hi = int(np.round(self.fmax / sample_rate * self.nfft))
        bins = np.arange(lo, hi, dtype=np.int64)
        bins = bins[(bins >= 0) & (bins < max_bin)]
        omega = 2.0 * np.pi * sample_rate * bins / self.nfft
        self._steering = np.exp(1j * omega[:, None, None] * self._tau[None, :, :])
        self._freq_bins = bins
        self._sample_rate = sample_rate
        logger.debug(f"steering matrix shape: {self._steering.shape}, bins: {len(bins)}")

    def estimate(self, signals: SensorSignals, sample_rate: int) -> ArrayF:
        if self._steering is None or self._sample_rate != sample_rate:
            self._prepare_steering(sample_rate)
        assert self._freq_bins is not None and self._steering is not None

        X = pra.transform.stft.analysis(signals, self.nfft, self.hop, win=self._window)
        X = np.transpose(X, (2, 1, 0))  # (M, F, S)
        X = X[:, self._freq_bins, :]

        # R_f = mean_s x x^H
        Xt = np.transpose(X, (2, 1, 0))  # (S, F, M)
        R = np.mean(
            np.matmul(Xt[..., None], np.conjugate(Xt[..., None, :])),
            axis=0,
        )

        _, V = np.linalg.eigh(R)
        Es = V[..., -self.num_src :]
        # Pn = I - Es Es^H
        Pn = np.eye(self.mics_xyz.shape[0], dtype=np.complex128)[None, :, :] - np.matmul(
            Es, np.conjugate(np.swapaxes(Es, -1, -2))
        )

        A = np.transpose(self._steering, (0, 2, 1))  # (F, G, M)
        PA = np.matmul(Pn, self._steering)  # (F, M, G)
        denom = np.sum(np.conjugate(A) * np.transpose(PA, (0, 2, 1)), axis=-1)
        spectrum = np.mean(1.0 / np.abs(denom), axis=0)
        return spectrum.reshape(self._n_el, self._n_az)

    @property
    def azimuth_axis_rad(self) -> ArrayF:
        return self._az_axis

    @property
    def elevation_axis_rad(self) -> ArrayF:
        return self._el_axis


def run_music_doa(
    signals: SensorSignals,
    sample_rate: int,
    mics_xyz: MicPositions,
    azimuth_rad: ArrayF,
    elevation_rad: ArrayF,
    speed_of_sound: float,
    nfft: int = 1024,
    hop: int = 256,
    num_src: int = 2,
    fmin: float = 300.0,
    fmax: float = 4000.0,
    estimator: Optional[MusicDoaEstimator] = None,
) -> tuple[ArrayF, ArrayF, ArrayF]:
    """Convenience wrapper — run MUSIC and return (az_rad, el_rad, spectrum)."""
    if estimator is None:
        estimator = MusicDoaEstimator(
            mics_xyz, azimuth_rad, elevation_rad, speed_of_sound,
            nfft=nfft, hop=hop, num_src=num_src, fmin=fmin, fmax=fmax,
            sample_rate=sample_rate,
        )
    P = estimator.estimate(signals, sample_rate)
    return estimator.azimuth_axis_rad, estimator.elevation_axis_rad, P


# --------------------------------------------------------------------------- #
# Peaks
# --------------------------------------------------------------------------- #


def find_top_peaks(
    azimuth_rad: ArrayF,
    elevation_rad: ArrayF,
    pseudospectrum: ArrayF,
    num_peaks: int = 2,
) -> list[Peak]:
    """Top local maxima (8-neighbourhood). Same behaviour as the original loops."""
    eps = 1e-12
    el_deg = np.rad2deg(elevation_rad)
    order = np.argsort(el_deg)
    el_sorted = el_deg[order]
    ps_db = 10.0 * np.log10(np.maximum(pseudospectrum[order, :], eps))

    if num_peaks <= 0 or ps_db.shape[0] < 3 or ps_db.shape[1] < 3:
        return []

    local = ps_db == maximum_filter(ps_db, size=3, mode="nearest")
    local[0, :] = local[-1, :] = False
    local[:, 0] = local[:, -1] = False

    coords = np.argwhere(local)
    if coords.size == 0:
        return []

    powers = ps_db[coords[:, 0], coords[:, 1]]
    ranked = np.argsort(-powers, kind="mergesort")[: min(num_peaks, len(powers))]

    peaks: list[Peak] = []
    for idx in ranked:
        el_i, az_i = int(coords[idx, 0]), int(coords[idx, 1])
        peaks.append(
            (
                float(np.rad2deg(azimuth_rad[az_i])),
                float(el_sorted[el_i]),
                float(powers[idx]),
            )
        )
    return peaks


def format_peak_angles(peaks: Sequence[Peak]) -> str:
    """Format detected peaks as a readable multi-line string."""
    lines = []
    for i, (az_deg, el_deg, power_db) in enumerate(peaks, start=1):
        lines.append(
            f"Peak {i}: azimuth={az_deg:.2f} deg, "
            f"elevation={el_deg:.2f} deg, power={power_db:.2f} dB"
        )
    return "\n".join(lines)


def plot_pseudospectrum(
    azimuth_rad: ArrayF,
    elevation_rad: ArrayF,
    pseudospectrum: ArrayF,
    center_xyz: ArrayF,
) -> None:
    az_deg = np.rad2deg(azimuth_rad)
    el_deg = np.rad2deg(elevation_rad)
    order = np.argsort(el_deg)
    el_deg = el_deg[order]
    ps_db = 10.0 * np.log10(np.maximum(pseudospectrum[order, :], 1e-12))
    plt.figure(figsize=(8, 5))
    plt.imshow(
        ps_db,
        origin="lower",
        aspect="auto",
        extent=[az_deg[0], az_deg[-1], el_deg[0], el_deg[-1]],
        cmap="magma",
    )
    plt.colorbar(label="MUSIC pseudospectrum (dB)")
    plt.xlabel("Azimuth (deg)")
    plt.ylabel("Elevation (deg)")
    plt.title(f"MUSIC pseudospectrum around mic center {center_xyz}")
    plt.tight_layout()
    plt.show()


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def angular_distance_deg(a: AnglePair, b: AnglePair) -> float:
    """Euclidean distance between two (az, el) angle pairs in degrees."""
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def find_closest_peak(
    peaks: Sequence[Peak],
    true_angles: Sequence[AnglePair],
) -> Optional[tuple[int, int, float]]:
    """Return (peak_idx, truth_idx, distance_deg) for the closest pair, or None."""
    if not peaks or not true_angles:
        return None
    best: Optional[tuple[int, int, float]] = None
    for p_idx, (p_az, p_el, _) in enumerate(peaks):
        for t_idx, (t_az, t_el) in enumerate(true_angles):
            d = angular_distance_deg((p_az, p_el), (t_az, t_el))
            if best is None or d < best[2]:
                best = (p_idx, t_idx, d)
    return best


@dataclass
class FalseAlarmResult:
    count: int
    detection_indices: list[int] = field(default_factory=list)
    distances_deg: list[float] = field(default_factory=list)


def compute_false_alarms(
    detections: Sequence[AnglePair],
    ground_truth: Sequence[AnglePair],
    threshold_deg: float = 10.0,
) -> FalseAlarmResult:
    """
    False alarms = detections that don't get a unique GT match within threshold.

    Greedy match by ascending angular distance. Reusable standalone helper.
    """
    if not detections:
        return FalseAlarmResult(count=0)
    if not ground_truth:
        return FalseAlarmResult(
            count=len(detections),
            detection_indices=list(range(len(detections))),
            distances_deg=[float("inf")] * len(detections),
        )

    candidates = sorted(
        (
            angular_distance_deg(det, gt),
            d_idx,
            t_idx,
        )
        for d_idx, det in enumerate(detections)
        for t_idx, gt in enumerate(ground_truth)
    )

    matched_det: set[int] = set()
    matched_gt: set[int] = set()
    for dist, d_idx, t_idx in candidates:
        if d_idx in matched_det or t_idx in matched_gt:
            continue
        if dist < threshold_deg:
            matched_det.add(d_idx)
            matched_gt.add(t_idx)

    fa_idx = [i for i in range(len(detections)) if i not in matched_det]
    fa_dist = [
        min(angular_distance_deg(detections[i], gt) for gt in ground_truth)
        for i in fa_idx
    ]
    return FalseAlarmResult(count=len(fa_idx), detection_indices=fa_idx, distances_deg=fa_dist)


@dataclass
class FrameEvaluation:
    filename: str
    peaks: list[Peak]
    true_angles: list[AnglePair]
    closest: Optional[tuple[int, int, float]]
    false_alarms: FalseAlarmResult
    angular_error_deg: Optional[float]


@dataclass
class EvaluationSummary:
    frames: list[FrameEvaluation]
    true_positive_count: int
    total_cases: int
    false_alarm_count: int
    angular_errors_deg: list[float]

    @property
    def true_positive_rate(self) -> float:
        return self.true_positive_count / self.total_cases if self.total_cases else 0.0


# --------------------------------------------------------------------------- #
# Plots / report
# --------------------------------------------------------------------------- #


def plot_angular_errors(
    angular_errors_deg: Sequence[float],
    output_path: str,
) -> str:
    """Save a per-frame angular error plot as PNG. Returns the output path."""
    errors = list(angular_errors_deg)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(errors))
    ax.plot(x, errors, "o-", markersize=4, linewidth=1.4)
    ax.axhline(10.0, linestyle="--", color="C1", label="TP threshold (10 deg)")
    ax.set_xlabel("Frame index")
    ax.set_ylabel("Angular error (deg)")
    ax.set_title("Angular error vs ground truth (closest peak)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=140)
    plt.close(fig)
    return output_path


def generate_pdf_report(
    summary: EvaluationSummary,
    output_path: str,
    angular_error_png: Optional[str] = None,
) -> str:
    """Build a multi-page PDF with summary stats and embedded plots."""
    with PdfPages(output_path) as pdf:
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis("off")
        lines = [
            "MUSIC DOA Evaluation Report",
            "",
            f"Frames: {len(summary.frames)}",
            f"TP (<10 deg): {summary.true_positive_count}/{summary.total_cases}",
            f"TP rate: {summary.true_positive_rate:.3f}",
            f"False alarms (total unmatched detections): {summary.false_alarm_count}",
        ]
        if summary.angular_errors_deg:
            errs = np.asarray(summary.angular_errors_deg)
            lines += [
                f"Angular error mean: {errs.mean():.2f} deg",
                f"Angular error median: {np.median(errs):.2f} deg",
                f"Angular error max: {errs.max():.2f} deg",
            ]
        ax.text(0.06, 0.95, "\n".join(lines), va="top", family="monospace", fontsize=11,
                transform=ax.transAxes)
        pdf.savefig(fig)
        plt.close(fig)

        if angular_error_png and os.path.exists(angular_error_png):
            fig, ax = plt.subplots(figsize=(11, 6))
            ax.imshow(plt.imread(angular_error_png))
            ax.axis("off")
            ax.set_title("Angular errors")
            pdf.savefig(fig)
            plt.close(fig)

        fa_counts = [f.false_alarms.count for f in summary.frames]
        if fa_counts:
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.bar(np.arange(len(fa_counts)), fa_counts)
            ax.set_xlabel("Frame index")
            ax.set_ylabel("False alarms")
            ax.set_title("False alarms per frame")
            ax.grid(True, axis="y", alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    return output_path


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #


@dataclass
class FileDoaResult:
    filename: str
    peaks: list[Peak]
    azimuth_rad: ArrayF
    elevation_rad: ArrayF
    spectrum: ArrayF


def _process_one(
    input_dir: str,
    filename: str,
    estimator: MusicDoaEstimator,
    num_peaks: int,
) -> FileDoaResult:
    sr, signals = load_multichannel_wav(os.path.join(input_dir, filename))
    spectrum = estimator.estimate(signals, sr)
    peaks = find_top_peaks(
        estimator.azimuth_axis_rad, estimator.elevation_axis_rad, spectrum, num_peaks
    )
    return FileDoaResult(
        filename, peaks, estimator.azimuth_axis_rad, estimator.elevation_axis_rad, spectrum
    )


def _run_doa_on_files(
    cfg: MusicEvalConfig,
    estimator: MusicDoaEstimator,
    wav_files: list[str],
) -> list[FileDoaResult]:
    """Run MUSIC DOA estimation on all WAV files (parallel or sequential)."""
    if cfg.use_parallel and len(wav_files) > 1:
        workers = cfg.max_workers or min(4, os.cpu_count() or 2)
        by_name: dict[str, FileDoaResult] = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_process_one, cfg.input_dir, f, estimator, cfg.num_peaks): f
                for f in wav_files
            }
            for fut in as_completed(futs):
                res = fut.result()
                by_name[res.filename] = res
        return [by_name[f] for f in wav_files]

    return [
        _process_one(cfg.input_dir, f, estimator, cfg.num_peaks) for f in wav_files
    ]


def _evaluate_metrics(
    results: list[FileDoaResult],
    telemetry: TelemetryMap,
    cfg: MusicEvalConfig,
    center: ArrayF,
) -> EvaluationSummary:
    """Compare DOA results against ground truth and collect per-frame metrics."""
    frames: list[FrameEvaluation] = []
    tp_count = total_cases = fa_total = 0
    angular_errors: list[float] = []

    for res in results:
        logger.info(f"File: {res.filename}")
        peak_str = format_peak_angles(res.peaks)
        if peak_str:
            logger.info(peak_str)

        true_angles = telemetry.get(res.filename, [])
        closest = find_closest_peak(res.peaks, true_angles)
        fa = compute_false_alarms(
            [(p[0], p[1]) for p in res.peaks],
            true_angles,
            threshold_deg=cfg.match_threshold_deg,
        )
        fa_total += fa.count

        ang_err: Optional[float] = None
        if closest is not None:
            p_idx, t_idx, dist = closest
            p_az, p_el, p_pow = res.peaks[p_idx]
            t_az, t_el = true_angles[t_idx]
            logger.info(
                "Closest peak: "
                f"peak#{p_idx + 1} (az={p_az:.2f}, el={p_el:.2f}, {p_pow:.2f} dB) "
                f"to true source#{t_idx + 1} (az={t_az:.2f}, el={t_el:.2f}), "
                f"error={dist:.2f} deg"
            )
            total_cases += 1
            ang_err = dist
            angular_errors.append(dist)
            if dist < cfg.match_threshold_deg:
                tp_count += 1

        frames.append(
            FrameEvaluation(res.filename, res.peaks, true_angles, closest, fa, ang_err)
        )
        if cfg.show_plot:
            plot_pseudospectrum(res.azimuth_rad, res.elevation_rad, res.spectrum, center)

    if total_cases > 0:
        logger.info(f"TP (<10 deg): {tp_count}/{total_cases}")
    logger.info(f"FA (unmatched detections): {fa_total}")

    return EvaluationSummary(frames, tp_count, total_cases, fa_total, angular_errors)


def _generate_outputs(summary: EvaluationSummary, cfg: MusicEvalConfig) -> None:
    """Save angular-error plot and PDF report."""
    if summary.angular_errors_deg:
        plot_angular_errors(summary.angular_errors_deg, cfg.angular_error_png)
        logger.info(f"Angular-error figure: {cfg.angular_error_png}")

    generate_pdf_report(
        summary,
        cfg.report_pdf,
        angular_error_png=cfg.angular_error_png if summary.angular_errors_deg else None,
    )
    logger.info(f"PDF report: {cfg.report_pdf}")


def run_evaluation(cfg: MusicEvalConfig) -> EvaluationSummary:
    """Main evaluation pipeline: load data, run MUSIC on each WAV, compute metrics."""
    raw = load_config(cfg.config_path)
    mics = load_mic_positions_from_config(raw)
    center = compute_mic_center(mics)

    az, el = build_search_grid(
        cfg.azimuth_deg_range, cfg.elevation_deg_range, cfg.resolution_deg
    )

    telemetry_path = os.path.join(cfg.input_dir, "telemetry.csv")
    telemetry = load_telemetry(telemetry_path) if os.path.exists(telemetry_path) else {}
    wav_files = list_wav_files(cfg.input_dir)

    first_sr, _ = load_multichannel_wav(os.path.join(cfg.input_dir, wav_files[0]))
    logger.debug(f"building estimator: {len(mics)} mics, sr={first_sr}")
    estimator = MusicDoaEstimator(
        mics, az, el, cfg.speed_of_sound,
        nfft=cfg.nfft, hop=cfg.hop, num_src=cfg.num_src,
        fmin=cfg.fmin, fmax=cfg.fmax, sample_rate=first_sr,
    )

    results = _run_doa_on_files(cfg, estimator, wav_files)
    summary = _evaluate_metrics(results, telemetry, cfg, center)
    _generate_outputs(summary, cfg)
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_evaluation(MusicEvalConfig.from_yaml("music_config.yaml"))


if __name__ == "__main__":
    main()
