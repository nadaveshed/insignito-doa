# Insignito DOA Home Assignment

A Python project for direction-of-arrival (DOA) estimation using the MUSIC algorithm and evaluation against telemetry ground truth.

## Project Structure

* `architecture.py` - Part 1: SOLID interfaces and pipeline structure for detection + tracking.
* `music_beamformer.py` - Parts 2 & 3: Modular implementation of the MUSIC DOA evaluation pipeline. Includes false alarm metrics, plotting, PDF report generation, and parallel processing.
* `test_music_beamformer.py` - Pytest suite covering calculations, configuration, geometry, and integration.

## Setup & Running

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the main evaluation:
   ```bash
   python music_beamformer.py
   ```
   This will process the WAV files in `moving_sources_outputs`, calculate metrics, and save:
   * `angular_errors.png` - Visual plot of errors over time.
   * `doa_evaluation_report.pdf` - PDF report summarizing the results.

3. Run tests:
   ```bash
   pytest test_music_beamformer.py -v
   ```

## Optimization Note

The main bottleneck was in `pyroomacoustics` rebuilding steering vectors (`ModeVector`) for every single file.
We resolved this in `MusicDoaEstimator` by precomputing and caching the steering matrix once for the active frequency bins, and processing files in parallel using a thread pool. This reduces runtime from ~33s to ~10s.
