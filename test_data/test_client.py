"""Send the example ECG to the running server and plot the response."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MultipleLocator
import numpy as np
import requests

DATA = Path(__file__).resolve().parent


def compare_peaks(detected, reference, tolerance=0.05):
    used = set()
    errors = []
    det_arr = np.asarray(detected, dtype=float)
    for ref_t in reference:
        if det_arr.size == 0:
            break
        diffs = np.abs(det_arr - ref_t)
        for j in np.argsort(diffs):
            if diffs[j] > tolerance:
                break
            idx = int(j)
            if idx not in used:
                used.add(idx)
                errors.append(float(diffs[j]))
                break
    matches = len(errors)
    return {"tp": matches, "fp": len(detected)-matches, "fn": len(reference)-matches,
            "precision": matches/len(detected) if len(detected) else None,
            "recall": matches/len(reference) if len(reference) else None,
            "median_abs_error_ms": float(np.median(errors)*1000) if errors else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--file", type=Path, default=DATA / "raw_signal.txt")
    parser.add_argument("--fs", type=float)
    parser.add_argument("--column", type=int, default=0)
    parser.add_argument("--header", action="store_true")
    parser.add_argument("--seconds", type=float, default=10, help="Displayed interval; 0 means the whole recording")
    parser.add_argument("--output-dir", type=Path, help="Directory for the graph and JSON summary")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    source_dir = args.file.resolve().parent
    metadata_file = source_dir / "metadata.json"
    metadata = json.loads(metadata_file.read_text(encoding="utf-8")) if args.file.name == "raw_signal.txt" and metadata_file.is_file() else None
    fs = args.fs if args.fs is not None else (metadata["fs_hz"] if metadata else 250.0)
    reference_file = source_dir / "reference_events.txt"
    reference = np.loadtxt(reference_file, ndmin=1) if metadata and fs == metadata["fs_hz"] and reference_file.is_file() else None
    with args.file.open("rb") as f:
        response = requests.post(args.url.rstrip("/") + "/analyze", files={"file": (args.file.name, f)},
                                 params={"fs": fs, "column": args.column, "header": args.header}, timeout=120)
    response.raise_for_status()
    result = response.json()
    assert result["status"] == "success"
    raw = np.asarray(result["raw_signal"])
    cleaned = np.asarray(result["filtered_signal"])
    peaks = np.asarray(result["detected_events"])
    assert raw.ndim == 1 and raw.shape == cleaned.shape
    assert np.all(np.isfinite(cleaned)) and np.all(np.diff(peaks) > 0)
    assert np.all((peaks >= 0) & (peaks < len(raw)/fs))
    assert result["fs"] == fs
    if metadata and reference is not None:
        assert raw.size == metadata["samples"] and reference.size == metadata["expert_r_peaks"]
    t = np.arange(len(raw)) / fs
    end = len(raw)/fs if args.seconds <= 0 else min(args.seconds, len(raw)/fs)
    visible = t < end
    shown_peaks = peaks[peaks < end]
    indices = np.rint(shown_peaks*fs).astype(int)
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    axes[0].plot(t[visible], raw[visible], color="#35566b", linewidth=0.9, label="Исходный сигнал")
    axes[0].set_title("Исходный сигнал ЭКГ")
    if reference is not None:
        shown_reference = reference[(reference >= 0) & (reference < end)]
        axes[0].scatter(shown_reference, np.interp(shown_reference, t, raw), marker="x", color="#853f13", s=31, label="Эталонные метки", zorder=3)
    else:
        axes[0].scatter(shown_peaks, raw[indices], c="#b02538", s=21, zorder=3)
    axes[1].plot(t[visible], cleaned[visible], color="#216856", linewidth=0.9, label="После фильтрации")
    axes[1].scatter(shown_peaks, cleaned[indices], c="#b02538", s=21, label="Обнаруженные R-пики", zorder=3)
    axes[1].set_title("Полосовой фильтр Баттерворта, 0,5–50 Гц")
    axes[1].set_xlabel("Время, с")
    raw_handles, raw_labels = axes[0].get_legend_handles_labels()
    filtered_handles, filtered_labels = axes[1].get_legend_handles_labels()
    fig.legend(raw_handles + filtered_handles, raw_labels + filtered_labels,
               loc="outside lower center", ncol=4)
    for ax in axes:
        ax.set_ylabel("Амплитуда, мВ" if metadata and metadata.get("unit") == "mV" else "Амплитуда")
        ax.set_axisbelow(True)
        if end <= 15:
            ax.xaxis.set_major_locator(MultipleLocator(1.0))
            ax.xaxis.set_minor_locator(MultipleLocator(0.2))
        else:
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(4))
        ax.grid(which="major", color="#707070", linestyle="-", linewidth=0.7, alpha=0.6)
        ax.grid(which="minor", color="#9c9c9c", linestyle=":", linewidth=0.6, alpha=0.65)
        ax.set_xlim(0, end)
    if metadata:
        fig.suptitle(f"{metadata['dataset']} – запись № {metadata['case_id']}, {metadata['track']}, {fs:g} Гц")
    output = args.output_dir or (source_dir / "output" if metadata else DATA / "output")
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / "ecg_analysis.png", dpi=160)
    summary = {"status": result["status"], "http_status": response.status_code, "fs": fs, "samples": len(raw), "duration_s": len(raw)/fs,
               "calculated_features": result["calculated_features"]}
    if metadata:
        summary["dataset"] = metadata["dataset"]
        summary["case_id"] = metadata["case_id"]
        summary["channel"] = metadata["track"]
    if reference is not None:
        summary["reference_comparison_50ms"] = compare_peaks(peaks, reference)
        reference_rr = np.diff(reference) * 1000
        summary["reference_features_ms"] = {
            "sdnn_ms": float(np.std(reference_rr, ddof=1)),
            "rmssd_ms": float(np.sqrt(np.mean(np.diff(reference_rr) ** 2))),
        }
    (output / "response_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
