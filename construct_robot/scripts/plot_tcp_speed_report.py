#!/usr/bin/env python3
"""Export commanded/measured seam-direction TCP speed from an immutable weld log.

For a straight, non-weaving weld the seam-direction speed describes TCP
travel. For weaving it is the forward seam speed, not total weaving speed.
No planned trajectory or zero-speed endpoints are synthesized.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from construct_robot.core.weld_quality_metrics import tcp_motion_profile
from construct_robot.io.weld_feedback_plot import (
    parse_weld_feedback_log,
    parse_weld_trajectory_log,
)


def export_profile(log_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_path = Path(log_path).resolve()
    output = Path(output)
    sections, _ = parse_weld_feedback_log(log_path)
    conditions = sections.get("execution_conditions", {})
    production = sections.get("production_metrics", {})
    start = float(production["weld_motion_start_elapsed_s"])
    end = float(production["weld_motion_complete_elapsed_s"])
    target = float(conditions["weld_tcp_speed_mm_s"])
    if not (np.isfinite([start, end, target]).all() and end > start and target > 0):
        raise ValueError("A completed motion with a finite positive speed is required")
    profile = tcp_motion_profile({
        "execution_conditions": {"weld_tcp_speed_mm_s": target},
        "production_metrics": production,
        "tcp_trajectory": parse_weld_trajectory_log(log_path)["actual"],
    })
    if profile is None:
        raise ValueError("No TF-stamped TCP motion profile is available")
    rows = np.asarray(profile["rows"], dtype=float)
    rows = rows[(rows[:, 0] >= start) & (rows[:, 0] <= end)]
    if len(rows) < 10:
        raise ValueError("Insufficient measured motion samples")
    times = rows[:, 0] - start
    speeds = rows[:, 2]
    duration = end - start
    central = speeds[(times >= 0.1 * duration) & (times <= 0.9 * duration)]
    if len(central) < 3:
        raise ValueError("Insufficient samples in the central 80% of motion")
    weaving = str(conditions.get("weld_weave_enabled", "False")).lower() == "true"
    stats = {
        "source_log": str(log_path),
        "source_sha256": hashlib.sha256(log_path.read_bytes()).hexdigest(),
        "started": sections.get("header", {}).get("started"),
        "weaving": weaving,
        "commanded_speed_mm_s": target,
        "commanded_speed_source": "logged constant motion target; not an instantaneous controller command trace",
        "motion_duration_s": duration,
        "speed_definition": "TCP velocity projected onto the weld seam direction",
        "estimation": "TF timestamps; 1 s local quadratic fit; 0.05 s sampling",
        "time_origin": "logged weld motion command start",
        "evaluation_interval_s": [0.1 * duration, 0.9 * duration],
        "phase_windows_s": {"start_up": [0, 0.1 * duration],
                            "evaluation": [0.1 * duration, 0.9 * duration],
                            "end": [0.9 * duration, duration]},
        "phase_window_definition": "fixed 10% / 80% / 10% time windows; not detected ramp boundaries",
        "central_mean_mm_s": float(np.mean(central)),
        "central_std_mm_s": float(np.std(central)),
        "central_min_mm_s": float(np.min(central)),
        "central_max_mm_s": float(np.max(central)),
        "central_mean_error_percent": float(100 * (np.mean(central) / target - 1)),
        "planned_speed_available": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "commanded_speed_mm_s", "measured_seam_speed_mm_s"])
        writer.writerows(zip(times, np.full(len(times), target), speeds))
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False}):
        fig, axis = plt.subplots(figsize=(11, 6))
        start_end, finish_start = 0.1 * duration, 0.9 * duration
        for first, last, color in ((0, start_end, "#f1bb58"),
                                   (start_end, finish_start, "#68b58b"),
                                   (finish_start, duration, "#94a3b8")):
            axis.axvspan(first, last, color=color, alpha=0.17, linewidth=0)
        for first, last, label in (
            (0, start_end, "Start-up\n(first 10%)"),
            (start_end, finish_start, "Speed evaluation (central 80%)"),
            (finish_start, duration, "End\n(last 10%)"),
        ):
            axis.text((first + last) / 2, 0.97, label,
                      transform=axis.get_xaxis_transform(), ha="center", va="top",
                      fontsize=9, color="#46505c")
        axis.axhline(target, color="#dc6842", linestyle="--", linewidth=2,
                     label=f"Commanded target ({target:g} mm/s, logged setting)")
        axis.plot(times, speeds, color="#2369aa", linewidth=1.7,
                  label="Measured speed (1 s local fit)")
        axis.set(xlabel="Time [s]", ylabel="TCP speed [mm/s]",
                 title="Seam-direction TCP speed" if weaving else "TCP speed vs time",
                 xlim=(0, duration))
        axis.set_ylim(min(0, float(np.min(speeds)) * 1.1),
                      max(target, float(np.max(speeds))) * 1.18)
        axis.grid(True, color="#d9dee5", alpha=0.65, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.set_title(axis.get_title(), pad=54)
        axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
                    frameon=False, fontsize=10)

        # Magnify the actual first 10% without adding an artificial zero
        # endpoint. The target is constant; measured motion still ramps up.
        detail = axis.inset_axes([0.18, 0.13, 0.32, 0.36])
        detail.set_facecolor("#fffaf0")
        detail.axhline(target, color="#dc6842", linestyle="--", linewidth=1.4)
        initial = times <= start_end
        detail.plot(times[initial], speeds[initial], color="#2369aa", linewidth=1.3)
        detail.set(xlim=(0, start_end), ylim=axis.get_ylim())
        detail.set_title("Start-up detail: constant target", fontsize=8, pad=5)
        detail.set_xlabel("Time [s]", fontsize=8, labelpad=2)
        detail.set_ylabel("mm/s", fontsize=8, labelpad=2)
        detail.tick_params(labelsize=8)
        detail.grid(True, color="#ddd8ca", alpha=0.6, linewidth=0.5)
        fig.text(0.105, 0.125,
                 f"Central 80%: mean {stats['central_mean_mm_s']:.3f} mm/s; "
                 f"SD {stats['central_std_mm_s']:.3f} mm/s; "
                 f"mean error {stats['central_mean_error_percent']:+.2f}%", fontsize=10)
        fig.text(0.105, 0.085, f"Source: {log_path.name}", fontsize=8, color="#555555")
        fig.text(0.105, 0.025,
                 "TF-stamped seam travel, 1 s fit; t = 0 at motion command start. "
                 "Shading: fixed time windows, not detected ramp boundaries.\n"
                 "Dashed line: logged motion target, not an instantaneous controller command trace.",
                 fontsize=8, color="#555555")
        fig.tight_layout(rect=(0, 0.18, 1, 1))
        for suffix in (".png", ".svg", ".pdf"):
            fig.savefig(output.with_suffix(suffix), dpi=300, facecolor="white")
        plt.close(fig)
    print(json.dumps(stats, indent=2))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Output file prefix")
    args = parser.parse_args()
    export_profile(args.log, args.output)


if __name__ == "__main__":
    main()
