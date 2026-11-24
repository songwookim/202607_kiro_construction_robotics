"""Operator parameters of the Scan + 4 Passes cycle (4-PASS PARAMS tab).

The cycle used to freeze fixed values (PASS_PROFILES, PASS4_WEAVE, START_TOUCH). These are still the defaults;
the tab edits, validates and saves them (config/scan_four_pass_parameters.yaml) and the cycle builder takes them.
Touch-probe bounds are the runtime's own (scan_start_touch.seek_start_touch refuses anything outside them).

position "3G" (3G MULTIPASS PARAMS tab): the 3G Root → Fill → Cap conditions, saved apart
(config/scan_four_pass_parameters_3g.yaml). They are not a cycle build: a pass's row is copied into the Welding · 3G
task (welding_tab_values) and welded there with its taught I / J.
"""

import copy
from datetime import datetime
import math
from pathlib import Path

import yaml

from construct_robot.core.cartesian_path_common import WEAVE_START_SIDES
from construct_robot.io.teaching_yaml import teaching_config_dir

PASSES = (1, 2, 3, 4)
PASSES_3G = (1, 2, 3)         # 3G multipass: Root, Fill, Cap
WEAVE_PATTERNS = ("sine", "crescent", "circle")
CLEANER_MODES = ("cut_only", "full")
PASS_KEYS = ("current_a", "voltage_v", "speed_mm_s", "weave", "weave_pattern", "weave_amplitude_mm",
             "weave_pitch_mm", "weave_left_dwell_s", "weave_right_dwell_s", "weave_start_side", "start_touch",
             "groove_touch")
# 3G touch correction (groove_touch_3g: floor + 90 deg face touched at both ends, then the pass from them) - operator
# 2026-11-12: P1 after its scan; 20:2x also P2 / P3 (the wall above the previous bead; a filled groove keeps the scan's
# sideways place and corrects the height only). Allowed on these passes, OFF by default (operator 21:1x: the real
# scenario is scan + Traverse only - the touch correction is a development measurement).
GROOVE_TOUCH_PASSES = (1, 2, 3)
GROOVE_TOUCH_DEFAULT = False
# START_TOUCH in m / m/s; the tab edits mm / mm/s
TOUCH_LIMITS_MM = {"speed_mm_s": (0.0, 0.5), "max_descent_mm": (0.0, 10.0)}
# hot start / crater per pass: the Welding tab's recipe keys and ranges (weld_config.validate_digital_weld_settings);
# None range = on/off. Used only when params["arc"]["use_table"]; otherwise the Build-time Welding tab recipe.
ARC_LIMITS = {
    "hot_start_enabled": None, "hot_start_percent": (0.0, 100.0), "hot_start_hold_adjustment": (-15.0, 15.0),
    "custom_hot_start_enabled": None, "custom_hot_start_percent": (0.0, 100.0),
    "custom_hot_start_hold_s": (0.01, 5.0),
    "software_crater_enabled": None, "software_crater_ratio_percent": (20.0, 50.0),
    "software_crater_voltage_v": (10.0, 40.0), "software_crater_hold_s": (0.0, 5.0),
}


POSITIONS = ("1G", "3G")
# operator 2026-11-09, FCAW 1.2 mm CO2, 3G uphill single bevel (10 mm, 31 deg, gap ~4.5 mm). Dwell L = bevel side,
# R = 90 deg face (wall) side, as in the Welding tab.
#   Until 2026-11-11 the set was the 11-09 root / side-by-side B1 (wall) + B2 (bevel) / cap; the operator then
#   switched to two stacked fill layers (side by side was not possible at the recommended current / voltage).
PASS_NAMES_3G = {1: "Root", 2: "Fill", 3: "Cap"}
# operator 2026-11-11 (3G multipass, 3 passes: root / one fill / cap; the 22:xx welds).
#   (current, voltage, speed, amplitude, pitch, dwell L, dwell R, first side, custom hot start (percent, hold s) or None)
#   2026-11-12 22:1x: custom hot start hold 0.1 -> 1.0 s on P2 / P3 (the P2 start sat cold and sooty at the plate end)
#   2026-11-12 22:3x operator table: root 180/24.5/3.0 ±1.2/2.7 first left, hot off; fill 190/25.0/2.75 ±2.5/2.5 first
#   right, custom hot 30 % / 1 s (operator sheet 11-13); cap 180/24.5/3.25 ±6/4 first right, custom hot 20 %/0.1 s;
#   crater 35 % on all
DEFAULTS_3G = {
    1: (180.0, 24.5, 3.0, 1.2, 2.7, 0.2, 0.2, "left", None),
    2: (190.0, 25.0, 2.75, 2.5, 2.5, 0.2, 0.2, "right", (30.0, 1.0)),   # operator sheet 2026-11-13: 30 %, 1 s
    3: (180.0, 24.5, 3.25, 6.0, 4.0, 0.2, 0.2, "right", (20.0, 0.1)),
}
# where the pass's wire tip is taught (I / J), shown beside the row
AIMS_3G = {1: "root face centre",
           2: "the bevel face / root bead intersection (from the rescan)",
           3: "opening centre (from the rescan); saved height / end-inset correction"}
CRATER_3G = {"software_crater_enabled": True, "software_crater_ratio_percent": 35.0, "software_crater_hold_s": 0.6,
             "hot_start_enabled": False, "custom_hot_start_enabled": False}


def _check_position(position):
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {', '.join(POSITIONS)}")


def passes_for(position="1G"):
    """The pass numbers of a position's table: 1G Scan + 4 Passes, 3G multipass Root / Fill / Cap."""
    _check_position(position)
    return PASSES_3G if position == "3G" else PASSES


def default_params(position="1G"):
    """The values the cycle used before the tab existed (PASS_PROFILES / PASS4_WEAVE / START_TOUCH); 3G: the
    Root / Fill / Cap conditions (DEFAULTS_3G) with the per-pass crater table on."""
    _check_position(position)
    if position == "3G":
        params = default_params()
        for k in PASSES:
            if k not in PASSES_3G:
                del params["passes"][k], params["arc"]["passes"][k]
        for k, (current, voltage, speed, amplitude, pitch, left, right, side, hot) in DEFAULTS_3G.items():
            params["passes"][k].update(current_a=current, voltage_v=voltage, speed_mm_s=speed, weave=True,
                                       weave_pattern="sine", weave_amplitude_mm=amplitude, weave_pitch_mm=pitch,
                                       weave_left_dwell_s=left, weave_right_dwell_s=right, weave_start_side=side,
                                       start_touch=True, groove_touch=GROOVE_TOUCH_DEFAULT)
            params["arc"]["passes"][k].update(CRATER_3G, software_crater_voltage_v=voltage)
            if hot is not None:
                params["arc"]["passes"][k].update(custom_hot_start_enabled=True, custom_hot_start_percent=hot[0],
                                                  custom_hot_start_hold_s=hot[1])
        params["arc"]["use_table"] = True
        return params
    from construct_robot.application.scan_start_touch import START_TOUCH
    from construct_robot.application.scan_weld_cycle import PASS4_WEAVE, PASS_PROFILES
    passes = {}
    for k, (current, voltage, speed) in zip(PASSES, PASS_PROFILES):
        passes[k] = {"current_a": float(current), "voltage_v": float(voltage), "speed_mm_s": float(speed),
                     "weave": k == 4, "weave_pattern": PASS4_WEAVE["weave_pattern"],
                     "weave_amplitude_mm": PASS4_WEAVE["weave_amplitude_mm"],
                     "weave_pitch_mm": PASS4_WEAVE["weave_pitch_mm"],
                     "weave_left_dwell_s": PASS4_WEAVE["weave_left_dwell_s"],
                     "weave_right_dwell_s": PASS4_WEAVE["weave_right_dwell_s"], "weave_start_side": "left",
                     "start_touch": True, "groove_touch": False}
    from construct_robot.core.weld_config import DEFAULT_DIGITAL_WELD_SETTINGS
    arc = {key: DEFAULT_DIGITAL_WELD_SETTINGS[key] for key in ARC_LIMITS}
    return {"passes": passes,
            "start_touch": {"speed_mm_s": START_TOUCH["speed_m_s"] * 1e3,
                            "max_descent_mm": START_TOUCH["max_descent_m"] * 1e3},
            "arc": {"use_table": False, "passes": {k: dict(arc) for k in PASSES}},
            "cleaner": "cut_only"}


def _number(value, name, low, high, *, low_open=False):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: not a number ({value!r})") from None
    if not math.isfinite(value) or value > high or (value <= low if low_open else value < low):
        raise ValueError(f"{name} must be in {'(' if low_open else '['}{low:g}..{high:g}]")
    return value


def validate_params(params, position="1G"):
    """Normalized copy (all passes and keys present, numbers checked) or ValueError naming the field."""
    base = default_params(position)
    params = params or {}
    out = {"passes": {}, "start_touch": {}, "cleaner": str(params.get("cleaner", base["cleaner"]))}
    given = {int(k): v for k, v in (params.get("passes") or {}).items()}
    passes = passes_for(position)
    extra = sorted(set(given) - set(passes))
    if extra:
        # a 3G file from the old 4-row layout: its P3 (2nd fill) would silently become the cap
        raise ValueError(f"{position} parameters have passes {extra} beyond {passes[-1]} "
                         f"(old layout?); use Defaults and Save")
    for k in passes:
        row = dict(base["passes"][k], **(given.get(k) or {}))
        p = f"P{k} "
        out["passes"][k] = {
            "current_a": _number(row["current_a"], p + "current [A]", 30, 400),
            "voltage_v": _number(row["voltage_v"], p + "voltage [V]", 10, 45),
            "speed_mm_s": _number(row["speed_mm_s"], p + "speed [mm/s]", 0.1, 100),
            "weave": _flag(row["weave"]),
            "weave_pattern": str(row["weave_pattern"]),
            "weave_amplitude_mm": _number(row["weave_amplitude_mm"], p + "weave amplitude [mm]", 0.1, 50),
            "weave_pitch_mm": _number(row["weave_pitch_mm"], p + "weave pitch [mm]", 0.1, 100),
            "weave_left_dwell_s": _number(row["weave_left_dwell_s"], p + "left dwell [s]", 0, 10),
            "weave_right_dwell_s": _number(row["weave_right_dwell_s"], p + "right dwell [s]", 0, 10),
            "weave_start_side": str(row.get("weave_start_side") or "left").strip().lower(),
            "start_touch": _flag(row["start_touch"]),
            "groove_touch": _flag(row.get("groove_touch", base["passes"][k]["groove_touch"])),
        }
        if out["passes"][k]["groove_touch"] and (position != "3G" or k not in GROOVE_TOUCH_PASSES):
            raise ValueError(f"{p}touch correction: " + (
                f"3G passes {GROOVE_TOUCH_PASSES} only" if position == "3G" else "3G only"))
        if out["passes"][k]["weave_start_side"] not in WEAVE_START_SIDES:
            raise ValueError(f"{p}weave first side must be left or right")
        if out["passes"][k]["weave_pattern"] not in WEAVE_PATTERNS:
            raise ValueError(f"{p}weave pattern must be one of {', '.join(WEAVE_PATTERNS)}")
    touch = dict(base["start_touch"], **(params.get("start_touch") or {}))
    for key, (low, high) in TOUCH_LIMITS_MM.items():
        out["start_touch"][key] = _number(touch[key], f"touch {key}", low, high, low_open=True)
    if out["cleaner"] not in CLEANER_MODES:
        raise ValueError(f"cleaner must be one of {', '.join(CLEANER_MODES)}")
    arc_in = params.get("arc") or {}
    arc_given = {int(k): v for k, v in (arc_in.get("passes") or {}).items()}
    out["arc"] = {"use_table": _flag(arc_in.get("use_table", base["arc"]["use_table"])), "passes": {}}
    for k in passes:
        row = dict(base["arc"]["passes"][k], **(arc_given.get(k) or {}))
        clean = {}
        for key, limits in ARC_LIMITS.items():
            if limits is None:
                clean[key] = _flag(row[key])
            else:
                clean[key] = _number(row[key], f"P{k} {key}", *limits, low_open=key == "software_crater_hold_s")
        clean["hot_start_hold_adjustment"] = int(round(clean["hot_start_hold_adjustment"]))
        out["arc"]["passes"][k] = clean
    return out


def _flag(value):
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def arc_settings(params, k):
    """Hot start / crater recipe keys for pass k ({} = keep the Build-time Welding tab recipe)."""
    params = validate_params(params)
    return dict(params["arc"]["passes"][int(k)]) if params["arc"]["use_table"] else {}


def touch_policy(params):
    """START_TOUCH-shaped policy (m, m/s) from the validated params."""
    t = validate_params(params)["start_touch"]
    return {"speed_m_s": t["speed_mm_s"] * 1e-3, "max_descent_m": t["max_descent_mm"] * 1e-3}


def params_path(position="1G"):
    _check_position(position)
    return teaching_config_dir() / ("scan_four_pass_parameters.yaml" if position == "1G" else
                                    f"scan_four_pass_parameters_{position.lower()}.yaml")


def hbeam_params_path(position="1G"):
    """H-BEAM PARAMS (operator 2026-11-22): the H-beam pass conditions, saved apart from the specimen ones."""
    _check_position(position)
    return teaching_config_dir() / f"hbeam_pass_parameters_{position.lower()}.yaml"


def _path(path, position):
    return Path(path or (params_path() if position == "1G" else params_path(position)))


def load_params(path=None, position="1G"):
    """Saved params (validated) or the defaults when nothing is saved."""
    path = _path(path, position)
    if not path.is_file():
        return default_params(position)
    return validate_params(yaml.safe_load(path.read_text()) or {}, position)


def save_params(params, path=None, position="1G", passes=None):
    """passes: store only these rows (H-BEAM tables, 2026-11-23: the rest removed from the file)."""
    params = validate_params(params, position)
    doc = copy.deepcopy(params)
    if passes is not None:
        keep = {int(k) for k in passes}
        for block in (doc["passes"], doc["arc"]["passes"]):
            for k in [k for k in block if int(k) not in keep]:
                del block[k]
    doc["passes"] = {int(k): v for k, v in doc["passes"].items()}
    doc["arc"]["passes"] = {int(k): v for k, v in doc["arc"]["passes"].items()}
    doc = {"schema": "construct_robot_scan_four_pass_parameters_v1",
           "saved": datetime.now().astimezone().isoformat(timespec="seconds"),
           **({} if position == "1G" else {"weld_position": position}), **doc}
    path = _path(path, position)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def summary(params, position="1G", passes=None, names=None):
    """One-line operator text, e.g. '190A/24.5V/5 → ... · P4 sine ±4/4mm · touch P1-P4 0.5mm/s'.
    passes / names: a table with its own rows (H-BEAM 3G: P1 Root, P2 Cap)."""
    params = validate_params(params, position)
    shown = tuple(passes or passes_for(position))
    names = names or ({} if position == "1G" else PASS_NAMES_3G)
    rows = []
    for k in shown:
        r = params["passes"][k]
        name = f"P{k} {names[k]}" if k in names else f"P{k}"
        text = f"{name} {r['current_a']:g}A/{r['voltage_v']:g}V/{r['speed_mm_s']:g}mm/s"
        if r["weave"]:
            text += (f" {r['weave_pattern']} ±{r['weave_amplitude_mm']:g}/{r['weave_pitch_mm']:g}mm "
                     f"dwell {r['weave_left_dwell_s']:g}/{r['weave_right_dwell_s']:g}s")
            if position != "1G":
                text += f" first {r['weave_start_side']}"
        rows.append(text)
    if params["arc"]["use_table"]:
        for k, a in params["arc"]["passes"].items():
            if k not in shown:
                continue
            hot = (f"hot {a['hot_start_percent']:g}%" if a["hot_start_enabled"] else "hot off") + \
                (f"+custom {a['custom_hot_start_percent']:g}%/{a['custom_hot_start_hold_s']:g}s"
                 if a["custom_hot_start_enabled"] else "")
            crater = (f"crater {a['software_crater_ratio_percent']:g}%/{a['software_crater_voltage_v']:g}V/"
                      f"{a['software_crater_hold_s']:g}s" if a["software_crater_enabled"] else "crater off")
            rows[shown.index(k)] += f" [{hot}, {crater}]"
    touched = [f"P{k}" for k in shown if params["passes"][k]["start_touch"]]
    if position != "1G":
        corrected = [f"P{k}" for k in shown if params["passes"][k]["groove_touch"]]
        return " → ".join(rows) + f" · touch {','.join(touched) or 'none'} · touch corr. {','.join(corrected) or 'none'}" \
            " · hot start/crater " + (
            "per-pass table" if params["arc"]["use_table"] else "Welding tab recipe")
    t = params["start_touch"]
    return (" → ".join(rows) + f" · touch {','.join(touched) or 'none'} {t['speed_mm_s']:g}mm/s "
            f"≤{t['max_descent_mm']:g}mm · cleaner {params['cleaner']} · hot start/crater "
            f"{'per-pass table' if params['arc']['use_table'] else 'Welding tab recipe'}")


def welding_tab_values(params, k, position="3G"):
    """{host Tk variable name: value} that put pass k's row into the Welding task (current, voltage, speed, weave,
    Traverse = START touch; hot start / crater only when the per-pass table is on). Setting them moves nothing."""
    params = validate_params(params, position)
    r = params["passes"][int(k)]
    out = {"weld_current_raw": int(round(r["current_a"])), "weld_voltage_raw": int(round(r["voltage_v"] * 10)),
           "weld_tcp_speed_mm_s": r["speed_mm_s"], "weld_weave_enabled": r["weave"],
           "weave_pattern": r["weave_pattern"], "weave_amplitude_mm": r["weave_amplitude_mm"],
           "weave_pitch_mm": r["weave_pitch_mm"], "weave_left_dwell_s": r["weave_left_dwell_s"],
           "weave_right_dwell_s": r["weave_right_dwell_s"], "weave_start_side": r["weave_start_side"],
           "scan_cycle_traverse_enabled": r["start_touch"]}
    if params["arc"]["use_table"]:
        out.update({f"weld_{key}": value for key, value in params["arc"]["passes"][int(k)].items()})
    return out
