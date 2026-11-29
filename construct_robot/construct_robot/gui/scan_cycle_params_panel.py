"""4-PASS PARAMS tab: edit / save the Scan + 4 Passes parameters and build the cycle with them (no motion).
3G MULTIPASS PARAMS tab (position "3G"): the Root / Fill / Cap conditions; Apply copies a pass into the
Welding · 3G task (no motion, no arc)."""

import tkinter as tk
from tkinter import ttk

import yaml

from construct_robot.application import scan_cycle_params as scp
from construct_robot.application.pass_postures import posture_name

COLUMNS = (("current_a", "Current A", 7), ("voltage_v", "Voltage V", 7), ("speed_mm_s", "Speed mm/s", 7),
           ("weave", "Weave", 0), ("weave_pattern", "Pattern", 9), ("weave_amplitude_mm", "Amp ± mm", 6),
           ("weave_pitch_mm", "Pitch mm", 6), ("weave_left_dwell_s", "Dwell L s", 6),
           ("weave_right_dwell_s", "Dwell R s", 6), ("start_touch", "Traverse", 0))
# 3G adds the weave's first side (Welding tab "첫 이동 방향"); the 1G cycle keeps the Welding tab's own setting
# and the touch correction (floor + wall touches before the pass, 3G P1 only - operator 2026-11-12)
COLUMNS_3G = COLUMNS[:-1] + (("weave_start_side", "First", 6),) + COLUMNS[-1:] + (("groove_touch", "Touch corr.", 0),)
# H-BEAM PARAMS (1G and 3G): the per-pass conditions with the weave's first side, no specimen touch correction
COLUMNS_HBEAM = COLUMNS_3G[:-1]
ARC_COLUMNS = (("hot_start_enabled", "Hot start", 0), ("hot_start_percent", "Boost %", 5),
               ("hot_start_hold_adjustment", "Hold adj", 4), ("custom_hot_start_enabled", "Custom hot", 0),
               ("custom_hot_start_percent", "Boost %", 5), ("custom_hot_start_hold_s", "Hold s", 5),
               ("software_crater_enabled", "SW crater", 0), ("software_crater_ratio_percent", "Current %", 5),
               ("software_crater_voltage_v", "Voltage V", 5), ("software_crater_hold_s", "Hold s", 5))
TOUCH_FIELDS = (("speed_mm_s", "Descent speed below the reference TCP mm/s (≤ 0.5)"),
                ("max_descent_mm", "Max descent below the reference TCP mm (≤ 10)"))


class ScanCycleParamsPanel:
    def __init__(self, host, page, position="1G", variant=None):
        self.host = host
        self.position = position
        self.variant = variant
        self.params_file = scp.hbeam_params_path(position) if variant == "hbeam" else None
        self.tag = (f"H-BEAM {position} PARAMS" if variant == "hbeam" else
                    "4-PASS PARAMS" if position == "1G" else f"{position} MULTIPASS PARAMS")
        self.passes = scp.passes_for(position)
        self.vars = {k: {} for k in self.passes}
        self.touch_vars = {}
        self.arc_vars = {k: {} for k in self.passes}
        self.arc_use_table = tk.BooleanVar(value=False)
        self.cleaner = tk.StringVar(value="cut_only")
        # not saved with the parameters: every GUI start begins at P1 again
        self.start_pass = tk.StringVar(value="1")
        self.status = tk.StringVar(value="")
        if variant == "hbeam":
            from construct_robot.application.pass_postures import HBEAM_PASSES
            self.passes = HBEAM_PASSES[position]
            self.vars = {k: {} for k in self.passes}
            self.arc_vars = {k: {} for k in self.passes}
            self._build_hbeam(page)
            return
        if position != "1G":
            self._build_3g(page)
            return
        ttk.Label(page, text="Scan + 4 Passes · parameters", style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(page, foreground="#5f6368", wraplength=900, justify=tk.LEFT, text=(
            "The Sequence Builder's Scan + 4 Passes buttons keep the fixed values. The buttons below build the same "
            "cycle (scan → P1 → clean → P2 → clean → P3 → clean → P4) with this table. Build only freezes the "
            "sequence; nothing moves until Execute. Weave runs across the seam in the scanned plate plane; "
            "Traverse = START touch: move to the pass's reference TCP (its START), then descend World −Z slowly "
            "until the touch input, and shift that pass by the touched height. Apply P<n> copies that row (and, with the "
            "hot start / crater table on, its arc row) into the Welding · 1G task, saves its task settings and gives "
            "the taught weld states that pass's saved torch posture (pass_postures/pass<n>_*: orientation only, "
            "positions kept, joints by IK); nothing moves and no arc starts.")).pack(anchor=tk.W, pady=(2, 8))

        table = ttk.LabelFrame(page, text="Per pass", padding=6)
        table.pack(fill=tk.X)
        ttk.Label(table, text="Pass").grid(row=0, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(COLUMNS, 1):
            ttk.Label(table, text=title).grid(row=0, column=c, padx=4)
        for r, k in enumerate(scp.PASSES, 1):
            ttk.Button(table, text=f"Apply P{k}", command=lambda k=k: self.apply_pass(k)).grid(
                row=r, column=len(COLUMNS) + 1, padx=4)
            ttk.Label(table, text=f"P{k}").grid(row=r, column=0, padx=4, sticky=tk.W)
            for c, (key, _title, width) in enumerate(COLUMNS, 1):
                if key in ("weave", "start_touch"):
                    var = tk.BooleanVar()
                    ttk.Checkbutton(table, variable=var).grid(row=r, column=c, padx=4)
                elif key == "weave_pattern":
                    var = tk.StringVar()
                    ttk.Combobox(table, textvariable=var, values=scp.WEAVE_PATTERNS, state="readonly",
                                 width=width).grid(row=r, column=c, padx=4)
                else:
                    var = tk.StringVar()
                    ttk.Entry(table, textvariable=var, width=width).grid(row=r, column=c, padx=4, pady=2)
                self.vars[k][key] = var

        arc = ttk.LabelFrame(page, text="Hot start / crater per pass", padding=6)
        arc.pack(fill=tk.X, pady=(8, 0))
        head = ttk.Frame(arc)
        head.grid(row=0, column=0, columnspan=len(ARC_COLUMNS) + 1, sticky=tk.W)
        ttk.Checkbutton(head, text="Use this table (off: every pass takes the Welding tab recipe at Build)",
                        variable=self.arc_use_table).pack(side=tk.LEFT)
        ttk.Button(head, text="Copy from Welding tab", command=self.copy_arc_from_recipe).pack(side=tk.LEFT, padx=8)
        ttk.Label(arc, text="Pass").grid(row=1, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(ARC_COLUMNS, 1):
            ttk.Label(arc, text=title).grid(row=1, column=c, padx=4)
        for r, k in enumerate(scp.PASSES, 2):
            ttk.Label(arc, text=f"P{k}").grid(row=r, column=0, padx=4, sticky=tk.W)
            for c, (key, _title, width) in enumerate(ARC_COLUMNS, 1):
                if width == 0:
                    var = tk.BooleanVar()
                    ttk.Checkbutton(arc, variable=var).grid(row=r, column=c, padx=4)
                else:
                    var = tk.StringVar()
                    ttk.Entry(arc, textvariable=var, width=width).grid(row=r, column=c, padx=4, pady=2)
                self.arc_vars[k][key] = var
        ttk.Label(arc, foreground="#5f6368", text=(
            "Hot start = the welder's native boost (Hi-COMM); Custom hot = PC-timed boost; SW crater = PC crater at "
            "the end (current % of that pass's current).")).grid(row=6, column=0, columnspan=len(ARC_COLUMNS) + 1,
                                                                   sticky=tk.W, pady=(4, 0))

        other = ttk.LabelFrame(page, text="Traverse (START touch) and cleaner", padding=6)
        other.pack(fill=tk.X, pady=(8, 0))
        for c, (key, title) in enumerate(TOUCH_FIELDS):
            ttk.Label(other, text=title).grid(row=0, column=2 * c, padx=(4, 2), sticky=tk.E)
            var = tk.StringVar()
            ttk.Entry(other, textvariable=var, width=6).grid(row=0, column=2 * c + 1, padx=(2, 10))
            self.touch_vars[key] = var
        ttk.Label(other, text="Cleaner between passes").grid(row=1, column=0, padx=(4, 2), pady=(6, 0), sticky=tk.E)
        ttk.Combobox(other, textvariable=self.cleaner, values=scp.CLEANER_MODES, state="readonly",
                     width=9).grid(row=1, column=1, padx=(2, 10), pady=(6, 0), sticky=tk.W)

        buttons = ttk.Frame(page)
        buttons.pack(fill=tk.X, pady=(10, 0))
        for text, command in (("Load saved", self.load_saved), ("Defaults", self.load_defaults),
                              ("Save", self.save)):
            ttk.Button(buttons, text=text, command=command).pack(side=tk.LEFT, padx=2)
        ttk.Separator(buttons, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=8)
        for text, kwargs in (("Build Scan + 4 Passes", {}),
                             ("Build Scan + 4 Passes (1 Scan)", {"rescan_after_passes": False})):
            ttk.Button(buttons, text=text, command=lambda kw=kwargs: self.build(**kw)).pack(side=tk.LEFT, padx=2)
        no_scan = ttk.LabelFrame(page, text="No Scan (saved targets of the latest scan)", padding=6)
        no_scan.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(no_scan, text="Start at pass").pack(side=tk.LEFT, padx=(4, 2))
        ttk.Combobox(no_scan, textvariable=self.start_pass, values=("1", "2", "3", "4"), state="readonly",
                     width=3).pack(side=tk.LEFT, padx=(2, 8))
        ttk.Button(no_scan, text="Build No Scan + Passes",
                   command=lambda: self.build(rescan_after_passes=False, reuse_latest=True,
                                              start_pass=int(self.start_pass.get()))).pack(side=tk.LEFT, padx=2)
        ttk.Label(no_scan, foreground="#5f6368", text=(
            "Start at 2 / 3 / 4: the earlier passes are taken as already welded; the cycle runs that pass → clean → "
            "... → P4 with the same saved targets")).pack(side=tk.LEFT, padx=8)
        self._finish(page)

    def _finish(self, page):
        ttk.Label(page, textvariable=self.status, foreground="#5f6368", wraplength=900,
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(8, 0))
        try:
            self.set_params(self._load())
        except (OSError, ValueError) as error:
            self.set_params(scp.default_params(self.position))
            self.status.set(f"saved parameters unreadable, defaults shown: {error}")

    def _load(self):
        """Saved params; H-beam without its own file yet: the specimen's saved values as the starting point."""
        if self.params_file is not None and self.params_file.is_file():
            return scp.load_params(self.params_file, position=self.position)
        return scp.load_params(position=self.position)

    def _build_hbeam(self, page):
        passes = " → ".join(f"P{k}" for k in self.passes)
        ttk.Label(page, text=f"H-beam · Welding · {self.position} · {passes} · parameters",
                  style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(page, foreground="#5f6368", wraplength=900, justify=tk.LEFT, text=(
            f"Apply P<n> loads the pass conditions and its saved weld poses into Welding · {self.position}. "
            "I/J teaching after Apply updates that pass's start and goal. M is the task Initial pose.\n"
            "Apply Corrected uses the active scan targets. Corrected P2 derives its GOAL from the active P1 and the measured J."
        )).pack(anchor=tk.W, pady=(2, 8))
        table = ttk.LabelFrame(page, text="Per pass", padding=6)
        table.pack(fill=tk.X)
        ttk.Label(table, text="Pass").grid(row=0, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(COLUMNS_HBEAM, 1):
            ttk.Label(table, text=title).grid(row=0, column=c, padx=4)
        for r, k in enumerate(self.passes, 1):
            ttk.Label(table, text=f"P{k}").grid(row=r, column=0, padx=4, sticky=tk.W)
            self._pass_cells(table, r, k, COLUMNS_HBEAM, self.vars)
            ttk.Button(table, text=f"Apply P{k}", command=lambda k=k: self.apply_pass(k)).grid(
                row=r, column=len(COLUMNS_HBEAM) + 1, padx=4)
            ttk.Button(table, text=f"Apply Corrected P{k}", command=lambda k=k: self.apply_corrected_pass(k)).grid(
                row=r, column=len(COLUMNS_HBEAM) + 2, padx=4)
        if self.position == "1G":
            plane = ttk.Frame(page)
            plane.pack(fill=tk.X, pady=(6, 0))
            ttk.Button(plane, text="위빙 평면 = 지금 I / J / O / K 네 점",
                       command=self.save_weave_plane).pack(side=tk.LEFT)
            self.weave_plane_status = tk.StringVar(value=self._weave_plane_text())
            ttk.Label(plane, textvariable=self.weave_plane_status, foreground="#5f6368").pack(side=tk.LEFT, padx=8)
        arc = ttk.LabelFrame(page, text="Hot start / crater per pass", padding=6)
        arc.pack(fill=tk.X, pady=(8, 0))
        head = ttk.Frame(arc)
        head.grid(row=0, column=0, columnspan=len(ARC_COLUMNS) + 1, sticky=tk.W)
        ttk.Checkbutton(head, text=f"Use this table (off: Apply keeps the Welding · {self.position} hot start / crater)",
                        variable=self.arc_use_table).pack(side=tk.LEFT)
        ttk.Button(head, text="Copy from Welding tab", command=self.copy_arc_from_recipe).pack(side=tk.LEFT, padx=8)
        ttk.Label(arc, text="Pass").grid(row=1, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(ARC_COLUMNS, 1):
            ttk.Label(arc, text=title).grid(row=1, column=c, padx=4)
        for r, k in enumerate(self.passes, 2):
            ttk.Label(arc, text=f"P{k}").grid(row=r, column=0, padx=4, sticky=tk.W)
            self._pass_cells(arc, r, k, ARC_COLUMNS, self.arc_vars)
        buttons = ttk.Frame(page)
        buttons.pack(fill=tk.X, pady=(10, 0))
        for text, command in (("Load saved", self.load_saved), ("Defaults", self.load_defaults),
                              ("Save", self.save)):
            ttk.Button(buttons, text=text, command=command).pack(side=tk.LEFT, padx=2)
        self._finish(page)

    def _pass_cells(self, table, row, k, columns, store, first_column=1):
        for c, (key, _title, width) in enumerate(columns, first_column):
            if width == 0:
                var = tk.BooleanVar()
                ttk.Checkbutton(table, variable=var).grid(row=row, column=c, padx=4)
            elif key in ("weave_pattern", "weave_start_side"):
                var = tk.StringVar()
                values = scp.WEAVE_PATTERNS if key == "weave_pattern" else scp.WEAVE_START_SIDES
                ttk.Combobox(table, textvariable=var, values=values, state="readonly",
                             width=width).grid(row=row, column=c, padx=4)
            else:
                var = tk.StringVar()
                ttk.Entry(table, textvariable=var, width=width).grid(row=row, column=c, padx=4, pady=2)
            store[k][key] = var

    def _build_3g(self, page):
        ttk.Label(page, text=f"Welding · {self.position} · multipass (Root → Fill → Cap) · parameters",
                  style="Title.TLabel").pack(anchor=tk.W)
        ttk.Label(page, foreground="#5f6368", wraplength=900, justify=tk.LEFT, text=(
            "Each pass is welded in the Welding · 3G task with its own taught I (START) / J (GOAL) at the place shown "
            "in 'Teach I / J at'. Apply P<n> copies that row (current, voltage, speed, weave, Traverse and, with the "
            "table on, hot start / crater) into the Welding · 3G task and saves its task settings, and gives the "
            "taught weld states that pass's saved torch posture (pass_postures: orientation only, positions kept, "
            "joints by IK); nothing moves and "
            "no arc starts. Dwell L = bevel side, R = wall (90 deg face) side. First = the weave's first excursion: "
            "left = to the L-dwell (bevel) peak, right = to the R-dwell (wall) peak. "
            "Traverse = start touch (a scan-generated START: the touch sets its height). Touch corr. = before the "
            "pass, the floor + 90 deg face are touched at both ends and the pass ends set from them (P2 / P3: the wall above "
            "the previous bead and the bead under the pass; the Sequence Builder's 3G steps run it).")).pack(anchor=tk.W, pady=(2, 8))
        table = ttk.LabelFrame(page, text="Per pass", padding=6)
        table.pack(fill=tk.X)
        ttk.Label(table, text="Pass").grid(row=0, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(COLUMNS_3G, 1):
            ttk.Label(table, text=title).grid(row=0, column=c, padx=4)
        ttk.Label(table, text="Teach I / J at").grid(row=0, column=len(COLUMNS_3G) + 2, padx=4, sticky=tk.W)
        for r, k in enumerate(self.passes, 1):
            ttk.Label(table, text=f"P{k} {scp.PASS_NAMES_3G[k]}").grid(row=r, column=0, padx=4, sticky=tk.W)
            self._pass_cells(table, r, k, COLUMNS_3G, self.vars)
            ttk.Button(table, text=f"Apply P{k}", command=lambda k=k: self.apply_pass(k)).grid(
                row=r, column=len(COLUMNS_3G) + 1, padx=4)
            ttk.Label(table, text=scp.AIMS_3G[k], foreground="#5f6368").grid(
                row=r, column=len(COLUMNS_3G) + 2, padx=4, sticky=tk.W)
        arc = ttk.LabelFrame(page, text="Hot start / crater per pass", padding=6)
        arc.pack(fill=tk.X, pady=(8, 0))
        head = ttk.Frame(arc)
        head.grid(row=0, column=0, columnspan=len(ARC_COLUMNS) + 1, sticky=tk.W)
        ttk.Checkbutton(head, text="Use this table (off: Apply keeps the Welding · 3G hot start / crater)",
                        variable=self.arc_use_table).pack(side=tk.LEFT)
        ttk.Button(head, text="Copy from Welding tab", command=self.copy_arc_from_recipe).pack(side=tk.LEFT, padx=8)
        ttk.Label(arc, text="Pass").grid(row=1, column=0, padx=4, sticky=tk.W)
        for c, (_key, title, _w) in enumerate(ARC_COLUMNS, 1):
            ttk.Label(arc, text=title).grid(row=1, column=c, padx=4)
        for r, k in enumerate(self.passes, 2):
            ttk.Label(arc, text=f"P{k} {scp.PASS_NAMES_3G[k]}").grid(row=r, column=0, padx=4, sticky=tk.W)
            self._pass_cells(arc, r, k, ARC_COLUMNS, self.arc_vars)
        buttons = ttk.Frame(page)
        buttons.pack(fill=tk.X, pady=(10, 0))
        for text, command in (("Load saved", self.load_saved), ("Defaults", self.load_defaults),
                              ("Save", self.save)):
            ttk.Button(buttons, text=text, command=command).pack(side=tk.LEFT, padx=2)
        self._finish(page)

    def _weave_plane_text(self):
        from construct_robot.application.hbeam_weave_plane import plane_path
        path = plane_path(self.position)
        if not path.is_file():
            return "위빙 평면 없음: 위빙 축 선택 사용"
        import yaml
        doc = yaml.safe_load(path.read_text()) or {}
        return (f"H형강 패스 위빙: {doc.get('saved')} 네 점 평면 안에서 이음매를 가로질러 · 법선 "
                f"{[round(v, 3) for v in doc.get('normal_world', [])]} · 평면 오차 {doc.get('out_of_plane_mm')} mm")

    def save_weave_plane(self):
        """The Welding task's taught I / J / O / K (four points across the groove) -> the H-beam weave plane."""
        from construct_robot.application.hbeam_weave_plane import save_from_states
        from construct_robot.application.welding_tasks import task_config_directory
        try:
            path, _fit = save_from_states(task_config_directory(self.position), self.position)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.host.error(f"{self.tag}: 위빙 평면 저장 실패 · {error}")
            return
        self.weave_plane_status.set(self._weave_plane_text())
        self.host.log(f"{self.tag}: weave plane saved from I/J/O/K · {path}")

    def apply_corrected_pass(self, k):
        from construct_robot.application import hbeam_scan_weld as scan_weld
        from construct_robot.application.hongik_hbeam_development import load_apply_corrected
        from construct_robot.application.hbeam_pass_arrival import POSITIONS
        from construct_robot.application.hbeam_sensing import HBeamFiles

        host = self.host
        sensing = host.hbeam_sensing_panel
        if (sensing.command is not None or sensing.posture_busy or host.hbeam_sequence_panel.active
                or getattr(getattr(sensing, "development", None), "active", False)):
            host.error(f"{self.tag}: 진행 중인 H형강 작업이 끝난 뒤 P{k} 보정을 적용하세요.")
            return False
        joint = next(joint for joint, position in POSITIONS.items() if position == self.position)
        files = HBeamFiles(sensing.files.session, joint)
        try:
            published = load_apply_corrected(files, k)
            if published is not None:
                path, target = published
            elif k == 2 and scan_weld.target_path(files, 1).is_file():
                path, target = scan_weld.write_p2_from_p1(files)
            else:
                path, target = scan_weld.load_targets(files, k, for_weld=True)
            poses = {"source": path, "states": target["states"], "scan_weld": True}
            from_p1 = target.get("schema") == scan_weld.P2_FROM_P1_SCHEMA
            if from_p1:
                poses["capture_source"] = "hbeam_p2_from_p1"
            elif target.get("cap_rescan"):
                poses["capture_source"] = "hongik_1g_cap_rescan"
            elif published is not None:
                poses["capture_source"] = ("hongik_1g_bevel_lip" if self.position == "1G"
                                           else "hongik_3g_development")
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
            host.error(f"{self.tag}: P{k} 보정 적용 실패 · {error}")
            return False
        if not self.apply_pass(k, corrected_poses=poses):
            return False
        status = f"Corrected P{k}"
        if published is not None:
            status += f" · 홍익 {self.position} {target['registration']}"
        if target.get("p2_from_root"):
            status += " · GOAL J 보정"
        elif from_p1:
            status += " · P1 기준 예상 · GOAL J 보정"
        if from_p1 or published is not None:
            sensing.publish_weld_markers(self.position, k, {}, target)
        if target.get("start_blocked"):
            status += " · START 기둥 간섭 · 접근 계획 확인"
        self.status.set(f"{self.status.get()} · {status} · {target.get('capture_run', path.parent.name)} · MoveIt IK 로그 확인")
        return True

    def apply_pass(self, k, *, corrected_poses=None, use_saved_targets=True):
        """Copy pass k into this mode's Welding task (Tk variables + settings). No motion, no arc."""
        host = self.host
        try:
            params = self.params()
        except ValueError as error:
            host.error(f"{self.tag}: {error}")
            return False
        if getattr(host, "welding_position", "1G") != self.position:
            host.error(f"{self.tag}: select the Welding · {self.position} task first")
            return False
        if host.sequence_running or host.active_weld_feedback_session is not None:
            host.error(f"{self.tag}: cannot change the welding conditions while a sequence or weld is running")
            return False
        values = scp.welding_tab_values(params, k, self.position)
        posture = posture_name(self.position, k, self.variant)
        saved = None
        if corrected_poses is None and self.variant == "hbeam" and use_saved_targets:
            from construct_robot.application import hbeam_scan_weld

            try:
                saved = hbeam_scan_weld.load_saved_targets(self.position, k, required=False)
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
                host.error(f"{self.tag}: {error}")
                return False
            if saved is not None:
                source, target = saved
                corrected_poses = dict(source=source, states=target["states"], scan_weld=True,
                                       capture_source="hbeam_saved_target",
                                       teaching_posture=hbeam_scan_weld.saved_posture_name(k))
        if corrected_poses is not None:
            if (self.variant != "hbeam" or k not in self.passes
                    or host.apply_pass_posture(posture, restore_positions=True, corrected_poses=corrected_poses) is None):
                return False
        for name, value in values.items():
            getattr(host, name).set(value)
        host.save_welding_task_settings()
        if posture is not None and corrected_poses is None:
            # H-beam passes restore their taught weld places as well (operator 2026-11-23)
            applied = (host.apply_pass_posture(posture, restore_positions=True) if self.variant == "hbeam"
                       else host.apply_pass_posture(posture))
            if applied is None:
                return False
        index = self.passes.index(k) if getattr(self, "variant", None) == "hbeam" else k - 1
        row = self._summary(params).split(" → ")[index]
        hint = f" · teach I / J at: {scp.AIMS_3G[k]}" if self.position == "3G" and self.variant is None else ""
        if saved is not None:
            hint = f" · 저장된 보정 목표 · {saved[0].name}"
        self.status.set(f"applied to Welding · {self.position}: {row}{hint}")
        host.log(f"{self.tag}: P{k} applied to Welding · {self.position} · {row}")
        return True

    def _summary(self, params):
        if getattr(self, "variant", None) != "hbeam":
            return scp.summary(params, self.position)
        from construct_robot.application.pass_postures import HBEAM_PASS_NAMES
        return scp.summary(params, self.position, passes=self.passes, names=HBEAM_PASS_NAMES.get(self.position, {}))

    def set_params(self, params):
        params = scp.validate_params(params, self.position)
        for k in self.passes:
            for key, var in self.vars[k].items():
                value = params["passes"][k][key]
                var.set(value if isinstance(value, (bool, str)) else f"{value:g}")
        for key, var in self.touch_vars.items():
            var.set(f"{params['start_touch'][key]:g}")
        self.cleaner.set(params["cleaner"])
        self.arc_use_table.set(params["arc"]["use_table"])
        for k in self.passes:
            for key, var in self.arc_vars[k].items():
                value = params["arc"]["passes"][k][key]
                var.set(value if isinstance(value, bool) else f"{value:g}")
        self.status.set(self._summary(params))

    def params(self):
        """Validated params from the table (ValueError names the field)."""
        raw = {"passes": {k: {key: var.get() for key, var in self.vars[k].items()} for k in self.passes},
               "start_touch": {key: var.get() for key, var in self.touch_vars.items()},
               "cleaner": self.cleaner.get(),
               "arc": {"use_table": self.arc_use_table.get(),
                       "passes": {k: {key: var.get() for key, var in self.arc_vars[k].items()} for k in self.passes}}}
        return scp.validate_params(raw, self.position)

    def copy_arc_from_recipe(self):
        """Fill every pass row with the Welding tab's current hot start / crater values (then edit per pass)."""
        try:
            recipe = self.host._digital_weld_settings()
        except ValueError as error:
            self.host.error(f"{self.tag}: {error}")
            return
        for k in self.passes:
            for key, var in self.arc_vars[k].items():
                value = recipe[key]
                var.set(bool(value) if scp.ARC_LIMITS[key] is None else f"{float(value):g}")
        self.status.set("hot start / crater copied from the Welding tab (switch 'Use this table' on to apply)")

    def load_saved(self):
        try:
            self.set_params(self._load())
        except (OSError, ValueError) as error:
            self.host.error(f"{self.tag}: {error}")

    def load_defaults(self):
        self.set_params(scp.default_params(self.position))
        self.status.set("defaults (not saved) · " + self.status.get())

    def save(self):
        try:
            params = self.params()
            path = scp.save_params(params, self.params_file, position=self.position,
                                   passes=self.passes if getattr(self, "variant", None) == "hbeam" else None)
        except (OSError, ValueError) as error:
            self.host.error(f"{self.tag}: {error}")
            return
        self.status.set(f"saved {path} · {self._summary(params)}")
        self.host.log(f"{self.tag} saved · {self._summary(params)}")

    def build(self, **kwargs):
        try:
            params = self.params()
        except ValueError as error:
            self.host.error(f"{self.tag}: {error}")
            return False
        ok = self.host.build_scan_weld_cycle(params=params, **kwargs)
        if ok:
            first = kwargs.get("start_pass", 1)
            start = f"starts at P{first} · " if first != 1 else ""
            self.status.set(f"built {start}with: {scp.summary(params)} · check the Sequence table, then Execute")
        return ok
