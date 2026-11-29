"""Place the 3G weld assembly in the MoveIt model from its scan and two contacts."""

import xml.etree.ElementTree as ET

import numpy as np
import PyKDL

from construct_robot.application import hbeam_scan_weld as weld
from construct_robot.application.hbeam_sensing import HBeamFiles, read_report
from construct_robot.core.hbeam_placement import MODEL_FRAME, fixed_transform
from construct_robot.core.scan_reference import SeamFrame


def web_collision_model(description, session):
    files = HBeamFiles(session, "web")
    if not weld.reference_path(files).is_file():
        return None
    paths = weld.calibration_files(files, 1)
    if not paths.fit.is_file():
        return None
    _, fit = weld.load_fit(files, 1)
    scan = weld._scan(files, paths.reference)
    archived = scan.path.parent / "robot/robot_description.urdf"
    if description != archived.read_text():
        raise ValueError("3G 기준 스캔이 현재 로봇·형강 모델과 다릅니다.")

    spec = read_report(weld.checked_path(scan.request["joint_spec"]))
    nominal = read_report(weld.checked_path(spec["scene"]["model"]))
    if spec["id"] != "web":
        raise ValueError("3G 모델 정합에 필요한 형상과 좌표계가 일치하지 않습니다.")
    joint = nominal["joints"]["web"]
    root = np.asarray(joint["root_line_m"])
    design = SeamFrame.from_estimate(root[1] - root[0], joint["normal_model"])
    fitted = SeamFrame.from_estimate(scan.measured["centerline"]["station_axis"], scan.measured["centerline"]["n"])
    rotation = np.column_stack((fitted.u, fitted.w, fitted.n)) @ np.column_stack((design.u, design.w, design.n)).T
    names = tuple(sorted(set(spec["scene"]["joint_pieces"])))
    if set(names) != set(joint["piece_ids"]):
        raise ValueError("3G 기준 스캔의 용접부 부품 목록이 설계와 다릅니다.")
    nominal_vertices = {piece["id"]: np.asarray(piece["vertices_m"]) for piece in nominal["pieces"]}
    fitted_vertices = {piece["id"]: np.asarray(piece["V"]) for piece in scan.measured["fitted_scene"]}
    translation = np.mean([fitted_vertices[name].mean(axis=0) - rotation @ nominal_vertices[name].mean(axis=0)
                           for name in names], axis=0)
    for name in names:
        predicted = nominal_vertices[name] @ rotation.T + translation
        distance = np.linalg.norm(predicted[:, None] - fitted_vertices[name][None, :], axis=-1)
        if not np.isfinite(distance).all() or max(distance.min(axis=0).max(), distance.min(axis=1).max()) > 1e-6:
            raise ValueError(f"3G 형상 {name}의 정합 변환을 검증할 수 없습니다.")
    base_from_model = np.eye(4)
    base_from_model[:3, :3] = rotation
    base_from_model[:3, 3] = translation

    robot = ET.fromstring(description)
    declared = fixed_transform(robot, "World", MODEL_FRAME)
    corrected = scan.world_from_base @ weld._matrix(fit["base_from_scan"]) @ base_from_model
    change = weld._matrix(np.linalg.solve(declared, corrected))
    rpy = PyKDL.Rotation(*change[:3, :3].ravel()).GetRPY()
    beam = robot.find(f"link[@name='{MODEL_FRAME}']")
    for kind in ("collision", "visual"):
        for name in names:
            element = beam.find(f"{kind}[@name='{name}']")
            origin = element.find("origin") if element is not None else None
            if (origin is None or origin.get("xyz") != "0 0 0" or origin.get("rpy") != "0 0 0"):
                raise ValueError(f"3G 형상 {name}의 원래 배치를 확인할 수 없습니다.")
            origin.set("xyz", " ".join(f"{value:.12g}" for value in change[:3, 3]))
            origin.set("rpy", " ".join(f"{value:.12g}" for value in rpy))

    wire = robot.find("link[@name='hongik_welding_wire_link']/collision")
    cylinder = wire.find("geometry/cylinder")
    length = float(paths.wire[2])
    cylinder.set("length", f"{length:.12g}")
    wire.find("origin").set("xyz", f"0 0 {length / 2:.12g}")
    return ET.tostring(robot, encoding="unicode"), paths.reference.parent.name, names
