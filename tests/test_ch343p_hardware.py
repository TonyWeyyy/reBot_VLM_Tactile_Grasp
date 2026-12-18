"""Unit tests for v2.0 WCH CH343P / V13.1 tactile hardware adaptation & diagnostics."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

import rebot_vlm_tactile_grasp as pkg
from rebot_vlm_tactile_grasp.cli import main as cli_main
from rebot_vlm_tactile_grasp.config import VLMGraspConfig
from rebot_vlm_tactile_grasp.tactile_hardware import (
    inspect_tactile_port,
    resolve_tactile_ports,
    summarize_tactile_hardware,
)
from rebot_vlm_tactile_grasp.web.robot_hub import RobotHub, _render_tactile_canvas


def _fake_port(
    device: str,
    *,
    vid: int,
    pid: int,
    serial: str | None = None,
    desc: str = "USB Single Serial",
    is_sen0705: bool | None = None,
    fw: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        device=device,
        description=desc,
        hwid=f"USB VID:PID={vid:04x}:{pid:04x}",
        vid=vid,
        pid=pid,
        serial_number=serial,
        location="1-7.4",
        by_id=None,
        by_path=None,
        is_sen0705=is_sen0705,
        firmware_version=fw,
    )


def test_version_and_hardware_yaml_v2():
    assert pkg.__version__ == "2.0.1"

    hw_path = Path(__file__).resolve().parents[1] / "configs" / "robot_hardware.yaml"
    raw = yaml.safe_load(hw_path.read_text(encoding="utf-8"))
    tac = raw["tactile"]
    assert tac["left_port"] == "/dev/tactile_left"
    assert tac["right_port"] == "/dev/tactile_right"
    assert tac["auto_discover_ports"] is True
    assert abs(float(tac["left_gain"]) - 0.8561) < 1e-4
    assert abs(float(tac["right_gain"]) - 1.1681) < 1e-4
    profiles = tac["preset_profiles"]
    assert profiles["ultra_fragile"]["target_force"] == 320.0
    assert profiles["fragile"]["target_force"] == 510.0
    assert profiles["soft"]["target_force"] == 1550.0
    assert profiles["standard"]["target_force"] == 4710.0
    assert profiles["heavy"]["target_force"] == 6920.0
    assert profiles["firm"]["target_force"] == 10160.0
    assert abs(float(raw["grasp_pipeline"]["upright_side_grasp"]["sensor_pad_offset_m"]) - 0.0171) < 1e-6

    vlm_cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    assert vlm_cfg.policy.hard_max_target_force >= 12000.0
    assert vlm_cfg.policy.hard_max_peak_taxel >= 1800.0


def test_ch343p_auto_discovery_skips_usb_cameras_and_prioritizes_ch343p():
    fake_ports = [
        _fake_port("/dev/ttyACM0", vid=0x2BDF, pid=0x0296, serial="CAM0", desc="1080P USB Camera - cdc Control"),
        _fake_port("/dev/ttyACM1", vid=0x2BDF, pid=0x0289, serial="CAM1", desc="1080P USB Camera - ACM"),
        _fake_port("/dev/ttyUSB0", vid=0x10C4, pid=0xEA60, serial="0001", desc="CP2102 USB to UART"),
        _fake_port("/dev/ttyACM3", vid=0x1A86, pid=0x55D3, serial="5CE5028172", is_sen0705=True, fw=4096),
        _fake_port("/dev/ttyACM2", vid=0x1A86, pid=0x55D3, serial="5CE5027223", is_sen0705=True, fw=4096),
    ]
    left, right, info = resolve_tactile_ports(
        {
            "left_port": "/dev/nonexistent_tactile_left_for_test",
            "right_port": "/dev/nonexistent_tactile_right_for_test",
            "mock": False,
        },
        auto_discover=True,
        known_ports=fake_ports,
    )
    assert left == "/dev/ttyACM2"
    assert right == "/dev/ttyACM3"
    assert info["auto_discovered"] is True
    assert info["adapter_summary"] == "CH343P (1a86:55d3)"
    assert info["left"]["serial_number"] == "5CE5027223"
    assert info["right"]["serial_number"] == "5CE5028172"
    assert "rebot-tactile udev-rules --left-port /dev/ttyACM2 --right-port /dev/ttyACM3" in info["udev_hint"]


def test_inspect_tactile_port_resolves_symlink(tmp_path: Path):
    target_dev = tmp_path / "ttyACM2"
    target_dev.write_text("", encoding="utf-8")
    symlink_path = tmp_path / "tactile_left"
    symlink_path.symlink_to(target_dev)

    fake_ports = [
        _fake_port(str(target_dev.resolve()), vid=0x1A86, pid=0x55D3, serial="5CE5027223", is_sen0705=True, fw=4096),
    ]
    meta = inspect_tactile_port(str(symlink_path), known_ports=fake_ports)
    assert meta["exists"] is True
    assert meta["resolved_device"] == str(target_dev.resolve())
    assert meta["adapter"] == "CH343P"
    assert meta["vid_pid"] == "1a86:55d3"
    assert meta["serial_number"] == "5CE5027223"


def test_summarize_tactile_hardware_filters_detected_adapters():
    fake_ports = [
        _fake_port("/dev/ttyACM0", vid=0x2BDF, pid=0x0296, desc="1080P USB Camera"),
        _fake_port("/dev/ttyACM2", vid=0x1A86, pid=0x55D3, serial="5CE5027223"),
    ]
    summary = summarize_tactile_hardware({"mock": False, "auto_discover_ports": False}, known_ports=fake_ports)
    assert len(summary["detected_usb_adapters"]) == 1
    assert summary["detected_usb_adapters"][0]["adapter"] == "CH343P"


def test_web_console_exposes_version_and_tactile_hardware_telemetry(tmp_path: Path):
    cfg = VLMGraspConfig.from_yaml(backend_override="mock")
    cfg.memory.path = str(tmp_path / "mem.json")
    hub = RobotHub(cfg, mock_hardware=True)
    hub.start()
    try:
        state = hub.get_public_state()
        assert state["version"] == "2.0.1"
        hw = state["tactile"]["hardware"]
        assert hw["adapter_summary"] == "CH343P (Mock)"
        assert hw["left"]["adapter"] == "CH343P"
        assert hw["right"]["adapter"] == "CH343P"
    finally:
        hub.shutdown()

    canvas = _render_tactile_canvas(
        np.zeros((4, 8), dtype=np.float32),
        np.zeros((4, 8), dtype=np.float32),
        left_force=0.0,
        right_force=0.0,
        total_force=0.0,
        peak_taxel=0.0,
        balance=0.0,
        preset="fragile",
        slip_flag=False,
        holding=False,
        adapter_label="CH343P",
    )
    assert canvas.shape == (360, 640, 3)


def test_cli_check_reports_v2_and_tactile_hardware(capsys):
    rc = cli_main(["check", "--backend", "mock"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "v2.0.1" in out
    assert "Tactile hardware" in out
