"""CH343P / CP2102 USB-TTL tactile hardware inspection & auto-discovery helpers (v2.0).

Wraps `rebot_tactile.ports` (v2.0.0+) so `RobotSession`, `RobotHub` (Web Console), and
`rebot-vlm-grasp check` automatically recognize WCH CH343P (`1a86:55d3`, `/dev/ttyACM*`)
and legacy CP2102 (`10c4:ea60`, `/dev/ttyUSB*`) tactile fingers without touching unrelated
USB camera CDC endpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import rebot_tactile
    from rebot_tactile.ports import (
        KNOWN_USB_TTL_ADAPTERS,
        SerialPortInfo,
        discover_tactile_ports,
        identify_adapter,
    )

    REBOT_TACTILE_VERSION: str = getattr(rebot_tactile, "__version__", "unknown")
except Exception:  # pragma: no cover - defensive fallback
    KNOWN_USB_TTL_ADAPTERS = {
        (0x1A86, 0x55D3): "CH343P",
        (0x1A86, 0x55D4): "CH9102",
        (0x1A86, 0x7523): "CH340/CH341",
        (0x10C4, 0xEA60): "CP2102",
        (0x0403, 0x6001): "FT232",
        (0x0403, 0x6015): "FT231X",
    }
    SerialPortInfo = Any  # type: ignore[misc,assignment]
    REBOT_TACTILE_VERSION = "unavailable"

    def identify_adapter(vid: Optional[int], pid: Optional[int]) -> Optional[str]:
        if vid is None or pid is None:
            return None
        return KNOWN_USB_TTL_ADAPTERS.get((vid, pid))

    def discover_tactile_ports(
        *,
        probe_sen0705: bool = False,
        baudrate: int = 115200,
        addr: int = 1,
        timeout: float = 0.15,
        usb_only: bool = True,
    ) -> List[Any]:
        return []


def _real_device_path(port_path: Optional[str]) -> Optional[str]:
    if not port_path:
        return None
    p = Path(str(port_path))
    try:
        if p.exists():
            return str(p.resolve())
    except OSError:
        pass
    return str(port_path)


def _format_vid_pid(vid: Optional[int], pid: Optional[int]) -> Optional[str]:
    if vid is None or pid is None:
        return None
    return f"{vid:04x}:{pid:04x}"


def _port_info_to_dict(info: Any) -> Dict[str, Any]:
    adapter = identify_adapter(getattr(info, "vid", None), getattr(info, "pid", None))
    return {
        "device": str(getattr(info, "device", "")),
        "description": str(getattr(info, "description", "")),
        "adapter": adapter,
        "vid_pid": _format_vid_pid(getattr(info, "vid", None), getattr(info, "pid", None)),
        "serial_number": getattr(info, "serial_number", None),
        "location": getattr(info, "location", None),
        "by_id": getattr(info, "by_id", None),
        "by_path": getattr(info, "by_path", None),
        "is_sen0705": getattr(info, "is_sen0705", None),
        "firmware_version": getattr(info, "firmware_version", None),
    }


def _scan_usb_ports(*, probe: bool = False, baudrate: int = 115200, addr: int = 1) -> List[Any]:
    try:
        return list(
            discover_tactile_ports(
                probe_sen0705=probe,
                baudrate=baudrate,
                addr=addr,
                usb_only=True,
            )
        )
    except Exception:
        return []


def inspect_tactile_port(
    port_path: Optional[str],
    *,
    known_ports: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Inspect a configured tactile serial port (including `/dev/tactile_*` udev symlinks)."""
    if not port_path:
        return {
            "configured_port": None,
            "resolved_device": None,
            "exists": False,
            "adapter": None,
            "vid_pid": None,
            "serial_number": None,
            "is_sen0705": None,
            "firmware_version": None,
        }

    p = Path(str(port_path))
    exists = p.exists()
    resolved = _real_device_path(port_path)
    ports = list(known_ports) if known_ports is not None else _scan_usb_ports(probe=False)

    matched = None
    for info in ports:
        dev = str(getattr(info, "device", ""))
        if dev == resolved or dev == str(port_path):
            matched = info
            break

    adapter = identify_adapter(getattr(matched, "vid", None), getattr(matched, "pid", None)) if matched else None
    return {
        "configured_port": str(port_path),
        "resolved_device": resolved if exists else None,
        "exists": exists,
        "adapter": adapter,
        "vid_pid": _format_vid_pid(getattr(matched, "vid", None), getattr(matched, "pid", None)) if matched else None,
        "serial_number": getattr(matched, "serial_number", None) if matched else None,
        "is_sen0705": getattr(matched, "is_sen0705", None) if matched else None,
        "firmware_version": getattr(matched, "firmware_version", None) if matched else None,
    }


def _rank_candidate_ports(ports: Iterable[Any]) -> List[Any]:
    """Return recognized USB-TTL adapters ordered deterministically (CH343P prioritized)."""
    recognized = []
    for info in ports:
        adapter = identify_adapter(getattr(info, "vid", None), getattr(info, "pid", None))
        if adapter is None:
            continue
        is_sen = getattr(info, "is_sen0705", None)
        if is_sen is False:
            continue
        recognized.append(info)

    def _sort_key(info: Any) -> Tuple[int, int, str, str]:
        adapter = identify_adapter(getattr(info, "vid", None), getattr(info, "pid", None))
        sen_rank = 0 if getattr(info, "is_sen0705", None) is True else 1
        chip_rank = 0 if adapter == "CH343P" else 1
        serial = str(getattr(info, "serial_number", None) or "")
        dev = str(getattr(info, "device", ""))
        return (sen_rank, chip_rank, serial, dev)

    recognized.sort(key=_sort_key)
    return recognized


def _build_adapter_summary(left_info: Dict[str, Any], right_info: Dict[str, Any], *, mock: bool = False) -> str:
    if mock:
        return "CH343P (Mock)"
    chips: List[str] = []
    for item in (left_info, right_info):
        chip = item.get("adapter")
        vp = item.get("vid_pid")
        if chip:
            tag = f"{chip} ({vp})" if vp else str(chip)
            if tag not in chips:
                chips.append(tag)
    if chips:
        return " + ".join(chips)
    if left_info.get("exists") or right_info.get("exists"):
        return "USB-TTL Serial"
    return "Not detected"


def resolve_tactile_ports(
    tactile_cfg: Optional[Dict[str, Any]],
    *,
    auto_discover: bool = True,
    probe: bool = False,
    known_ports: Optional[Sequence[Any]] = None,
) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
    """Resolve left/right tactile ports with CH343P/CP2102 auto-discovery fallback.

    Preserves explicit `/dev/tactile_left` & `/dev/tactile_right` udev symlinks whenever
    present. If a configured symlink is missing and `auto_discover=True`, falls back to
    recognized USB-TTL serial adapters (prioritizing WCH CH343P `1a86:55d3` `/dev/ttyACM*`)
    while ignoring unrelated USB camera CDC endpoints.
    """
    cfg = dict(tactile_cfg or {})
    is_mock = bool(cfg.get("mock", False))
    left_port: Optional[str] = cfg.get("left_port", "/dev/tactile_left")
    right_port: Optional[str] = cfg.get("right_port", "/dev/tactile_right")

    if is_mock:
        hw_info = {
            "mock": True,
            "rebot_tactile_version": REBOT_TACTILE_VERSION,
            "adapter_summary": "CH343P (Mock)",
            "auto_discovered": False,
            "udev_hint": None,
            "left": {"configured_port": "mock://left", "resolved_device": "mock://left", "exists": True, "adapter": "CH343P", "vid_pid": "1a86:55d3", "serial_number": "MOCK-L"},
            "right": {"configured_port": "mock://right", "resolved_device": "mock://right", "exists": True, "adapter": "CH343P", "vid_pid": "1a86:55d3", "serial_number": "MOCK-R"},
        }
        return left_port, right_port, hw_info

    baud = int(cfg.get("baudrate", 115200))
    addr = int(cfg.get("left_addr", 1))
    ports = list(known_ports) if known_ports is not None else _scan_usb_ports(probe=probe, baudrate=baud, addr=addr)

    left_info = inspect_tactile_port(left_port, known_ports=ports)
    right_info = inspect_tactile_port(right_port, known_ports=ports)

    used_devices = {
        d for d in (left_info.get("resolved_device"), right_info.get("resolved_device")) if d
    }
    auto_used = False

    if auto_discover:
        candidates = [p for p in _rank_candidate_ports(ports) if str(getattr(p, "device", "")) not in used_devices]
        cand_iter = iter(candidates)
        if left_port is not None and not left_info["exists"]:
            cand = next(cand_iter, None)
            if cand is not None:
                left_port = str(cand.device)
                used_devices.add(left_port)
                left_info = inspect_tactile_port(left_port, known_ports=ports)
                left_info["exists"] = True
                left_info["resolved_device"] = left_port
                auto_used = True
        if right_port is not None and not right_info["exists"]:
            cand = next(cand_iter, None)
            if cand is not None:
                right_port = str(cand.device)
                used_devices.add(right_port)
                right_info = inspect_tactile_port(right_port, known_ports=ports)
                right_info["exists"] = True
                right_info["resolved_device"] = right_port
                auto_used = True

    udev_hint = None
    if auto_used and left_port and right_port:
        udev_hint = (
            f"rebot-tactile udev-rules --left-port {left_port} --right-port {right_port} "
            "| sudo tee /etc/udev/rules.d/99-rebot-tactile.rules && "
            "sudo udevadm control --reload-rules && sudo udevadm trigger && sudo udevadm settle"
        )

    hw_info = {
        "mock": False,
        "rebot_tactile_version": REBOT_TACTILE_VERSION,
        "adapter_summary": _build_adapter_summary(left_info, right_info, mock=False),
        "auto_discovered": auto_used,
        "udev_hint": udev_hint,
        "left": left_info,
        "right": right_info,
    }
    return left_port, right_port, hw_info


def summarize_tactile_hardware(
    tactile_cfg: Optional[Dict[str, Any]] = None,
    *,
    probe: bool = False,
    known_ports: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Return full diagnostic summary of connected USB-TTL adapters & configured tactile ports."""
    cfg = dict(tactile_cfg or {})
    baud = int(cfg.get("baudrate", 115200))
    addr = int(cfg.get("left_addr", 1))
    ports = list(known_ports) if known_ports is not None else _scan_usb_ports(probe=probe, baudrate=baud, addr=addr)

    left_port, right_port, resolved_info = resolve_tactile_ports(
        cfg,
        auto_discover=bool(cfg.get("auto_discover_ports", True)),
        probe=probe,
        known_ports=ports,
    )
    usb_adapters = [
        _port_info_to_dict(p)
        for p in ports
        if identify_adapter(getattr(p, "vid", None), getattr(p, "pid", None)) is not None
    ]
    resolved_info["resolved_left_port"] = left_port
    resolved_info["resolved_right_port"] = right_port
    resolved_info["detected_usb_adapters"] = usb_adapters
    return resolved_info
