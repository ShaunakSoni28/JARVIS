"""System module — the house-management wing.

Machine vitals, clock, and application launching, all via stdlib and
macOS built-ins (no psutil required).
"""

import os
import re
import shutil
import subprocess
from datetime import datetime

from .base import Module, ModuleStatus


def _run(cmd: list[str], timeout: float = 3) -> str:
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return out.stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


class SystemModule(Module):
    name = "system"
    description = "machine vitals, clock, app launcher"

    def vitals(self) -> dict:
        stats: dict[str, str] = {}

        try:
            load1, _, _ = os.getloadavg()
            cores = os.cpu_count() or 1
            stats["cpu"] = f"load {load1:.2f} across {cores} cores"
        except OSError:
            stats["cpu"] = "unavailable"

        disk = shutil.disk_usage("/")
        stats["disk"] = (
            f"{disk.free / 1e9:.0f} GB free of {disk.total / 1e9:.0f} GB "
            f"({disk.used / disk.total:.0%} used)"
        )

        mem_line = _run(["sysctl", "-n", "hw.memsize"]).strip()
        if mem_line.isdigit():
            stats["memory"] = f"{int(mem_line) / 1e9:.0f} GB installed"
        else:
            stats["memory"] = "unavailable"

        batt = _run(["pmset", "-g", "batt"])
        match = re.search(r"(\d+)%;\s*(\w[\w ]*)", batt)
        if match:
            stats["battery"] = f"{match.group(1)}% ({match.group(2).strip()})"
        else:
            stats["battery"] = "no battery detected"

        return stats

    def vitals_report(self) -> str:
        stats = self.vitals()
        lines = ["House diagnostics, sir:"]
        for key in ("cpu", "memory", "disk", "battery"):
            lines.append(f"  • {key:<8} {stats[key]}")
        return "\n".join(lines)

    def time_report(self) -> str:
        now = datetime.now()
        return now.strftime(
            f"It is %-I:%M %p on %A, %B %-d, %Y, sir."
        )

    def open_app(self, app_name: str) -> str:
        app = app_name.strip().title()
        result = subprocess.run(
            ["open", "-a", app], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            return f"Opening {app} for you, sir."
        return f"I could not locate an application called {app!r}, sir."

    def status(self) -> ModuleStatus:
        return ModuleStatus(self.name, True, "vitals, clock, launcher ready")
