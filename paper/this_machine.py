"""The computer on which the scripts of this folder measure times.

``description`` names the processor and the compilers. The scripts store it beside their times, and
``generate_tables.py`` writes it into the manuscript.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def program(name: str) -> str | None:
    """Path of a program, also if the folder of Rust's programs is not among the known ones."""
    folders = [*os.environ.get("PATH", "").split(os.pathsep), str(Path.home() / ".cargo" / "bin")]
    return shutil.which(name, path=os.pathsep.join(folders))


def first_line(*command: str) -> str:
    """First line that a program prints, or nothing if it is missing."""
    try:
        run = subprocess.run(
            (program(command[0]) or command[0], *command[1:]),
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return run.stdout.splitlines()[0] if run.stdout else ""


def processor() -> str:
    """Model of the processor under Linux, macOS, and Windows."""
    info = Path("/proc/cpuinfo")
    name = ""
    if info.exists():
        lines = info.read_text(encoding="utf-8").splitlines()
        names = [line.partition(":")[2] for line in lines if line.startswith("model name")]
        name = names[0] if names else ""
    elif platform.system() == "Darwin":
        name = first_line("sysctl", "-n", "machdep.cpu.brand_string")
    elif platform.system() == "Windows":
        import winreg  # type: ignore[import-not-found,unused-ignore]

        path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:  # type: ignore[attr-defined,unused-ignore]
            name = str(winreg.QueryValueEx(key, "ProcessorNameString")[0])  # type: ignore[attr-defined,unused-ignore]
    return " ".join(name.split()) or platform.processor()


def physical_cores() -> int | None:
    """Number of cores, which is smaller than that of threads if each core runs two of them."""
    info = Path("/proc/cpuinfo")
    if info.exists():
        text = info.read_text(encoding="utf-8")
        blocks = [
            dict(re.findall(r"^(physical id|core id)\s*:\s*(\d+)$", b, re.M))
            for b in text.split("\n\n")
        ]
        found = {tuple(sorted(b.items())) for b in blocks if len(b) == 2}
        return len(found) or None
    if platform.system() == "Darwin":
        answer = first_line("sysctl", "-n", "hw.physicalcpu")
    else:
        total = "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"
        answer = first_line("powershell", "-NoProfile", "-Command", total)
    return int(answer) if answer.strip().isdigit() else None


def threads(logical: int, physical: int | None) -> str:
    """What the solver uses for long lists, ``2 cores`` or ``32 threads``."""
    return f"{logical} cores" if physical in (None, logical) else f"{logical} threads"


def plain_name(name: str) -> str:
    """The model without the signs for trademarks, for the manuscript."""
    return re.sub(r"\((R|TM)\)", "", name, flags=re.IGNORECASE).strip()


def description() -> dict[str, Any]:
    """The processor, its vector unit, threads, and cores, and the versions of the compilers."""
    from dromic.rust import cpu_isa

    return {
        "processor": processor(),
        "vector_unit": cpu_isa(),
        "threads": os.cpu_count(),
        "physical_cores": physical_cores(),
        "rust": first_line("rustc", "--version"),
        "c++": first_line("c++", "--version"),
    }


def unsteadiness(repeats: int = 400) -> float:
    """Slowest tenth of many equal short computations, divided by the fastest one.

    The result is close to 1 on an idle computer. Other programs, a processor that saves energy, or
    a shared virtual machine make it larger.
    """
    spent = []
    for _ in range(repeats):
        start = time.perf_counter()
        x = 0.0
        for i in range(20_000):
            x += i * 0.5
        spent.append(time.perf_counter() - start)
    spent.sort()
    return spent[int(0.9 * repeats)] / spent[0]
