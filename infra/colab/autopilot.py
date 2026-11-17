"""Autonomous RASC pilot pipeline: wait for a Kaggle kernel version, download, verify, report.

Run as a service:
  PYTHONUTF8=1 python -u infra/colab/autopilot.py VERSION [OUTNAME]
e.g. `python autopilot.py 6` watches .../validation-pilot/6 and downloads to
results/rasc_v2/kaggle_v6/. Ready regex: AUTOPILOT STARTED. Logs every state
change; on COMPLETE downloads kernel output, verifies selection.json +
6 completed 15-epoch summaries (+ paired when a candidate was selected), writes
results/rasc_v2/AUTOPILOT_REPORT.md, prints AUTOPILOT DONE and exits 0.
On ERROR/timeout prints AUTOPILOT FAILED with diagnosis and exits nonzero.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
VERSION = sys.argv[1] if len(sys.argv) > 1 else "5"
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else f"kaggle_v{VERSION}"
REF = f"nguyenhuuthoi/dl-btl-rasc-v2-validation-pilot/{VERSION}"
OUT_DIR = PROJECT / "results" / "rasc_v2" / OUTNAME
REPORT = PROJECT / "results" / "rasc_v2" / "AUTOPILOT_REPORT.md"
STATUS = PROJECT / "results" / "rasc_v2" / "submission_status.json"
DEADLINE = time.time() + 13 * 3600  # queue + 12h wall cap + slack


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8")


def status_of(ref: str) -> str:
    proc = kaggle("kernels", "status", ref)
    text = (proc.stdout + proc.stderr).strip()
    match = re.search(r"KernelWorkerStatus\.(\w+)", text)
    return match.group(1) if match else text


def log_tail(minutes: float = 30.0) -> str:
    proc = kaggle("kernels", "logs", "nguyenhuuthoi/dl-btl-rasc-v2-validation-pilot")
    raw = (proc.stdout or "").strip()
    start = raw.find("[")
    if start < 0:
        return "(no log entries)"
    try:
        entries = json.loads(raw[start:])
    except json.JSONDecodeError:
        return "(log JSON unparseable)"
    keep = [e for e in entries if e.get("time", 0) >= minutes or True][-40:]
    return "\n".join(f"{e.get('time', 0):8.1f} {e.get('data', '').rstrip()}" for e in keep)


def base_dir() -> Path:
    """Kernel output tree mirrors /kaggle/working: results live under rasc_v2/."""
    nested = OUT_DIR / "rasc_v2"
    return nested if nested.is_dir() else OUT_DIR


def verify() -> list[str]:
    problems: list[str] = []
    if not OUT_DIR.is_dir():
        return ["output directory missing"]
    base = base_dir()
    completion = base / "completion.json"
    if not completion.is_file():
        problems.append("completion.json missing")
    selection = base / "selection.json"
    paired = base / "paired_validation.json"
    if not selection.is_file():
        problems.append("selection.json missing")
    else:
        sel = json.loads(selection.read_text(encoding="utf-8"))
        if sel.get("selected") and not paired.is_file():
            problems.append("paired_validation.json missing despite selected candidate")
    summaries = list((base / "runs").glob("*/summary.json"))
    if len(summaries) != 6:
        problems.append(f"expected 6 pilot summaries, found {len(summaries)}")
    for path in summaries:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            problems.append(f"{path.name}: unreadable summary")
            continue
        if not data.get("completed") or data.get("epochs_completed") != 15:
            problems.append(f"{path.parent.name}: not completed 15 epochs")
    return problems


def write_report(problems: list[str]) -> None:
    lines = ["# RASC v2 pilot v5 — autonomous download report", ""]
    lines.append(f"Generated {time.strftime('%Y-%m-%d %H:%M:%S')} local.")
    lines.append("")
    if problems:
        lines.append("## Verification problems")
        lines.extend(f"- {p}" for p in problems)
    else:
        lines.append("All 6 pilot runs completed 15 epochs; selection.json and "
                     "paired_validation.json present.")
        sel = json.loads((base_dir() / "selection.json").read_text(encoding="utf-8"))
        lines.append("")
        lines.append("## Selection (validation only)")
        lines.append(f"- supported: {sel.get('supported')}")
        selected = sel.get("selected")
        lines.append(f"- selected: {selected.get('name') if selected else None}")
        lines.append(f"- reason: {sel.get('reason')}")
        for obs in sel.get("observations", []):
            lines.append(
                f"- {obs.get('name')}: clean={obs.get('clean')} "
                f"heavy={obs.get('heavy')} g={obs.get('global_weight')} "
                f"p={obs.get('patch_weight')}"
            )
        paired = base_dir() / "paired_validation.json"
        if paired.is_file():
            lines.append("")
            lines.append("Paired bootstrap analysis present: see "
                         "results/rasc_v2/kaggle_v5/paired_validation.json "
                         "(flips, harm, group CIs — read before quoting).")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"report written -> {REPORT}")


def update_status(text: str) -> None:
    try:
        data = json.loads(STATUS.read_text(encoding="utf-8"))
        data[f"kaggle_version{VERSION}"]["status"] = text
        STATUS.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        log(f"status update skipped: {exc}")


def quota_remaining_hours() -> float | None:
    proc = kaggle("quota", "--format", "json")
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    for row in rows:
        if row.get("resource") == "GPU":
            return float(str(row.get("remaining", "")).rstrip("h"))
    return None


def main() -> int:
    log("AUTOPILOT STARTED")
    previous = ""
    polls = 0
    while time.time() < DEADLINE:
        current = status_of(REF)
        if current != previous:
            log(f"status: {current}")
            update_status(f"{current} (autopilot watching)")
            previous = current
        polls += 1
        if polls % 15 == 0:  # every ~30 minutes
            remaining = quota_remaining_hours()
            if remaining is not None:
                log(f"quota GPU remaining: {remaining:.2f}h")
                if remaining < 4.0:
                    log("QUOTA_LOW WARNING: concurrent runs threaten completion")
        low = current.lower()
        if low in {"complete", "completed"}:
            log("fetching kernel output")
            proc = kaggle("kernels", "output", REF, "-p", str(OUT_DIR), "-q",
                          "--file-pattern", "^(?!.*isic256_local).*")
            log((proc.stdout + proc.stderr).strip()[:500])
            problems = verify()
            write_report(problems)
            if problems:
                update_status("COMPLETE but verification problems: " + "; ".join(problems))
                log("AUTOPILOT FAILED: verification problems")
                return 1
            update_status("COMPLETE, outputs verified and downloaded")
            log("AUTOPILOT DONE")
            return 0
        if low in {"error", "cancelled", "canceled", "failed"}:
            log("terminal failure; last logs:\n" + log_tail())
            update_status(f"terminal {current}; see log tail in autopilot output")
            log("AUTOPILOT FAILED")
            return 1
        time.sleep(120)
    log("watch deadline exceeded; last logs:\n" + log_tail())
    update_status("autopilot 7.5h deadline exceeded while still " + previous)
    log("AUTOPILOT FAILED: timeout")
    return 2


if __name__ == "__main__":
    sys.exit(main())
