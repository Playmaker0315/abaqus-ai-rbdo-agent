"""Mesh convergence study for the parametric L-bracket Abaqus model.

Runs 5 mesh sizes within the Abaqus Learning Edition 1,000-node limit
and writes a summary table to data/mesh_convergence.csv.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ABAQUS_SCRIPTS_DIR, DATA_DIR, RUNS_DIR, get_abaqus_executable


def run_single_case(abaqus_exe: str, params: dict, case_dir: Path) -> dict:
    case_dir.mkdir(parents=True, exist_ok=True)
    params_file = case_dir / "params.json"
    result_file = case_dir / "result.json"
    params_file.write_text(json.dumps(params, indent=2), encoding="utf-8")

    cmd = [
        abaqus_exe,
        "cae",
        f"noGUI={ABAQUS_SCRIPTS_DIR / 'run_sample.py'}",
        "--",
        "--params",
        str(params_file),
        "--out",
        str(result_file),
        "--workdir",
        str(case_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if not result_file.exists():
        raise RuntimeError(
            f"Abaqus did not produce {result_file} (rc={proc.returncode}).\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(result_file.read_text(encoding="utf-8"))


def main() -> None:
    abaqus_exe = get_abaqus_executable()
    print(f"Using Abaqus executable: {abaqus_exe}")

    mesh_sizes = [11.0, 8.5, 6.8, 5.8, 5.1]
    rows = []

    for idx, ms in enumerate(mesh_sizes):
        case_name = f"conv_{idx:02d}_ms_{str(ms).replace('.', 'p')}"
        case_dir = RUNS_DIR / "convergence" / case_name
        params = {
            "job_name": case_name,
            "mesh_size": ms,
            "auto_adjust_mesh": False,
        }
        print(f"[{idx + 1}/{len(mesh_sizes)}] Running mesh_size = {ms:.1f} mm ...", flush=True)
        res = run_single_case(abaqus_exe, params, case_dir)
        if res.get("status") != "OK":
            print(f"  ERROR: {res.get('error')}")
            continue
        m = res["metrics"]
        rows.append(
            {
                "mesh_size_mm": ms,
                "node_count": m["node_count"],
                "elem_count": m["elem_count"],
                "max_mises_MPa": m["max_mises_MPa"],
                "max_disp_mm": m["max_disp_mm"],
                "freq1_Hz": m["freq1_Hz"],
                "mass_kg": m["mass_kg"],
                "elapsed_sec": res["elapsed_sec"],
            }
        )

    if not rows:
        print("No valid convergence results.")
        return

    ref = rows[-1]
    for r in rows:
        r["mises_err_pct"] = round(
            abs(r["max_mises_MPa"] - ref["max_mises_MPa"]) / ref["max_mises_MPa"] * 100.0, 2
        )
        r["disp_err_pct"] = round(
            abs(r["max_disp_mm"] - ref["max_disp_mm"]) / ref["max_disp_mm"] * 100.0, 2
        )
        r["freq1_err_pct"] = round(
            abs(r["freq1_Hz"] - ref["freq1_Hz"]) / ref["freq1_Hz"] * 100.0, 2
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_DIR / "mesh_convergence.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== Mesh Convergence Summary (vs finest mesh) ===")
    header = (
        f"{'Mesh(mm)':>8} {'Nodes':>6} {'Elems':>6} "
        f"{'Mises(MPa)':>11} {'Err%':>6} "
        f"{'Disp(mm)':>9} {'Err%':>6} "
        f"{'Freq1(Hz)':>10} {'Err%':>6} {'Mass(kg)':>9} {'Time(s)':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['mesh_size_mm']:8.1f} {r['node_count']:6d} {r['elem_count']:6d} "
            f"{r['max_mises_MPa']:11.2f} {r['mises_err_pct']:6.2f} "
            f"{r['max_disp_mm']:9.4f} {r['disp_err_pct']:6.2f} "
            f"{r['freq1_Hz']:10.2f} {r['freq1_err_pct']:6.2f} "
            f"{r['mass_kg']:9.5f} {r['elapsed_sec']:7.2f}"
        )
    print(f"\nSaved convergence table to: {csv_path}")


if __name__ == "__main__":
    main()
