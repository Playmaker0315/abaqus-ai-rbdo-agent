"""Tool registry wrapping RAG, PyTorch Surrogate, RBDO Optimizer, Sobol Sensitivity, and Abaqus FEA."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.rag import StandardsRAG
from config import ABAQUS_SCRIPTS_DIR, DATA_DIR, RUNS_DIR, get_abaqus_executable
from scripts.optimize_and_verify import optimize_bracket
from surrogate.model import FEATURE_NAMES, PARAM_BOUNDS, SurrogateEnsemble


class BracketToolbox:
    """Stateful toolbox exposing 5 engineering tools with OpenAI-compatible JSON schemas."""

    def __init__(self) -> None:
        self.rag = StandardsRAG(PROJECT_ROOT / "knowledge" / "engineering_standards.md")
        al_ckpt = PROJECT_ROOT / "models" / "surrogate_ensemble_al.pt"
        base_ckpt = PROJECT_ROOT / "models" / "surrogate_ensemble.pt"
        self.ckpt_path = al_ckpt if al_ckpt.exists() else base_ckpt
        self.ensemble = SurrogateEnsemble.load(self.ckpt_path)

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------
    def search_engineering_standards(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        hits = self.rag.search(query=query, top_k=int(top_k))
        return {"query": query, "num_hits": len(hits), "standards": hits}

    def predict_bracket_performance(
        self,
        W: float,
        t_flange: float,
        t_rib: float,
        L_rib: float,
        H_rib: float,
        R_hole: float,
    ) -> Dict[str, Any]:
        params = {
            "W": float(W),
            "t_flange": float(t_flange),
            "t_rib": float(t_rib),
            "L_rib": float(L_rib),
            "H_rib": float(H_rib),
            "R_hole": float(R_hole),
        }
        warnings = []
        for k, v in params.items():
            lo, hi = PARAM_BOUNDS[k]
            if v < lo or v > hi:
                warnings.append(f"{k}={v} is outside training bounds [{lo}, {hi}] (extrapolation risk)")

        pred = self.ensemble.predict(params)
        return {
            "model": self.ckpt_path.name,
            "params_mm": params,
            "warnings": warnings,
            "prediction": {
                "max_mises_MPa": {k: round(v, 3) for k, v in pred["max_mises_MPa"].items()},
                "max_disp_mm": {k: round(v, 4) for k, v in pred["max_disp_mm"].items()},
                "freq1_Hz": {k: round(v, 3) for k, v in pred["freq1_Hz"].items()},
                "mass_kg": round(pred["mass_analytical_kg"]["mean"], 5),
            },
        }

    def optimize_bracket_design(
        self,
        max_mises_MPa: float = 200.0,
        max_disp_mm: float = 2.0,
        min_freq1_Hz: float = 150.0,
        uq_sigma: float = 1.5,
    ) -> Dict[str, Any]:
        res = optimize_bracket(
            self.ensemble,
            max_mises_limit=float(max_mises_MPa),
            max_disp_limit=float(max_disp_mm),
            min_freq1_limit=float(min_freq1_Hz),
            uq_sigma=float(uq_sigma),
        )
        pred = res["surrogate_prediction"]
        return {
            "model": self.ckpt_path.name,
            "constraints": res["constraints"],
            "optimal_params_mm": res["optimal_params"],
            "surrogate_prediction": {
                "max_mises_MPa": {k: round(v, 3) for k, v in pred["max_mises_MPa"].items()},
                "max_disp_mm": {k: round(v, 4) for k, v in pred["max_disp_mm"].items()},
                "freq1_Hz": {k: round(v, 3) for k, v in pred["freq1_Hz"].items()},
                "mass_kg": round(pred["mass_analytical_kg"]["mean"], 5),
            },
            "optimizer_elapsed_sec": res["optimizer_elapsed_sec"],
            "slsqp_success": res["slsqp_success"],
        }

    def verify_design_in_abaqus(
        self,
        W: float,
        t_flange: float,
        t_rib: float,
        L_rib: float,
        H_rib: float,
        R_hole: float,
    ) -> Dict[str, Any]:
        params = {
            "W": float(W),
            "t_flange": float(t_flange),
            "t_rib": float(t_rib),
            "L_rib": float(L_rib),
            "H_rib": float(H_rib),
            "R_hole": float(R_hole),
        }
        pred = self.ensemble.predict(params)
        abaqus_exe = get_abaqus_executable()
        case_dir = RUNS_DIR / "agent_verify"
        case_dir.mkdir(parents=True, exist_ok=True)
        params_file = case_dir / "params.json"
        result_file = case_dir / "result.json"

        abq_params = {
            "job_name": "agent_verify",
            "mesh_size": 5.8,
            "auto_adjust_mesh": True,
            "max_nodes_limit": 960,
            **params,
        }
        params_file.write_text(json.dumps(abq_params, indent=2), encoding="utf-8")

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
            return {"status": "ERROR", "error": f"Abaqus verification failed (rc={proc.returncode})"}
        abq_res = json.loads(result_file.read_text(encoding="utf-8"))
        shutil.rmtree(case_dir, ignore_errors=True)

        if abq_res.get("status") != "OK":
            return {"status": "ERROR", "error": abq_res.get("error")}

        truth = abq_res["metrics"]
        rel_err = {
            "max_mises_MPa_pct": round(abs(pred["max_mises_MPa"]["mean"] - truth["max_mises_MPa"]) / truth["max_mises_MPa"] * 100.0, 2),
            "max_disp_mm_pct": round(abs(pred["max_disp_mm"]["mean"] - truth["max_disp_mm"]) / truth["max_disp_mm"] * 100.0, 2),
            "freq1_Hz_pct": round(abs(pred["freq1_Hz"]["mean"] - truth["freq1_Hz"]) / truth["freq1_Hz"] * 100.0, 2),
            "mass_kg_pct": round(abs(pred["mass_analytical_kg"]["mean"] - truth["mass_kg"]) / truth["mass_kg"] * 100.0, 2),
        }
        return {
            "status": "OK",
            "params_mm": params,
            "abaqus_truth": truth,
            "surrogate_vs_abaqus_rel_err": rel_err,
            "elapsed_sec": abq_res["elapsed_sec"],
        }

    def get_sensitivity_insights(self, target: str = "max_mises_MPa") -> Dict[str, Any]:
        sobol_path = DATA_DIR / "sobol_indices.json"
        if not sobol_path.exists():
            return {"error": "Sobol sensitivity file not found. Run scripts/sobol_sensitivity.py first."}
        data = json.loads(sobol_path.read_text(encoding="utf-8"))["indices"]
        if target not in data:
            return {"error": f"Unknown target '{target}'. Choose from {list(data.keys())}"}
        s1 = data[target]["S1"]
        st = data[target]["ST"]
        ranked = sorted(FEATURE_NAMES, key=lambda k: st[k], reverse=True)
        return {
            "target": target,
            "ranked_parameters": [
                {"param": p, "S1_main": s1[p], "ST_total": st[p]} for p in ranked
            ],
        }

    # ------------------------------------------------------------------
    # OpenAI Tool-Calling Schema & Dispatcher
    # ------------------------------------------------------------------
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        geom_props = {
            "W": {"type": "number", "description": "Bracket width in mm [60, 100]"},
            "t_flange": {"type": "number", "description": "Flange thickness in mm [2, 8]"},
            "t_rib": {"type": "number", "description": "Triangular stiffener rib thickness in mm [2, 8]"},
            "L_rib": {"type": "number", "description": "Rib horizontal length in mm [30, 75]"},
            "H_rib": {"type": "number", "description": "Rib vertical height in mm [30, 78]"},
            "R_hole": {"type": "number", "description": "Circular hole radius in mm [4, 15]"},
        }
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_engineering_standards",
                    "description": "Retrieve DIN/Eurocode/FKM structural design standards, allowable stress, deflection limits, modal separation, and FEA guidelines.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Engineering standard query (English or Chinese)."},
                            "top_k": {"type": "integer", "default": 3},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "predict_bracket_performance",
                    "description": "Fast PyTorch ensemble surrogate prediction (~5 ms) of max Mises stress, max displacement, 1st natural frequency, and mass with +/-std uncertainty.",
                    "parameters": {
                        "type": "object",
                        "properties": geom_props,
                        "required": FEATURE_NAMES,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "optimize_bracket_design",
                    "description": "Find the globally lightest reliable L-bracket geometry satisfying stress, displacement, and 1st natural frequency constraints using RBDO.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "max_mises_MPa": {"type": "number", "default": 200.0},
                            "max_disp_mm": {"type": "number", "default": 2.0},
                            "min_freq1_Hz": {"type": "number", "default": 150.0},
                            "uq_sigma": {"type": "number", "default": 1.5, "description": "Conservative UQ sigma multiplier (1.5-2.0 recommended)."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "verify_design_in_abaqus",
                    "description": "Run headless Abaqus 2026LE static + modal FEA to obtain ground-truth stress, displacement, frequency, and mass for a candidate geometry.",
                    "parameters": {
                        "type": "object",
                        "properties": geom_props,
                        "required": FEATURE_NAMES,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_sensitivity_insights",
                    "description": "Return Sobol global sensitivity rankings (S1, ST) showing which geometric parameters drive a given structural metric.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "enum": ["max_mises_MPa", "max_disp_mm", "freq1_Hz", "mass_kg"],
                                "default": "max_mises_MPa",
                            }
                        },
                    },
                },
            },
        ]

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        dispatch: Dict[str, Callable[..., Dict[str, Any]]] = {
            "search_engineering_standards": self.search_engineering_standards,
            "predict_bracket_performance": self.predict_bracket_performance,
            "optimize_bracket_design": self.optimize_bracket_design,
            "verify_design_in_abaqus": self.verify_design_in_abaqus,
            "get_sensitivity_insights": self.get_sensitivity_insights,
        }
        if name not in dispatch:
            return {"error": f"Unknown tool: {name}"}
        return dispatch[name](**arguments)
