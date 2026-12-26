"""Engineering Structural Design Copilot (RAG + PyTorch Surrogate + Abaqus Tool-Calling Agent).

Supports two modes:
  1. LLM Mode (OpenAI-compatible API via httpx):
       Set OPENAI_API_KEY (and optionally OPENAI_BASE_URL, OPENAI_MODEL) to run a full
       multi-turn tool-calling LLM agent (works with OpenAI, DeepSeek, Gemini, Ollama, vLLM).
  2. Offline Deterministic ReAct Mode (--offline or automatic fallback if no API key):
       Executes a structured RAG -> Sensitivity -> RBDO Optimization -> Abaqus Verification
       workflow locally so the full pipeline can be demonstrated without any external API key.

Usage:
  python agent/engineering_agent.py --demo
  python agent/engineering_agent.py --query "请按 S355 工业支架规范帮我设计一个最轻的 L 型支架，要求避开 100Hz 电机共振并用 Abaqus 校核"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import BracketToolbox

SYSTEM_PROMPT = """You are a Senior Structural FEA & Lightweight Design Engineer (DIN EN 1993 / FKM / Abaqus).
You have access to 5 engineering tools:
1. search_engineering_standards: look up DIN/Eurocode/FKM material, allowable stress, deflection, modal separation, and manufacturability rules.
2. get_sensitivity_insights: inspect Sobol global sensitivity indices to explain physical drivers.
3. predict_bracket_performance: evaluate a geometry with the PyTorch 5-member ensemble surrogate (+/-std).
4. optimize_bracket_design: run RBDO (global DE + SLSQP) to find the lightest reliable geometry.
5. verify_design_in_abaqus: run real Abaqus 2026LE static + modal FEA to verify the final candidate.

Always ground your constraints in retrieved standards (cite [STD-xx]), quantify uncertainty, and verify final optimal designs in Abaqus when requested."""


def run_llm_agent(toolbox: BracketToolbox, user_query: str, max_turns: int = 8) -> str:
    api_key = os.environ["OPENAI_API_KEY"]
    base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_query},
    ]
    tools = toolbox.get_tool_schemas()

    with httpx.Client(timeout=120.0) as client:
        for step in range(max_turns):
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": messages, "tools": tools, "tool_choice": "auto", "temperature": 0.2},
            )
            resp.raise_for_status()
            msg = resp.json()["choices"][0]["message"]
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return msg.get("content", "")

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                fn_args = json.loads(tc["function"].get("arguments") or "{}")
                print(f"  [Tool Call #{step+1}] {fn_name}({json.dumps(fn_args, ensure_ascii=False)})", flush=True)
                result = toolbox.call_tool(fn_name, fn_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
    return "Reached maximum tool-calling turns without a final response."


def _parse_constraints_from_query(query: str) -> Dict[str, float]:
    """Extract custom numerical constraints from natural language query if provided."""
    c = {"max_mises_MPa": 200.0, "max_disp_mm": 2.0, "min_freq1_Hz": 150.0, "uq_sigma": 2.0}
    m_stress = re.search(r"(\d+(?:\.\d+)?)\s*MPa", query, re.IGNORECASE)
    if m_stress:
        c["max_mises_MPa"] = float(m_stress.group(1))
    m_disp = re.search(r"(?:位移|disp|deflection)[^\d]{0,10}(\d+(?:\.\d+)?)\s*mm", query, re.IGNORECASE)
    if m_disp:
        c["max_disp_mm"] = float(m_disp.group(1))
    m_freq = re.search(r"(?:频率|freq|f1)[^\d]{0,10}(\d+(?:\.\d+)?)\s*Hz", query, re.IGNORECASE)
    if m_freq:
        c["min_freq1_Hz"] = float(m_freq.group(1))
    return c


def run_offline_react(toolbox: BracketToolbox, user_query: str, run_abaqus: bool = True) -> str:
    """Deterministic multi-step ReAct execution without external LLM API key."""
    print("[Offline Engineering Agent Mode — no OPENAI_API_KEY detected]\n", flush=True)

    # Step 1: Retrieve relevant engineering standards via RAG
    print("[Step 1/4] Tool -> search_engineering_standards(...)", flush=True)
    rag_res = toolbox.call_tool("search_engineering_standards", {"query": user_query + " S355 stress deflection frequency", "top_k": 3})
    cited_ids = [s["doc_id"] for s in rag_res["standards"]]
    print(f"          Retrieved clauses: {', '.join(cited_ids)}", flush=True)

    # Step 2: Inspect Sobol physical sensitivity drivers
    print("[Step 2/4] Tool -> get_sensitivity_insights(target='max_mises_MPa')", flush=True)
    sens = toolbox.call_tool("get_sensitivity_insights", {"target": "max_mises_MPa"})
    top_drivers = sens.get("ranked_parameters", [])[:3]

    # Step 3: Run RBDO lightweight optimization on PyTorch ensemble surrogate
    constraints = _parse_constraints_from_query(user_query)
    print(f"[Step 3/4] Tool -> optimize_bracket_design({constraints})", flush=True)
    opt = toolbox.call_tool("optimize_bracket_design", constraints)
    best_p = opt["optimal_params_mm"]
    pred = opt["surrogate_prediction"]

    # Step 4: Ground-truth Abaqus verification
    ver = None
    if run_abaqus:
        print(f"[Step 4/4] Tool -> verify_design_in_abaqus({best_p})", flush=True)
        ver = toolbox.call_tool("verify_design_in_abaqus", best_p)

    # Synthesize structured engineering report
    lines = [
        "======================================================================",
        "  CAE-AI Structural Engineering Assistant — Design & Verification Report",
        "======================================================================",
        f"Query: {user_query}",
        "",
        "1. Retrieved Engineering Standards (RAG Citations):",
    ]
    for s in rag_res["standards"]:
        lines.append(f"   - [{s['doc_id']}] {s['title']} (relevance={s['score']})")

    lines.extend(
        [
            "",
            "2. Design Constraints Applied (S355 Steel, F = 400 N):",
            f"   - Max Von Mises Stress <= {constraints['max_mises_MPa']:.1f} MPa",
            f"   - Max Tip Displacement <= {constraints['max_disp_mm']:.2f} mm",
            f"   - 1st Natural Frequency >= {constraints['min_freq1_Hz']:.1f} Hz",
            f"   - RBDO Reliability Margin: {constraints['uq_sigma']:.1f} sigma",
            "",
            "3. Physical Sensitivity Drivers (Sobol Total-Order ST for Von Mises Stress):",
        ]
    )
    for d in top_drivers:
        lines.append(f"   - {d['param']:<10s}: S1 = {d['S1_main']:.4f}, ST = {d['ST_total']:.4f}")

    lines.extend(
        [
            "",
            f"4. Optimal Lightweight Geometry ({opt['model']}, solved in {opt['optimizer_elapsed_sec']}s):",
            "   " + ", ".join(f"{k} = {v} mm" for k, v in best_p.items()),
            f"   - Surrogate Pred Mises : {pred['max_mises_MPa']['mean']:.2f} ± {pred['max_mises_MPa']['std']:.2f} MPa",
            f"   - Surrogate Pred Disp  : {pred['max_disp_mm']['mean']:.4f} ± {pred['max_disp_mm']['std']:.4f} mm",
            f"   - Surrogate Pred Freq1 : {pred['freq1_Hz']['mean']:.2f} ± {pred['freq1_Hz']['std']:.2f} Hz",
            f"   - Analytical Mass      : {pred['mass_kg']:.5f} kg",
        ]
    )

    if ver and ver.get("status") == "OK":
        t = ver["abaqus_truth"]
        e = ver["surrogate_vs_abaqus_rel_err"]
        ok_m = t["max_mises_MPa"] <= constraints["max_mises_MPa"]
        ok_d = t["max_disp_mm"] <= constraints["max_disp_mm"]
        ok_f = t["freq1_Hz"] >= constraints["min_freq1_Hz"]
        overall = "PASS (Ready for Detailed 3D CAD / Sub-modeling)" if (ok_m and ok_d and ok_f) else "MARGINAL (Tighten uq_sigma)"
        lines.extend(
            [
                "",
                f"5. Abaqus 2026LE Ground-Truth Verification ({t['node_count']} nodes, {ver['elapsed_sec']}s):",
                f"   - Max Mises : {t['max_mises_MPa']:.2f} MPa (err {e['max_mises_MPa_pct']:.2f}%) [{'PASS' if ok_m else 'FAIL'}]",
                f"   - Max Disp  : {t['max_disp_mm']:.4f} mm  (err {e['max_disp_mm_pct']:.2f}%) [{'PASS' if ok_d else 'FAIL'}]",
                f"   - 1st Freq  : {t['freq1_Hz']:.2f} Hz   (err {e['freq1_Hz_pct']:.2f}%) [{'PASS' if ok_f else 'FAIL'}]",
                f"   - Mass      : {t['mass_kg']:.5f} kg  (err {e['mass_kg_pct']:.2f}%)",
                f"   - Verdict   : {overall}",
            ]
        )

    lines.append("======================================================================")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="CAE-AI Engineering RAG & Tool-Calling Agent.")
    parser.add_argument("--query", type=str, default="", help="Natural language engineering request.")
    parser.add_argument("--demo", action="store_true", help="Run built-in S355 lightweight design & verification demo.")
    parser.add_argument("--offline", action="store_true", help="Force offline deterministic ReAct mode.")
    parser.add_argument("--no-abaqus", action="store_true", help="Skip live Abaqus verification in offline mode.")
    args = parser.parse_args()

    query = args.query
    if args.demo or not query:
        query = (
            "请依据 S355 工业支架规范（DIN EN 1993 / FKM），在满足应力、刚度与避开 100Hz 电机共振的条件下，"
            "帮我反推最轻的 L 型带孔带筋支架几何参数，并用 Abaqus 真值回代校核。"
        )

    toolbox = BracketToolbox()
    if (not args.offline) and os.environ.get("OPENAI_API_KEY"):
        report = run_llm_agent(toolbox, query)
    else:
        report = run_offline_react(toolbox, query, run_abaqus=not args.no_abaqus)

    print("\n" + report)


if __name__ == "__main__":
    main()
