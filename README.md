# CAE-AI Structural Design Copilot: Abaqus Automation + PyTorch RBDO Surrogate + Engineering RAG/Agent

> End-to-end **Physics-Informed CAE Automation & AI-Driven Lightweight Optimization** pipeline combining **Abaqus 2026 Learning Edition (headless Python 3.10)**, **PyTorch Deep Ensemble Surrogate Modeling with Uncertainty Quantification (UQ)**, **Active Learning (Infill) + Reliability-Based Design Optimization (RBDO)**, **Sobol Global Sensitivity Analysis**, and a **DIN/Eurocode/FKM Engineering RAG + Tool-Calling Agent**.

---

## 1. Architecture Overview (Two-Stage Decoupled Design)

To keep Abaqus's embedded Python cleanly decoupled from modern ML/LLM ecosystems (PyTorch 2.x, SciPy, httpx), the project adopts a **two-stage decoupled architecture**:

```mermaid
flowchart LR
    A["External Python 3.12<br/>LHS / Active Learning / RBDO"] -->|"params.json"| B["Abaqus 2026LE (noGUI)<br/>run_sample.py (S4R Static+Modal)"]
    B -->|"result.json"| C["Dataset (250 LHS + 9 AL Infill)<br/>data/dataset_al.csv"]
    C --> D["PyTorch 5-Member Residual MLP<br/>Log-Space Ensemble (mean ± std)"]
    D --> E["Sobol Global Sensitivity<br/>16,384 Evals in 0.08s"]
    D --> F["DE + SLSQP RBDO Optimizer<br/>Minimize Mass s.t. k-sigma Bounds"]
    F -->|"Ground-Truth Verification"| B
    G["DIN EN 1993 / FKM / DIN 4024<br/>RAG Knowledge Base"] --> H["Engineering Copilot Agent<br/>(OpenAI-Compatible + Offline ReAct)"]
    D --> H
    E --> H
    F --> H
    B --> H
```

### Key Engineering Highlights
- **100% Headless & Reproducible Abaqus Automation**: Parametric L-shaped bracket with circular lightening hole & central triangular stiffener rib (`S4R` shell elements), running **Linear Static + Lanczos Modal Analysis** in a single job (~2.5–3.5 s/run), with an automatic **1,000-node Learning Edition guard** (`504–907` nodes across all 259 runs, **0% failure rate**).
- **Physics-Informed PyTorch Ensemble Surrogate**: 5-member `SiLU` Residual MLP trained in standardized log-target space (capturing $1/t^2$ stress and $1/t^3$ deflection scaling), delivering $R^2 > 0.994$ across all 4 outputs on a leak-free held-out test set ($N=50$) plus calibrated epistemic uncertainty (`mean ± std`).
- **Active Learning + RBDO**: Combines global Differential Evolution (DE) + local SLSQP with conservative $k\sigma$ reliability bounds and local uncertainty infill, achieving **-9.71% weight reduction** over the best feasible LHS sample (`0.6269 kg -> 0.5661 kg`), verified directly in Abaqus.
- **Physical Explainability (Sobol GSA)**: 16,384 Saltelli quasi-Monte Carlo evaluations in `0.08 s` quantitatively explain every optimization move.
- **Engineering RAG + Tool-Calling Agent**: Grounds design constraints in DIN EN 10025-2 / Eurocode 3 / FKM / DIN 4024 clauses (`[STD-01]`–`[STD-06]`), calls the PyTorch surrogate, optimizer, sensitivity analyzer, and live Abaqus verifier, and outputs a cited engineering report (works both with any OpenAI-compatible LLM API and in zero-key offline ReAct mode).

---

## 2. Parametric FEA Model & Mesh Convergence

- **Geometry (Fixed Envelope)**: Horizontal flange `L = 120 mm`, vertical flange `H = 100 mm`, top mounting strip `mount_h = 15 mm` (`ENCASTRE`), downward tip line load `F = 400 N` (`S355` steel: $E = 210\text{ GPa}$, $\nu = 0.30$, $\rho = 7.85 \times 10^{-9}\text{ tonne/mm}^3$).
- **6 Design Variables**: `W ∈ [60, 100]`, `t_flange ∈ [2, 8]`, `t_rib ∈ [2, 8]`, `L_rib ∈ [30, 75]`, `H_rib ∈ [30, 78]`, `R_hole ∈ [4, 15]` (all in `mm`).

| Mesh Size (mm) | Nodes | Elements | Max Mises (MPa) | Mises Err% | Max Disp (mm) | Disp Err% | 1st Freq (Hz) | Freq1 Err% | Mass (kg) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11.0 | 222 | 191 | 255.45 | 9.86% | 3.6313 | 2.01% | 136.17 | 0.56% | 0.59027 |
| 8.5 | 329 | 290 | 267.99 | 5.43% | 3.6521 | 1.45% | 135.88 | 0.35% | 0.59027 |
| 6.8 | 513 | 466 | 265.39 | 6.35% | 3.6875 | 0.49% | 135.54 | 0.10% | 0.59027 |
| **5.8 (Selected)** | **695** | **639** | **273.66** | **3.43%** | **3.7061** | **0.01%** | **135.39** | **0.01%** | **0.59027** |
| 5.1 (Ref) | 889 | 827 | 283.38 | 0.00% | 3.7057 | 0.00% | 135.41 | 0.00% | 0.59027 |

![Mesh Convergence](figures/fig1_mesh_convergence.png)

---

## 3. PyTorch Ensemble Surrogate Accuracy (Held-Out Test Set, N = 50)

After 250 Latin Hypercube samples (200 train / 50 held-out test) + 9 Active Learning infill samples (209 train):

| Physical Metric | $R^2$ | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|---:|
| `max_mises_MPa` | **0.99668** | 8.3822 MPa | 16.6929 MPa | **2.704%** |
| `max_disp_mm` | **0.99428** | 0.1191 mm | 0.4830 mm | **0.931%** |
| `freq1_Hz` | **0.99981** | 0.4919 Hz | 0.7178 Hz | **0.411%** |
| `mass_kg` | **0.99986** | 0.0019 kg | 0.0028 kg | **0.398%** |

![Surrogate Parity Plot](figures/fig2_surrogate_parity.png)

---

## 4. Sobol Global Sensitivity Analysis (Physical Explainability)

Running `16,384` Saltelli evaluations on the PyTorch surrogate (`0.08 s`) reveals clear structural mechanics:
- **`t_flange`** dominates stress (`S_T = 0.990`), displacement (`S_T = 0.959`), and 1st natural frequency (`S_T = 0.939`), governed by bending stiffness $\propto t^3$ and bending stress $\propto 1/t^2$ above the stiffener rib.
- **`H_rib`** is the #2 driver of stiffness (`S_T = 0.084`) and frequency (`S_T = 0.056`) because extending the rib upward shortens the un-stiffened vertical lever arm.
- **`W`** is the #2 mass driver (`S_T = 0.165`) with negligible frequency benefit (`S_T = 0.0006`), explaining why the optimizer drives `W -> 60 mm` and `R_hole -> 15 mm` while maximizing `H_rib`.

![Sobol Sensitivity](figures/fig3_sobol_sensitivity.png)

---

## 5. RBDO Lightweight Optimization & Abaqus Ground-Truth Verification

**Design Constraints** (per `[STD-02]`–`[STD-04]`, S355 steel, $F = 400\text{ N}$):
`max_mises <= 200 MPa` ($SF \ge 1.775$), `max_disp <= 2.0 mm` ($L/60$), `freq1 >= 150 Hz` ($1.5\times$ margin above 100 Hz motor harmonic).

| Design | Mass (kg) | Max Mises (MPa) | Max Disp (mm) | 1st Freq (Hz) | Status |
|---|---:|---:|---:|---:|---|
| Default Baseline (`W=80, t=4, L_r=55, H_r=55, R=10`) | 0.5903 | 273.66 | 3.7061 | 135.39 | Infeasible |
| Best Feasible LHS Sample (`sid=140`, out of 250 runs) | 0.6269 | 198.96 | 1.9189 | 190.02 | Feasible |
| **RBDO Optimal (Abaqus 2026LE Ground Truth)** | **0.5661** (**-9.71%**) | **199.09** (err 2.25%) | **1.9500** (err 0.93%) | **204.43** (err 0.60%) | **ALL PASS** |

- **Optimal Geometry (mm)**: `W = 60.00, t_flange = 5.108, t_rib = 4.680, L_rib = 47.667, H_rib = 74.349, R_hole = 15.00` (solved in **5.85 s** vs. hours of direct FEA optimization).

![Active Learning & Comparison](figures/fig4_al_optimization.png)

---

## 6. Quick Start

```bash
# 1. Install external Python dependencies
pip install -r requirements.txt

# 2. Verify Abaqus headless simulation & mesh convergence
python scripts/run_convergence.py

# 3. Generate 250-sample LHS dataset (resumable, auto-cleans temp solver files)
python scripts/run_lhs_batch.py --n-samples 250 --seed 42

# 4. Train PyTorch 5-member Residual MLP Ensemble
python scripts/train_surrogate.py

# 5. Run Active Learning infill loop + Sobol GSA + generate figures
python scripts/active_learning_loop.py
python scripts/sobol_sensitivity.py
python scripts/generate_figures.py

# 6. Run Engineering RAG + Tool-Calling Agent
# (Works offline out-of-the-box; set OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL for LLM mode)
python agent/engineering_agent.py --demo
```

---

## 7. Repository Structure

```text
.
├── config.py                         # Abaqus executable & path configuration
├── abaqus_scripts/
│   └── run_sample.py                 # Headless Abaqus CAE (S4R Static + Modal + ODB extraction)
├── scripts/
│   ├── run_convergence.py            # 5-point mesh convergence study
│   ├── run_lhs_batch.py              # Resumable 6D LHS batch runner
│   ├── train_surrogate.py            # PyTorch 5-member Residual MLP ensemble training
│   ├── optimize_and_verify.py        # DE + SLSQP RBDO + Abaqus truth verification
│   ├── active_learning_loop.py       # 3-round Active Learning infill loop
│   ├── sobol_sensitivity.py          # Saltelli Sobol global sensitivity analysis
│   └── generate_figures.py           # 300 DPI publication-quality figure generator
├── surrogate/
│   └── model.py                      # Reusable PyTorch SurrogateEnsemble inference API
├── knowledge/
│   └── engineering_standards.md      # DIN EN 10025 / Eurocode 3 / FKM / DIN 4024 knowledge base
├── agent/
│   ├── rag.py                        # Bilingual BM25 RAG retriever with clause citations
│   ├── tools.py                      # 5 OpenAI-compatible engineering tools
│   └── engineering_agent.py          # Multi-turn Tool-Calling Agent (LLM + offline ReAct mode)
├── data/                             # LHS plan, dataset.csv, dataset_al.csv, convergence & Sobol JSON
├── models/                           # Trained PyTorch checkpoints (.pt) & metrics JSON
└── figures/                          # 4 publication-ready 300 DPI PNG figures
```

---

## 8. Engineering Limitations & Future Work

1. **Shell vs. 3D Solid Fidelity**: Due to the Abaqus Learning Edition 1,000-node cap, the model uses `S4R` shells and neglects 3D weld-toe fillet stress concentrations, bolt pretension contact nonlinearity, and elastic/plastic buckling. High-utilization optimal candidates (`> 85%` allowable stress) should undergo 3D `C3D10`/`C3D8R` sub-modeling in commercial Abaqus.
2. **Mesh-Induced Noise on Local Peak Stress**: Free quad remeshing introduces ~2–4% local peak stress discretization jitter across varying geometries; future work can use structured/mapped partitioning around the rib root and hole perimeter or switch to hot-spot stress extrapolation (IIW / FKM).
3. **Multi-Objective Pareto & Graph Neural Surrogates**: Extend the scalar MLP surrogate to a full-field GNN/MeshGraphNet predicting node-wise stress fields and Pareto fronts (`Mass` vs. `1st Natural Frequency`).
