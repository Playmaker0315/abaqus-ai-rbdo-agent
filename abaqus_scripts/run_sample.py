# -*- coding: utf-8 -*-
"""
Headless Abaqus CAE script for a parametric L-shaped bracket with circular hole
and central triangular stiffener rib (S4R shell elements).

Runs two steps in one job:
  1. Static, General (vertical downward load at horizontal flange tip)
  2. Frequency, Lanczos (first 3 natural modes)

Usage:
  SMALauncherLE.exe cae noGUI=run_sample.py -- --params params.json --out result.json --workdir ./runs/sample_000
"""

from __future__ import print_function
import json
import math
import os
import sys
import time
import traceback

# Abaqus modules
from abaqus import mdb, session
from abaqusConstants import (
    THREE_D,
    DEFORMABLE_BODY,
    SHELL,
    XYPLANE,
    XZPLANE,
    YZPLANE,
    XAXIS,
    YAXIS,
    ON,
    OFF,
    SIDE1,
    SIDE2,
    TOP,
    RIGHT,
    MIDDLE_SURFACE,
    FROM_SECTION,
    UNIFORM,
    GENERAL,
    DEFAULT,
    STANDARD,
    S4R,
    S3,
    QUAD,
    FREE,
    SIMPSON,
    LANCZOS,
    ANALYSIS,
    NODAL,
    INTEGRATION_POINT,
    MISES,
)
import part
import material
import section
import assembly
import step
import load
import mesh
import job
import regionToolset
from odbAccess import openOdb


DEFAULT_PARAMS = {
    "job_name": "bracket_sample",
    # Fixed envelope (mm)
    "L": 120.0,            # Horizontal flange length
    "H": 100.0,            # Vertical flange height
    "mount_h": 15.0,       # Top mounting strip height on vertical flange (ENCASTRE)
    # 6 Design variables (mm)
    "W": 80.0,             # Bracket width
    "t_flange": 4.0,       # Flange shell thickness
    "t_rib": 4.0,          # Triangular stiffener rib thickness
    "L_rib": 55.0,         # Rib length along horizontal flange
    "H_rib": 55.0,         # Rib height along vertical flange
    "R_hole": 10.0,        # Circular hole radius on horizontal flange
    # Load & Material (mm-tonne-s-N-MPa)
    "F_load": 400.0,       # Total downward force (N) along tip edge X=L (~40 kgf)
    "E": 210000.0,         # Young's modulus (MPa) - S355 steel
    "nu": 0.30,            # Poisson's ratio
    "rho": 7.85e-9,        # Density (tonne/mm^3)
    # Mesh control
    "mesh_size": 5.8,      # Global seed size (mm)
    "max_nodes_limit": 960,
    "auto_adjust_mesh": True,
    "num_eigenmodes": 3,
}


def parse_cli_args(argv):
    """Parse arguments passed after '--' to abaqus cae noGUI."""
    if "--" in argv:
        args = argv[argv.index("--") + 1:]
    else:
        args = argv[1:]

    opts = {
        "params": None,
        "out": "result.json",
        "workdir": None,
    }
    i = 0
    while i < len(args):
        if args[i] == "--params" and i + 1 < len(args):
            opts["params"] = args[i + 1]
            i += 2
        elif args[i] == "--out" and i + 1 < len(args):
            opts["out"] = args[i + 1]
            i += 2
        elif args[i] == "--workdir" and i + 1 < len(args):
            opts["workdir"] = args[i + 1]
            i += 2
        else:
            i += 1
    return opts


def validate_params(p):
    """Ensure geometry parameters are physically valid and non-overlapping."""
    L = float(p["L"])
    H = float(p["H"])
    W = float(p["W"])
    mount_h = float(p["mount_h"])
    L_rib = float(p["L_rib"])
    H_rib = float(p["H_rib"])
    R_hole = float(p["R_hole"])

    if H_rib >= (H - mount_h - 3.0):
        raise ValueError("H_rib (%.2f) must be < H - mount_h - 3 (%.2f)" % (H_rib, H - mount_h - 3.0))
    if L_rib >= (L - 15.0):
        raise ValueError("L_rib (%.2f) must be < L - 15 (%.2f)" % (L_rib, L - 15.0))

    x_hole = 0.5 * (L_rib + L)
    max_r_x = 0.5 * (L - L_rib) - 4.0
    max_r_z = 0.5 * W - 6.0
    if R_hole <= 1.0 or R_hole > min(max_r_x, max_r_z):
        raise ValueError(
            "R_hole (%.2f) out of valid range (1.0, %.2f] for L_rib=%.2f, W=%.2f"
            % (R_hole, min(max_r_x, max_r_z), L_rib, W)
        )
    return x_hole


def build_and_run(params, workdir):
    t_start = time.time()

    L = float(params["L"])
    H = float(params["H"])
    W = float(params["W"])
    mount_h = float(params["mount_h"])
    t_flange = float(params["t_flange"])
    t_rib = float(params["t_rib"])
    L_rib = float(params["L_rib"])
    H_rib = float(params["H_rib"])
    R_hole = float(params["R_hole"])
    F_load = float(params["F_load"])
    E_mod = float(params["E"])
    nu = float(params["nu"])
    rho = float(params["rho"])
    mesh_size = float(params["mesh_size"])
    max_nodes_limit = int(params["max_nodes_limit"])
    auto_adjust_mesh = bool(params["auto_adjust_mesh"])
    num_eigenmodes = int(params["num_eigenmodes"])
    job_name = str(params["job_name"])

    x_hole = validate_params(params)

    if workdir:
        if not os.path.exists(workdir):
            os.makedirs(workdir)
        os.chdir(workdir)

    model_name = "BracketModel"
    if model_name in mdb.models.keys():
        del mdb.models[model_name]
    model = mdb.Model(name=model_name)

    # ------------------------------------------------------------------
    # 1. Geometry: L-shaped shell extruded along +Z from 0 to W
    # ------------------------------------------------------------------
    s_base = model.ConstrainedSketch(name="L_profile", sheetSize=400.0)
    s_base.Line(point1=(0.0, H), point2=(0.0, 0.0))
    s_base.Line(point1=(0.0, 0.0), point2=(L, 0.0))

    p = model.Part(name="Bracket", dimensionality=THREE_D, type=DEFORMABLE_BODY)
    p.BaseShellExtrude(sketch=s_base, depth=W)

    # Datum planes for mid-plane (Z = W/2) and mounting strip (Y = H - mount_h)
    dp_mid = p.DatumPlaneByPrincipalPlane(principalPlane=XYPLANE, offset=0.5 * W)
    dp_mount = p.DatumPlaneByPrincipalPlane(principalPlane=XZPLANE, offset=H - mount_h)
    dp_xz0 = p.DatumPlaneByPrincipalPlane(principalPlane=XZPLANE, offset=0.0)

    # Partition all faces by mid-plane Z = W/2 (creates shared edge for central rib)
    p.PartitionFaceByDatumPlane(datumPlane=p.datums[dp_mid.id], faces=p.faces[:])

    # Partition vertical flange faces (X = 0) by mounting strip plane Y = H - mount_h
    vert_faces = p.faces.getByBoundingBox(
        xMin=-0.5, xMax=0.5, yMin=-0.5, yMax=H + 0.5, zMin=-0.5, zMax=W + 0.5
    )
    p.PartitionFaceByDatumPlane(datumPlane=p.datums[dp_mount.id], faces=vert_faces)

    # ------------------------------------------------------------------
    # 2. Central triangular stiffener rib on Z = W/2
    # ------------------------------------------------------------------
    da_y = p.DatumAxisByPrincipalAxis(principalAxis=YAXIS)
    da_x = p.DatumAxisByPrincipalAxis(principalAxis=XAXIS)

    t_rib_xf = p.MakeSketchTransform(
        sketchPlane=p.datums[dp_mid.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE2,
        sketchOrientation=TOP,
        origin=(0.0, 0.0, 0.5 * W),
    )
    s_rib = model.ConstrainedSketch(name="Rib_profile", sheetSize=300.0, transform=t_rib_xf)
    # On XYPLANE (SIDE2) with sketchUpEdge=+Y (TOP): local u = +Y (H_rib), local v = +X (L_rib)
    s_rib.Line(point1=(0.0, 0.0), point2=(H_rib, 0.0))
    s_rib.Line(point1=(H_rib, 0.0), point2=(0.0, L_rib))
    s_rib.Line(point1=(0.0, L_rib), point2=(0.0, 0.0))

    p.Shell(
        sketchPlane=p.datums[dp_mid.id],
        sketchUpEdge=p.datums[da_y.id],
        sketchPlaneSide=SIDE2,
        sketchOrientation=TOP,
        sketch=s_rib,
    )

    # ------------------------------------------------------------------
    # 3. Circular hole on horizontal flange (Y = 0), centered at (x_hole, 0, W/2)
    # ------------------------------------------------------------------
    t_hole_xf = p.MakeSketchTransform(
        sketchPlane=p.datums[dp_xz0.id],
        sketchUpEdge=p.datums[da_x.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        origin=(x_hole, 0.0, 0.5 * W),
    )
    s_hole = model.ConstrainedSketch(name="Hole_profile", sheetSize=300.0, transform=t_hole_xf)
    # Origin is directly at the hole center (x_hole, 0, W/2), so circle center is (0, 0)
    s_hole.CircleByCenterPerimeter(center=(0.0, 0.0), point1=(R_hole, 0.0))
    p.CutExtrude(
        sketchPlane=p.datums[dp_xz0.id],
        sketchUpEdge=p.datums[da_x.id],
        sketchPlaneSide=SIDE1,
        sketchOrientation=RIGHT,
        sketch=s_hole,
        flipExtrudeDirection=OFF,
    )

    # ------------------------------------------------------------------
    # 4. Material & Shell Sections
    # ------------------------------------------------------------------
    mat = model.Material(name="Steel_S355")
    mat.Elastic(table=((E_mod, nu),))
    mat.Density(table=((rho,),))

    model.HomogeneousShellSection(
        name="Sec_Flange",
        material="Steel_S355",
        thickness=t_flange,
        numIntPts=5,
        integrationRule=SIMPSON,
    )
    model.HomogeneousShellSection(
        name="Sec_Rib",
        material="Steel_S355",
        thickness=t_rib,
        numIntPts=5,
        integrationRule=SIMPSON,
    )

    # Select flange faces (X=0 or Y=0) vs rib face (Z=W/2, X>0, Y>0)
    tol = 0.5
    vert_all = p.faces.getByBoundingBox(xMin=-tol, xMax=tol, yMin=-tol, yMax=H + tol, zMin=-tol, zMax=W + tol)
    horiz_all = p.faces.getByBoundingBox(xMin=-tol, xMax=L + tol, yMin=-tol, yMax=tol, zMin=-tol, zMax=W + tol)
    rib_faces = p.faces.getByBoundingBox(
        xMin=-tol, xMax=L_rib + tol, yMin=-tol, yMax=H_rib + tol, zMin=0.5 * W - tol, zMax=0.5 * W + tol
    )

    if len(rib_faces) == 0:
        pts = [f.pointOn[0] for f in p.faces]
        raise RuntimeError("Failed to select rib face! Faces pointOn: %s" % (pts,))

    flange_faces = vert_all + horiz_all
    p.Set(faces=flange_faces, name="Set_Flange")
    p.Set(faces=rib_faces, name="Set_Rib")

    p.SectionAssignment(
        region=p.sets["Set_Flange"],
        sectionName="Sec_Flange",
        offset=0.0,
        offsetType=MIDDLE_SURFACE,
        thicknessAssignment=FROM_SECTION,
    )
    p.SectionAssignment(
        region=p.sets["Set_Rib"],
        sectionName="Sec_Rib",
        offset=0.0,
        offsetType=MIDDLE_SURFACE,
        thicknessAssignment=FROM_SECTION,
    )

    # ------------------------------------------------------------------
    # 5. Assembly
    # ------------------------------------------------------------------
    a = model.rootAssembly
    inst = a.Instance(name="Bracket-1", part=p, dependent=ON)

    # ------------------------------------------------------------------
    # 6. Steps: Static + Frequency (Lanczos)
    # ------------------------------------------------------------------
    model.StaticStep(
        name="Step-Static",
        previous="Initial",
        nlgeom=OFF,
        description="Linear static vertical tip load",
    )
    model.FrequencyStep(
        name="Step-Modal",
        previous="Step-Static",
        eigensolver=LANCZOS,
        numEigen=num_eigenmodes,
        description="Natural frequency extraction",
    )

    # Field outputs needed
    model.fieldOutputRequests["F-Output-1"].setValues(variables=("S", "U", "RF"))

    # ------------------------------------------------------------------
    # 7. Boundary Conditions & Load
    # ------------------------------------------------------------------
    # Fixed top mounting strip on vertical flange: X = 0, Y in [H - mount_h, H]
    mount_faces = inst.faces.getByBoundingBox(
        xMin=-tol, xMax=tol, yMin=H - mount_h - tol, yMax=H + tol, zMin=-tol, zMax=W + tol
    )
    if len(mount_faces) == 0:
        raise RuntimeError("Failed to select mounting strip faces.")
    a.Set(faces=mount_faces, name="Set_Mount")
    model.EncastreBC(name="BC_Mount", createStepName="Initial", region=a.sets["Set_Mount"])

    # Downward tip edge load on X = L, Y = 0, Z in [0, W]
    tip_edges = inst.edges.getByBoundingBox(
        xMin=L - tol, xMax=L + tol, yMin=-tol, yMax=tol, zMin=-tol, zMax=W + tol
    )
    if len(tip_edges) == 0:
        raise RuntimeError("Failed to select tip load edges.")
    a.Surface(side1Edges=tip_edges, name="Surf_TipEdge")

    # ShellEdgeLoad magnitude is force per unit edge length (N/mm)
    line_load = F_load / W
    model.ShellEdgeLoad(
        name="Load_Tip",
        createStepName="Step-Static",
        region=a.surfaces["Surf_TipEdge"],
        magnitude=line_load,
        distributionType=UNIFORM,
        traction=GENERAL,
        directionVector=((0.0, 0.0, 0.0), (0.0, -1.0, 0.0)),
    )

    # ------------------------------------------------------------------
    # 8. Meshing (S4R + S3 fallback) with 1,000-node Learning Edition guard
    # ------------------------------------------------------------------
    elem_quad = mesh.ElemType(elemCode=S4R, elemLibrary=STANDARD)
    elem_tri = mesh.ElemType(elemCode=S3, elemLibrary=STANDARD)
    p.setElementType(regions=(p.faces[:],), elemTypes=(elem_quad, elem_tri))
    p.setMeshControls(regions=p.faces[:], elemShape=QUAD, technique=FREE)

    used_mesh_size = mesh_size
    for _ in range(8):
        p.deleteMesh()
        p.seedPart(size=used_mesh_size, deviationFactor=0.1, minSizeFactor=0.1)
        p.generateMesh()
        n_nodes = len(p.nodes)
        n_elems = len(p.elements)
        if (not auto_adjust_mesh) or (n_nodes <= max_nodes_limit):
            break
        # Scale seed size up proportionally to bring node count under limit
        scale = math.sqrt(float(n_nodes) / float(max_nodes_limit - 40))
        used_mesh_size = round(used_mesh_size * max(scale, 1.05), 3)

    a.regenerate()

    # Exact mass from Abaqus mass properties (in tonne -> kg), with analytical fallback
    mass_props = a.getMassProperties()
    raw_mass = mass_props.get("mass", None) if isinstance(mass_props, dict) else None
    if raw_mass is not None:
        mass_tonne = float(raw_mass)
    else:
        area_flange = (L * W + H * W) - math.pi * (R_hole ** 2)
        area_rib = 0.5 * L_rib * H_rib
        mass_tonne = (area_flange * t_flange + area_rib * t_rib) * rho
    mass_kg = mass_tonne * 1000.0

    # ------------------------------------------------------------------
    # 9. Submit Job and Wait
    # ------------------------------------------------------------------
    my_job = mdb.Job(
        name=job_name,
        model=model_name,
        type=ANALYSIS,
        numCpus=1,
        numDomains=1,
    )
    my_job.submit(consistencyChecking=OFF)
    my_job.waitForCompletion()

    odb_path = os.path.join(os.getcwd(), job_name + ".odb")
    if not os.path.exists(odb_path):
        raise RuntimeError("ODB file not found after job completion: " + odb_path)

    # ------------------------------------------------------------------
    # 10. Post-process ODB
    # ------------------------------------------------------------------
    odb = openOdb(path=odb_path, readOnly=True)
    try:
        # Static step results
        static_step = odb.steps["Step-Static"]
        last_frame = static_step.frames[-1]

        # Max Von Mises stress across all integration points (both top/bottom shell surfaces)
        s_field = last_frame.fieldOutputs["S"]
        mises_values = [val.mises for val in s_field.values]
        max_mises = float(max(mises_values)) if mises_values else float("nan")

        # Max displacement magnitude
        u_field = last_frame.fieldOutputs["U"]
        disp_mags = [float(val.magnitude) for val in u_field.values]
        max_disp = float(max(disp_mags)) if disp_mags else float("nan")

        # Modal step results (1st natural frequency in Hz)
        modal_step = odb.steps["Step-Modal"]
        freqs = []
        for frame in modal_step.frames:
            freq = getattr(frame, "frequency", None)
            if freq is not None and freq > 1e-3:
                freqs.append(float(freq))
        freq1 = freqs[0] if freqs else float("nan")
    finally:
        odb.close()

    elapsed = time.time() - t_start
    result = {
        "status": "OK",
        "job_name": job_name,
        "params": {
            "L": L,
            "H": H,
            "W": W,
            "mount_h": mount_h,
            "t_flange": t_flange,
            "t_rib": t_rib,
            "L_rib": L_rib,
            "H_rib": H_rib,
            "R_hole": R_hole,
            "x_hole": x_hole,
            "F_load": F_load,
            "mesh_size_requested": mesh_size,
            "mesh_size_used": used_mesh_size,
        },
        "metrics": {
            "max_mises_MPa": round(max_mises, 4),
            "max_disp_mm": round(max_disp, 6),
            "freq1_Hz": round(freq1, 4),
            "freqs_Hz": [round(f, 4) for f in freqs],
            "mass_kg": round(mass_kg, 6),
            "node_count": int(n_nodes),
            "elem_count": int(n_elems),
        },
        "elapsed_sec": round(elapsed, 2),
    }
    return result


def main():
    opts = parse_cli_args(sys.argv)
    params = dict(DEFAULT_PARAMS)
    if opts["params"] and os.path.exists(opts["params"]):
        with open(opts["params"], "r") as f:
            user_params = json.load(f)
        params.update(user_params)

    out_path = os.path.abspath(opts["out"])
    workdir = os.path.abspath(opts["workdir"]) if opts["workdir"] else None

    try:
        result = build_and_run(params, workdir)
    except Exception as exc:
        result = {
            "status": "ERROR",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "params": params,
        }

    out_dir = os.path.dirname(out_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print("RESULT_JSON:", json.dumps(result))


if __name__ == "__main__":
    main()
