"""Matched-physics head-to-head benchmarks: venant vs openTELEMAC MASCARET v9.1.1 (TelApy) vs EPA SWMM 5.2.

Designed to run inside a River SLURM job (AMD EPYC 9275F + NVIDIA L40S) with zero
hardcoded personal paths: all binary/environment locations come from CLI flags or
environment variables (`VENANT_MASCARET_DATA_DIR`, `VENANT_SWMM_BIN`).

Experiments:
  1. flood_1d:        40 km trapezoidal flood wave (grid scaling N=100..1600 + 64-member Manning ensemble)
  2. ritter_dambreak: 1000 m frictionless Ritter dam break (MASCARET transcritical vs venant, N=200..4000)
  3. weir_storage:    10 km reach + lateral overflow weir into 0D floodplain storage (venant v0.3 vs MASCARET CASIER vs SWMM 5.2)
  4. confluence:      3-branch Y-junction (venant junctions vs SWMM 5.2, single + 64-member ensemble)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import logging
import math
import multiprocessing
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
from scipy.optimize import brentq

import venant

G = 9.80665


def _normal_depth_trapezoid(q: float, b0: float, m: float, s0: float, n: float) -> float:
    """Solve steady normal depth H for Manning flow in a trapezoidal channel."""

    def resid(h: float) -> float:
        area = (b0 + m * h) * h
        perim = b0 + 2.0 * h * math.sqrt(1.0 + m * m)
        rh = area / perim
        return (area * (rh ** (2.0 / 3.0)) * math.sqrt(s0) / n) - q

    return float(brentq(resid, 1e-4, 50.0, xtol=1e-12))


def _quartic_pulse(t: np.ndarray, base: float, amp: float, start: float, dur: float) -> np.ndarray:
    """Exact match to venant's eval_hydrograph: base + amp * (4*u*(1-u))^2 on [start, start+dur]."""
    u = np.clip((t - start) / dur, 0.0, 1.0)
    shape = 4.0 * u * (1.0 - u)
    return base + amp * shape * shape


def _ritter_exact(x: np.ndarray, t: float, x0: float = 500.0, h_l: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical Ritter dry-bed dam-break depth and discharge (unit width)."""
    c0 = math.sqrt(G * h_l)
    xi = (x - x0) / t
    h = np.zeros_like(x, dtype=np.float64)
    u = np.zeros_like(x, dtype=np.float64)
    left = xi <= -c0
    fan = (xi > -c0) & (xi < 2.0 * c0)
    h[left] = h_l
    h[fan] = ((2.0 * c0 - xi[fan]) ** 2) / (9.0 * G)
    u[fan] = (2.0 / 3.0) * (xi[fan] + c0)
    return h, h * u


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


# ---------------------------------------------------------------------------
# MASCARET v9.1.1 (TelApy in-memory Fortran API) writers and workers
# ---------------------------------------------------------------------------


def _write_mascaret_geo_single(
    path: Path,
    length: float,
    z0: float,
    z1: float,
    b0: float,
    m: float,
    bank_height: float = 15.0,
) -> None:
    """Write a 2-profile prismatic trapezoidal/rectangular MASCARET .geo file."""
    top_dx = m * bank_height
    lines = []
    for pname, x_absc, zb in (("P0", 0.0, z0), ("P1", length, z1)):
        lines.append(f"PROFIL Bief_1 {pname} {x_absc:.6f}")
        if m > 0.0:
            pts = [
                (0.0, zb + bank_height),
                (top_dx, zb),
                (top_dx + b0, zb),
                (2.0 * top_dx + b0, zb + bank_height),
            ]
        else:
            pts = [
                (0.0, zb + bank_height),
                (0.0, zb),
                (b0, zb),
                (b0, zb + bank_height),
            ]
        for px, pz in pts:
            lines.append(f"{px:.6f} {pz:.6f} B")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mascaret_loi(path: Path, name: str, times: np.ndarray, values: np.ndarray, header_col: str) -> None:
    lines = [f"# {name}", f"# Temps (s) {header_col}", "         S"]
    for t, v in zip(times, values, strict=True):
        lines.append(f" {float(t):.6f} {float(v):.6f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mascaret_xcas_single(
    case_dir: Path,
    *,
    kernel_code: int,
    length: float,
    dx: float,
    dt: float,
    t_max: float,
    variable_dt: bool,
    cfl: float,
    ks: float,
    z_top_planim: float = 15.0,
    mascaret_data_dir: Path | None = None,
    dam_break: bool = False,
) -> None:
    """Write a DTD-valid single-reach MASCARET .xcas for TelApy (in-memory init_hydro)."""
    if mascaret_data_dir is not None and mascaret_data_dir.is_dir():
        for helper_name in ("mascaret-1.0.dtd", "Abaques.txt", "Controle.txt"):
            src = mascaret_data_dir / helper_name
            dst = case_dir / helper_name
            if src.is_file() and not dst.exists():
                if helper_name == "Controle.txt":
                    shutil.copy2(src, dst)
                else:
                    os.symlink(src, dst)

    planim_step = max(0.05, z_top_planim / 100.0)
    planim_nb = int(math.ceil(z_top_planim / planim_step)) + 2
    vflags_str = (
        "true false false false false true true true false false true false false false "
        "false false false false false true false false true false false false false false "
        "false false false false false false false false false false false false false false"
    )

    xcas = f"""<!DOCTYPE fichierCas SYSTEM "mascaret-1.0.dtd">
<fichierCas>
  <parametresCas>
    <parametresGeneraux>
      <versionCode>3</versionCode>
      <code>{kernel_code}</code>
      <fichMotsCles>case.xcas</fichMotsCles>
      <dictionaire>dico.txt</dictionaire>
      <progPrincipal>princi.f</progPrincipal>
      <sauveModele>false</sauveModele>
      <fichSauvModele>case.tmp</fichSauvModele>
      <validationCode>false</validationCode>
      <typeValidation>1</typeValidation>
      <presenceCasiers>false</presenceCasiers>
      <bibliotheques>
        <bibliotheque>mascaretV5P1.a damoV3P0.a</bibliotheque>
      </bibliotheques>
    </parametresGeneraux>
    <parametresModelePhysique>
      <perteChargeConf>false</perteChargeConf>
      <compositionLits>1</compositionLits>
      <conservFrotVertical>false</conservFrotVertical>
      <elevCoteArrivFront>0.05</elevCoteArrivFront>
      <interpolLinStrickler>true</interpolLinStrickler>
      <debordement>
        <litMajeur>false</litMajeur>
        <zoneStock>false</zoneStock>
      </debordement>
    </parametresModelePhysique>
    <parametresNumeriques>
      <calcOndeSubmersion>{"true" if dam_break else "false"}</calcOndeSubmersion>
      <froudeLimCondLim>1000.0</froudeLimCondLim>
      <traitImplicitFrot>false</traitImplicitFrot>
      <hauteurEauMini>0.005</hauteurEauMini>
      <implicitNoyauTrans>false</implicitNoyauTrans>
      <optimisNoyauTrans>false</optimisNoyauTrans>
      <perteChargeAutoElargissement>false</perteChargeAutoElargissement>
      <termesNonHydrostatiques>false</termesNonHydrostatiques>
      <apportDebit>0</apportDebit>
      <attenuationConvection>false</attenuationConvection>
    </parametresNumeriques>
    <parametresTemporels>
      <pasTemps>{dt:.6f}</pasTemps>
      <tempsInit>0.0</tempsInit>
      <critereArret>1</critereArret>
      <nbPasTemps>1000000</nbPasTemps>
      <tempsMax>{t_max:.6f}</tempsMax>
      <pasTempsVar>{"true" if variable_dt else "false"}</pasTempsVar>
      <nbCourant>{cfl:.4f}</nbCourant>
      <coteMax>0.0</coteMax>
      <abscisseControle>0.0</abscisseControle>
      <biefControle>1</biefControle>
    </parametresTemporels>
    <parametresGeometrieReseau>
      <geometrie>
        <fichier>case.geo</fichier>
        <format>2</format>
        <profilsAbscAbsolu>true</profilsAbscAbsolu>
      </geometrie>
      <listeBranches>
        <nb>1</nb>
        <numeros>1</numeros>
        <abscDebut>0.0</abscDebut>
        <abscFin>{length:.6f}</abscFin>
        <numExtremDebut>1</numExtremDebut>
        <numExtremFin>2</numExtremFin>
      </listeBranches>
      <listeNoeuds>
        <nb>0</nb>
        <noeuds/>
      </listeNoeuds>
      <extrLibres>
        <nb>2</nb>
        <num>1 2</num>
        <numExtrem>1 2</numExtrem>
        <noms>
          <string>limite1</string>
          <string>limite2</string>
        </noms>
        <typeCond>1 2</typeCond>
        <numLoi>1 2</numLoi>
      </extrLibres>
    </parametresGeometrieReseau>
    <parametresConfluents>
      <nbConfluents>0</nbConfluents>
      <confluents/>
    </parametresConfluents>
    <parametresPlanimetrageMaillage>
      <methodeMaillage>5</methodeMaillage>
      <planim>
        <nbPas>{planim_nb}</nbPas>
        <nbZones>1</nbZones>
        <valeursPas>{planim_step:.4f}</valeursPas>
        <num1erProf>1</num1erProf>
        <numDerProf>2</numDerProf>
      </planim>
      <maillage>
        <modeSaisie>2</modeSaisie>
        <sauvMaillage>false</sauvMaillage>
        <maillageClavier>
          <nbSections>0</nbSections>
          <nbPlages>1</nbPlages>
          <num1erProfPlage>1</num1erProfPlage>
          <numDerProfPlage>2</numDerProfPlage>
          <pasEspacePlage>{dx:.6f}</pasEspacePlage>
          <nbZones>0</nbZones>
        </maillageClavier>
      </maillage>
    </parametresPlanimetrageMaillage>
    <parametresSingularite>
      <nbSeuils>0</nbSeuils>
    </parametresSingularite>
    <parametresApportDeversoirs/>
    <parametresCalage>
      <frottement>
        <loi>1</loi>
        <nbZone>1</nbZone>
        <numBranche>1</numBranche>
        <absDebZone>0.0</absDebZone>
        <absFinZone>{length:.6f}</absFinZone>
        <coefLitMin>{ks:.6f}</coefLitMin>
        <coefLitMaj>{ks:.6f}</coefLitMaj>
      </frottement>
      <zoneStockage>
        <nbProfils>0</nbProfils>
        <numProfil>[0]</numProfil>
        <limGauchLitMaj>[0]</limGauchLitMaj>
        <limDroitLitMaj>[0]</limDroitLitMaj>
      </zoneStockage>
    </parametresCalage>
    <parametresLoisHydrauliques>
      <nb>2</nb>
      <lois>
        <structureParametresLoi>
          <nom>loi_1_hydrogramme</nom>
          <type>1</type>
          <donnees>
            <modeEntree>1</modeEntree>
            <fichier>upstream.loi</fichier>
            <uniteTps>-0</uniteTps>
            <nbPoints>-0</nbPoints>
            <nbDebitsDifferents>-0</nbDebitsDifferents>
          </donnees>
        </structureParametresLoi>
        <structureParametresLoi>
          <nom>loi_2_limnigramme</nom>
          <type>2</type>
          <donnees>
            <modeEntree>1</modeEntree>
            <fichier>downstream.loi</fichier>
            <uniteTps>-0</uniteTps>
            <nbPoints>-0</nbPoints>
            <nbDebitsDifferents>-0</nbDebitsDifferents>
          </donnees>
        </structureParametresLoi>
      </lois>
    </parametresLoisHydrauliques>
    <parametresConditionsInitiales>
      <repriseEtude>
        <repriseCalcul>false</repriseCalcul>
      </repriseEtude>
      <ligneEau>
        <LigEauInit>false</LigEauInit>
        <modeEntree>2</modeEntree>
        <formatFichLig>1</formatFichLig>
        <nbPts>0</nbPts>
        <branche>[0]</branche>
        <abscisse>[0]</abscisse>
        <cote>[0]</cote>
        <debit>[0]</debit>
      </ligneEau>
    </parametresConditionsInitiales>
    <parametresImpressionResultats>
      <titreCalcul>venant_benchmark</titreCalcul>
      <impression>
        <impressionGeometrie>false</impressionGeometrie>
        <impressionPlanimetrage>false</impressionPlanimetrage>
        <impressionReseau>false</impressionReseau>
        <impressionLoiHydraulique>false</impressionLoiHydraulique>
        <impressionligneEauInitiale>false</impressionligneEauInitiale>
        <impressionCalcul>false</impressionCalcul>
      </impression>
      <pasStockage>
        <premPasTpsStock>1000000</premPasTpsStock>
        <pasStock>1000000</pasStock>
        <pasImpression>1000000</pasImpression>
      </pasStockage>
      <resultats>
        <fichResultat>case.opt</fichResultat>
        <postProcesseur>2</postProcesseur>
      </resultats>
      <listing>
        <fichListing>case.lis</fichListing>
      </listing>
      <fichReprise>
        <fichRepriseEcr>case.rep</fichRepriseEcr>
      </fichReprise>
      <rubens>
        <ecartInterBranch>1.0</ecartInterBranch>
      </rubens>
      <stockage>
        <option>1</option>
        <nbSite>0</nbSite>
      </stockage>
    </parametresImpressionResultats>
    <parametresVariablesCalculees>
      <variablesCalculees>false false false false false false false false false false false false false false false</variablesCalculees>
    </parametresVariablesCalculees>
    <parametresVariablesStockees>
      <variablesStockees>{vflags_str}</variablesStockees>
    </parametresVariablesStockees>
  </parametresCas>
</fichierCas>
"""
    (case_dir / "case.xcas").write_text(xcas, encoding="utf-8")


def _run_telapy_flood_one(
    args: tuple[str, float, float, float, float, float, float, float, list[float]],
) -> dict[str, Any]:
    """Run one MASCARET flood simulation in-memory via TelApy; returns timings and gauge series."""
    work_dir, z0, z1, h0, q0, dt, duration, sample_interval, gauge_xs = args
    logging.disable(logging.CRITICAL)
    masc_cls = importlib.import_module("telapy.api.masc").Mascaret

    prev_cwd = os.getcwd()
    os.chdir(work_dir)
    t_total_0 = time.perf_counter()
    masc = masc_cls()
    try:
        masc.create_mascaret(iprint=0)
        masc.import_model(
            ["case.xcas", "case.geo", "upstream.loi", "downstream.loi"],
            ["xcas", "geo", "loi", "loi"],
        )
        if masc.error != 0:
            return {"ok": False, "error": f"import_model error {masc.error}"}
        n_sect = int(masc.get_var_size("Model.X")[0])
        xs = np.array([masc.get("Model.X", i) for i in range(n_sect)], dtype=np.float64)
        z_init = np.interp(xs, [xs[0], xs[-1]], [z0 + h0, z1 + h0])
        q_init = np.full(n_sect, q0, dtype=np.float64)
        masc.init_hydro(z_init, q_init)
        if masc.error != 0:
            return {"ok": False, "error": f"init_hydro error {masc.error}"}

        gauge_idx = [int(np.argmin(np.abs(xs - gx))) for gx in gauge_xs]
        n_samples = int(round(duration / sample_interval)) + 1
        times_out = np.linspace(0.0, duration, n_samples)
        z_out = np.empty((n_samples, len(gauge_idx)), dtype=np.float64)
        q_out = np.empty((n_samples, len(gauge_idx)), dtype=np.float64)
        for j, gi in enumerate(gauge_idx):
            z_out[0, j] = float(masc.get("State.Z", gi))
            q_out[0, j] = float(masc.get("State.Q", gi))

        t_comp_0 = time.perf_counter()
        t_cur = 0.0
        for s_idx in range(1, n_samples):
            t_next = float(times_out[s_idx])
            masc.compute(t_cur, t_next, dt)
            if masc.error != 0:
                return {"ok": False, "error": f"compute error {masc.error}"}
            t_cur = t_next
            for j, gi in enumerate(gauge_idx):
                z_out[s_idx, j] = float(masc.get("State.Z", gi))
                q_out[s_idx, j] = float(masc.get("State.Q", gi))
        compute_s = time.perf_counter() - t_comp_0
        total_s = time.perf_counter() - t_total_0
        return {
            "ok": True,
            "n_sect": n_sect,
            "compute_s": compute_s,
            "total_s": total_s,
            "times": times_out,
            "stage": z_out,
            "discharge": q_out,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            masc.delete_mascaret()
        except Exception:
            pass
        os.chdir(prev_cwd)


def _run_telapy_ritter_one(args: tuple[str, float, float, float, float]) -> dict[str, Any]:
    """Run one MASCARET transcritical Ritter dam break via TelApy."""
    work_dir, x0, h_l, t_end, dt = args
    logging.disable(logging.CRITICAL)
    masc_cls = importlib.import_module("telapy.api.masc").Mascaret

    prev_cwd = os.getcwd()
    os.chdir(work_dir)
    t_total_0 = time.perf_counter()
    masc = masc_cls()
    try:
        masc.create_mascaret(iprint=0)
        masc.import_model(
            ["case.xcas", "case.geo", "upstream.loi", "downstream.loi"],
            ["xcas", "geo", "loi", "loi"],
        )
        if masc.error != 0:
            return {"ok": False, "error": f"import_model error {masc.error}"}
        n_sect = int(masc.get_var_size("Model.X")[0])
        xs = np.array([masc.get("Model.X", i) for i in range(n_sect)], dtype=np.float64)
        z_init = np.where(xs <= x0, h_l, 0.005)
        q_init = np.zeros(n_sect, dtype=np.float64)
        masc.init_hydro(z_init, q_init)
        if masc.error != 0:
            return {"ok": False, "error": f"init_hydro error {masc.error}"}

        t_comp_0 = time.perf_counter()
        masc.compute(0.0, t_end, dt)
        if masc.error != 0:
            return {"ok": False, "error": f"compute error {masc.error}"}
        compute_s = time.perf_counter() - t_comp_0
        total_s = time.perf_counter() - t_total_0
        z_end = np.array([masc.get("State.Z", i) for i in range(n_sect)], dtype=np.float64)
        return {
            "ok": True,
            "n_sect": n_sect,
            "compute_s": compute_s,
            "total_s": total_s,
            "xs": xs,
            "z_end": z_end,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            masc.delete_mascaret()
        except Exception:
            pass
        os.chdir(prev_cwd)


# ---------------------------------------------------------------------------
# EPA SWMM 5.2 writers, runner, and pure-Python binary .out reader
# ---------------------------------------------------------------------------


def _fmt_hhmmss(seconds: float) -> str:
    sec_i = int(round(seconds))
    h, rem = divmod(sec_i, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _write_swmm_inp_single(
    inp_path: Path,
    *,
    n_cells: int,
    length: float,
    z0: float,
    z1: float,
    b0: float,
    m: float,
    manning: float,
    h0: float,
    q0: float,
    inflow_times: np.ndarray,
    inflow_qs: np.ndarray,
    duration_s: float,
    routing_step_s: int,
    report_step_s: int,
    report_nodes: list[str],
    report_links: list[str],
    variable_step: float = 0.0,
    max_depth: float = 15.0,
) -> None:
    dx = length / n_cells
    end_days, end_rem = divmod(int(round(duration_s)), 86400)
    end_date = f"01/{1 + end_days:02d}/2025"
    end_time = _fmt_hhmmss(end_rem)

    junc_lines = []
    for i in range(n_cells):
        zb = z0 + (z1 - z0) * ((i * dx) / length)
        junc_lines.append(f"J{i:<10d} {zb:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")

    outfall_stage = z1 + h0
    cond_lines = []
    xsec_lines = []
    for i in range(n_cells):
        fn = f"J{i}"
        tn = f"J{i + 1}" if i + 1 < n_cells else "OUT"
        cid = f"C{i}"
        cond_lines.append(f"{cid:<10s} {fn:<10s} {tn:<10s} {dx:10.4f} {manning:8.5f} 0 0 {q0:8.4f} 0")
        if m > 0.0:
            xsec_lines.append(f"{cid:<10s} TRAPEZOIDAL {max_depth:8.3f} {b0:8.3f} {m:6.3f} {m:6.3f} 1")
        else:
            xsec_lines.append(f"{cid:<10s} RECT_OPEN   {max_depth:8.3f} {b0:8.3f} 0 0 1")

    ts_lines = []
    for t, q in zip(inflow_times, inflow_qs, strict=True):
        d_i, rem_i = divmod(int(round(float(t))), 86400)
        ts_lines.append(f"IN_Q       01/{1 + d_i:02d}/2025 {_fmt_hhmmss(rem_i)} {float(q):.6f}")

    inp = f"""[TITLE]
venant vs SWMM 5.2 matched 1D benchmark

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
MIN_SLOPE            0
ALLOW_PONDING        NO
SKIP_STEADY_STATE    NO
START_DATE           01/01/2025
START_TIME           00:00:00
REPORT_START_DATE    01/01/2025
REPORT_START_TIME    00:00:00
END_DATE             {end_date}
END_TIME             {end_time}
REPORT_STEP          {_fmt_hhmmss(report_step_s)}
ROUTING_STEP         {_fmt_hhmmss(routing_step_s)}
INERTIAL_DAMPING     NONE
NORMAL_FLOW_LIMITED  BOTH
FORCE_MAIN_EQUATION  H-W
VARIABLE_STEP        {variable_step:.2f}
LENGTHENING_STEP     0
MIN_SURFAREA         0
MAX_TRIALS           8
HEAD_TOLERANCE       0.0005
THREADS              1

[JUNCTIONS]
{chr(10).join(junc_lines)}

[OUTFALLS]
OUT        {z1:10.5f} FIXED      {outfall_stage:10.5f} NO

[CONDUITS]
{chr(10).join(cond_lines)}

[XSECTIONS]
{chr(10).join(xsec_lines)}

[INFLOWS]
J0           FLOW       IN_Q       FLOW 1.0     1.0     0.0

[TIMESERIES]
{chr(10).join(ts_lines)}

[REPORT]
INPUT      NO
CONTROLS   NO
SUBCATCHMENTS NONE
NODES      {" ".join(report_nodes) if report_nodes else "NONE"}
LINKS      {" ".join(report_links) if report_links else "NONE"}
"""
    inp_path.write_text(inp, encoding="utf-8")


def _run_swmm_one(args: tuple[str, str, str, str]) -> tuple[int, float, str]:
    swmm_bin, inp_p, rpt_p, out_p = args
    t0 = time.perf_counter()
    proc = subprocess.run(
        [swmm_bin, inp_p, rpt_p, out_p],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return proc.returncode, time.perf_counter() - t0, proc.stdout[-500:]


def _read_swmm_out(
    out_path: Path,
    target_nodes: list[str],
    target_links: list[str],
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read SWMM 5.2 binary .out directly via struct (node head, node volume, link flow)."""
    data = out_path.read_bytes()
    if len(data) < 64:
        raise RuntimeError(f"SWMM .out file too small: {out_path}")
    id_pos, obj_prop_pos, results_pos, n_periods, err_code, _magic2 = struct.unpack_from("<6i", data, len(data) - 24)
    if err_code != 0 or n_periods <= 0:
        raise RuntimeError(f"SWMM .out error_code={err_code}, n_periods={n_periods}")

    n_sub, n_nodes, n_links, _n_poll = struct.unpack_from("<4i", data, 12)
    pos = id_pos
    for _ in range(n_sub):
        (slen,) = struct.unpack_from("<i", data, pos)
        pos += 4 + slen
    node_map: dict[str, int] = {}
    for i in range(n_nodes):
        (slen,) = struct.unpack_from("<i", data, pos)
        pos += 4
        node_map[data[pos : pos + slen].decode("utf-8", errors="replace").strip()] = i
        pos += slen
    link_map: dict[str, int] = {}
    for i in range(n_links):
        (slen,) = struct.unpack_from("<i", data, pos)
        pos += 4
        link_map[data[pos : pos + slen].decode("utf-8", errors="replace").strip()] = i
        pos += slen

    off = obj_prop_pos + ((n_sub + 2) + (3 * n_nodes + 4) + (5 * n_links + 6)) * 4
    (sub_vars,) = struct.unpack_from("<i", data, off)
    off += 4 + sub_vars * 4
    (node_vars,) = struct.unpack_from("<i", data, off)
    off += 4 + node_vars * 4
    (link_vars,) = struct.unpack_from("<i", data, off)
    off += 4 + link_vars * 4
    (sys_vars,) = struct.unpack_from("<i", data, off)

    (rep_step,) = struct.unpack_from("<i", data, results_pos - 4)
    times = np.arange(1, n_periods + 1, dtype=np.float64) * float(rep_step)

    rec_floats = n_sub * sub_vars + n_nodes * node_vars + n_links * link_vars + sys_vars
    rec_bytes = 8 + rec_floats * 4
    node_base = n_sub * sub_vars
    link_base = node_base + n_nodes * node_vars

    node_heads = {nm: np.empty(n_periods, dtype=np.float64) for nm in target_nodes if nm in node_map}
    node_vols = {nm: np.empty(n_periods, dtype=np.float64) for nm in target_nodes if nm in node_map}
    link_flows = {nm: np.empty(n_periods, dtype=np.float64) for nm in target_links if nm in link_map}

    for p in range(n_periods):
        f_off = results_pos + p * rec_bytes + 8
        for nm, arr in node_heads.items():
            idx = node_map[nm]
            head_f, vol_f = struct.unpack_from("<2f", data, f_off + (node_base + idx * node_vars + 1) * 4)
            arr[p] = head_f
            node_vols[nm][p] = vol_f
        for nm, arr in link_flows.items():
            idx = link_map[nm]
            (flow_f,) = struct.unpack_from("<f", data, f_off + (link_base + idx * link_vars) * 4)
            arr[p] = flow_f

    return times, node_heads, node_vols, link_flows


def _noop(_: int) -> int:
    return 0


# ---------------------------------------------------------------------------
# MASCARET CASIER (0D floodplain storage) and 3-branch confluence helpers
# ---------------------------------------------------------------------------


def _write_mascaret_casier_file(
    path: Path,
    *,
    storage_bed_z: float,
    storage_area: float,
    height_m: float = 15.0,
) -> None:
    """Write a prismatic 1-casier elevation/area/volume table matching venant StorageCurve."""
    lines = ["CASIER Casier1"]
    for k in range(int(height_m) + 1):
        z = storage_bed_z + float(k)
        vol = storage_area * float(k)
        lines.append(f"{z:.4f} {storage_area:.2f} {vol:.2f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_mascaret_xcas_casier(
    case_dir: Path,
    *,
    length: float,
    dx: float,
    dt: float,
    t_max: float,
    ks: float,
    storage_bed_z: float,
    weir_crest_z: float,
    weir_len: float,
    weir_mu: float,
    weir_x: float,
    z_top_planim: float = 15.0,
    mascaret_data_dir: Path | None = None,
) -> None:
    """Write MASCARET REZO (code=2) case.xcas with 1 CASIER storage basin and 1 lateral weir link."""
    if mascaret_data_dir is not None:
        for helper_name in ("mascaret-1.0.dtd", "Abaques.txt", "Controle.txt"):
            src = mascaret_data_dir / helper_name
            dst = case_dir / helper_name
            if src.is_file() and not dst.exists():
                if helper_name == "Controle.txt":
                    shutil.copy2(src, dst)
                else:
                    os.symlink(src, dst)

    planim_step = max(0.05, z_top_planim / 100.0)
    planim_nb = int(math.ceil(z_top_planim / planim_step)) + 2
    vflags_str = (
        "true false false false false true true true false false true false false false "
        "false false false false false true false false true false false false false false "
        "false false false false false false false false false false false false false false"
    )

    xcas = f"""<!DOCTYPE fichierCas SYSTEM "mascaret-1.0.dtd">
<fichierCas>
  <parametresCas>
    <parametresGeneraux>
      <versionCode>3</versionCode>
      <code>2</code>
      <fichMotsCles>case.xcas</fichMotsCles>
      <dictionaire>dico.txt</dictionaire>
      <progPrincipal>princi.f</progPrincipal>
      <sauveModele>false</sauveModele>
      <fichSauvModele>case.tmp</fichSauvModele>
      <validationCode>false</validationCode>
      <typeValidation>1</typeValidation>
      <presenceCasiers>true</presenceCasiers>
      <bibliotheques>
        <bibliotheque>mascaretV5P1.a damoV3P0.a</bibliotheque>
      </bibliotheques>
    </parametresGeneraux>
    <parametresModelePhysique>
      <perteChargeConf>false</perteChargeConf>
      <compositionLits>1</compositionLits>
      <conservFrotVertical>false</conservFrotVertical>
      <elevCoteArrivFront>0.05</elevCoteArrivFront>
      <interpolLinStrickler>true</interpolLinStrickler>
      <debordement>
        <litMajeur>false</litMajeur>
        <zoneStock>false</zoneStock>
      </debordement>
    </parametresModelePhysique>
    <parametresNumeriques>
      <calcOndeSubmersion>false</calcOndeSubmersion>
      <froudeLimCondLim>1000.0</froudeLimCondLim>
      <traitImplicitFrot>false</traitImplicitFrot>
      <hauteurEauMini>0.005</hauteurEauMini>
      <implicitNoyauTrans>false</implicitNoyauTrans>
      <optimisNoyauTrans>false</optimisNoyauTrans>
      <perteChargeAutoElargissement>false</perteChargeAutoElargissement>
      <termesNonHydrostatiques>false</termesNonHydrostatiques>
      <apportDebit>0</apportDebit>
      <attenuationConvection>false</attenuationConvection>
    </parametresNumeriques>
    <parametresTemporels>
      <pasTemps>{dt:.6f}</pasTemps>
      <tempsInit>0.0</tempsInit>
      <critereArret>1</critereArret>
      <nbPasTemps>1000000</nbPasTemps>
      <tempsMax>{t_max:.6f}</tempsMax>
      <pasTempsVar>false</pasTempsVar>
      <nbCourant>0.8000</nbCourant>
      <coteMax>0.0</coteMax>
      <abscisseControle>0.0</abscisseControle>
      <biefControle>1</biefControle>
    </parametresTemporels>
    <parametresGeometrieReseau>
      <geometrie>
        <fichier>case.geo</fichier>
        <format>2</format>
        <profilsAbscAbsolu>true</profilsAbscAbsolu>
      </geometrie>
      <listeBranches>
        <nb>1</nb>
        <numeros>1</numeros>
        <abscDebut>0.0</abscDebut>
        <abscFin>{length:.6f}</abscFin>
        <numExtremDebut>1</numExtremDebut>
        <numExtremFin>2</numExtremFin>
      </listeBranches>
      <listeNoeuds>
        <nb>0</nb>
        <noeuds/>
      </listeNoeuds>
      <extrLibres>
        <nb>2</nb>
        <num>1 2</num>
        <numExtrem>1 2</numExtrem>
        <noms>
          <string>limite1</string>
          <string>limite2</string>
        </noms>
        <typeCond>1 2</typeCond>
        <numLoi>1 2</numLoi>
      </extrLibres>
    </parametresGeometrieReseau>
    <parametresConfluents>
      <nbConfluents>0</nbConfluents>
      <confluents/>
    </parametresConfluents>
    <parametresPlanimetrageMaillage>
      <methodeMaillage>5</methodeMaillage>
      <planim>
        <nbPas>{planim_nb}</nbPas>
        <nbZones>1</nbZones>
        <valeursPas>{planim_step:.4f}</valeursPas>
        <num1erProf>1</num1erProf>
        <numDerProf>2</numDerProf>
      </planim>
      <maillage>
        <modeSaisie>2</modeSaisie>
        <sauvMaillage>false</sauvMaillage>
        <maillageClavier>
          <nbSections>0</nbSections>
          <nbPlages>1</nbPlages>
          <num1erProfPlage>1</num1erProfPlage>
          <numDerProfPlage>2</numDerProfPlage>
          <pasEspacePlage>{dx:.6f}</pasEspacePlage>
          <nbZones>0</nbZones>
        </maillageClavier>
      </maillage>
    </parametresPlanimetrageMaillage>
    <parametresSingularite>
      <nbSeuils>0</nbSeuils>
    </parametresSingularite>
    <parametresCasier>
      <nbCasiers>1</nbCasiers>
      <optionPlanimetrage>1</optionPlanimetrage>
      <optionCalcul>1</optionCalcul>
      <fichierGeomCasiers>casier</fichierGeomCasiers>
      <cotesInitiale>{storage_bed_z:.6f}</cotesInitiale>
      <liaisons>
        <nbLiaisons>1</nbLiaisons>
        <types>1</types>
        <nature>1</nature>
        <cote>{weir_crest_z:.6f}</cote>
        <largeur>{weir_len:.6f}</largeur>
        <longueur>-1.0</longueur>
        <rugosite>-1.0</rugosite>
        <section>-1.0</section>
        <coefPerteCharge>-1.0</coefPerteCharge>
        <coefDebitSeuil>{weir_mu:.6f}</coefDebitSeuil>
        <coefActivation>0.2</coefActivation>
        <coefDebitOrifice>-1.0</coefDebitOrifice>
        <typeOrifice>-1</typeOrifice>
        <numCasierOrigine>1</numCasierOrigine>
        <numCasierFin>-1</numCasierFin>
        <numBiefAssocie>1</numBiefAssocie>
        <abscBief>{weir_x:.6f}</abscBief>
      </liaisons>
    </parametresCasier>
    <parametresApportDeversoirs/>
    <parametresCalage>
      <frottement>
        <loi>1</loi>
        <nbZone>1</nbZone>
        <numBranche>1</numBranche>
        <absDebZone>0.0</absDebZone>
        <absFinZone>{length:.6f}</absFinZone>
        <coefLitMin>{ks:.6f}</coefLitMin>
        <coefLitMaj>{ks:.6f}</coefLitMaj>
      </frottement>
      <zoneStockage>
        <nbProfils>0</nbProfils>
        <numProfil>[0]</numProfil>
        <limGauchLitMaj>[0]</limGauchLitMaj>
        <limDroitLitMaj>[0]</limDroitLitMaj>
      </zoneStockage>
    </parametresCalage>
    <parametresLoisHydrauliques>
      <nb>2</nb>
      <lois>
        <structureParametresLoi>
          <nom>loi_1_hydrogramme</nom>
          <type>1</type>
          <donnees>
            <modeEntree>1</modeEntree>
            <fichier>upstream.loi</fichier>
            <uniteTps>-0</uniteTps>
            <nbPoints>-0</nbPoints>
            <nbDebitsDifferents>-0</nbDebitsDifferents>
          </donnees>
        </structureParametresLoi>
        <structureParametresLoi>
          <nom>loi_2_limnigramme</nom>
          <type>2</type>
          <donnees>
            <modeEntree>1</modeEntree>
            <fichier>downstream.loi</fichier>
            <uniteTps>-0</uniteTps>
            <nbPoints>-0</nbPoints>
            <nbDebitsDifferents>-0</nbDebitsDifferents>
          </donnees>
        </structureParametresLoi>
      </lois>
    </parametresLoisHydrauliques>
    <parametresConditionsInitiales>
      <repriseEtude>
        <repriseCalcul>false</repriseCalcul>
      </repriseEtude>
      <ligneEau>
        <LigEauInit>false</LigEauInit>
        <modeEntree>2</modeEntree>
        <formatFichLig>1</formatFichLig>
        <nbPts>0</nbPts>
        <branche>[0]</branche>
        <abscisse>[0]</abscisse>
        <cote>[0]</cote>
        <debit>[0]</debit>
      </ligneEau>
    </parametresConditionsInitiales>
    <parametresImpressionResultats>
      <titreCalcul>venant_casier_benchmark</titreCalcul>
      <impression>
        <impressionGeometrie>false</impressionGeometrie>
        <impressionPlanimetrage>false</impressionPlanimetrage>
        <impressionReseau>false</impressionReseau>
        <impressionLoiHydraulique>false</impressionLoiHydraulique>
        <impressionligneEauInitiale>false</impressionligneEauInitiale>
        <impressionCalcul>false</impressionCalcul>
      </impression>
      <pasStockage>
        <premPasTpsStock>1000000</premPasTpsStock>
        <pasStock>1000000</pasStock>
        <pasImpression>1000000</pasImpression>
      </pasStockage>
      <resultats>
        <fichResultat>case.opt</fichResultat>
        <postProcesseur>2</postProcesseur>
      </resultats>
      <listing>
        <fichListing>case.lis</fichListing>
      </listing>
      <fichReprise>
        <fichRepriseEcr>case.rep</fichRepriseEcr>
      </fichReprise>
      <rubens>
        <ecartInterBranch>1.0</ecartInterBranch>
      </rubens>
      <stockage>
        <option>1</option>
        <nbSite>0</nbSite>
      </stockage>
      <casier>
        <resultatCasier>case.cas_opt</resultatCasier>
        <listingCasier>case.cas_lis</listingCasier>
        <resultatLiaison>case.liai_opt</resultatLiaison>
        <listingLiaison>case.liai_lis</listingLiaison>
      </casier>
    </parametresImpressionResultats>
    <parametresVariablesCalculees>
      <variablesCalculees>false false false false false false false false false false false false false false false</variablesCalculees>
    </parametresVariablesCalculees>
    <parametresVariablesStockees>
      <variablesStockees>{vflags_str}</variablesStockees>
    </parametresVariablesStockees>
  </parametresCas>
</fichierCas>
"""
    (case_dir / "case.xcas").write_text(xcas, encoding="utf-8")


def _run_telapy_casier_one(
    args: tuple[str, float, float, float, float, float, float, float, float],
) -> dict[str, Any]:
    """Run one MASCARET REZO + CASIER storage simulation via TelApy."""
    work_dir, z0, z1, h0, q0, dt, duration, sample_interval, weir_x = args
    logging.disable(logging.CRITICAL)
    masc_cls = importlib.import_module("telapy.api.masc").Mascaret

    prev_cwd = os.getcwd()
    os.chdir(work_dir)
    t_total_0 = time.perf_counter()
    masc = masc_cls()
    try:
        masc.create_mascaret(iprint=0)
        masc.import_model(
            ["case.xcas", "case.geo", "upstream.loi", "downstream.loi", "casier"],
            ["xcas", "geo", "loi", "loi", "casier"],
        )
        if masc.error != 0:
            return {"ok": False, "error": f"import_model error {masc.error}"}
        n_sect = int(masc.get_var_size("Model.X")[0])
        xs = np.array([masc.get("Model.X", i) for i in range(n_sect)], dtype=np.float64)
        z_init = np.interp(xs, [xs[0], xs[-1]], [z0 + h0, z1 + h0])
        q_init = np.full(n_sect, q0, dtype=np.float64)
        masc.init_hydro(z_init, q_init)
        if masc.error != 0:
            return {"ok": False, "error": f"init_hydro error {masc.error}"}

        weir_idx = int(np.argmin(np.abs(xs - weir_x)))
        n_samples = int(round(duration / sample_interval)) + 1
        times_out = np.linspace(0.0, duration, n_samples)
        river_z = np.empty(n_samples, dtype=np.float64)
        polder_z = np.empty(n_samples, dtype=np.float64)
        polder_v = np.empty(n_samples, dtype=np.float64)
        river_z[0] = float(masc.get("State.Z", weir_idx))
        polder_z[0] = float(masc.get("State.StoArea.Level", 0))
        polder_v[0] = float(masc.get("State.StoArea.Volume", 0))

        t_comp_0 = time.perf_counter()
        t_cur = 0.0
        for s_idx in range(1, n_samples):
            t_next = float(times_out[s_idx])
            masc.compute(t_cur, t_next, dt)
            if masc.error != 0:
                return {"ok": False, "error": f"compute error {masc.error}"}
            t_cur = t_next
            river_z[s_idx] = float(masc.get("State.Z", weir_idx))
            polder_z[s_idx] = float(masc.get("State.StoArea.Level", 0))
            polder_v[s_idx] = float(masc.get("State.StoArea.Volume", 0))
        compute_s = time.perf_counter() - t_comp_0
        total_s = time.perf_counter() - t_total_0
        return {
            "ok": True,
            "n_sect": n_sect,
            "compute_s": compute_s,
            "total_s": total_s,
            "times": times_out,
            "river_z": river_z,
            "polder_z": polder_z,
            "polder_v": polder_v,
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        try:
            masc.delete_mascaret()
        except Exception:
            pass
        os.chdir(prev_cwd)


def _write_swmm_confluence_inp(
    inp_path: Path,
    *,
    n_up: int,
    n_trib: int,
    n_dn: int,
    l_up: float,
    l_trib: float,
    l_dn: float,
    z_up0: float,
    z_trib0: float,
    z_junc: float,
    z_dn1: float,
    b_up: float,
    b_trib: float,
    b_dn: float,
    m: float,
    manning: float,
    h0: float,
    q_up0: float,
    q_trib0: float,
    inflow_times: np.ndarray,
    q_up_vals: np.ndarray,
    q_trib_vals: np.ndarray,
    duration_s: float,
    routing_step_s: int,
    report_step_s: int,
    report_nodes: list[str],
    report_links: list[str],
) -> None:
    """Write a 3-branch Y-confluence SWMM 5.2 dynamic-wave input file."""
    dx_up = l_up / n_up
    dx_trib = l_trib / n_trib
    dx_dn = l_dn / n_dn
    end_days, end_rem = divmod(int(round(duration_s)), 86400)
    end_date = f"01/{1 + end_days:02d}/2025"
    end_time = _fmt_hhmmss(end_rem)
    max_depth = 15.0

    junc_lines: list[str] = []
    cond_lines: list[str] = []
    xsec_lines: list[str] = []

    for i in range(n_up):
        zb = z_up0 + (z_junc - z_up0) * ((i * dx_up) / l_up)
        junc_lines.append(f"U{i:<9d} {zb:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")
    for i in range(n_trib):
        zb = z_trib0 + (z_junc - z_trib0) * ((i * dx_trib) / l_trib)
        junc_lines.append(f"T{i:<9d} {zb:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")
    junc_lines.append(f"JUNC       {z_junc:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")
    for i in range(1, n_dn):
        zb = z_junc + (z_dn1 - z_junc) * ((i * dx_dn) / l_dn)
        junc_lines.append(f"D{i:<9d} {zb:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")

    for i in range(n_up):
        fn = f"U{i}"
        tn = f"U{i + 1}" if i + 1 < n_up else "JUNC"
        cid = f"CU{i}"
        cond_lines.append(f"{cid:<10s} {fn:<10s} {tn:<10s} {dx_up:10.4f} {manning:8.5f} 0 0 {q_up0:8.4f} 0")
        xsec_lines.append(f"{cid:<10s} TRAPEZOIDAL {max_depth:8.3f} {b_up:8.3f} {m:6.3f} {m:6.3f} 1")
    for i in range(n_trib):
        fn = f"T{i}"
        tn = f"T{i + 1}" if i + 1 < n_trib else "JUNC"
        cid = f"CT{i}"
        cond_lines.append(f"{cid:<10s} {fn:<10s} {tn:<10s} {dx_trib:10.4f} {manning:8.5f} 0 0 {q_trib0:8.4f} 0")
        xsec_lines.append(f"{cid:<10s} TRAPEZOIDAL {max_depth:8.3f} {b_trib:8.3f} {m:6.3f} {m:6.3f} 1")
    q_dn0 = q_up0 + q_trib0
    for i in range(n_dn):
        fn = "JUNC" if i == 0 else f"D{i}"
        tn = f"D{i + 1}" if i + 1 < n_dn else "OUT"
        cid = f"CD{i}"
        cond_lines.append(f"{cid:<10s} {fn:<10s} {tn:<10s} {dx_dn:10.4f} {manning:8.5f} 0 0 {q_dn0:8.4f} 0")
        xsec_lines.append(f"{cid:<10s} TRAPEZOIDAL {max_depth:8.3f} {b_dn:8.3f} {m:6.3f} {m:6.3f} 1")

    ts_lines: list[str] = []
    for t, q in zip(inflow_times, q_up_vals, strict=True):
        d_i, rem_i = divmod(int(round(float(t))), 86400)
        ts_lines.append(f"IN_UP      01/{1 + d_i:02d}/2025 {_fmt_hhmmss(rem_i)} {float(q):.6f}")
    for t, q in zip(inflow_times, q_trib_vals, strict=True):
        d_i, rem_i = divmod(int(round(float(t))), 86400)
        ts_lines.append(f"IN_TRIB    01/{1 + d_i:02d}/2025 {_fmt_hhmmss(rem_i)} {float(q):.6f}")

    inp = f"""[TITLE]
venant vs MASCARET vs SWMM 5.2 3-branch confluence

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
MIN_SLOPE            0
ALLOW_PONDING        NO
SKIP_STEADY_STATE    NO
START_DATE           01/01/2025
START_TIME           00:00:00
REPORT_START_DATE    01/01/2025
REPORT_START_TIME    00:00:00
END_DATE             {end_date}
END_TIME             {end_time}
REPORT_STEP          {_fmt_hhmmss(report_step_s)}
ROUTING_STEP         {_fmt_hhmmss(routing_step_s)}
INERTIAL_DAMPING     NONE
NORMAL_FLOW_LIMITED  BOTH
FORCE_MAIN_EQUATION  H-W
VARIABLE_STEP        0.00
LENGTHENING_STEP     0
MIN_SURFAREA         0
MAX_TRIALS           8
HEAD_TOLERANCE       0.0005
THREADS              1

[JUNCTIONS]
{chr(10).join(junc_lines)}

[OUTFALLS]
OUT        {z_dn1:10.5f} FIXED      {z_dn1 + h0:10.5f} NO

[CONDUITS]
{chr(10).join(cond_lines)}

[XSECTIONS]
{chr(10).join(xsec_lines)}

[INFLOWS]
U0         FLOW         IN_UP    FLOW 1.0   1.0 0.0
T0         FLOW         IN_TRIB  FLOW 1.0   1.0 0.0

[TIMESERIES]
{chr(10).join(ts_lines)}

[REPORT]
INPUT      NO
CONTROLS   NO
SUBCATCHMENTS NONE
NODES      {" ".join(report_nodes) if report_nodes else "NONE"}
LINKS      {" ".join(report_links) if report_links else "NONE"}
"""
    inp_path.write_text(inp, encoding="utf-8")


# ---------------------------------------------------------------------------
# Experiment 1: 40 km Flood Wave (Scaling + 64-Member Ensemble)
# ---------------------------------------------------------------------------


def run_exp1_flood_1d(
    *,
    mascaret_data_dir: Path | None,
    swmm_bin: Path,
    work_root: Path,
    smoke: bool,
    has_cuda: bool,
    workers: int,
    metal_only: bool = False,
) -> dict[str, Any]:
    length = 40_000.0
    z0, z1 = 10.0, 2.0
    s0 = (z0 - z1) / length
    b0, m_slope = 50.0, 2.0
    n_base = 0.030
    q0, q_amp, q_start, q_dur = 150.0, 450.0, 1800.0, 14_400.0
    duration = 43_200.0
    sample_interval = 600.0
    h0 = _normal_depth_trapezoid(q0, b0, m_slope, s0, n_base)
    gauge_xs = [20_000.0, 36_000.0]

    # Fine-grid venant FP64 reference (N=6400 on CUDA-FP64 or N=1600 on smoke CPU)
    ref_n = 1600 if smoke else 6400
    ref_dx = length / ref_n
    ref_bed = z0 + (z1 - z0) * ((np.arange(ref_n) + 0.5) * ref_dx / length)
    ref_net = venant.Network()
    ref_net.add_reach(
        "main",
        dx=length / ref_n,
        bed=ref_bed,
        width=b0,
        side_slope=m_slope,
        manning=n_base,
        initial_stage=ref_bed + h0,
        initial_discharge=q0,
    )
    ref_net.add_pulse_boundary("main", "left", "discharge", base=q0, amplitude=q_amp, start=q_start, duration=q_dur)
    ref_net.add_pulse_boundary("main", "right", "stage", base=z1 + h0)
    ref_net.add_gauge("mid", "main", gauge_xs[0])
    ref_net.add_gauge("dn", "main", gauge_xs[1])
    ref_res = ref_net.solve(
        duration=duration,
        sample_interval=sample_interval,
        backend="cuda-fp64" if has_cuda else "cpu",
        scheme="second",
    )
    ref_times = ref_res.times
    ref_mid_z = ref_res.stage[:, 0]
    ref_mid_q = ref_res.discharge[:, 0]

    n_list = [100] if smoke else [100, 400, 1600]
    repeats = 1 if smoke else 3
    ens_members = 4 if smoke else 64
    ens_ns = [100] if smoke else [400, 1600]
    rng = np.random.default_rng(12345)
    manning_scales = rng.uniform(0.80, 1.25, size=ens_members)

    inflow_t = np.linspace(0.0, duration, 721)
    inflow_q = _quartic_pulse(inflow_t, q0, q_amp, q_start, q_dur)
    stage_t = np.array([0.0, duration])
    stage_z = np.array([z1 + h0, z1 + h0])

    single_rows: list[dict[str, Any]] = []
    ens_rows: list[dict[str, Any]] = []

    for n_cells in n_list:
        dx = length / n_cells
        bed = z0 + (z1 - z0) * ((np.arange(n_cells) + 0.5) * dx / length)
        net = venant.Network()
        net.add_reach(
            "main",
            dx=dx,
            bed=bed,
            width=b0,
            side_slope=m_slope,
            manning=n_base,
            initial_stage=bed + h0,
            initial_discharge=q0,
        )
        net.add_pulse_boundary("main", "left", "discharge", base=q0, amplitude=q_amp, start=q_start, duration=q_dur)
        net.add_pulse_boundary("main", "right", "stage", base=z1 + h0)
        net.add_gauge("mid", "main", gauge_xs[0])
        net.add_gauge("dn", "main", gauge_xs[1])

        # --- venant single runs ---
        backends: list[tuple[venant.Backend, venant.Scheme]]
        if metal_only:
            backends = [("metal", "second"), ("metal", "first")]
        else:
            backends = [("cpu", "second"), ("cpu", "first")]
            if has_cuda:
                backends = [("cuda", "second"), ("cuda", "first")] + backends
        for bk, sch in backends:
            if bk in ("cuda", "metal"):
                _ = net.solve(duration=duration, sample_interval=sample_interval, backend=bk, scheme=sch)
            times_r = []
            res = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = net.solve(
                    duration=duration,
                    sample_interval=sample_interval,
                    backend=bk,
                    scheme=sch,
                    cpu_threads=1 if bk == "cpu" else 0,
                )
                times_r.append(time.perf_counter() - t0)
            assert res is not None
            single_rows.append(
                {
                    "solver": f"venant_{bk}_{sch}",
                    "cells": n_cells,
                    "wall_median_s": statistics.median(times_r),
                    "gpu_s": res.gpu_seconds,
                    "steps": res.steps,
                    "mid_stage_rmse_m": _rmse(res.stage[:, 0], ref_mid_z),
                    "mid_q_rmse_m3s": _rmse(res.discharge[:, 0], ref_mid_q),
                    "mid_peak_stage_m": float(np.max(res.stage[:, 0])),
                    "mid_peak_q_m3s": float(np.max(res.discharge[:, 0])),
                }
            )

        if metal_only:
            continue

        # --- MASCARET v9.1.1 (TelApy in-memory) single runs: REZO dt=60/10 & Transcritical CFL=0.8 ---
        masc_configs = [
            ("mascaret_rezo_dt60", 2, 60.0, False),
            ("mascaret_rezo_dt10", 2, 10.0, False),
            ("mascaret_trans_cfl08", 3, 1.0, True),
        ]
        for label, kcode, mdt, var_dt in masc_configs:
            cdir = work_root / f"exp1_n{n_cells}_{label}"
            cdir.mkdir(parents=True, exist_ok=True)
            _write_mascaret_geo_single(cdir / "case.geo", length, z0, z1, b0, m_slope)
            _write_mascaret_loi(cdir / "upstream.loi", "loi_1_hydrogramme", inflow_t, inflow_q, "Debit")
            _write_mascaret_loi(cdir / "downstream.loi", "loi_2_limnigramme", stage_t, stage_z, "Cote")
            _write_mascaret_xcas_single(
                cdir,
                kernel_code=kcode,
                length=length,
                dx=dx,
                dt=mdt,
                t_max=duration,
                variable_dt=var_dt,
                cfl=0.8,
                ks=1.0 / n_base,
                mascaret_data_dir=mascaret_data_dir,
            )
            comp_ts, tot_ts = [], []
            last_out: dict[str, Any] = {}
            for _ in range(repeats):
                last_out = _run_telapy_flood_one((str(cdir), z0, z1, h0, q0, mdt, duration, sample_interval, gauge_xs))
                if not last_out.get("ok"):
                    break
                comp_ts.append(float(last_out["compute_s"]))
                tot_ts.append(float(last_out["total_s"]))
            if not last_out.get("ok"):
                single_rows.append({"solver": label, "cells": n_cells, "error": last_out.get("error", "failed")})
                continue
            mz = np.asarray(last_out["stage"])[:, 0]
            mq = np.asarray(last_out["discharge"])[:, 0]
            single_rows.append(
                {
                    "solver": label,
                    "cells": n_cells,
                    "n_sect": int(last_out["n_sect"]),
                    "wall_median_s": statistics.median(tot_ts),
                    "compute_median_s": statistics.median(comp_ts),
                    "mid_stage_rmse_m": _rmse(mz, ref_mid_z),
                    "mid_q_rmse_m3s": _rmse(mq, ref_mid_q),
                    "mid_peak_stage_m": float(np.max(mz)),
                    "mid_peak_q_m3s": float(np.max(mq)),
                }
            )

        # --- SWMM 5.2 single runs ---
        mid_node = f"J{n_cells // 2}"
        dn_node = f"J{int(round(0.9 * n_cells))}"
        mid_link = f"C{n_cells // 2}"
        dn_link = f"C{int(round(0.9 * n_cells))}"
        for label, r_step in (("swmm52_dt60", 60), ("swmm52_dt15", 15), ("swmm52_dt5", 5)):
            cdir = work_root / f"exp1_n{n_cells}_{label}"
            cdir.mkdir(parents=True, exist_ok=True)
            inp_p, rpt_p, out_p = cdir / "case.inp", cdir / "case.rpt", cdir / "case.out"
            _write_swmm_inp_single(
                inp_p,
                n_cells=n_cells,
                length=length,
                z0=z0,
                z1=z1,
                b0=b0,
                m=m_slope,
                manning=n_base,
                h0=h0,
                q0=q0,
                inflow_times=inflow_t,
                inflow_qs=inflow_q,
                duration_s=duration,
                routing_step_s=r_step,
                report_step_s=int(sample_interval),
                report_nodes=[mid_node, dn_node],
                report_links=[mid_link, dn_link],
            )
            times_r = []
            rc, out_txt = 0, ""
            for _ in range(repeats):
                rc, dt_w, out_txt = _run_swmm_one((str(swmm_bin), str(inp_p), str(rpt_p), str(out_p)))
                times_r.append(dt_w)
            if rc != 0 or not out_p.is_file():
                single_rows.append({"solver": label, "cells": n_cells, "error": f"rc={rc}: {out_txt}"})
                continue
            st_t, node_heads, _, link_flows = _read_swmm_out(out_p, [mid_node, dn_node], [mid_link, dn_link])
            interp_z = np.interp(ref_times, st_t, node_heads[mid_node])
            interp_q = np.interp(ref_times, st_t, link_flows[mid_link])
            single_rows.append(
                {
                    "solver": label,
                    "cells": n_cells,
                    "wall_median_s": statistics.median(times_r),
                    "mid_stage_rmse_m": _rmse(interp_z, ref_mid_z),
                    "mid_q_rmse_m3s": _rmse(interp_q, ref_mid_q),
                    "mid_peak_stage_m": float(np.max(interp_z)),
                    "mid_peak_q_m3s": float(np.max(interp_q)),
                }
            )

    # --- 64-member (or 4-member smoke) Ensemble Benchmarks ---
    for n_cells in ens_ns:
        dx = length / n_cells
        bed = z0 + (z1 - z0) * ((np.arange(n_cells) + 0.5) * dx / length)
        net = venant.Network()
        net.add_reach(
            "main",
            dx=dx,
            bed=bed,
            width=b0,
            side_slope=m_slope,
            manning=n_base,
            initial_stage=bed + h0,
            initial_discharge=q0,
        )
        net.add_pulse_boundary("main", "left", "discharge", base=q0, amplitude=q_amp, start=q_start, duration=q_dur)
        net.add_pulse_boundary("main", "right", "stage", base=z1 + h0)
        net.add_gauge("mid", "main", gauge_xs[0])
        net.add_gauge("dn", "main", gauge_xs[1])
        params = {"run_id": [f"m{i:02d}" for i in range(ens_members)], "manning_scale": manning_scales}

        # venant GPU packed
        gpu_bk: venant.Backend | None = "metal" if metal_only else ("cuda" if has_cuda else None)
        if gpu_bk is not None:
            for sch in ("second", "first"):
                _ = venant.sweep_ensemble(
                    net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk, scheme=sch
                )
                t0 = time.perf_counter()
                ens = venant.sweep_ensemble(
                    net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk, scheme=sch
                )
                wall_s = time.perf_counter() - t0
                ens_rows.append(
                    {
                        "solver": f"venant_{gpu_bk}_{sch}_packed",
                        "cells": n_cells,
                        "members": ens_members,
                        "wall_s": wall_s,
                        "gpu_s": ens.gpu_seconds,
                        "ms_per_run": wall_s * 1e3 / ens_members,
                    }
                )
        if metal_only:
            continue

        # venant CPU native multi-worker ensemble
        mp_ctx = multiprocessing.get_context("spawn")
        t0 = time.perf_counter()
        ens_cpu = venant.sweep_ensemble(
            net,
            params,
            duration=duration,
            sample_interval=sample_interval,
            backend="cpu",
            scheme="second",
            cpu_threads=workers,
        )
        wall_s = time.perf_counter() - t0
        ens_rows.append(
            {
                "solver": f"venant_cpu_{workers}w_second",
                "cells": n_cells,
                "members": ens_members,
                "wall_s": wall_s,
                "ms_per_run": wall_s * 1e3 / ens_members,
                "device": ens_cpu.device,
            }
        )

        # MASCARET TelApy 32-proc ensembles (pre-stage files & pre-warm spawn pool before timing!)
        for label, kcode, mdt, var_dt in (
            ("mascaret_rezo_dt60", 2, 60.0, False),
            ("mascaret_rezo_dt10", 2, 10.0, False),
            ("mascaret_trans_cfl08", 3, 1.0, True),
        ):
            job_args = []
            for idx, sc in enumerate(manning_scales):
                cdir = work_root / f"ens1_n{n_cells}_{label}" / f"m{idx:02d}"
                cdir.mkdir(parents=True, exist_ok=True)
                _write_mascaret_geo_single(cdir / "case.geo", length, z0, z1, b0, m_slope)
                _write_mascaret_loi(cdir / "upstream.loi", "loi_1_hydrogramme", inflow_t, inflow_q, "Debit")
                _write_mascaret_loi(cdir / "downstream.loi", "loi_2_limnigramme", stage_t, stage_z, "Cote")
                _write_mascaret_xcas_single(
                    cdir,
                    kernel_code=kcode,
                    length=length,
                    dx=dx,
                    dt=mdt,
                    t_max=duration,
                    variable_dt=var_dt,
                    cfl=0.8,
                    ks=1.0 / float(n_base * sc),
                    mascaret_data_dir=mascaret_data_dir,
                )
                job_args.append((str(cdir), z0, z1, h0, q0, mdt, duration, sample_interval, gauge_xs))
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                list(ex.map(_noop, range(workers)))
                t0 = time.perf_counter()
                outs = list(ex.map(_run_telapy_flood_one, job_args))
                wall_s = time.perf_counter() - t0
            n_fail = sum(1 for o in outs if not o.get("ok"))
            comp_sum = sum(float(o.get("compute_s", 0.0)) for o in outs if o.get("ok"))
            ens_rows.append(
                {
                    "solver": f"{label}_{workers}p_telapy",
                    "cells": n_cells,
                    "members": ens_members,
                    "wall_s": wall_s,
                    "ms_per_run": wall_s * 1e3 / ens_members,
                    "sum_compute_core_s": comp_sum,
                    "failures": n_fail,
                }
            )

        # SWMM 5.2 32-proc ensembles (pre-stage .inp & pre-warm spawn pool before timing!)
        mid_node_e = f"J{n_cells // 2}"
        dn_node_e = f"J{int(round(0.9 * n_cells))}"
        mid_link_e = f"C{n_cells // 2}"
        dn_link_e = f"C{int(round(0.9 * n_cells))}"
        for label, r_step in (("swmm52_dt60", 60), ("swmm52_dt15", 15)):
            job_args_s = []
            for idx, sc in enumerate(manning_scales):
                cdir = work_root / f"ens1_n{n_cells}_{label}" / f"m{idx:02d}"
                cdir.mkdir(parents=True, exist_ok=True)
                inp_p, rpt_p, out_p = cdir / "case.inp", cdir / "case.rpt", cdir / "case.out"
                _write_swmm_inp_single(
                    inp_p,
                    n_cells=n_cells,
                    length=length,
                    z0=z0,
                    z1=z1,
                    b0=b0,
                    m=m_slope,
                    manning=float(n_base * sc),
                    h0=h0,
                    q0=q0,
                    inflow_times=inflow_t,
                    inflow_qs=inflow_q,
                    duration_s=duration,
                    routing_step_s=r_step,
                    report_step_s=int(sample_interval),
                    report_nodes=[mid_node_e, dn_node_e],
                    report_links=[mid_link_e, dn_link_e],
                )
                job_args_s.append((str(swmm_bin), str(inp_p), str(rpt_p), str(out_p)))
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                list(ex.map(_noop, range(workers)))
                t0 = time.perf_counter()
                outs_s = list(ex.map(_run_swmm_one, job_args_s))
                wall_s = time.perf_counter() - t0
            n_fail = sum(1 for rc, _, _ in outs_s if rc != 0)
            ens_rows.append(
                {
                    "solver": f"{label}_{workers}p",
                    "cells": n_cells,
                    "members": ens_members,
                    "wall_s": wall_s,
                    "ms_per_run": wall_s * 1e3 / ens_members,
                    "failures": n_fail,
                }
            )

    return {
        "ref_mid_peak_stage_m": float(np.max(ref_mid_z)),
        "ref_mid_peak_q_m3s": float(np.max(ref_mid_q)),
        "normal_depth_h0_m": h0,
        "single_runs": single_rows,
        "ensembles": ens_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 2: Transcritical Dry-Bed Dam Break (Ritter Analytical Solution)
# ---------------------------------------------------------------------------


def run_exp2_ritter(
    *,
    mascaret_data_dir: Path | None,
    work_root: Path,
    smoke: bool,
    has_cuda: bool,
    metal_only: bool = False,
) -> dict[str, Any]:
    length = 1000.0
    x0 = 500.0
    h_l = 4.0
    t_end = 20.0
    n_list = [200] if smoke else [200, 1000, 4000]
    repeats = 1 if smoke else 3
    rows: list[dict[str, Any]] = []

    for n_cells in n_list:
        dx = length / n_cells
        xs = (np.arange(n_cells) + 0.5) * dx
        h_exact, _ = _ritter_exact(xs, t_end, x0=x0, h_l=h_l)

        init_stage = np.where(xs < x0, h_l, 0.0)
        net = venant.Network()
        net.add_reach("r", dx=dx, bed=0.0, width=1.0, side_slope=0.0, manning=0.0, initial_stage=init_stage)
        net.add_wall("r", "left")
        net.add_wall("r", "right")
        net.add_gauge("mid", "r", 500.0)

        backends: list[tuple[venant.Backend, venant.Scheme]]
        if metal_only:
            backends = [("metal", "first"), ("metal", "second")]
        else:
            backends = [("cpu", "first"), ("cpu", "second")]
            if has_cuda:
                backends = [("cuda", "first"), ("cuda", "second")] + backends
        for bk, sch in backends:
            if bk in ("cuda", "metal"):
                _ = net.solve(duration=t_end, sample_interval=t_end, backend=bk, scheme=sch)
            ts = []
            res = None
            for _ in range(repeats):
                t0 = time.perf_counter()
                res = net.solve(
                    duration=t_end,
                    sample_interval=t_end,
                    backend=bk,
                    scheme=sch,
                    cpu_threads=1 if bk == "cpu" else 0,
                )
                ts.append(time.perf_counter() - t0)
            assert res is not None
            rows.append(
                {
                    "solver": f"venant_{bk}_{sch}",
                    "cells": n_cells,
                    "wall_median_s": statistics.median(ts),
                    "gpu_s": res.gpu_seconds,
                    "steps": res.steps,
                    "depth_rmse_m": _rmse(res.final_area, h_exact),
                }
            )
        if metal_only:
            continue

        # MASCARET Transcritical finite-volume (code=3, frictionless K_s=1e6, h_R=0.005 m min depth)
        cdir = work_root / f"exp2_n{n_cells}_mascaret_trans"
        cdir.mkdir(parents=True, exist_ok=True)
        _write_mascaret_geo_single(cdir / "case.geo", length, 0.0, 0.0, 1.0, 0.0, bank_height=6.0)
        _write_mascaret_loi(
            cdir / "upstream.loi", "loi_1_hydrogramme", np.array([0.0, 100.0]), np.array([0.0, 0.0]), "Debit"
        )
        _write_mascaret_loi(
            cdir / "downstream.loi", "loi_2_limnigramme", np.array([0.0, 100.0]), np.array([0.005, 0.005]), "Cote"
        )
        _write_mascaret_xcas_single(
            cdir,
            kernel_code=3,
            length=length,
            dx=dx,
            dt=0.05,
            t_max=t_end,
            variable_dt=True,
            cfl=0.8,
            ks=1e6,
            z_top_planim=6.0,
            mascaret_data_dir=mascaret_data_dir,
            dam_break=False,
        )
        comp_ts, tot_ts = [], []
        last_out: dict[str, Any] = {}
        for _ in range(repeats):
            last_out = _run_telapy_ritter_one((str(cdir), x0, h_l, t_end, 0.05))
            if not last_out.get("ok"):
                break
            comp_ts.append(float(last_out["compute_s"]))
            tot_ts.append(float(last_out["total_s"]))
        if not last_out.get("ok"):
            rows.append({"solver": "mascaret_trans_cfl08", "cells": n_cells, "error": last_out.get("error", "failed")})
        else:
            mxs = np.asarray(last_out["xs"])
            mz = np.asarray(last_out["z_end"])
            h_ex_m, _ = _ritter_exact(mxs, t_end, x0=x0, h_l=h_l)
            rows.append(
                {
                    "solver": "mascaret_trans_cfl08",
                    "cells": n_cells,
                    "n_sect": int(last_out["n_sect"]),
                    "wall_median_s": statistics.median(tot_ts),
                    "compute_median_s": statistics.median(comp_ts),
                    "depth_rmse_m": _rmse(mz, h_ex_m),
                }
            )

    return {"runs": rows}


# ---------------------------------------------------------------------------
# Experiment 3: Lateral Overflow Weir + 0D Floodplain Storage (venant v0.3 vs SWMM 5.2)
# ---------------------------------------------------------------------------


def _write_swmm_weir_storage_inp(
    inp_path: Path,
    *,
    n_cells: int,
    length: float,
    z0: float,
    z1: float,
    b0: float,
    m: float,
    manning: float,
    h0: float,
    q0: float,
    inflow_times: np.ndarray,
    inflow_qs: np.ndarray,
    weir_cell: int,
    weir_crest_z: float,
    weir_len: float,
    weir_cw: float,
    storage_area: float,
    storage_bed_z: float,
    duration_s: float,
    routing_step_s: int,
    report_step_s: int,
    report_nodes: list[str],
    report_links: list[str],
) -> None:
    dx = length / n_cells
    end_days, end_rem = divmod(int(round(duration_s)), 86400)
    end_date = f"01/{1 + end_days:02d}/2025"
    end_time = _fmt_hhmmss(end_rem)
    max_depth = 15.0

    junc_lines = []
    for i in range(n_cells):
        zb = z0 + (z1 - z0) * ((i * dx) / length)
        junc_lines.append(f"J{i:<10d} {zb:10.5f} {max_depth:8.3f} {h0:8.5f} 0 0")
    outfall_stage = z1 + h0
    cond_lines = []
    xsec_lines = []
    for i in range(n_cells):
        fn = f"J{i}"
        tn = f"J{i + 1}" if i + 1 < n_cells else "OUT"
        cid = f"C{i}"
        cond_lines.append(f"{cid:<10s} {fn:<10s} {tn:<10s} {dx:10.4f} {manning:8.5f} 0 0 {q0:8.4f} 0")
        xsec_lines.append(f"{cid:<10s} TRAPEZOIDAL {max_depth:8.3f} {b0:8.3f} {m:6.3f} {m:6.3f} 1")

    zb_weir = z0 + (z1 - z0) * ((weir_cell * dx) / length)
    weir_offset = weir_crest_z - zb_weir
    ts_lines = []
    for t, q in zip(inflow_times, inflow_qs, strict=True):
        d_i, rem_i = divmod(int(round(float(t))), 86400)
        ts_lines.append(f"IN_Q       01/{1 + d_i:02d}/2025 {_fmt_hhmmss(rem_i)} {float(q):.6f}")

    inp = f"""[TITLE]
venant v0.3 vs SWMM 5.2 lateral weir + floodplain storage

[OPTIONS]
FLOW_UNITS           CMS
INFILTRATION         HORTON
FLOW_ROUTING         DYNWAVE
LINK_OFFSETS         DEPTH
MIN_SLOPE            0
ALLOW_PONDING        NO
SKIP_STEADY_STATE    NO
START_DATE           01/01/2025
START_TIME           00:00:00
REPORT_START_DATE    01/01/2025
REPORT_START_TIME    00:00:00
END_DATE             {end_date}
END_TIME             {end_time}
REPORT_STEP          {_fmt_hhmmss(report_step_s)}
ROUTING_STEP         {_fmt_hhmmss(routing_step_s)}
INERTIAL_DAMPING     NONE
NORMAL_FLOW_LIMITED  BOTH
FORCE_MAIN_EQUATION  H-W
VARIABLE_STEP        0.00
MIN_SURFAREA         0
MAX_TRIALS           8
HEAD_TOLERANCE       0.0005
THREADS              1

[JUNCTIONS]
{chr(10).join(junc_lines)}

[OUTFALLS]
OUT        {z1:10.5f} FIXED      {outfall_stage:10.5f} NO

[STORAGE]
POLDER     {storage_bed_z:10.5f} 15.0     0.0       FUNCTIONAL  0            0      {storage_area:.1f}

[CONDUITS]
{chr(10).join(cond_lines)}

[WEIRS]
LEVEE      J{weir_cell:<10d} POLDER   TRANSVERSE {weir_offset:10.5f} {weir_cw:.4f}  NO    0      0        NO

[XSECTIONS]
{chr(10).join(xsec_lines)}
LEVEE      RECT_OPEN    5.0      {weir_len:8.3f} 0 0 1

[INFLOWS]
J0         FLOW         IN_Q     FLOW 1.0   1.0 0.0

[TIMESERIES]
{chr(10).join(ts_lines)}

[REPORT]
INPUT      NO
CONTROLS   NO
SUBCATCHMENTS NONE
NODES      {" ".join(report_nodes) if report_nodes else "NONE"}
LINKS      {" ".join(report_links) if report_links else "NONE"}
"""
    inp_path.write_text(inp, encoding="utf-8")


def run_exp3_weir_storage(
    *,
    mascaret_data_dir: Path | None,
    swmm_bin: Path,
    work_root: Path,
    smoke: bool,
    has_cuda: bool,
    workers: int,
    metal_only: bool = False,
) -> dict[str, Any]:
    length = 10_000.0
    n_cells = 100
    dx = length / n_cells
    z0, z1 = 4.0, 2.0
    s0 = (z0 - z1) / length
    b0, m_slope = 40.0, 2.0
    n_base = 0.030
    q0, q_amp, q_start, q_dur = 100.0, 450.0, 600.0, 10_800.0
    duration = 21_600.0
    sample_interval = 300.0
    h0 = _normal_depth_trapezoid(q0, b0, m_slope, s0, n_base)

    weir_cell = 50
    weir_x = (weir_cell + 0.5) * dx
    zb_weir = z0 + (z1 - z0) * (weir_x / length)
    weir_crest_z = zb_weir + h0 + 0.80
    weir_len = 100.0
    weir_cw = 1.70
    weir_cd_venant = weir_cw / ((2.0 / 3.0) * math.sqrt(2.0 * G))
    storage_area = 1.0e6
    storage_bed_z = zb_weir - 1.0

    bed = z0 + (z1 - z0) * ((np.arange(n_cells) + 0.5) * dx / length)
    curve = venant.StorageCurve(
        elevations=np.array([storage_bed_z, storage_bed_z + 15.0]),
        volumes=np.array([0.0, storage_area * 15.0]),
    )
    net = venant.Network()
    net.add_reach(
        "main",
        dx=dx,
        bed=bed,
        width=b0,
        side_slope=m_slope,
        manning=n_base,
        initial_stage=bed + h0,
        initial_discharge=q0,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=q0, amplitude=q_amp, start=q_start, duration=q_dur)
    net.add_pulse_boundary("main", "right", "stage", base=z1 + h0)
    net.add_storage_cell("polder", curve=curve, initial_volume=0.0)
    net.add_levee_link(
        "main",
        "polder",
        crest=weir_crest_z,
        length=weir_len,
        distance_m=weir_x,
        kind="weir",
        discharge_coeff=weir_cd_venant,
        name="levee",
    )
    net.add_gauge("at_levee", "main", weir_x)
    net.add_gauge("outlet", "main", length - dx)

    ens_members = 4 if smoke else 64
    rng = np.random.default_rng(777)
    manning_scales = rng.uniform(0.80, 1.25, size=ens_members)
    params = {"run_id": [f"m{i:02d}" for i in range(ens_members)], "manning_scale": manning_scales}

    res_cpu = net.solve(
        duration=duration, sample_interval=sample_interval, backend="cpu", scheme="second", cpu_threads=1
    )
    v_polder_stage = res_cpu.storage_stage[:, 0]
    v_polder_vol = res_cpu.storage_volume[:, 0]

    single_rows: list[dict[str, Any]] = []
    ens_rows: list[dict[str, Any]] = []
    exp3_backends: list[venant.Backend] = ["metal"] if metal_only else (["cuda", "cpu"] if has_cuda else ["cpu"])
    for bk in exp3_backends:
        if bk in ("cuda", "metal"):
            _ = net.solve(duration=duration, sample_interval=sample_interval, backend=bk, scheme="second")
        t0 = time.perf_counter()
        res = net.solve(
            duration=duration,
            sample_interval=sample_interval,
            backend=bk,
            scheme="second",
            cpu_threads=1 if bk == "cpu" else 0,
        )
        wall_s = time.perf_counter() - t0
        single_rows.append(
            {
                "solver": f"venant_{bk}_second",
                "wall_s": wall_s,
                "gpu_s": res.gpu_seconds,
                "polder_peak_stage_m": float(np.max(res.storage_stage[:, 0])),
                "polder_peak_vol_m3": float(np.max(res.storage_volume[:, 0])),
                "levee_river_peak_stage_m": float(np.max(res.stage[:, 0])),
            }
        )

    gpu_bk3: venant.Backend | None = "metal" if metal_only else ("cuda" if has_cuda else None)
    if gpu_bk3 is not None:
        _ = venant.sweep_ensemble(
            net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk3, scheme="second"
        )
        t0 = time.perf_counter()
        ens = venant.sweep_ensemble(
            net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk3, scheme="second"
        )
        wall_s = time.perf_counter() - t0
        ens_rows.append(
            {
                "solver": f"venant_{gpu_bk3}_second_packed",
                "members": ens_members,
                "wall_s": wall_s,
                "gpu_s": ens.gpu_seconds,
                "ms_per_run": wall_s * 1e3 / ens_members,
            }
        )
    if metal_only:
        return {
            "venant_polder_peak_vol_m3": float(np.max(v_polder_vol)),
            "single_runs": single_rows,
            "ensembles": ens_rows,
        }

    mp_ctx = multiprocessing.get_context("spawn")
    t0 = time.perf_counter()
    ens_cpu3 = venant.sweep_ensemble(
        net,
        params,
        duration=duration,
        sample_interval=sample_interval,
        backend="cpu",
        scheme="second",
        cpu_threads=workers,
    )
    wall_s = time.perf_counter() - t0
    ens_rows.append(
        {
            "solver": f"venant_cpu_{workers}w_second",
            "members": ens_members,
            "wall_s": wall_s,
            "ms_per_run": wall_s * 1e3 / ens_members,
            "device": ens_cpu3.device,
        }
    )

    inflow_t = np.linspace(0.0, duration, 361)
    inflow_q = _quartic_pulse(inflow_t, q0, q_amp, q_start, q_dur)
    stage_t = np.array([0.0, duration])
    stage_z = np.array([z1 + h0, z1 + h0])

    # --- MASCARET v9.1.1 CASIER (REZO dt=10 s, matched weir mu = C_w / sqrt(2g)) ---
    weir_mu_mascaret = weir_cw / math.sqrt(2.0 * G)
    mcdir = work_root / "exp3_mascaret_casier_single"
    mcdir.mkdir(parents=True, exist_ok=True)
    _write_mascaret_geo_single(mcdir / "case.geo", length, z0, z1, b0, m_slope)
    _write_mascaret_loi(mcdir / "upstream.loi", "loi_1_hydrogramme", inflow_t, inflow_q, "Debit")
    _write_mascaret_loi(mcdir / "downstream.loi", "loi_2_limnigramme", stage_t, stage_z, "Cote")
    _write_mascaret_casier_file(mcdir / "casier", storage_bed_z=storage_bed_z, storage_area=storage_area)
    _write_mascaret_xcas_casier(
        mcdir,
        length=length,
        dx=dx,
        dt=10.0,
        t_max=duration,
        ks=1.0 / n_base,
        storage_bed_z=storage_bed_z,
        weir_crest_z=weir_crest_z,
        weir_len=weir_len,
        weir_mu=weir_mu_mascaret,
        weir_x=weir_x,
        mascaret_data_dir=mascaret_data_dir,
    )
    mc_out = _run_telapy_casier_one((str(mcdir), z0, z1, h0, q0, 10.0, duration, sample_interval, weir_x))
    if mc_out.get("ok"):
        mpz = np.asarray(mc_out["polder_z"])
        mpv = np.asarray(mc_out["polder_v"])
        mrz = np.asarray(mc_out["river_z"])
        single_rows.append(
            {
                "solver": "mascaret_casier_dt10",
                "wall_s": float(mc_out["total_s"]),
                "compute_s": float(mc_out["compute_s"]),
                "polder_peak_stage_m": float(np.max(mpz)),
                "polder_peak_vol_m3": float(np.max(mpv)),
                "levee_river_peak_stage_m": float(np.max(mrz)),
                "polder_stage_rmse_vs_venant_m": _rmse(mpz, v_polder_stage),
                "river_stage_rmse_vs_venant_m": _rmse(mrz, res_cpu.stage[:, 0]),
            }
        )
    else:
        single_rows.append({"solver": "mascaret_casier_dt10", "error": mc_out.get("error", "failed")})

    mc_jobs = []
    for idx, sc in enumerate(manning_scales):
        edir = work_root / "exp3_mascaret_casier_ens" / f"m{idx:02d}"
        edir.mkdir(parents=True, exist_ok=True)
        _write_mascaret_geo_single(edir / "case.geo", length, z0, z1, b0, m_slope)
        _write_mascaret_loi(edir / "upstream.loi", "loi_1_hydrogramme", inflow_t, inflow_q, "Debit")
        _write_mascaret_loi(edir / "downstream.loi", "loi_2_limnigramme", stage_t, stage_z, "Cote")
        _write_mascaret_casier_file(edir / "casier", storage_bed_z=storage_bed_z, storage_area=storage_area)
        _write_mascaret_xcas_casier(
            edir,
            length=length,
            dx=dx,
            dt=10.0,
            t_max=duration,
            ks=1.0 / float(n_base * sc),
            storage_bed_z=storage_bed_z,
            weir_crest_z=weir_crest_z,
            weir_len=weir_len,
            weir_mu=weir_mu_mascaret,
            weir_x=weir_x,
            mascaret_data_dir=mascaret_data_dir,
        )
        mc_jobs.append((str(edir), z0, z1, h0, q0, 10.0, duration, sample_interval, weir_x))
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        list(ex.map(_noop, range(workers)))
        t0 = time.perf_counter()
        mc_outs = list(ex.map(_run_telapy_casier_one, mc_jobs))
        wall_s = time.perf_counter() - t0
    ens_rows.append(
        {
            "solver": f"mascaret_casier_dt10_{workers}p_telapy",
            "members": ens_members,
            "wall_s": wall_s,
            "ms_per_run": wall_s * 1e3 / ens_members,
            "sum_compute_core_s": sum(float(o.get("compute_s", 0.0)) for o in mc_outs if o.get("ok")),
            "failures": sum(1 for o in mc_outs if not o.get("ok")),
        }
    )
    cdir = work_root / "exp3_swmm_single"
    cdir.mkdir(parents=True, exist_ok=True)
    inp_p, rpt_p, out_p = cdir / "case.inp", cdir / "case.rpt", cdir / "case.out"
    _write_swmm_weir_storage_inp(
        inp_p,
        n_cells=n_cells,
        length=length,
        z0=z0,
        z1=z1,
        b0=b0,
        m=m_slope,
        manning=n_base,
        h0=h0,
        q0=q0,
        inflow_times=inflow_t,
        inflow_qs=inflow_q,
        weir_cell=weir_cell,
        weir_crest_z=weir_crest_z,
        weir_len=weir_len,
        weir_cw=weir_cw,
        storage_area=storage_area,
        storage_bed_z=storage_bed_z,
        duration_s=duration,
        routing_step_s=10,
        report_step_s=int(sample_interval),
        report_nodes=["POLDER", f"J{weir_cell}"],
        report_links=[],
    )
    rc, dt_w, out_txt = _run_swmm_one((str(swmm_bin), str(inp_p), str(rpt_p), str(out_p)))
    if rc == 0 and out_p.is_file():
        st_t, node_heads, node_vols, _ = _read_swmm_out(out_p, ["POLDER", f"J{weir_cell}"], [])
        interp_pz = np.interp(res_cpu.times, st_t, node_heads["POLDER"])
        interp_rz = np.interp(res_cpu.times, st_t, node_heads[f"J{weir_cell}"])
        polder_vol_swmm = float(np.max(node_vols["POLDER"]))
        single_rows.append(
            {
                "solver": "swmm52_dt10",
                "wall_s": dt_w,
                "polder_peak_stage_m": float(np.max(interp_pz)),
                "polder_peak_vol_m3": polder_vol_swmm,
                "levee_river_peak_stage_m": float(np.max(interp_rz)),
                "polder_stage_rmse_vs_venant_m": _rmse(interp_pz, v_polder_stage),
                "river_stage_rmse_vs_venant_m": _rmse(interp_rz, res_cpu.stage[:, 0]),
            }
        )
    else:
        single_rows.append({"solver": "swmm52_dt10", "error": f"rc={rc}: {out_txt}"})

    s_jobs = []
    for idx, sc in enumerate(manning_scales):
        edir = work_root / "exp3_swmm_ens" / f"m{idx:02d}"
        edir.mkdir(parents=True, exist_ok=True)
        ip, rp, op = edir / "case.inp", edir / "case.rpt", edir / "case.out"
        _write_swmm_weir_storage_inp(
            ip,
            n_cells=n_cells,
            length=length,
            z0=z0,
            z1=z1,
            b0=b0,
            m=m_slope,
            manning=float(n_base * sc),
            h0=h0,
            q0=q0,
            inflow_times=inflow_t,
            inflow_qs=inflow_q,
            weir_cell=weir_cell,
            weir_crest_z=weir_crest_z,
            weir_len=weir_len,
            weir_cw=weir_cw,
            storage_area=storage_area,
            storage_bed_z=storage_bed_z,
            duration_s=duration,
            routing_step_s=10,
            report_step_s=int(sample_interval),
            report_nodes=["POLDER", f"J{weir_cell}"],
            report_links=[],
        )
        s_jobs.append((str(swmm_bin), str(ip), str(rp), str(op)))
    mp_ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
        list(ex.map(_noop, range(workers)))
        t0 = time.perf_counter()
        s_outs = list(ex.map(_run_swmm_one, s_jobs))
        wall_s = time.perf_counter() - t0
    ens_rows.append(
        {
            "solver": f"swmm52_dt10_{workers}p",
            "members": ens_members,
            "wall_s": wall_s,
            "ms_per_run": wall_s * 1e3 / ens_members,
            "failures": sum(1 for r, _, _ in s_outs if r != 0),
        }
    )

    return {
        "venant_polder_peak_vol_m3": float(np.max(v_polder_vol)),
        "single_runs": single_rows,
        "ensembles": ens_rows,
    }


# ---------------------------------------------------------------------------
# Experiment 4: 3-Branch River Confluence (Y-Junction: venant vs SWMM 5.2)
# ---------------------------------------------------------------------------


def run_exp4_confluence(
    *,
    swmm_bin: Path,
    work_root: Path,
    smoke: bool,
    has_cuda: bool,
    workers: int,
    metal_only: bool = False,
) -> dict[str, Any]:
    l_up, l_trib, l_dn = 10_000.0, 10_000.0, 15_000.0
    dx = 100.0
    n_up, n_trib, n_dn = int(l_up / dx), int(l_trib / dx), int(l_dn / dx)
    z_up0, z_trib0, z_junc, z_dn1 = 6.0, 6.0, 4.0, 1.0
    s0 = 2.0e-4
    b_up, b_trib, b_dn = 40.0, 20.0, 60.0
    m_slope = 2.0
    n_base = 0.030

    q_up0, q_up_amp, q_up_start, q_up_dur = 120.0, 300.0, 1200.0, 10_800.0
    q_trib0, q_trib_amp, q_trib_start, q_trib_dur = 60.0, 220.0, 3600.0, 10_800.0
    q_dn0 = q_up0 + q_trib0
    duration = 36_000.0
    sample_interval = 600.0
    h0 = _normal_depth_trapezoid(q_dn0, b_dn, m_slope, s0, n_base)

    def _build_net(scale_n: int) -> venant.Network:
        dxi = dx / scale_n
        nu, nt, nd = n_up * scale_n, n_trib * scale_n, n_dn * scale_n
        bed_up = z_up0 + (z_junc - z_up0) * ((np.arange(nu) + 0.5) * dxi / l_up)
        bed_tr = z_trib0 + (z_junc - z_trib0) * ((np.arange(nt) + 0.5) * dxi / l_trib)
        bed_dn = z_junc + (z_dn1 - z_junc) * ((np.arange(nd) + 0.5) * dxi / l_dn)
        net_i = venant.Network()
        net_i.add_reach(
            "main_up",
            dx=dxi,
            bed=bed_up,
            width=b_up,
            side_slope=m_slope,
            manning=n_base,
            initial_stage=bed_up + h0,
            initial_discharge=q_up0,
        )
        net_i.add_reach(
            "trib",
            dx=dxi,
            bed=bed_tr,
            width=b_trib,
            side_slope=m_slope,
            manning=n_base,
            initial_stage=bed_tr + h0,
            initial_discharge=q_trib0,
        )
        net_i.add_reach(
            "main_dn",
            dx=dxi,
            bed=bed_dn,
            width=b_dn,
            side_slope=m_slope,
            manning=n_base,
            initial_stage=bed_dn + h0,
            initial_discharge=q_dn0,
        )
        net_i.add_junction("main_up", "right", "trib", "right", "main_dn", "left")
        net_i.add_pulse_boundary(
            "main_up", "left", "discharge", base=q_up0, amplitude=q_up_amp, start=q_up_start, duration=q_up_dur
        )
        net_i.add_pulse_boundary(
            "trib", "left", "discharge", base=q_trib0, amplitude=q_trib_amp, start=q_trib_start, duration=q_trib_dur
        )
        net_i.add_pulse_boundary("main_dn", "right", "stage", base=z_dn1 + h0)
        net_i.add_gauge("up_8km", "main_up", 8000.0)
        net_i.add_gauge("trib_8km", "trib", 8000.0)
        net_i.add_gauge("dn_5km", "main_dn", 5000.0)
        return net_i

    # Fine-grid 4x reference (1400 cells) on CUDA-FP64 (or 2x CPU in smoke)
    ref_net = _build_net(2 if smoke else 4)
    ref_res = ref_net.solve(
        duration=duration,
        sample_interval=sample_interval,
        backend="cuda-fp64" if has_cuda else "cpu",
        scheme="second",
    )
    ref_times = ref_res.times
    ref_dn_z = ref_res.stage[:, 2]
    ref_dn_q = ref_res.discharge[:, 2]

    net = _build_net(1)
    repeats = 1 if smoke else 3
    ens_members = 4 if smoke else 64
    rng = np.random.default_rng(2026)
    manning_scales = rng.uniform(0.80, 1.25, size=ens_members)
    params = {"run_id": [f"m{i:02d}" for i in range(ens_members)], "manning_scale": manning_scales}

    single_rows: list[dict[str, Any]] = []
    ens_rows: list[dict[str, Any]] = []

    exp4_backends: list[venant.Backend] = ["metal"] if metal_only else (["cuda", "cpu"] if has_cuda else ["cpu"])
    for bk in exp4_backends:
        if bk in ("cuda", "metal"):
            _ = net.solve(duration=duration, sample_interval=sample_interval, backend=bk, scheme="second")
        ts = []
        res = None
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = net.solve(
                duration=duration,
                sample_interval=sample_interval,
                backend=bk,
                scheme="second",
                cpu_threads=1 if bk == "cpu" else 0,
            )
            ts.append(time.perf_counter() - t0)
        assert res is not None
        single_rows.append(
            {
                "solver": f"venant_{bk}_second",
                "cells": n_up + n_trib + n_dn,
                "wall_median_s": statistics.median(ts),
                "gpu_s": res.gpu_seconds,
                "steps": res.steps,
                "dn_stage_rmse_m": _rmse(res.stage[:, 2], ref_dn_z),
                "dn_q_rmse_m3s": _rmse(res.discharge[:, 2], ref_dn_q),
                "dn_peak_stage_m": float(np.max(res.stage[:, 2])),
                "dn_peak_q_m3s": float(np.max(res.discharge[:, 2])),
            }
        )

    gpu_bk4: venant.Backend | None = "metal" if metal_only else ("cuda" if has_cuda else None)
    if gpu_bk4 is not None:
        _ = venant.sweep_ensemble(
            net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk4, scheme="second"
        )
        t0 = time.perf_counter()
        ens_cu = venant.sweep_ensemble(
            net, params, duration=duration, sample_interval=sample_interval, backend=gpu_bk4, scheme="second"
        )
        wall_s = time.perf_counter() - t0
        ens_rows.append(
            {
                "solver": f"venant_{gpu_bk4}_second_packed",
                "cells": n_up + n_trib + n_dn,
                "members": ens_members,
                "wall_s": wall_s,
                "gpu_s": ens_cu.gpu_seconds,
                "ms_per_run": wall_s * 1e3 / ens_members,
            }
        )
    if metal_only:
        return {
            "ref_dn_peak_stage_m": float(np.max(ref_dn_z)),
            "ref_dn_peak_q_m3s": float(np.max(ref_dn_q)),
            "single_runs": single_rows,
            "ensembles": ens_rows,
        }

    t0 = time.perf_counter()
    ens_cpu = venant.sweep_ensemble(
        net,
        params,
        duration=duration,
        sample_interval=sample_interval,
        backend="cpu",
        scheme="second",
        cpu_threads=workers,
    )
    wall_s = time.perf_counter() - t0
    ens_rows.append(
        {
            "solver": f"venant_cpu_{workers}w_second",
            "cells": n_up + n_trib + n_dn,
            "members": ens_members,
            "wall_s": wall_s,
            "ms_per_run": wall_s * 1e3 / ens_members,
            "device": ens_cpu.device,
        }
    )

    # --- SWMM 5.2 3-branch confluence (dt=15 s & dt=5 s) ---
    inflow_t = np.linspace(0.0, duration, 601)
    q_up_vals = _quartic_pulse(inflow_t, q_up0, q_up_amp, q_up_start, q_up_dur)
    q_trib_vals = _quartic_pulse(inflow_t, q_trib0, q_trib_amp, q_trib_start, q_trib_dur)
    mp_ctx = multiprocessing.get_context("spawn")
    dn_node, dn_link = "D50", "CD50"
    for label, r_step in (("swmm52_dt15", 15), ("swmm52_dt5", 5)):
        cdir = work_root / f"exp4_{label}"
        cdir.mkdir(parents=True, exist_ok=True)
        inp_p, rpt_p, out_p = cdir / "case.inp", cdir / "case.rpt", cdir / "case.out"
        _write_swmm_confluence_inp(
            inp_p,
            n_up=n_up,
            n_trib=n_trib,
            n_dn=n_dn,
            l_up=l_up,
            l_trib=l_trib,
            l_dn=l_dn,
            z_up0=z_up0,
            z_trib0=z_trib0,
            z_junc=z_junc,
            z_dn1=z_dn1,
            b_up=b_up,
            b_trib=b_trib,
            b_dn=b_dn,
            m=m_slope,
            manning=n_base,
            h0=h0,
            q_up0=q_up0,
            q_trib0=q_trib0,
            inflow_times=inflow_t,
            q_up_vals=q_up_vals,
            q_trib_vals=q_trib_vals,
            duration_s=duration,
            routing_step_s=r_step,
            report_step_s=int(sample_interval),
            report_nodes=["U80", "T80", dn_node],
            report_links=[dn_link],
        )
        ts = []
        rc, out_txt = 0, ""
        for _ in range(repeats):
            rc, dt_w, out_txt = _run_swmm_one((str(swmm_bin), str(inp_p), str(rpt_p), str(out_p)))
            ts.append(dt_w)
        if rc != 0 or not out_p.is_file():
            single_rows.append({"solver": label, "cells": n_up + n_trib + n_dn, "error": f"rc={rc}: {out_txt}"})
        else:
            st_t, node_heads, _, link_flows = _read_swmm_out(out_p, [dn_node], [dn_link])
            interp_z = np.interp(ref_times, st_t, node_heads[dn_node])
            interp_q = np.interp(ref_times, st_t, link_flows[dn_link])
            single_rows.append(
                {
                    "solver": label,
                    "cells": n_up + n_trib + n_dn,
                    "wall_median_s": statistics.median(ts),
                    "dn_stage_rmse_m": _rmse(interp_z, ref_dn_z),
                    "dn_q_rmse_m3s": _rmse(interp_q, ref_dn_q),
                    "dn_peak_stage_m": float(np.max(interp_z)),
                    "dn_peak_q_m3s": float(np.max(interp_q)),
                }
            )

        if r_step == 15:
            s_jobs = []
            for idx, sc in enumerate(manning_scales):
                edir = work_root / f"exp4_ens_{label}" / f"m{idx:02d}"
                edir.mkdir(parents=True, exist_ok=True)
                ip, rp, op = edir / "case.inp", edir / "case.rpt", edir / "case.out"
                _write_swmm_confluence_inp(
                    ip,
                    n_up=n_up,
                    n_trib=n_trib,
                    n_dn=n_dn,
                    l_up=l_up,
                    l_trib=l_trib,
                    l_dn=l_dn,
                    z_up0=z_up0,
                    z_trib0=z_trib0,
                    z_junc=z_junc,
                    z_dn1=z_dn1,
                    b_up=b_up,
                    b_trib=b_trib,
                    b_dn=b_dn,
                    m=m_slope,
                    manning=float(n_base * sc),
                    h0=h0,
                    q_up0=q_up0,
                    q_trib0=q_trib0,
                    inflow_times=inflow_t,
                    q_up_vals=q_up_vals,
                    q_trib_vals=q_trib_vals,
                    duration_s=duration,
                    routing_step_s=r_step,
                    report_step_s=int(sample_interval),
                    report_nodes=["U80", "T80", dn_node],
                    report_links=[dn_link],
                )
                s_jobs.append((str(swmm_bin), str(ip), str(rp), str(op)))
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as ex:
                list(ex.map(_noop, range(workers)))
                t0 = time.perf_counter()
                s_outs = list(ex.map(_run_swmm_one, s_jobs))
                wall_s = time.perf_counter() - t0
            ens_rows.append(
                {
                    "solver": f"{label}_{workers}p",
                    "cells": n_up + n_trib + n_dn,
                    "members": ens_members,
                    "wall_s": wall_s,
                    "ms_per_run": wall_s * 1e3 / ens_members,
                    "failures": sum(1 for r, _, _ in s_outs if r != 0),
                }
            )

    return {
        "ref_dn_peak_stage_m": float(np.max(ref_dn_z)),
        "ref_dn_peak_q_m3s": float(np.max(ref_dn_q)),
        "single_runs": single_rows,
        "ensembles": ens_rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run matched venant vs MASCARET (TelApy) vs SWMM 5.2 benchmarks.")
    parser.add_argument("--mascaret-data-dir", type=Path, default=Path(os.environ.get("VENANT_MASCARET_DATA_DIR", "")))
    parser.add_argument("--swmm-bin", type=Path, default=Path(os.environ.get("VENANT_SWMM_BIN", "")))
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--metal-only", action="store_true", help="Run venant Metal-only pass (Exps 1-4) on Apple Silicon."
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.metal_only and not args.swmm_bin.is_file():
        raise FileNotFoundError(f"SWMM binary not found: {args.swmm_bin}")

    has_cuda = False
    metal_device = ""
    if args.metal_only:
        tnet = venant.Network()
        tnet.add_reach("t", cells=4, dx=25.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0)
        tnet.add_wall("t", "left")
        tnet.add_wall("t", "right")
        tnet.add_gauge("g", "t", 50.0)
        tres = tnet.solve(duration=10.0, sample_interval=10.0, backend="metal", scheme="first")
        metal_device = tres.device
    else:
        try:
            has_cuda = venant.resolve_backend("cuda", cell_count=1000) == "cuda"
            tnet = venant.Network()
            tnet.add_reach("t", cells=4, dx=25.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0)
            tnet.add_wall("t", "left")
            tnet.add_wall("t", "right")
            tnet.add_gauge("g", "t", 50.0)
            tnet.solve(duration=10.0, sample_interval=10.0, backend="cuda", scheme="first")
        except Exception:
            has_cuda = False

    work_root = Path(tempfile.mkdtemp(prefix="venant_comp_bench_"))
    try:
        out: dict[str, Any] = {
            "smoke": args.smoke,
            "workers": args.workers,
            "has_cuda": has_cuda,
            "metal_only": args.metal_only,
            "metal_device": metal_device,
            "venant_version": venant.__version__,
            "mascaret_data_dir": str(args.mascaret_data_dir),
            "swmm_bin": str(args.swmm_bin),
        }
        print("=== Exp 1: 40 km flood wave (scaling + 64-member ensemble) ===", flush=True)
        out["exp1_flood_1d"] = run_exp1_flood_1d(
            mascaret_data_dir=args.mascaret_data_dir if args.mascaret_data_dir.is_dir() else None,
            swmm_bin=args.swmm_bin,
            work_root=work_root,
            smoke=args.smoke,
            has_cuda=has_cuda,
            workers=args.workers,
            metal_only=args.metal_only,
        )
        print("=== Exp 2: Ritter dam break (MASCARET transcritical vs venant) ===", flush=True)
        out["exp2_ritter"] = run_exp2_ritter(
            mascaret_data_dir=args.mascaret_data_dir if args.mascaret_data_dir.is_dir() else None,
            work_root=work_root,
            smoke=args.smoke,
            has_cuda=has_cuda,
            metal_only=args.metal_only,
        )
        print(
            "=== Exp 3: Lateral weir + 0D floodplain storage (venant v0.3 vs MASCARET CASIER vs SWMM 5.2) ===",
            flush=True,
        )
        out["exp3_weir_storage"] = run_exp3_weir_storage(
            mascaret_data_dir=args.mascaret_data_dir if args.mascaret_data_dir.is_dir() else None,
            swmm_bin=args.swmm_bin,
            work_root=work_root,
            smoke=args.smoke,
            has_cuda=has_cuda,
            workers=args.workers,
            metal_only=args.metal_only,
        )
        print("=== Exp 4: 3-branch confluence (venant vs SWMM 5.2) ===", flush=True)
        out["exp4_confluence"] = run_exp4_confluence(
            swmm_bin=args.swmm_bin,
            work_root=work_root,
            smoke=args.smoke,
            has_cuda=has_cuda,
            workers=args.workers,
            metal_only=args.metal_only,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = args.output.with_suffix(".tmp")
        tmp_out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        tmp_out.replace(args.output)
        print(f"Wrote benchmark results to {args.output}", flush=True)
    finally:
        shutil.rmtree(work_root, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
