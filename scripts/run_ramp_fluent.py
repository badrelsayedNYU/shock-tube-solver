"""Laminar compression ramps in Fluent 2026 R1 Student (2-D, density-based, AUSM, PyFluent 0.45, Windows). In progress.

    python scripts/export_ramp_mesh.py --out-dir WORK/meshes
    python scripts/run_ramp_fluent.py WORK selftest            checks that need no Fluent
    python scripts/run_ramp_fluent.py WORK run carter medium   one case, resumes from its newest checkpoint
    python scripts/run_ramp_fluent.py WORK run holden fine 61000 5e-4
                                                               same, up to 61,000 iterations, until the separation and
                                                               reattachment points move less than 5e-4 L in 2,000
    python scripts/run_ramp_fluent.py WORK all                 every case that has no result yet

Setup and stop rule: verification/fluent_ramp/SETUP.md. Results go to WORK/runs/<case>_<level>.
The published runs used these functions from three local files. The `holden` runs reached the default limit
(21,000 iterations) unsettled and were continued as in the second `run` line.
This file has only been self-tested and replayed on the saved run histories; it has not been run in Fluent itself.

CPU guard: the temperature is read every 10 s from the ACPI zone "hptz". Two readings at 85 C save the case, close Fluent
and restart it with one process fewer. A PC without that sensor needs its own read_temp().
"""
import warnings; warnings.filterwarnings("ignore", message=".*deprecated.*")
import csv, ctypes, glob, json, os, re, subprocess, sys, threading, time

import numpy as np

ROOT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.getcwd()
MESHES, RUNS, STATE = os.path.join(ROOT, "meshes"), os.path.join(ROOT, "runs"), os.path.join(ROOT, "state.json")
HOT, COOL = 85.0, 75.0
K_EXPR = "2.39406e-2 [W m^-1 K^-1]*(StaticTemperature/273.11 [K])^1.5*(383.67 [K])/(StaticTemperature+110.56 [K])"
FLUENT_PROC = re.compile(r"^(fluent|cx\d|fl\d|fl_mpi|mpiexec|hydra)", re.I)
FIRST, SECOND = "first-order-upwind", "second-order-upwind"
# (scheme, Courant number, up to iteration)
PLAN = {"carter": [(FIRST, 1, 200), (FIRST, 2, 500), (FIRST, 5, 2000), (SECOND, 5, 5000), (SECOND, 10, 10000)],
        "holden": [(FIRST, 0.5, 500), (FIRST, 1, 1500), (FIRST, 2, 4000), (SECOND, 2, 8000), (SECOND, 5, 16000)]}
ORDER = [(c, l) for c in ("carter", "holden") for l in ("coarse", "medium", "fine")]
BATCH, LOOK, SAVE, WIN, EXTRA = 50, 500, 1000, 2000, 5000
MSG = "Divergence detected"          # Fluent's own temporary Courant reduction, counted, not a failure


def fluent_procs():
    out = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
    rows = [l.split('","') for l in out.splitlines() if l]
    return {int(r[1]): r[0].strip('"') for r in rows if len(r) > 1 and FLUENT_PROC.match(r[0].strip('"'))}


def free_ram_mb():
    class M(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_ulonglong) for k in
                    ("tot", "avail", "tpf", "apf", "tv", "av", "ext")]
    m = M(); m.n = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.avail / 2**20


def below_normal(pids):
    """Set BelowNormal priority (no affinity change) on the given PIDs; return the class read back per PID."""
    k, out = ctypes.windll.kernel32, {}
    for pid in pids:
        h = k.OpenProcess(0x0200 | 0x1000, False, pid)      # SET_INFORMATION | QUERY_LIMITED_INFORMATION
        if h:
            k.SetPriorityClass(h, 0x4000)                   # BELOW_NORMAL_PRIORITY_CLASS
            out[pid] = k.GetPriorityClass(h); k.CloseHandle(h)
        else:
            out[pid] = None
    return out


def match(exp, got):
    if isinstance(exp, bool) or isinstance(exp, str):
        return exp == got
    if isinstance(exp, (list, tuple)):
        return len(exp) == len(got) and all(match(a, b) for a, b in zip(exp, got))
    try:
        return abs(float(got) - exp) <= 1e-6 * max(abs(exp), 1e-30) if exp else float(got) == 0.0
    except (TypeError, ValueError):
        return False


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}  [free RAM {free_ram_mb():.0f} MB]"
    print(line, flush=True)
    open(os.path.join(ROOT, "queue.log"), "a").write(line + "\n")


def state(**kw):
    s = json.load(open(STATE)) if os.path.exists(STATE) else {}
    if kw:
        s.update(kw); json.dump(s, open(STATE, "w"), indent=1)
    return s


def read_temp():
    c = r"((Get-Counter '\Thermal Zone Information(*)\Temperature' -ErrorAction Stop).CounterSamples | Where-Object InstanceName -match 'hptz').CookedValue-273.15"
    try:
        t = float(subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True, timeout=30).stdout.strip())
        return t if t > 1 else None
    except Exception:
        return None


class Heat(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.hist, self.hot, self.on = [], False, True; self.start()

    def run(self):
        n = bad = 0
        while self.on:
            t = read_temp()
            bad = bad + 1 if t is None else 0
            if t is not None:
                self.hist.append((time.time(), t)); n = n + 1 if t >= HOT else 0
            if n >= 2 or bad >= 6:              # a dead sensor counts as hot
                self.hot = True
            time.sleep(10)

    def peak(self):
        return max((t for _, t in self.hist), default=None)


def cool_down():
    end = time.time() + 1800
    while time.time() < end:
        t = read_temp()
        if t is not None and t < COOL: return
        time.sleep(15)
    raise RuntimeError(f"CPU did not fall below {COOL} C in 30 min")


def kill(pids):
    now = fluent_procs()
    for p in pids:
        if int(p) in now:
            subprocess.run(["taskkill", "/PID", str(p), "/F"], capture_output=True)
    time.sleep(5)


def close(s, pids):
    try:
        s.exit()
    except Exception as e:
        log(f"exit: {repr(e)[:150]}")
    time.sleep(15); kill(pids)


def stage(case, it):
    """(scheme, Courant number) for the iterations after `it`; the last stage carries on in an extension."""
    return next(((s, c) for s, c, end in PLAN[case] if it < end), PLAN[case][-1][:2])


def crossings(x, tau):
    """Separation and reattachment x/L from the wall shear; the first 5 % of the plate is left out (leading edge)."""
    k = x > 0.05; x, tau = x[k], tau[k]
    z = lambda i: x[i] - tau[i] * (x[i + 1] - x[i]) / (tau[i + 1] - tau[i])
    down = np.where((tau[:-1] > 0) & (tau[1:] <= 0))[0]; up = np.where((tau[:-1] <= 0) & (tau[1:] > 0))[0]
    sep = float(z(down[0])) if len(down) else None
    up = [i for i in up if len(down) and i > down[0]]
    return sep, float(z(up[-1])) if up else None, len(down)


def table(f):
    d = np.genfromtxt(f, delimiter=",", names=True)
    return {n: np.atleast_1d(d[n]) for n in d.dtype.names}


def walls(S, folder, tag):
    """Face values on plate and ramp, sorted by x. tau is the force on the wall; q is positive into the wall."""
    out = []
    for z in ("plate", "ramp"):
        f = os.path.join(folder, f"_{tag}_{z}.csv")
        S.file.export.ascii(file_name=f, surface_name_list=[z], delimiter="comma", location="cell-center",
                            quantities=["pressure", "x-wall-shear", "y-wall-shear", "heat-flux", "face-area-magnitude"])
        d = table(f); os.remove(f)
        out.append(np.column_stack([d["xcoordinate"], d["ycoordinate"], d["pressure"], d["xwallshear"], d["ywallshear"], -d["heatflux"],
                                    d["faceareamagnitude"], np.full(len(d["pressure"]), z == "ramp")]))
    w = np.vstack(out)
    return w[np.lexsort((w[:, 0],))]


def wall_numbers(w, c):
    t = np.radians(c["angle_deg"]); on = w[:, 7] > 0; A = w[:, 6]
    along = np.where(on, w[:, 3] * np.cos(t) + w[:, 4] * np.sin(t), w[:, 3])
    sep, rea, n = crossings(w[:, 0] / c["L_m"], along)
    k = 1 / (c["q_inf_Pa"] * c["L_m"])
    return {"separation_x_over_L": sep, "reattachment_x_over_L": rea, "separation_points": n,
            "cd_friction": float((w[:, 3] * A).sum() * k), "cd_pressure_minus_p_inf": float(((w[:, 2] - c["p_inf_Pa"]) * A)[on].sum() * np.sin(t) * k),
            "cd_pressure_absolute": float((w[:, 2] * A)[on].sum() * np.sin(t) * k), "wall_heat_W_per_m": float((w[:, 5] * A).sum())}


def history(R_):
    """iteration, drag coefficient, wall heat (W/m, into the wall); later segments replace earlier rows."""
    rows = {}
    for f in sorted(glob.glob(os.path.join(R_, "hist_*.out"))):
        for line in open(f, errors="replace"):
            p = line.split()
            if len(p) == 3 and re.fullmatch(r"\d+", p[0]): rows[int(p[0])] = (int(p[0]), float(p[1]), float(p[2]))
    return np.array([rows[k] for k in sorted(rows)]).reshape(-1, 3)


def steady(case, looks, h, it, move=1e-3):
    """looks: (iteration, separation, reattachment, residuals). Drag, wall heat and residuals count too. Tested over the last WIN iterations, all at the final setting."""
    start = PLAN[case][-2][2]
    if it < start + WIN: return False
    L = [k for k in looks if k[0] >= it - WIN]; hw = h[h[:, 0] > it - WIN]
    if len(L) < WIN // LOOK + 1 or len(hw) < WIN - 1: return False
    for j in (1, 2):
        v = [k[j] for k in L]
        if any(q is None for q in v):
            if not all(q is None for q in v): return False
        elif max(v) - min(v) >= move: return False
    flat = lambda q: np.ptp(q) <= 1e-3 * abs(q[-1])
    # each scaled residual must be small, or no higher than it was at the start of the window
    calm = all(L[-1][3][k] <= max(1e-5, 1.1 * L[0][3][k]) for k in L[-1][3])
    return bool(flat(hw[:, 1]) and flat(hw[:, 2]) and calm)


def residuals(txt):
    last = None
    for r in re.finditer(r"^\s+(\d+)\s+(\d\.\d+e[+-]\d+)\s+(\d\.\d+e[+-]\d+)\s+(\d\.\d+e[+-]\d+)\s+(\d\.\d+e[+-]\d+)\s", txt, re.M): last = r
    return dict(zip(("continuity", "x-velocity", "y-velocity", "energy"), map(float, last.groups()[1:]))) if last else None


def launch(n, cwd):
    """Start 2-D Fluent, or refuse if another Fluent is running or memory is short."""
    import ansys.fluent.core as pf
    if fluent_procs(): time.sleep(30)
    if fluent_procs(): raise RuntimeError(f"Fluent-type processes already running, not starting: {fluent_procs()}")
    if free_ram_mb() < 3000: raise RuntimeError("less than 3 GB of memory free, not starting")
    try:
        s = pf.launch_fluent(mode="solver", dimension=2, precision="double", processor_count=n, ui_mode="no_gui", cwd=cwd, start_timeout=300)
    except Exception:
        kill(fluent_procs()); raise                          # nothing ran before, so these are ours
    pids = fluent_procs(); below_normal(pids); state(pids=list(pids))
    return s, pids


def setup(s, c, hist):
    S = s.settings; g, sol = S.setup, S.solution
    L, p, T, U = c["L_m"], c["p_inf_Pa"], c["T_inf_K"], c["U_inf_m_s"]
    g.general.solver.type = "density-based-implicit"; g.general.solver.time = "steady"; g.general.solver.two_dim_space = "planar"
    g.general.operating_conditions.operating_pressure = 0
    g.models.energy.enabled = True; g.models.viscous.model = "laminar"
    air = g.materials.fluid["air"]
    air.density.option = "ideal-gas"; air.molecular_weight.value = 28.970253
    air.specific_heat.option = "value"; air.specific_heat.value = 1004.5
    air.viscosity.option = "sutherland"; q = air.viscosity.sutherland
    q.option = "three-coefficient-method"; q.reference_viscosity = 1.716e-5; q.reference_temperature = 273.11; q.effective_temperature = 110.56
    air.thermal_conductivity.option = "value"; air.thermal_conductivity.value = K_EXPR
    b = g.boundary_conditions
    ff = b.pressure_far_field["farfield"]
    ff.momentum.gauge_pressure.value = p; ff.momentum.mach_number.value = c["M"]; ff.thermal.temperature.value = T
    ff.momentum.flow_direction = [{"option": "value", "value": 1}, {"option": "value", "value": 0}]
    o = b.pressure_outlet["outlet"]; o.momentum.gauge_pressure.value = c["p_outlet_Pa"]; o.thermal.backflow_total_temperature.value = c["T_wall_K"]
    for z in ("plate", "ramp"):
        b.wall[z].thermal.set_state({"thermal_condition": "Temperature", "temperature": {"option": "value", "value": c["T_wall_K"]}})
    rv = g.reference_values
    for k, v in dict(area=L, length=L, density=c["rho_inf_kg_m3"], velocity=U, pressure=p, temperature=T).items(): getattr(rv, k).set_state(v)
    m = sol.methods
    m.p_v_coupling.flow_scheme = "Implicit"; m.p_v_coupling.flux_type = "AUSM"
    m.spatial_discretization.gradient_scheme = "least-square-cell-based"
    sol.monitor.residual.options.criterion_type = "none"
    rd = sol.report_definitions
    rd.drag.create(name="cd"); rd.drag["cd"].set_state({"zones": ["plate", "ramp"], "force_vector": [1, 0], "report_output_type": "Drag Coefficient"})
    rd.flux.create(name="qwall"); rd.flux["qwall"].set_state({"report_type": "flux-heattransfer", "boundaries": ["plate", "ramp"]})
    sol.monitor.report_files.create(name="hist")
    sol.monitor.report_files["hist"].set_state({"report_defs": ["cd", "qwall"], "file_name": hist, "print": False, "frequency": 1})
    ini = sol.initialization; ini.initialization_type = "standard"
    ini.defaults.set_state({"pressure": p, "temperature": T, "x-velocity": U, "y-velocity": 0})
    d = ini.defaults.get_state(); val = lambda v: v["value"] if isinstance(v, dict) else v
    rows = [("solver", "density-based-implicit", g.general.solver.type()), ("space", "planar", g.general.solver.two_dim_space()), ("time", "steady", g.general.solver.time()),
            ("viscous", "laminar", g.models.viscous.model()), ("energy", True, g.models.energy.enabled()), ("operating pressure", 0.0, g.general.operating_conditions.operating_pressure()),
            ("flux", "AUSM", m.p_v_coupling.flux_type()), ("formulation", "Implicit", m.p_v_coupling.flow_scheme()), ("gradients", "least-square-cell-based", m.spatial_discretization.gradient_scheme()),
            ("density", "ideal-gas", air.density.option()), ("molecular weight", 28.970253, air.molecular_weight.value()), ("cp", 1004.5, air.specific_heat.value()),
            ("mu0", 1.716e-5, q.reference_viscosity()), ("T0", 273.11, q.reference_temperature()), ("S", 110.56, q.effective_temperature()), ("k", K_EXPR, air.thermal_conductivity.value()),
            ("p_inf", p, ff.momentum.gauge_pressure.value()), ("Mach", c["M"], ff.momentum.mach_number.value()), ("T_inf", T, ff.thermal.temperature.value()),
            ("direction", [1, 0], [val(v) for v in ff.momentum.flow_direction()]), ("p_outlet", c["p_outlet_Pa"], o.momentum.gauge_pressure.value()),
            ("outlet backflow T", c["T_wall_K"], o.thermal.backflow_total_temperature.value()), ("upstream is symmetry", True, "upstream" in b.symmetry.keys()),
            ("ref area", L, rv.area()), ("ref length", L, rv.length()), ("ref density", c["rho_inf_kg_m3"], rv.density()), ("ref velocity", U, rv.velocity()), ("ref pressure", p, rv.pressure()),
            ("start p", p, d["pressure"]), ("start T", T, d["temperature"]), ("start u", U, d["x-velocity"])]
    for z in ("plate", "ramp"):
        w = b.wall[z]; rows += [(f"{z} T", c["T_wall_K"], w.thermal.temperature.value()), (f"{z} shear", "No Slip", w.momentum.shear_condition()), (f"{z} condition", "Temperature", w.thermal.thermal_condition())]
    with open(os.path.join(os.path.dirname(hist), "settings_check.txt"), "w") as fh:
        for a, e, got in rows: fh.write(f"{a:22s} | {e} | {got} | {'yes' if match(e, got) else 'NO'}\n")
    bad = [r for r in rows if not match(r[1], r[2])]
    if bad: raise RuntimeError(f"settings mismatch, not iterating: {bad}")


def run(case, level, limit=None, move=1e-3):
    if read_temp() is None: raise SystemExit("no CPU temperature reading, see read_temp()")
    c = json.load(open(os.path.join(MESHES, "ramp_cases.json")))[case]; name = f"{case}_{level}"
    F = os.path.join(RUNS, name); os.makedirs(F, exist_ok=True)
    P = lambda f: os.path.join(F, f)
    nmax = PLAN[case][-1][2]; limit = limit or nmax + EXTRA; n = state().get("nproc", 2)
    prog = json.load(open(P("progress.json"))) if os.path.exists(P("progress.json")) else {"factor": 1.0, "looks": [], "heat_restarts": [], "diverged_at": [], "peak_C": 0, "seconds": 0, "seg": 0}
    keep = lambda: json.dump(prog, open(P("progress.json"), "w"), indent=1)
    cks = lambda: sorted(glob.glob(P("ck_*.cas.h5")))
    while True:
        prog["seg"] += 1; keep()
        hist = P(f"hist_{prog['seg']:03d}.out"); trn = P(f"solve_{prog['seg']:03d}.trn")
        s, pids = launch(n, F); heat = Heat(); again = None
        try:
            s.transcript.start(trn); S = s.settings; sol = S.solution; done = 0
            if cks():
                S.file.read_case_data(file_name=cks()[-1]); done = int(re.search(r"ck_(\d+)", cks()[-1])[1])
                sol.monitor.report_files["hist"].file_name = hist
            else:
                S.file.read_mesh(file_name=os.path.join(MESHES, c["meshes"][level]["file"])); S.mesh.check(); S.mesh.quality()
                setup(s, c, hist); sol.initialization.standard_initialize()
                json.dump({"setup": S.setup.get_state(), "solution": sol.get_state()}, open(P("setup.json"), "w"), indent=1, default=str)
            prog["looks"] = [k for k in prog["looks"] if k[0] <= done]
            scheme = sol.methods.spatial_discretization.discretization_scheme["amg-c"]; now = None
            log(f"{name}: iterating from {done} on {n} processes, Courant factor {prog['factor']}")
            ok = False
            while done < limit:
                sch, cfl = stage(case, done); cfl *= prog["factor"]
                if now != (sch, cfl):
                    scheme.set_state(sch); sol.controls.courant_number.set_state(cfl); now = (scheme(), sol.controls.courant_number())
                    if now[0] != sch or abs(now[1] - cfl) > 1e-9: raise RuntimeError(f"stage not applied: {now}")
                t = time.time(); err = ""
                try: sol.run_calculation.iterate(iter_count=BATCH)
                except Exception as e: err = repr(e)[:200]
                prog["seconds"] += time.time() - t; h = history(F); txt = open(trn, errors="replace").read()
                if err or "floating point exception" in txt.lower() or not len(h) or not np.all(np.isfinite(h[-1])) or abs(h[-1, 1]) > 100:
                    again = "diverged"; log(f"{name}: diverged after iteration {done}, Courant {cfl}. {err}"); break
                done += BATCH
                if done % LOOK == 0:
                    w = wall_numbers(walls(S, F, "look"), c); res = residuals(txt); prog["looks"].append([done, w["separation_x_over_L"], w["reattachment_x_over_L"], res])
                    red = txt.count(MSG); keep()
                    log(f"{name} it {done}: sep {w['separation_x_over_L']} rea {w['reattachment_x_over_L']} cd {h[-1, 1]:.6f} heat {-h[-1, 2]:.4f} W/m res {res} reductions {red}")
                    ok = steady(case, prog["looks"], h, done, move)
                    if done == nmax and not ok: log(f"{name}: not steady at {nmax}, extending to at most {limit}")
                if done % SAVE == 0 or heat.hot:
                    f = P(f"ck_{done:06d}.cas.h5")
                    S.file.write(file_type="case-data", file_name=f)
                    for old in cks()[:-2]: os.remove(old); os.remove(old.replace(".cas.h5", ".dat.h5"))
                if ok: break
                if heat.hot: again = "heat"; break
            if not again:
                S.file.write(file_type="case-data", file_name=P("final.cas.h5"))
                out = export(s, c, F, name)
        finally:
            heat.on = False; prog["peak_C"] = max(prog["peak_C"], heat.peak() or 0); keep(); close(s, pids)
        if not again: break
        if again == "diverged":
            prog["diverged_at"].append(done); prog["factor"] *= 0.5; keep()
            if len(prog["diverged_at"]) > 1: raise RuntimeError(f"{name}: diverged twice, failed")
        else:
            prog["heat_restarts"].append(done); n = max(1, n - 1); state(nproc=n); keep(); log(f"{name}: CPU at {HOT} C, cooling, then {n} processes"); cool_down()
            if len(prog["heat_restarts"]) > 6: raise RuntimeError("more than 6 heat restarts")
    txt = "".join(open(f, errors="replace").read() for f in sorted(glob.glob(P("solve_*.trn")))); h = history(F)
    out.update(case=case, mesh=level, cells=c["meshes"][level]["cells"], status="steady" if ok else "NOT STEADY", iterations=done, cd_fluent=float(h[-1, 1]),
               wall_heat_fluent_W_per_m=float(-h[-1, 2]), residuals=residuals(txt), courant_reductions=txt.count(MSG), courant_factor=prog["factor"],
               diverged_at=prog["diverged_at"], heat_restarts=prog["heat_restarts"], processes_at_end=n, peak_C=prog["peak_C"], iterating_seconds=prog["seconds"],
               looks=prog["looks"], notes="x/L is horizontal distance over the plate length; in progress")
    json.dump(out, open(P("results.json"), "w"), indent=1)
    with open(P("history.csv"), "w", newline="") as fh:
        k = csv.writer(fh, lineterminator="\n"); k.writerow(["iteration", "cd", "wall_heat_W_per_m"]); k.writerows([int(r[0]), r[1], -r[2]] for r in h)
    log(f"{name}: {out['status']} at {done}; sep {out['separation_x_over_L']} rea {out['reattachment_x_over_L']} cd {out['cd_fluent']:.6f} peak {out['peak_C']:.0f} C")


def export(s, c, F, name):
    S = s.settings; w = walls(S, F, "final")
    np.savetxt(os.path.join(F, f"{name}_wall.csv"), w[:, :6], delimiter=",", fmt="%.9e", header="x_m,y_m,p_Pa,tau_x_Pa,tau_y_Pa,q_W_m2", comments="")
    out = wall_numbers(w, c)
    sv = s.fields.solution_variable_data
    d = {v: np.asarray(sv.get_data(variable_name=v, zone_names=["fluid"])["fluid"]) for v in ("SV_CENTROID", "SV_P", "SV_T", "SV_U", "SV_V")}
    M = np.hypot(d["SV_U"], d["SV_V"]) / np.sqrt(1.4 * 287.0 * d["SV_T"])
    np.savetxt(os.path.join(F, f"{name}_field.csv"), np.column_stack([d["SV_CENTROID"].reshape(-1, 2), d["SV_P"], d["SV_T"], d["SV_U"], d["SV_V"], M]),
               delimiter=",", fmt="%.9e", header="x_m,y_m,p_Pa,T_K,u_m_s,v_m_s,Mach", comments="")
    f = os.path.join(F, "farfield_faces.csv")
    S.file.export.ascii(file_name=f, surface_name_list=["farfield"], delimiter="comma", location="cell-center", quantities=["pressure"])
    e = table(f); inlet = e["xcoordinate"].min(); top = e["xcoordinate"] > inlet + 1e-9 * c["L_m"]
    out["top_max_p_over_p_inf"] = float(e["pressure"][top].max() / c["p_inf_Pa"])
    fl = S.results.report.fluxes; z = ["plate", "ramp", "farfield", "outlet"]
    ht = fl.get_heat_transfer(zones=z); mf = fl.get_mass_flow(zones=["farfield", "outlet"])
    out["heat_flow_W_per_m"] = {k: ht[k] for k in z}; out["mass_flow_kg_s_per_m"] = {k: mf[k] for k in ("farfield", "outlet")}
    out["energy_imbalance_over_wall_heat"] = sum(ht[k] for k in z) / (abs(ht["plate"] + ht["ramp"]) or 1)
    out["mass_imbalance_over_inflow"] = sum(mf[k] for k in ("farfield", "outlet")) / (abs(mf["farfield"]) or 1)
    return out


def everything():
    for case, level in ORDER:
        if not os.path.exists(os.path.join(RUNS, f"{case}_{level}", "results.json")): run(case, level)


def selftest():
    assert [stage("carter", i) for i in (0, 199, 200, 1999, 2000, 5000, 12000)] == [(FIRST, 1), (FIRST, 1), (FIRST, 2), (FIRST, 5), (SECOND, 5), (SECOND, 10), (SECOND, 10)]
    assert stage("holden", 3999) == (FIRST, 2) and stage("holden", 8000) == (SECOND, 5)
    assert all(end % BATCH == 0 for p in PLAN.values() for _, _, end in p)
    x = np.linspace(0, 2, 2001); sep, rea, k = crossings(x, (x - 0.8) * (x - 1.2)); assert abs(sep - .8) < 1e-6 and abs(rea - 1.2) < 1e-6 and k == 1
    assert crossings(x, x * 0 + 1) == (None, None, 0)
    q = dict(c=1e-4); looks = [[i, .8, 1.2, q] for i in range(500, 7001, 500)]; h = np.column_stack([np.arange(1, 7001), np.full(7000, .1), np.full(7000, -5.)])
    assert steady("carter", looks, h, 7000) and not steady("carter", looks[:-1], h[:6500], 6500)
    assert not steady("carter", looks[:-1] + [[7000, .802, 1.2, q]], h, 7000) and not steady("carter", looks[:-1] + [[7000, .8, 1.2, dict(c=1e-3)]], h, 7000); h2 = h.copy(); h2[-1, 1] = .1002; assert not steady("carter", looks, h2, 7000)
    r = residuals("  iter  continuity\n     1  1.0000e+00  2.0e-01  3.0e-01  4.0e-01 -8.6e+02  1.3e+00  0:00:01   9\n"); assert r["energy"] == .4
    tab = json.load(open(os.path.join(MESHES, "ramp_cases.json")))
    for case, c in tab.items():
        t = np.radians(c["angle_deg"]); L = c["L_m"]       # flat plate and ramp at p = 2 p_inf, tau = 1 along the wall
        xs = np.linspace(.005, 1.495, 150) * L; on = xs > L; A = np.where(on, 1 / np.cos(t), 1) * .01 * L
        w = np.column_stack([xs, 0 * xs, 0 * xs + 2 * c["p_inf_Pa"], np.where(on, np.cos(t), 1), np.where(on, np.sin(t), 0), 0 * xs + 3, A, on])
        v = wall_numbers(w, c); assert v["separation_x_over_L"] is None
        assert abs(v["wall_heat_W_per_m"] / (3 * A.sum()) - 1) < 1e-12 and abs(v["cd_pressure_minus_p_inf"] / (c["p_inf_Pa"] * .5 * np.tan(t) / c["q_inf_Pa"]) - 1) < 1e-9
        assert abs(c["rho_inf_kg_m3"] * 287 * c["T_inf_K"] / c["p_inf_Pa"] - 1) < 1e-12 and abs(c["rho_inf_kg_m3"] * c["U_inf_m_s"] * L / c["mu_inf_Pa_s"] / c["Re_L"] - 1) < 1e-12
        for m in c["meshes"].values():                       # mesh files: header counts and every zone present
            txt = open(os.path.join(MESHES, m["file"])).read(); assert int(re.search(r"\(12 \(0 1 ([0-9a-f]+) 0\)\)", txt)[1], 16) == m["cells"] == m["nx"] * m["ny"]
            assert all(f" {z})())" in txt for z in ("farfield", "upstream", "plate", "ramp", "outlet", "fluid")) and txt.count("(") == txt.count(")")
    L = looks[:-1] + [[7000, .8008, 1.2, q]]; assert steady("carter", L, h, 7000) and not steady("carter", L, h, 7000, 5e-4)
    print("selftest ok; CPU temperature", read_temp())


if __name__ == "__main__":
    a = sys.argv[2:]
    if a[:1] == ["selftest"]: selftest()
    elif a[:1] == ["all"]: everything()
    elif a[:1] == ["run"] and len(a) in (3, 4, 5): run(a[1], a[2], int(a[3]) if len(a) > 3 else None, float(a[4]) if len(a) > 4 else 1e-3)
    else: raise SystemExit(__doc__)
