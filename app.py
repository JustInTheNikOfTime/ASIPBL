"""MSF01 — Multi-Sensor Fusion for Resilient Aircraft Systems. Run: streamlit run app.py"""
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from msf01 import nav, shm, decide, experiments as ex

st.set_page_config(page_title="MSF01 flight deck", page_icon="✈", layout="wide", initial_sidebar_state="expanded")

# ---------------- design tokens ----------------
C = dict(void="#0B0B0C", panel="#121214", raised="#19191B", well="#202023", rule="#303034", grid="#252528",
         text="#F2F2F2", sub="#B2B2B6", mute="#85858A", faint="#555559", lit="#FFFFFF",
         caution="#E8B04B", warning="#E5484D")      # amber/red only for alert states, as on a flight deck
STATE_COLOR = {"GO": C["lit"], "CAUTION": C["caution"], "NO-GO": C["warning"]}
# Bahnschrift ships with Windows (offline use). Barlow (SIL OFL, DIN-like) is the web fallback for Linux hosts such
# as Streamlit Cloud; it loads from Google Fonts and fails silently offline.
FONT = '"Bahnschrift", "Barlow", "DIN Alternate", "Segoe UI", sans-serif'
FONT_TIGHT = '"Bahnschrift SemiCondensed", "Barlow Semi Condensed", "Bahnschrift", "DIN Condensed", sans-serif'

PAGES = {  # id: (label, group, one-line purpose)
    "home": ("Overview", None, ""),
    "outage": ("Outage planner", "Decide", "Will navigation stay inside your accuracy limit if GPS drops out?"),
    "structure": ("Airworthiness check", "Decide", "Is the structure fit to fly, and where should you look?"),
    "trust": ("Trust the error bars", "Understand", "A filter can be accurate and still lie about how accurate it is."),
    "practice": ("Practice case", "Practise", "Read the raw evidence yourself, commit a verdict, then compare with the fusion."),
    "lab": ("Engineering lab", "Lab", "Scenario replays, Monte Carlo campaigns and stored results."),
}

st.markdown(f"""<style>
@import url("https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Semi+Condensed:wght@500;600;700&display=swap");
:root {{ --void:{C['void']}; --panel:{C['panel']}; --raised:{C['raised']}; --well:{C['well']}; --rule:{C['rule']};
        --text:{C['text']}; --sub:{C['sub']}; --mute:{C['mute']}; --lit:{C['lit']}; --caution:{C['caution']};
        --warning:{C['warning']}; }}
html, body, [data-testid="stAppViewContainer"], .stApp {{ background:var(--void); color:var(--text); font-family:{FONT}; }}
[data-testid="stAppViewContainer"] *, [data-testid="stSidebar"] * {{ font-family:{FONT}; }}
[data-testid="stIconMaterial"], .material-symbols-rounded, [data-testid="stExpanderIcon"] span
  {{ font-family:"Material Symbols Rounded" !important; }}
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stDecoration"], #MainMenu, footer {{ display:none !important; }}
[data-testid="stHeader"] {{ background:transparent; }}
/* the sidebar open/close controls stay visible at every width: Streamlit remembers a collapsed sidebar,
   and hiding the controls would leave no way back to navigation */
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"] {{ color:var(--sub) !important; }}
.block-container {{ padding-top:2.2rem; max-width:1240px; }}
p, li, label {{ color:var(--text); font-size:1rem; line-height:1.5; }}
h1, h2, h3 {{ font-family:{FONT_TIGHT} !important; color:var(--lit); font-weight:600; letter-spacing:.005em; }}
h1 {{ font-size:2.6rem; line-height:1.05; margin:0 0 .4rem 0; }}
h2 {{ font-size:1.9rem; line-height:1.1; margin:0 0 .3rem 0; }}
h3 {{ font-size:1.25rem; margin:1.4rem 0 .4rem 0; }}
.purpose {{ color:var(--sub); font-size:1.1rem; max-width:62ch; margin:0 0 1.6rem 0; }}
.quiet {{ color:var(--mute); font-size:.92rem; }}
.num {{ font-variant-numeric:tabular-nums; }}

/* ---- flight-deck rail ---- */
[data-testid="stSidebar"] {{ background:var(--panel); border-right:1px solid var(--rule); min-width:276px !important; max-width:276px !important; }}
[data-testid="stSidebar"] > div {{ padding-top:1.4rem; }}
.rail-mark {{ display:flex; align-items:baseline; gap:.6rem; padding:0 .2rem .2rem .2rem; }}
.rail-mark b {{ font-family:{FONT_TIGHT}; font-size:1.7rem; color:var(--lit); letter-spacing:.02em; }}
.rail-mark span {{ color:var(--mute); font-size:.9rem; }}
.rail-tag {{ color:var(--sub); font-size:.88rem; padding:0 .2rem 1rem .2rem; border-bottom:1px solid var(--rule); margin-bottom:.6rem; }}
.rail-group {{ color:var(--mute); font-size:.85rem; margin:.9rem 0 .15rem .2rem; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button {{ background:transparent !important; border:0 !important;
   border-left:3px solid transparent !important; border-radius:0 6px 6px 0 !important; box-shadow:none !important;
   justify-content:flex-start !important; padding:.5rem .8rem !important; min-height:2.5rem; width:100%;
   color:var(--sub) !important; transition:background .12s ease, color .12s ease; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button > div {{ justify-content:flex-start !important; width:100%; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button p {{ font-size:1.02rem; color:inherit !important; text-align:left; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover {{ background:var(--raised) !important; color:var(--lit) !important;
   border-left-color:#555559 !important; }}
[data-testid="stSidebar"] [class*="st-key-nav_"] {{ margin-bottom:-.6rem; }}
button:focus-visible, [role="radio"]:focus-visible, input:focus-visible {{ outline:2px solid var(--lit) !important; outline-offset:2px; }}
.rail-status {{ border-top:1px solid var(--rule); margin-top:1.2rem; padding-top:.9rem; font-size:.88rem; color:var(--sub); }}
.rail-status div {{ display:flex; justify-content:space-between; gap:.6rem; padding:.18rem 0; }}
.rail-status em {{ font-style:normal; color:var(--text); font-variant-numeric:tabular-nums; }}
.led {{ display:inline-block; width:.55rem; height:.55rem; border-radius:50%; margin-right:.45rem; background:var(--lit);
        box-shadow:0 0 6px rgba(255,255,255,.6); }}
.led.off {{ background:var(--faint,#555559); box-shadow:none; }}
.led.amber {{ background:var(--caution); box-shadow:0 0 6px rgba(232,176,75,.6); }}

/* ---- annunciator: the one loud element ---- */
.annun {{ display:grid; grid-template-columns:auto 1fr; gap:1.2rem; align-items:stretch; background:var(--raised);
          border:1px solid var(--rule); border-radius:8px; padding:1.1rem 1.3rem; animation:lightup .9s ease-out 1; }}
.annun .lamp {{ align-self:start; min-height:4.6rem; white-space:nowrap; display:flex; align-items:center; justify-content:center; min-width:7.5rem; padding:.4rem .9rem;
               border:2px solid currentColor; border-radius:4px; font-family:{FONT_TIGHT}; font-weight:700;
               font-size:1.9rem; letter-spacing:.06em; }}
.annun .head {{ font-family:{FONT_TIGHT}; font-size:1.45rem; color:var(--lit); line-height:1.2; margin:0 0 .35rem 0; }}
.annun .act {{ color:var(--sub); margin:0; max-width:64ch; }}
.annun .figs {{ display:flex; gap:2rem; margin-top:.8rem; }}
.annun .figs b {{ display:block; font-size:1.6rem; color:var(--lit); font-variant-numeric:tabular-nums; font-weight:600; }}
.annun .figs span {{ color:var(--mute); font-size:.88rem; }}
.annun.idle .lamp {{ color:var(--faint,#555559); }}
@keyframes lightup {{ 0% {{ box-shadow:0 0 0 0 rgba(255,255,255,0); }} 25% {{ box-shadow:0 0 0 3px rgba(255,255,255,.18); }}
                     100% {{ box-shadow:0 0 0 0 rgba(255,255,255,0); }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation:none !important; transition:none !important; }} }}

/* ---- form well & controls ---- */
[data-testid="stForm"] {{ background:var(--panel); border:1px solid var(--rule); border-radius:8px; padding:1.1rem 1.2rem; }}
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {{ background:var(--well); color:var(--text);
   border:1px solid var(--rule); border-radius:6px; }}
.stFormSubmitButton > button, [class*="st-key-primary"] button {{ background:var(--lit) !important; color:var(--void) !important;
   border-color:var(--lit) !important; font-weight:600; }}
.stFormSubmitButton > button p, [class*="st-key-primary"] button p {{ color:var(--void) !important; }}
[data-testid="stExpander"] details {{ background:var(--panel); border:1px solid var(--rule); border-radius:8px; }}
[data-testid="stExpander"] summary p {{ font-size:1.02rem; color:var(--text); }}
.stTabs [data-baseweb="tab"] p {{ font-size:1rem; }}
.stTabs [aria-selected="true"] p {{ color:var(--lit); }}

/* ---- overview entry rows ---- */
.entry {{ display:grid; grid-template-columns:1fr auto; gap:1rem; padding:1.2rem 0; border-top:1px solid var(--rule); }}
.entry h3 {{ margin:0 0 .25rem 0; }}
.entry p {{ color:var(--sub); margin:0; max-width:60ch; }}
.steps {{ display:grid; grid-template-columns:repeat(3, 1fr); gap:1.4rem; margin-top:.6rem; }}
.steps div {{ border-left:2px solid var(--rule); padding-left:.9rem; color:var(--sub); }}
.steps b {{ display:block; color:var(--lit); font-family:{FONT_TIGHT}; font-size:1.15rem; margin-bottom:.2rem; }}
.chip {{ display:inline-block; padding:.05rem .5rem; border:1px solid currentColor; border-radius:3px; font-size:.85rem; font-weight:600; }}
@media (max-width: 900px) {{ .steps {{ grid-template-columns:1fr; }} .annun {{ grid-template-columns:1fr; }} h1 {{ font-size:2rem; }} }}
</style>""", unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "home"
if "seed" not in st.session_state:
    st.session_state.seed = ex.DEFAULT_SEED


def go_to(pid):
    st.session_state.page = pid


# ---------------- rail ----------------
def rail():
    sb = st.sidebar
    sb.markdown("<div class='rail-mark'><b>MSF01</b><span>flight deck</span></div>"
                "<div class='rail-tag'>Sensor-fusion decisions for navigation and structure</div>", unsafe_allow_html=True)
    group = None
    for pid, (label, g, _) in PAGES.items():
        if g != group and g is not None:
            sb.markdown(f"<div class='rail-group'>{g}</div>", unsafe_allow_html=True); group = g
        sb.button(label, key=f"nav_{pid}", on_click=go_to, args=(pid,), width="stretch")
    active = st.session_state.page
    st.markdown(f"<style>[data-testid='stSidebar'] .st-key-nav_{active} button {{ background:var(--raised) !important;"
                f" color:var(--lit) !important; border-left-color:var(--lit) !important; }}"
                f"[data-testid='stSidebar'] .st-key-nav_{active} button p {{ font-weight:600; }}</style>", unsafe_allow_html=True)
    vs = ex.RESULTS/"validation_summary.json"; pl = ex.RESULTS/"pytest_log.txt"
    v_txt = time.strftime("%d %b %H:%M", time.localtime(vs.stat().st_mtime)) if vs.exists() else "not run"
    lines = pl.read_text(encoding="utf-8", errors="replace").strip().splitlines() if pl.exists() else []
    t_txt = lines[-1].split(" in ")[0].strip("= ") if lines else "not run"   # tolerate a log being rewritten
    ok = "passed" in t_txt and "failed" not in t_txt
    sb.markdown(f"<div class='rail-status'>"
                f"<div><span><i class='led{'' if ok else ' amber'}'></i>Test suite</span><em>{t_txt}</em></div>"
                f"<div><span><i class='led{'' if vs.exists() else ' off'}'></i>Validation run</span><em>{v_txt}</em></div>"
                f"<div><span><i class='led'></i>Mode</span><em>offline, simulated</em></div></div>", unsafe_allow_html=True)
    with sb.expander("Simulation settings"):
        st.number_input("Random seed", key="seed", step=1, help="Same seed, same simulated data. Change it to see run-to-run spread.")


rail()
page = st.session_state.page
seed = int(st.session_state.seed)


# ---------------- shared pieces ----------------
def header(pid):
    label, _, purpose = PAGES[pid]
    st.markdown(f"<h2>{label}</h2><p class='purpose'>{purpose}</p>", unsafe_allow_html=True)


def annunciator(state, head, action, figs=()):
    col = STATE_COLOR.get(state, C["faint"])
    fig_html = "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in figs)
    st.markdown(f"<div class='annun' role='status' aria-live='polite'><div class='lamp' style='color:{col}'>{state}</div>"
                f"<div><p class='head'>{head}</p><p class='act'>{action}</p>"
                f"{f'<div class=figs>{fig_html}</div>' if figs else ''}</div></div>", unsafe_allow_html=True)


def idle(text):
    st.markdown(f"<div class='annun idle'><div class='lamp'>STANDBY</div><div><p class='head'>No assessment yet</p>"
                f"<p class='act'>{text}</p></div></div>", unsafe_allow_html=True)


def chart(fig, title="", h=360, xt="", yt=""):
    fig.update_layout(title=dict(text=title, font=dict(color=C["text"], size=15, family=FONT), x=0, xanchor="left"),
                      height=h, paper_bgcolor=C["panel"], plot_bgcolor=C["panel"], font=dict(color=C["sub"], family=FONT, size=13),
                      margin=dict(l=56, r=20, t=46, b=70), hoverlabel=dict(bgcolor=C["well"], font=dict(family=FONT)),
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.2, x=0),
                      xaxis=dict(title=xt, gridcolor=C["grid"], zerolinecolor=C["rule"], linecolor=C["rule"]),
                      yaxis=dict(title=yt, gridcolor=C["grid"], zerolinecolor=C["rule"], linecolor=C["rule"]))
    st.plotly_chart(fig, width="stretch", config=dict(displaylogo=False, displayModeBar=False))


@st.cache_data(show_spinner=False)
def outage_cached(outage, vo, imu, limit, runs, seed):
    return decide.assess_outage(outage, vo, imu, limit, n_runs=runs, seed=seed)


@st.cache_data(show_spinner=False)
def options_cached(outage, limit, seed):
    return decide.compare_options(outage, limit, n_runs=6, seed=seed)


@st.cache_resource(show_spinner=False)
def shm_reference(seed):
    return shm.build_reference(shm.BeamConfig(), seed=seed)


@st.cache_data(show_spinner=False)
def shm_run(cfg_dict, case_seed, ref_seed):
    cfg = shm.BeamConfig(**cfg_dict)
    return shm.analyse(cfg, shm_reference(ref_seed), seed=case_seed)


def beam_figure(cfg, highlight=None, suspect_gauge=None, scores=None):
    """Schematic of the instrumented cantilever: clamp, 20 elements, sensors, and the region to inspect."""
    fig = go.Figure()
    L = cfg.L
    fig.add_shape(type="rect", x0=-0.04, x1=0, y0=-0.5, y1=0.5, fillcolor=C["well"], line=dict(color=C["rule"]))
    for k in range(9):
        fig.add_shape(type="line", x0=-0.04, x1=-0.015, y0=-0.45+k*0.11, y1=-0.38+k*0.11, line=dict(color=C["faint"], width=1))
    EI = shm.element_EI(cfg); dmg = shm.damaged_elements(cfg)
    for e in range(cfg.n_el):
        a, b = e*L/cfg.n_el, (e+1)*L/cfg.n_el
        fig.add_shape(type="rect", x0=a, x1=b, y0=-0.12, y1=0.12, line=dict(color=C["rule"], width=1),
                      fillcolor=C["sub"] if EI[e] >= EI.max()*0.999 else C["mute"])
    if highlight:
        fig.add_shape(type="rect", x0=highlight[0], x1=highlight[1], y0=-0.32, y1=0.32,
                      line=dict(color=C["warning"], width=2), fillcolor="rgba(229,72,77,.18)")
        fig.add_annotation(x=(highlight[0]+highlight[1])/2, y=0.44, text="Inspect here", showarrow=False,
                           font=dict(color=C["warning"], size=13))
    gx = [(e+0.5)*L/cfg.n_el for e in shm.GAUGE_ELS]
    gcol = [C["caution"] if suspect_gauge == i else C["faint"] for i in range(len(gx))]
    fig.add_scatter(x=gx, y=[0.2]*len(gx), mode="markers", marker=dict(symbol="line-ew", size=10, line=dict(width=3, color=gcol)),
                    name="Strain gauges", hovertext=[f"G{i}" for i in shm.GAUGE_ELS], hoverinfo="text")
    fig.add_scatter(x=[k*L/cfg.n_el for k in shm.ACC_NODES], y=[-0.22]*len(shm.ACC_NODES), mode="markers",
                    marker=dict(symbol="square", size=9, color=C["sub"]), name="Accelerometers", hoverinfo="name")
    fig.add_scatter(x=list(shm.AE_POS), y=[-0.22]*len(shm.AE_POS), mode="markers",
                    marker=dict(symbol="diamond", size=10, color=C["lit"]), name="Acoustic emission", hoverinfo="name")
    if scores is not None:
        fig.add_scatter(x=[(e+0.5)*L/cfg.n_el for e in range(cfg.n_el)], y=-0.45+0.15*(scores+1)/2, mode="lines",
                        line=dict(color=C["mute"], width=1), name="Location match", hoverinfo="skip")
    fig.add_annotation(x=L, y=0, ax=L+0.06, ay=0, xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
                       arrowhead=2, arrowcolor=C["mute"])
    fig.update_xaxes(range=[-0.06, L+0.08], title="Distance from root [m]", gridcolor=C["grid"])
    fig.update_yaxes(visible=False, range=[-0.55, 0.55])
    return fig


# =====================================================================================================
if page == "home":
    st.markdown("<h1>Decide with evidence, not with a single sensor</h1>"
                "<p class='purpose'>MSF01 simulates an aircraft's navigation and structural sensors, fuses them, and turns "
                "the result into a verdict you can act on. Every figure is computed from simulated data on this machine.</p>",
                unsafe_allow_html=True)
    for pid, cta in (("outage", "Plan an outage"), ("structure", "Check a structure")):
        label, _, purpose = PAGES[pid]
        c1, c2 = st.columns([4, 1])
        c1.markdown(f"<div class='entry' style='border-bottom:0'><div><h3>{label}</h3><p>{purpose}</p></div></div>", unsafe_allow_html=True)
        c2.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
        c2.button(cta, key=f"primary_go_{pid}", on_click=go_to, args=(pid,), width="stretch")
    st.markdown("<h3>How each check works</h3><div class='steps'>"
                "<div><b>1  Describe the situation</b>Outage length and sensors, or the structure report you received.</div>"
                "<div><b>2  MSF01 simulates it</b>Many randomised runs with realistic sensor errors, fused by the filters.</div>"
                "<div><b>3  Read the verdict</b>GO, CAUTION or NO-GO, the action to take, and the evidence behind it.</div>"
                "</div>", unsafe_allow_html=True)
    try:
        s = json.load(open(ex.RESULTS/"validation_summary.json", encoding="utf-8"))
        st.markdown(f"<p class='quiet' style='margin-top:2rem'>Last validation: {s['n_trials']} paired runs per scenario. "
                    f"With camera aiding, a 20 s GPS outage costs {s['NAV-03']['rmse_denied']['EKF']['mean']:.1f} m RMS; "
                    f"without it, {s['NAV-02']['rmse_denied']['EKF']['mean']:.1f} m. Full numbers in VALIDATION_REPORT.md.</p>",
                    unsafe_allow_html=True)
    except (FileNotFoundError, KeyError, ValueError):   # ValueError covers a summary mid-write
        pass

# =====================================================================================================
elif page == "outage":
    header("outage")
    left, right = st.columns([1, 1.75], gap="large")
    with left:
        with st.form("outage_form"):
            outage = st.slider("Planned GPS outage", 5, 60, 20, step=5, format="%d s")
            limit = st.number_input("Accuracy you need [m]", 1.0, 100.0, 10.0, step=1.0,
                                    help="Largest 3-D position error the mission can tolerate.")
            imu = st.radio("Inertial sensor", list(decide.IMU_GRADES), horizontal=True)
            vo = st.toggle("Camera (visual odometry) available during the outage", value=False)
            depth = st.radio("Assessment depth", ["Quick, 8 runs", "Thorough, 24 runs"], horizontal=True)
            submitted = st.form_submit_button("Run assessment", key="run_outage", width="stretch")
    runs = 8 if depth.startswith("Quick") else 24
    if submitted:
        with right:
            bar = st.progress(0.0, text="Simulating outage runs")
            res = outage_cached(outage, vo, imu, limit, runs, seed); bar.empty()
        st.session_state.outage_res = res
        st.session_state.outage_inputs = dict(outage=outage, limit=limit, imu=imu, vo=vo)
    res = st.session_state.get("outage_res")
    with right:
        if res is None:
            idle("Set the outage you expect and the accuracy you need, then run the assessment.")
        else:
            ttl = f"{res['time_to_limit']:.1f} s" if res["time_to_limit"] is not None else "never"
            annunciator(res["state"], res["headline"], res["action"],
                        figs=(("worst error in outage", f"{res['worst']:.1f} m"), ("limit reached after", ttl),
                              ("truth inside claimed bound", f"{res['honesty']:.0%}")))
    if res is not None:
        t = res["t"]
        fig = go.Figure()
        fig.add_vrect(x0=0, x1=res["outage_s"], fillcolor=C["well"], line_width=0, layer="below")
        fig.add_annotation(x=res["outage_s"]/2, y=1.02, yref="paper", text="GPS lost", showarrow=False, font=dict(color=C["mute"]))
        fig.add_scatter(x=t, y=res["worst_curve"], name=f"Worst of {res['n_runs']} runs", line=dict(color=C["lit"], width=2))
        fig.add_scatter(x=t, y=res["median_curve"], name="Typical run", line=dict(color=C["mute"], width=1.5))
        fig.add_scatter(x=t, y=res["bound_curve"], name="Filter's own 2σ claim", line=dict(color=C["sub"], width=1, dash="dot"))
        fig.add_hline(y=res["limit_m"], line=dict(color=STATE_COLOR[res["state"]] if res["state"] != "GO" else C["caution"], dash="dash"),
                      annotation_text=f"Your limit {res['limit_m']:g} m", annotation_position="top left")
        if res["time_to_limit"] is not None:
            fig.add_vline(x=res["time_to_limit"], line=dict(color=C["warning"], width=1))
        chart(fig, "Error budget through the outage", h=380, xt="Time since GPS was lost [s]", yt="3-D position error [m]")
        with st.expander("Which change would help most?"):
            st.markdown("<p class='quiet'>Runs the same outage for each sensor combination (6 runs each, about half a minute).</p>",
                        unsafe_allow_html=True)
            if st.button("Compare sensor options", key="cmp"):
                with st.spinner("Comparing four sensor combinations"):
                    st.session_state.outage_cmp = options_cached(res["outage_s"], res["limit_m"], seed)
            cmp = st.session_state.get("outage_cmp")
            if cmp:
                rows = "".join(
                    f"<tr><td>{o['imu']}</td><td>{'yes' if o['camera'] else 'no'}</td><td class='num'>{o['worst']:.1f} m</td>"
                    f"<td><span class='chip' style='color:{STATE_COLOR[o['state']]}'>{o['state']}</span></td></tr>" for o in cmp)
                st.markdown(f"<table style='width:100%;border-collapse:collapse'><thead><tr style='color:#85858A;text-align:left'>"
                            f"<th>Inertial sensor</th><th>Camera</th><th>Worst error</th><th>Verdict</th></tr></thead>"
                            f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True)
        with st.expander("How this is worked out"):
            st.markdown(f"Each run simulates {decide.LEAD_IN:.0f} s of normal flight, the outage, then {decide.RECOVERY:.0f} s "
                        "with GPS back. A 15-state error-state Kalman filter fuses IMU, GPS and (optionally) camera velocity. "
                        "Truth is simulated with a finer model than the filter uses. *Worst error* is the maximum across runs, "
                        "an empirical figure rather than a certified bound. *Truth inside claimed bound* checks whether the filter's "
                        "own uncertainty estimate can be trusted. Verdict thresholds are design choices for this demonstrator.")

# =====================================================================================================
elif page == "structure":
    header("structure")
    left, right = st.columns([1, 1.75], gap="large")
    plain = {"SHM-01": "Routine post-flight check", "SHM-02": "Check after a hard landing",
             "SHM-03": "Crew heard a noise near the wing root", "SHM-04": "Ground-test data, noisy channel",
             "SHM-05": "First check after sensor maintenance", "SHM-06": "Cold-soak morning check",
             "SHM-07": "Overdue inspection, no recent events", "SHM-08": "Check after a bird strike inboard"}
    with left:
        source = st.radio("Case to check", ["Incoming report", "Build a case"], horizontal=True)
        with st.form("shm_form"):
            if source == "Incoming report":
                sid = st.selectbox("Report", list(plain), format_func=lambda s: plain[s])
                cfgd = shm.scenario_config(sid).dict()
            else:
                dmg = st.toggle("Introduce damage", value=True)
                el = st.slider("Damage location (element from root)", 0, 19, 10, disabled=not dmg)
                sev = st.slider("Stiffness loss", 0.05, 0.5, 0.25, step=0.05, format="%.2f", disabled=not dmg)
                active = st.toggle("Crack is actively growing", value=True, disabled=not dmg)
                temp = st.slider("Temperature effect on stiffness", -5.0, 5.0, 0.0, step=0.5, format="%+.1f %%")
                fault = st.selectbox("Faulty strain gauge", ["none"] + [f"G{i}" for i in shm.GAUGE_ELS])
                cfgd = shm.BeamConfig(damage_el=el if dmg else None, severity=sev if dmg else 0.0, crack_active=active,
                                      temp_factor=1 + temp/100,
                                      faulty_gauge=None if fault == "none" else int(fault[1:])).dict()
            go_btn = st.form_submit_button("Run check", key="run_shm", width="stretch")
    if go_btn:
        with right, st.spinner("Calibrating sensors and fusing evidence"):
            cfg = shm.BeamConfig(**cfgd)
            r = shm_run(cfgd, seed, seed)
            st.session_state.shm_res = (cfgd, r)
    state = st.session_state.get("shm_res")
    with right:
        if state is None:
            idle("Pick a report or build a case, then run the check.")
        else:
            cfgd, r = state; cfg = shm.BeamConfig(**cfgd); ref = shm_reference(seed)
            adv = decide.advise_structure(cfg, r, ref)
            annunciator(adv["state"], adv["headline"], adv["action"],
                        figs=(("belief in damage", f"{r['fused']['belief_D']:.2f}"), ("source conflict", f"{r['fused']['conflict']:.2f}"),
                              ("best location match", f"element {r['loc']}")))
    if state is not None:
        cfgd, r = state; cfg = shm.BeamConfig(**cfgd); ref = shm_reference(seed); adv = decide.advise_structure(cfg, r, ref)
        fig = beam_figure(cfg, highlight=adv.get("location") if adv["state"] != "GO" else None,
                          suspect_gauge=adv.get("suspect_gauge"), scores=r["loc_scores"])
        chart(fig, "Instrumented cantilever (darker segments carry the simulated damage)", h=300)
        with st.expander("Why the fusion reached this verdict"):
            names = {"modal": "Vibration frequencies", "strain": "Strain gauges", "AE": "Acoustic emission"}
            rows = "".join(f"<tr><td>{names[s]}</td><td class='num'>{r['masses'][i][1]:.2f}</td><td class='num'>{r['masses'][i][0]:.2f}</td>"
                           f"<td class='num'>{r['masses'][i][2]:.2f}</td><td>{'damage' if r['single_source_declared'][s] else 'no damage'}</td></tr>"
                           for i, s in enumerate(shm.SOURCES))
            f = r["fused"]
            st.markdown(f"<table style='width:100%;border-collapse:collapse'><thead><tr style='color:#85858A;text-align:left'>"
                        f"<th>Evidence source</th><th>Supports damage</th><th>Supports healthy</th><th>Undecided</th><th>Alone it would say</th>"
                        f"</tr></thead><tbody>{rows}<tr style='border-top:1px solid #303034'><td><b>Fused</b></td>"
                        f"<td class='num'><b>{f['m'][1]:.2f}</b></td><td class='num'>{f['m'][0]:.2f}</td><td class='num'>{f['m'][2]:.2f}</td>"
                        f"<td>{'damage' if r['declared_damage'] else 'no damage'} ({f['rule']} rule)</td></tr></tbody></table>",
                        unsafe_allow_html=True)
            sid_truth = next((k for k, v in shm.SCENARIOS.items() if shm.scenario_config(k).dict() == cfgd), None)
            truth_txt = shm.SCENARIOS[sid_truth]["name"] if sid_truth else (
                f"damage at element(s) {', '.join(map(str, shm.damaged_elements(cfg)))}, {cfg.severity:.0%} stiffness loss"
                if shm.damaged_elements(cfg) else "no damage")
            st.markdown(f"<p class='quiet'>Simulated truth for this case: {truth_txt}.</p>", unsafe_allow_html=True)
            st.markdown("<p class='quiet'>Acoustic emission can confirm active damage, but silence is not counted as evidence of "
                        "health: dormant cracks emit nothing. When sources conflict strongly, the conflict is kept as "
                        "uncertainty (Yager's rule) instead of being normalised away.</p>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                ratio = r["features"]["strain_pattern"]/ref["cal"].ref["strain_pattern"]
                fig = go.Figure(go.Bar(x=[f"G{i}" for i in shm.GAUGE_ELS], y=ratio-1,
                                       marker_color=[C["caution"] if abs(v-1) == np.max(np.abs(ratio-1)) else C["mute"] for v in ratio]))
                chart(fig, "Strain change against the healthy reference", h=300, yt="relative change")
            with c2:
                fig = go.Figure(go.Bar(x=[f"{p:.2f} m" for p in shm.AE_POS], y=r["features"]["ae"], marker_color=C["sub"]))
                fig.add_hline(y=float(np.mean(ref["cal"].ref["ae"])), line=dict(color=C["faint"], dash="dot"),
                              annotation_text="healthy level")
                chart(fig, "Acoustic-emission hits per sensor", h=300, yt="hits")

# =====================================================================================================
elif page == "trust":
    header("trust")
    st.markdown("<p class='quiet' style='max-width:70ch'>The scenario: from 30 s the GPS develops an 8 m drifting bias while the "
                "receiver keeps reporting 0.5 m accuracy. Four filter designs process exactly the same data. Watch whether each "
                "one's claimed error bar still contains the truth.</p>", unsafe_allow_html=True)

    @st.cache_data(show_spinner=False)
    def trap_run(seed):
        base = nav.scenario_config("NAV-04")
        sim = nav.simulate(base, np.random.default_rng(seed))
        out = {}
        for lab, over in nav.TRAP_VARIANTS.items():
            c = replace(base, **over); e = nav.run_ekf(sim, c); cs = nav.consistency(sim, e)
            out[lab] = dict(err=np.linalg.norm(sim["p"]-e["p"], axis=1), sd2=2*np.sqrt(np.einsum("nii->n", e["Pfull"][:, :3, :3])),
                            nees=cs["mean_nees_pos"], cover=cs["coverage_pos"], rmse=nav.evaluate(sim, c, e)["rmse_overall"],
                            alarm=nav.nis_window_alarm(e["nis"])[0])
        return sim["t"], out

    with st.spinner("Running four filter designs on the same data"):
        t, runs = trap_run(seed)
    plain = {"optimistic": "Trusts the receiver", "inflated (oracle)": "Inflated by the true bias (hindsight)",
             "honest 2 m + NIS gate": "Honest noise and outlier gate", "bias-state": "Models the bias explicitly"}
    pick = st.radio("Design to inspect", list(runs), format_func=lambda k: plain[k], horizontal=True, index=0)
    r = runs[pick]
    if r["cover"] < 0.5:
        state, head = "NO-GO", "Confidently wrong: the claimed error bar excludes the truth most of the time"
    elif r["cover"] < 0.9:
        state, head = "CAUTION", "Partly honest: the claimed error bar misses the truth too often"
    else:
        state, head = "GO", "Honest: the claimed error bar contains the truth"
    alarm = f"{r['alarm']:.1f} s" if r["alarm"] is not None else "never"
    notes = {"optimistic": "An innovation monitor would have flagged this design almost immediately.",
             "inflated (oracle)": "Uses the true bias size, which no designer knows in advance. Shown only for reference.",
             "honest 2 m + NIS gate": "The slow drift hides inside the innovations, so the gate rejects nothing and the monitor stays quiet.",
             "bias-state": "Estimates the bias as its own state. Consistent without knowing the bias size, at the cost of wider bars."}
    annunciator(state, head, notes[pick], figs=(("truth inside 2σ", f"{r['cover']:.0%}"), ("RMS error", f"{r['rmse']:.1f} m"),
                                                 ("monitor alarm", alarm)))
    fig = go.Figure()
    fig.add_vrect(x0=30, x1=60, fillcolor=C["well"], line_width=0, layer="below")
    fig.add_annotation(x=45, y=1.02, yref="paper", text="bias ramps up", showarrow=False, font=dict(color=C["mute"]))
    fig.add_scatter(x=t, y=r["sd2"], name="What the filter claims (2σ)", line=dict(color=C["sub"], dash="dot"), fill="tozeroy",
                    fillcolor="rgba(178,178,182,.08)")
    fig.add_scatter(x=t, y=r["err"], name="Actual error", line=dict(color=STATE_COLOR[state], width=2))
    chart(fig, "Actual error against the filter's own claim", h=380, xt="Time [s]", yt="3-D position error [m]")
    st.markdown("<p class='quiet' style='max-width:72ch'>All four designs end up with similar accuracy, because GPS and an IMU "
                "alone cannot tell a slow bias from real motion. The difference is honesty, and honesty decides whether a "
                "downstream system can safely rely on the reported accuracy.</p>", unsafe_allow_html=True)

# =====================================================================================================
elif page == "practice":
    header("practice")
    if "blind" not in st.session_state:
        rng = np.random.default_rng()
        st.session_state.blind = dict(sid=str(rng.choice(list(shm.SCENARIOS))), seed=int(rng.integers(1000, 9999)), revealed=False)
    b = st.session_state.blind
    cfg = shm.scenario_config(b["sid"]); r = shm_run(cfg.dict(), b["seed"], seed); ref = shm_reference(seed)
    c1, c2 = st.columns(2)
    with c1:
        ratio = r["features"]["strain_pattern"]/ref["cal"].ref["strain_pattern"]
        chart(go.Figure(go.Bar(x=[f"G{i}" for i in shm.GAUGE_ELS], y=ratio-1, marker_color=C["mute"])),
              "Strain change against healthy reference", h=300, yt="relative change")
    with c2:
        fig = go.Figure(go.Bar(x=[f"{p:.2f} m" for p in shm.AE_POS], y=r["features"]["ae"], marker_color=C["sub"]))
        fig.add_hline(y=float(np.mean(ref["cal"].ref["ae"])), line=dict(color=C["faint"], dash="dot"), annotation_text="healthy level")
        chart(fig, "Acoustic-emission hits", h=300, yt="hits")
    st.markdown(f"<p>Vibration frequencies moved by <b class='num'>{-100*r['di'][0]:+.2f} %</b> in total across the first three modes "
                f"(negative means softer).</p>", unsafe_allow_html=True)
    with st.form("practice_form"):
        verdict = st.radio("Your verdict", ["Fit to fly", "Check a sensor", "Ground and inspect"], horizontal=True)
        el = st.slider("If you would inspect, which element?", 0, 19, 10)
        commit = st.form_submit_button("Commit verdict and reveal")
    if commit: b["revealed"] = True
    if b["revealed"]:
        adv = decide.advise_structure(cfg, r, ref)
        mine = {"Fit to fly": "GO", "Check a sensor": "CAUTION", "Ground and inspect": "NO-GO"}[verdict]
        truth_d = shm.damaged_elements(cfg)
        annunciator(adv["state"], f"MSF01: {adv['headline']}", f"{adv['action']} Ground truth: {shm.SCENARIOS[b['sid']]['name']}.",
                    figs=(("your call", verdict), ("matches MSF01", "yes" if mine == adv["state"] else "no"),
                          ("true damage", ", ".join(f"element {e}" for e in truth_d) or "none")))
    st.button("Draw another case", key="newcase", on_click=lambda: st.session_state.pop("blind", None))

# =====================================================================================================
elif page == "lab":
    header("lab")
    t1, t2, t3, t4 = st.tabs(["Scenario replay", "Navigation Monte Carlo", "Structure batch", "Stored results"])

    @st.cache_data(show_spinner=False)
    def nav_replay(sid, seed):
        cfg = nav.scenario_config(sid)
        sim, res, m = nav.run_all(cfg, seed=seed)
        return cfg, sim["t"], sim["p"], {k: v["p"] for k, v in res.items()}, m

    with t1:
        sid = st.selectbox("Scenario", ["NAV-01", "NAV-02", "NAV-03", "NAV-05"], index=2,
                           format_func=lambda s: f"{s}: {nav.SCENARIOS[s]['name']}")
        with st.spinner("Simulating"):
            cfg, t, p, est, m = nav_replay(sid, seed)
        fig = go.Figure()
        if cfg.dropout: fig.add_vrect(x0=cfg.dropout[0], x1=cfg.dropout[1], fillcolor=C["well"], line_width=0, layer="below")
        tones = [C["lit"], C["sub"], C["mute"], C["mute"], C["sub"], C["faint"], C["faint"]]
        dashes = ["solid", "dash", "dot", "dashdot", "longdash", "dot", "dashdot"]
        for (k, v), col, d in zip(est.items(), tones, dashes):
            fig.add_scatter(x=t, y=np.linalg.norm(v-p, axis=1), name=k, line=dict(color=col, dash=d, width=1.5))
        fig.update_yaxes(type="log", range=[-1.5, 3.5])
        chart(fig, "Position error by estimator (log scale)", h=400, xt="Time [s]", yt="m")
        st.dataframe({k: {a: round(v2, 3) for a, v2 in v.items()} for k, v in m.items()}, width="stretch")
        st.caption("INS-coast and VO-coast hand over from the EKF when GPS is lost and use its bias estimates. "
                   "Raw baselines use no bias knowledge and are lower bounds only.")
    with t2:
        c1, c2, c3 = st.columns(3)
        sid = c1.selectbox("Scenario ", ["NAV-01", "NAV-02", "NAV-03", "NAV-05"], index=2)
        n = c2.number_input("Paired runs", 2, 100, 10)
        ukf = c3.toggle("Include UKF (slower)", True)
        if st.button("Run campaign", key="primary_mc"):
            bar = st.progress(0.0); series = {}
            rows = ex.nav_monte_carlo(sid, int(n), seed, ukf=ukf, progress=bar.progress, series=series)
            base = ex.save_run(f"mc_{sid}", rows, meta=dict(seed=seed))
            st.session_state.last_mc = (sid, rows, base.name, {k: ex.anees_epochs(v) for k, v in series.items()})
        if "last_mc" in st.session_state:
            sid, rows, base_name, anees = st.session_state.last_mc
            table = [["estimator", "RMSE overall", "RMSE denied", "RMSE recovery", "NEES", "NIS", "coverage"]]
            summ = {mm: ex.summarize_nav(rows, mm) for mm in ("rmse_overall", "rmse_denied", "rmse_recovery", "mean_nees", "mean_nis", "coverage")}
            for e in summ["rmse_overall"]:
                table.append([e] + [ex.fmt(summ[mm].get(e, {}).get("mean", float("nan"))) for mm in summ])
            st.table(table)
            for k, a in anees.items():
                st.markdown(f"{k}: per-epoch position ANEES {a['mean']:.2f}, {a['frac_inside']:.0%} of epochs inside "
                            f"[{a['lo']:.2f}, {a['hi']:.2f}].")
            if any(rr["estimator"] == "UKF" for rr in rows):
                pc = ex.paired_compare(ex.by(rows, "estimator", "EKF", "rmse_overall"), ex.by(rows, "estimator", "UKF", "rmse_overall"), "EKF", "UKF")
                st.markdown(f"Paired EKF minus UKF RMSE: {pc['mean_diff']:.4f} m, 95 % CI [{pc['ci95'][0]:.4f}, {pc['ci95'][1]:.4f}], "
                            f"Wilcoxon p = {pc['wilcoxon_p']:.3g} (n = {pc['n']}).")
            pdf = ex.RESULTS/f"report_{sid}.pdf"
            ex.export_pdf(pdf, f"MSF01 Monte Carlo {sid}", [(nav.SCENARIOS[sid]["name"], [f"{len(rows)} rows, seed base {seed}."], table)])
            st.download_button("Download PDF report", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf")
            st.caption(f"Saved results/{base_name}.json and .csv")
    with t3:
        nt = st.number_input("Runs per scenario", 1, 50, 5)
        if st.button("Run batch", key="primary_shm"):
            bar = st.progress(0.0)
            rows, _ = ex.shm_batch(int(nt), seed, progress=bar.progress)
            base = ex.save_run("shm_batch", rows, meta=dict(seed=seed))
            st.dataframe(rows, width="stretch"); st.caption(f"Saved results/{base.name}.json and .csv")
    with t4:
        files = sorted(ex.RESULTS.glob("*.json"), reverse=True) if ex.RESULTS.exists() else []
        if files:
            fsel = st.selectbox("Result file", files, format_func=lambda p: p.name)
            d = ex.load_run(fsel)
            st.json(d if "rows" not in d else dict(name=d["name"], created=d["created"], meta=d["meta"], n_rows=len(d["rows"])))
            if "rows" in d: st.dataframe(d["rows"], width="stretch")
        else:
            st.info("No stored results yet. Run a campaign in the Navigation Monte Carlo tab.")
