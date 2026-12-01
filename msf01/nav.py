"""MSF01 navigation: ENU nav frame, FRD body frame, scalar-first Hamilton quaternions (q_nb: body->nav).

Truth is generated with a HIGHER-fidelity model than the estimators use (closed-form position/velocity,
attitude integrated with 20 sub-steps per IMU sample), so the filters carry genuine discretisation model error.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import numpy as np
from scipy.stats import chi2

G_N = np.array([0.0, 0.0, -9.81])  # ENU gravity
NIS_GATE_3DOF = float(chi2.ppf(0.999, 3))


# ---------------- quaternion utilities (scalar-first Hamilton) ----------------
def qmul(a, b):
    a0, a1, a2, a3 = np.moveaxis(np.asarray(a), -1, 0)
    b0, b1, b2, b3 = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack([a0*b0 - a1*b1 - a2*b2 - a3*b3,
                     a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1,
                     a0*b3 + a1*b2 - a2*b1 + a3*b0], axis=-1)


def qexp(rv):
    """Rotation vector -> unit quaternion (vectorised over leading axes)."""
    rv = np.asarray(rv, float)
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    safe = np.where(ang > 1e-12, ang, 1.0)
    k = np.where(ang > 1e-12, np.sin(0.5*ang)/safe, 0.5)
    return np.concatenate([np.cos(0.5*ang), k*rv], axis=-1)


def qlog(q):
    q = np.asarray(q, float)
    q = q*np.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2*np.arctan2(s, q[..., :1])
    safe = np.where(s > 1e-12, s, 1.0)
    return np.where(s > 1e-12, ang/safe, 2.0)*v


def qconj(q):
    return np.asarray(q)*np.array([1, -1, -1, -1])


def qrot_batch(q):
    """Rotation matrix C(q) with x_n = C x_b; works for (4,) or (N,4)."""
    w, x, y, z = np.moveaxis(np.asarray(q), -1, 0)
    return np.stack([np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], -1),
                     np.stack([2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], -1),
                     np.stack([2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1)], -2)


qrot = qrot_batch


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


# ---------------- configuration ----------------
@dataclass
class NavConfig:
    T: float = 120.0
    imu_hz: float = 50.0
    gps_hz: float = 5.0
    vo_hz: float = 10.0
    gps_sigma: float = 2.0
    vo_sigma: float = 0.05           # m/s per axis, body frame
    acc_sigma: float = 0.05          # m/s^2 per sample
    gyr_sigma: float = 0.002         # rad/s per sample
    acc_bias0: float = 0.05          # m/s^2 1-sigma initial bias
    gyr_bias0: float = 0.002         # rad/s 1-sigma initial bias
    acc_rw: float = 2e-4             # m/s^2 per sqrt(s)
    gyr_rw: float = 2e-5             # rad/s per sqrt(s)
    p0: float = 1.0
    v0: float = 0.1
    att0: float = 0.01
    dropout: tuple | None = (50.0, 70.0)
    use_vo: bool = True
    use_gps: bool = True
    gps_bias_max: float = 0.0        # NAV-04: ramping GPS bias magnitude (m)
    gps_bias_window: tuple = (30.0, 60.0)
    filter_gps_sigma: float | None = None   # GPS white sigma the filter *believes*; None = truth
    gps_bias_states: bool = False    # augment EKF with 3 first-order Gauss-Markov GPS bias states (18 states)
    gps_bias_tau: float = 60.0       # s, GM correlation time (design value, not the truth)
    gps_bias_sd: float = 5.0         # m, GM steady-state sigma (design value)
    nis_gate: float | None = None    # reject GPS updates with NIS above this (chi2_3 99.9% = 16.27)
    q_inflate: float = 1.0           # process-noise multiplier (tuning knob for model error)

    def dict(self):
        return asdict(self)


SCENARIOS = {
    "NAV-01": dict(name="Nominal GPS+IMU+VO", dropout=None),
    "NAV-02": dict(name="20 s GPS dropout, IMU only", use_vo=False),
    "NAV-03": dict(name="20 s GPS dropout, VO aiding", use_vo=True),
    "NAV-04": dict(name="Confidence Trap: biased GPS, optimistic covariance", dropout=None, use_vo=False,
                   gps_bias_max=8.0, filter_gps_sigma=0.5),
    "NAV-05": dict(name="UKF stress: 0.5 rad initial attitude error, 1 Hz GPS, dropout", att0=0.5, gps_hz=1.0,
                   use_vo=False),
}
# Trap variants on identical data. 'inflated' uses the simulated bias bound — oracle knowledge, kept only as a
# reference point; 'bias-state' and 'nis-gate' use only information a designer could have.
TRAP_INFLATED_SIGMA = float(np.sqrt(2.0**2 + 8.0**2))
TRAP_VARIANTS = {
    "optimistic": dict(),
    "inflated (oracle)": dict(filter_gps_sigma=TRAP_INFLATED_SIGMA),
    "honest 2 m + NIS gate": dict(filter_gps_sigma=2.0, nis_gate=NIS_GATE_3DOF),
    "bias-state": dict(filter_gps_sigma=2.0, gps_bias_states=True),
}


def nis_window_alarm(nis, window=25, dof=3, p_run=0.01):
    """Windowed NIS test: alarm when the mean NIS over `window` consecutive GPS epochs exceeds the
    chi2(dof*window)/window bound. p_run is the per-RUN false-alarm budget, split (Bonferroni) over the
    len(nis)/window effectively independent windows — a per-window threshold alone gives frequent false
    alarms over hundreds of overlapping windows. Returns (first alarm time or None, alarm mask per epoch)."""
    if len(nis) < window: return None, np.zeros(len(nis), bool)
    bound = chi2.ppf(1-p_run/max(1.0, len(nis)/window), dof*window)/window
    m = np.convolve(nis[:, 1], np.ones(window)/window, "valid")
    mask = np.r_[np.zeros(window-1, bool), m > bound]
    return (float(nis[np.argmax(mask), 0]) if mask.any() else None), mask


def scenario_config(sid: str, **over) -> NavConfig:
    d = {k: v for k, v in SCENARIOS[sid].items() if k != "name"}
    d.update(over)
    return NavConfig(**d)


# ---------------- truth (higher fidelity) + sensors ----------------
P0_TRUTH = np.array([0.0, 0.0, 100.0])
V0_TRUTH = np.array([16.0, 0.0, 1.0])


def _accel_n(t):
    return np.stack([-0.2*np.sin(0.05*t), 0.54*np.cos(0.03*t), -0.1*np.sin(0.1*t)], -1)


def _vel_n(t):  # exact integral of _accel_n
    return V0_TRUTH + np.stack([4.0*(np.cos(0.05*t)-1), 18.0*np.sin(0.03*t), np.cos(0.1*t)-1], -1)


def _pos_n(t):  # exact integral of _vel_n
    t = np.asarray(t)[..., None]
    return P0_TRUTH + V0_TRUTH*t + np.concatenate([4.0*(np.sin(0.05*t)/0.05 - t), 18.0*(1-np.cos(0.03*t))/0.03,
                                                    np.sin(0.1*t)/0.1 - t], -1)


def _omega_b(t):
    return np.stack([0.02*np.sin(0.3*t), 0.015*np.sin(0.2*t + 1.0), 0.03*np.sin(0.04*t)], -1)


def mech_step(p, v, q, f, w, dt):
    """Estimator strapdown mechanization (vectorised over leading axis). f, w already bias-corrected and
    held constant over the step — this is the estimator's (lower-fidelity) model."""
    a = (qrot_batch(q) @ f[..., None])[..., 0] + G_N
    p2 = p + v*dt + 0.5*a*dt*dt
    v2 = v + a*dt
    q2 = qmul(q, qexp(w*dt))
    return p2, v2, q2/np.linalg.norm(q2, axis=-1, keepdims=True)


def simulate(cfg: NavConfig, rng: np.random.Generator, substeps: int = 20):
    dt = 1.0/cfg.imu_hz
    n = int(round(cfg.T*cfg.imu_hz)) + 1
    t = np.arange(n)*dt
    P, V, a_n, w_b = _pos_n(t), _vel_n(t), _accel_n(t), _omega_b(t)
    Q = np.zeros((n, 4)); Q[0] = qexp(np.array([0.0, 0.0, 0.3]))
    h = dt/substeps
    # midpoint sub-stepping of the true body rate; the sub-step rotations of each IMU interval are composed
    # with an order-preserving pairwise reduction (vectorised over all intervals)
    tsub = t[:-1, None] + (np.arange(substeps)[None, :] + 0.5)*h
    dq = qexp(_omega_b(tsub)*h)                                  # (n-1, substeps, 4)
    while dq.shape[1] > 1:
        if dq.shape[1] % 2:
            dq = np.concatenate([dq, np.broadcast_to([1.0, 0, 0, 0], (n-1, 1, 4))], 1)
        dq = qmul(dq[:, 0::2], dq[:, 1::2])
    dq = dq[:, 0]
    for k in range(n-1):
        qk = qmul(Q[k], dq[k])
        Q[k+1] = qk/np.linalg.norm(qk)
    F = np.einsum("nji,nj->ni", qrot_batch(Q), a_n - G_N)   # instantaneous specific force, body frame

    ba = rng.normal(0, cfg.acc_bias0, 3) + np.cumsum(rng.normal(0, cfg.acc_rw*np.sqrt(dt), (n, 3)), 0)
    bg = rng.normal(0, cfg.gyr_bias0, 3) + np.cumsum(rng.normal(0, cfg.gyr_rw*np.sqrt(dt), (n, 3)), 0)
    f_m = F + ba + rng.normal(0, cfg.acc_sigma, (n, 3))
    w_m = w_b + bg + rng.normal(0, cfg.gyr_sigma, (n, 3))

    gstep = int(round(cfg.imu_hz/cfg.gps_hz))
    gidx = np.arange(gstep, n, gstep)
    if cfg.dropout:
        gidx = gidx[(t[gidx] < cfg.dropout[0]) | (t[gidx] >= cfg.dropout[1])]
    if not cfg.use_gps:
        gidx = gidx[:0]
    bias = np.zeros((len(gidx), 3))
    if cfg.gps_bias_max:
        t0, t1 = cfg.gps_bias_window
        ramp = np.clip((t[gidx]-t0)/(t1-t0), 0, 1)
        bias = ramp[:, None]*np.array([0.8, -0.6, 0.0])*cfg.gps_bias_max
    gps = P[gidx] + bias + rng.normal(0, cfg.gps_sigma, (len(gidx), 3))

    # VO: incremental displacement over the frame interval, in body frame at frame end -> velocity pseudo-measurement
    vstep = int(round(cfg.imu_hz/cfg.vo_hz))
    vidx = np.arange(vstep, n, vstep) if cfg.use_vo else np.arange(0)
    vo = np.array([qrot(Q[k]).T @ ((P[k]-P[k-vstep])/(vstep*dt)) for k in vidx]).reshape(-1, 3)
    vo = vo + rng.normal(0, cfg.vo_sigma, vo.shape)

    x0err = np.concatenate([rng.normal(0, cfg.p0, 3), rng.normal(0, cfg.v0, 3), rng.normal(0, cfg.att0, 3)])
    return dict(t=t, dt=dt, p=P, v=V, q=Q, f_m=f_m, w_m=w_m, ba=ba, bg=bg, gidx=gidx, gps=gps,
                gps_bias=bias, vidx=vidx, vo=vo, vo_T=vstep*dt, x0err=x0err)


# ---------------- shared filter pieces ----------------
def _nstate(cfg):
    return 18 if cfg.gps_bias_states else 15


def _P0(cfg):
    d = np.r_[[cfg.p0**2]*3, [cfg.v0**2]*3, [cfg.att0**2]*3, [cfg.acc_bias0**2]*3, [cfg.gyr_bias0**2]*3]
    if cfg.gps_bias_states: d = np.r_[d, [cfg.gps_bias_sd**2]*3]
    return np.diag(d)


def _Qd(cfg, dt):
    d = cfg.q_inflate*np.r_[[0]*3, [(cfg.acc_sigma*dt)**2]*3, [(cfg.gyr_sigma*dt)**2]*3,
                            [cfg.acc_rw**2*dt]*3, [cfg.gyr_rw**2*dt]*3]
    if cfg.gps_bias_states: d = np.r_[d, [cfg.gps_bias_sd**2*(1-np.exp(-2*dt/cfg.gps_bias_tau))]*3]
    return np.diag(d)


def _init_state(sim):
    e = sim["x0err"]
    return (sim["p"][0]+e[:3], sim["v"][0]+e[3:6], qmul(sim["q"][0], qexp(e[6:9])), np.zeros(3), np.zeros(3))


def _r_gps(cfg):
    s = cfg.filter_gps_sigma if cfg.filter_gps_sigma is not None else cfg.gps_sigma
    return np.eye(3)*s**2


def _schedule(sim):
    return ({int(k): i for i, k in enumerate(sim["gidx"])}, {int(k): i for i, k in enumerate(sim["vidx"])})


def _measurements(k, sim, gmap, vmap, p, v, q, ba, Rg, Rv, N=15, bgps=None):
    """Yields (z, H, R, h, is_gps, v_off). VO is a frame-averaged velocity, so it is predicted at mid-interval:
    v_avg = v - a*T_vo/2 (v_off = -a*T_vo/2), with the nav acceleration a from the latest bias-corrected IMU sample."""
    if k in gmap:
        H = np.zeros((3, N)); H[:, 0:3] = np.eye(3)
        h = p.copy()
        if N == 18: H[:, 15:18] = np.eye(3); h = h + bgps
        yield sim["gps"][gmap[k]], H, Rg, h, True, None
    if k in vmap:
        C = qrot(q)
        v_off = -0.5*sim["vo_T"]*(C @ (sim["f_m"][max(k-1, 0)] - ba) + G_N)
        vb = C.T @ (v + v_off)
        H = np.zeros((3, N)); H[:, 3:6] = C.T; H[:, 6:9] = skew(vb)
        yield sim["vo"][vmap[k]], H, Rv, vb, False, v_off


def _inject(p, v, q, ba, bg, dx):
    q = qmul(q, qexp(dx[6:9]))
    return p+dx[0:3], v+dx[3:6], q/np.linalg.norm(q), ba+dx[9:12], bg+dx[12:15]


def _alloc(n, N=15):
    return dict(p=np.zeros((n, 3)), v=np.zeros((n, 3)), q=np.zeros((n, 4)), ba=np.zeros((n, 3)),
                bg=np.zeros((n, 3)), Pfull=np.zeros((n, N, N)), bgps=np.zeros((n, 3)))


def _store(o, k, p, v, q, ba, bg, P, bgps=None):
    o["p"][k], o["v"][k], o["q"][k], o["ba"][k], o["bg"][k], o["Pfull"][k] = p, v, q, ba, bg, P
    if bgps is not None: o["bgps"][k] = bgps


# ---------------- 15-state error-state EKF (+ optional 3 GPS-bias states) ----------------
def run_ekf(sim, cfg: NavConfig):
    dt = sim["dt"]; n = len(sim["t"]); N = _nstate(cfg)
    p, v, q, ba, bg = _init_state(sim); bgps = np.zeros(3)
    Pm = _P0(cfg); Qd = _Qd(cfg, dt); Rg = _r_gps(cfg); Rv = np.eye(3)*cfg.vo_sigma**2
    phi_b = np.exp(-dt/cfg.gps_bias_tau)
    gmap, vmap = _schedule(sim)
    out = _alloc(n, N); nis = []; rejected = []
    for k in range(n):
        if k > 0:
            f = sim["f_m"][k-1]-ba; w = sim["w_m"][k-1]-bg
            C = qrot(q)
            A = np.zeros((N, N))
            A[0:3, 3:6] = np.eye(3)
            A[3:6, 6:9] = -C @ skew(f); A[3:6, 9:12] = -C
            A[6:9, 6:9] = -skew(w); A[6:9, 12:15] = -np.eye(3)
            Fk = np.eye(N) + A*dt
            if N == 18:
                Fk[15:18, 15:18] = np.eye(3)*phi_b; bgps = bgps*phi_b
            p, v, q = mech_step(p, v, q, f, w, dt)
            Pm = Fk @ Pm @ Fk.T + Qd
        for z, H, R, h, is_gps, _ in _measurements(k, sim, gmap, vmap, p, v, q, ba, Rg, Rv, N, bgps):
            y = z - h
            S = H @ Pm @ H.T + R
            if is_gps:
                d2 = float(y @ np.linalg.solve(S, y)); nis.append((sim["t"][k], d2))
                if cfg.nis_gate is not None and d2 > cfg.nis_gate:
                    rejected.append(sim["t"][k]); continue
            K = np.linalg.solve(S, H @ Pm).T
            dx = K @ y
            p, v, q, ba, bg = _inject(p, v, q, ba, bg, dx)
            if N == 18: bgps = bgps + dx[15:18]
            IKH = np.eye(N) - K @ H
            Pm = IKH @ Pm @ IKH.T + K @ R @ K.T  # Joseph form
        _store(out, k, p, v, q, ba, bg, Pm, bgps)
    out["nis"] = np.array(nis).reshape(-1, 2)
    out["rejected"] = np.array(rejected)
    return out


# ---------------- quaternion-aware error-state UKF ----------------
def run_ukf(sim, cfg: NavConfig, alpha=0.1, beta=2.0, kappa=0.0):
    """Sigma points on the 15-D error; attitude mapped through exp/log about the propagated central point.
    Same P0, Q, R and measurement schedule as the EKF. (No GPS-bias augmentation / NIS gating.)"""
    assert not cfg.gps_bias_states and cfg.nis_gate is None, "UKF implements the 15-state design only"
    dt = sim["dt"]; n = len(sim["t"]); L = 15
    lam = alpha**2*(L+kappa) - L
    Wm = np.full(2*L+1, 1/(2*(L+lam))); Wc = Wm.copy()
    Wm[0] = lam/(L+lam); Wc[0] = Wm[0] + 1 - alpha**2 + beta
    p, v, q, ba, bg = _init_state(sim)
    Pm = _P0(cfg); Qd = _Qd(cfg, dt); Rg = _r_gps(cfg); Rv = np.eye(3)*cfg.vo_sigma**2
    gmap, vmap = _schedule(sim)
    out = _alloc(n); nis = []

    def sigmas(Pm):
        S = np.linalg.cholesky((L+lam)*(Pm+Pm.T)/2)
        return np.vstack([np.zeros(L), S.T, -S.T])

    for k in range(n):
        if k > 0:
            X = sigmas(Pm)
            qs = qmul(q, qexp(X[:, 6:9])); bas = ba+X[:, 9:12]; bgs = bg+X[:, 12:15]
            ps, vs, qs = mech_step(p+X[:, 0:3], v+X[:, 3:6], qs, sim["f_m"][k-1]-bas, sim["w_m"][k-1]-bgs, dt)
            q_ref = qs[0]
            E = np.hstack([ps, vs, qlog(qmul(qconj(q_ref), qs)), bas, bgs])
            m = Wm @ E
            p, v, ba, bg = m[0:3], m[3:6], m[9:12], m[12:15]
            q = qmul(q_ref, qexp(m[6:9])); q /= np.linalg.norm(q)
            D = E - m
            Pm = (D.T*Wc) @ D + Qd
        for z, _, R, _, is_gps, v_off in _measurements(k, sim, gmap, vmap, p, v, q, ba, Rg, Rv):
            X = sigmas(Pm)
            if is_gps:
                Z = p + X[:, 0:3]
            else:
                Cs = qrot_batch(qmul(q, qexp(X[:, 6:9])))
                Z = np.einsum("nji,nj->ni", Cs, v + v_off + X[:, 3:6])
            zm = Wm @ Z; Dz = Z - zm
            S = (Dz.T*Wc) @ Dz + R
            K = np.linalg.solve(S, ((X.T*Wc) @ Dz).T).T
            y = z - zm
            if is_gps: nis.append((sim["t"][k], float(y @ np.linalg.solve(S, y))))
            p, v, q, ba, bg = _inject(p, v, q, ba, bg, K @ y)
            Pm = Pm - K @ S @ K.T
        _store(out, k, p, v, q, ba, bg, Pm)
    out["nis"] = np.array(nis).reshape(-1, 2)
    return out


# ---------------- baselines ----------------
def run_gps_cv_kf(sim, cfg: NavConfig, q_acc=0.5):
    """GPS-only constant-velocity Kalman filter (white-acceleration model, q_acc m/s^2); predicts through outages."""
    dt = sim["dt"]; n = len(sim["t"])
    x = np.r_[sim["p"][0] + sim["x0err"][:3], sim["v"][0] + sim["x0err"][3:6]]
    P = np.diag(np.r_[[cfg.p0**2]*3, [max(cfg.v0, 1.0)**2]*3])
    F = np.eye(6); F[:3, 3:] = np.eye(3)*dt
    G = np.vstack([np.eye(3)*dt**2/2, np.eye(3)*dt]); Q = G @ G.T*q_acc**2
    H = np.hstack([np.eye(3), np.zeros((3, 3))]); R = _r_gps(cfg)
    gmap = {int(k): i for i, k in enumerate(sim["gidx"])}
    out = np.zeros((n, 3))
    for k in range(n):
        if k > 0: x = F @ x; P = F @ P @ F.T + Q
        if k in gmap:
            S = H @ P @ H.T + R; K = np.linalg.solve(S, H @ P).T
            x = x + K @ (sim["gps"][gmap[k]] - H @ x); P = (np.eye(6) - K @ H) @ P
        out[k] = x[:3]
    return dict(p=out)


def run_dead_reckoning(sim):
    """Raw IMU dead reckoning from the initial estimate, no bias knowledge (lower bound, not a fair competitor)."""
    p, v, q, _, _ = _init_state(sim)
    n = len(sim["t"]); P = np.zeros((n, 3)); P[0] = p
    for k in range(1, n):
        p, v, q = mech_step(p, v, q, sim["f_m"][k-1], sim["w_m"][k-1], sim["dt"])
        P[k] = p
    return dict(p=P)


def run_ins_coast(sim, cfg: NavConfig, ekf):
    """Fair INS baseline: EKF solution until the outage starts, then free inertial coasting using the EKF's
    bias estimates at hand-over (what an unaided INS would actually do in the outage)."""
    p_out = ekf["p"].copy()
    if not cfg.dropout: return dict(p=p_out)
    k0 = int(np.searchsorted(sim["t"], cfg.dropout[0]))
    p, v, q, ba, bg = ekf["p"][k0], ekf["v"][k0], ekf["q"][k0], ekf["ba"][k0], ekf["bg"][k0]
    for k in range(k0+1, len(sim["t"])):
        p, v, q = mech_step(p, v, q, sim["f_m"][k-1]-ba, sim["w_m"][k-1]-bg, sim["dt"])
        p_out[k] = p
    return dict(p=p_out)


def run_vo_only(sim, ekf=None, t_handover=None):
    """VO dead reckoning: gyro-propagated attitude + latest VO body velocity rotated to nav and integrated.
    With an EKF hand-over, starts from the EKF state and uses its gyro-bias estimate (fair version)."""
    n = len(sim["t"]); P = np.zeros((n, 3))
    if ekf is not None:
        k0 = int(np.searchsorted(sim["t"], t_handover)); P[:k0+1] = ekf["p"][:k0+1]
        p, q, bg = ekf["p"][k0], ekf["q"][k0], ekf["bg"][k0]; vel_b = qrot(q).T @ ekf["v"][k0]
    else:
        k0 = 0; p, v, q, _, _ = _init_state(sim); bg = np.zeros(3); vel_b = qrot(q).T @ v; P[0] = p
    vmap = {int(k): i for i, k in enumerate(sim["vidx"])}
    for k in range(k0+1, n):
        q = qmul(q, qexp((sim["w_m"][k-1]-bg)*sim["dt"])); q /= np.linalg.norm(q)
        p = p + qrot(q) @ vel_b*sim["dt"]
        if k in vmap: vel_b = sim["vo"][vmap[k]]
        P[k] = p
    return dict(p=P)


# ---------------- metrics ----------------
def error_states(sim, est):
    dth = qlog(qmul(qconj(est["q"]), sim["q"]))
    return np.hstack([sim["p"]-est["p"], sim["v"]-est["v"], dth, sim["ba"]-est["ba"], sim["bg"]-est["bg"]])


def windows(cfg: NavConfig, t):
    d = cfg.dropout or (cfg.T/2, cfg.T/2)
    return dict(overall=np.ones_like(t, bool), denied=(t >= d[0]) & (t < d[1]),
                recovery=(t >= d[1]) & (t < d[1]+20.0))


def rmse(err_p, mask):
    return float(np.sqrt(np.mean(np.sum(err_p[mask]**2, 1)))) if mask.any() else float("nan")


def consistency(sim, est):
    """NEES over the 15 navigation error states (GPS-bias states, if any, are marginalised out)."""
    e = error_states(sim, est); P = est["Pfull"][:, :15, :15]
    nees = np.einsum("ni,ni->n", e, np.linalg.solve(P, e[..., None])[..., 0])
    nees_pos = np.einsum("ni,ni->n", e[:, :3], np.linalg.solve(P[:, :3, :3], e[:, :3, None])[..., 0])
    sd = np.sqrt(np.einsum("nii->ni", P))
    cover = np.abs(e) <= 2*sd
    return dict(nees=nees, nees_pos=nees_pos, coverage=float(cover.mean()), coverage_pos=float(cover[:, :3].mean()),
                mean_nees=float(nees.mean()), mean_nees_pos=float(nees_pos.mean()),
                mean_nis=float(est["nis"][:, 1].mean()) if len(est["nis"]) else float("nan"))


def evaluate(sim, cfg, est):
    ep = sim["p"] - est["p"]
    r = {f"rmse_{k}": rmse(ep, m) for k, m in windows(cfg, sim["t"]).items()}
    if "Pfull" in est:
        r.update({k: v for k, v in consistency(sim, est).items() if not isinstance(v, np.ndarray)})
    return r


def run_all(cfg: NavConfig, seed: int = 42, ukf=True):
    sim = simulate(cfg, np.random.default_rng(seed))
    res = dict(EKF=run_ekf(sim, cfg))
    if ukf: res["UKF"] = run_ukf(sim, cfg)
    res["GPS-CV-KF"] = run_gps_cv_kf(sim, cfg)
    if cfg.dropout: res["INS-coast"] = run_ins_coast(sim, cfg, res["EKF"])
    if cfg.use_vo and cfg.dropout: res["VO-coast"] = run_vo_only(sim, res["EKF"], cfg.dropout[0])
    res["IMU-DR (raw)"] = run_dead_reckoning(sim)
    if cfg.use_vo: res["VO-only (raw)"] = run_vo_only(sim)
    return sim, res, {k: evaluate(sim, cfg, v) for k, v in res.items()}
