"""MSF01 structural health monitoring: Euler-Bernoulli cantilever FE model, sensor models,
signal-derived features, calibrated Dempster-Shafer fusion, scenario-grouped SVM, template localization."""
from __future__ import annotations
from dataclasses import dataclass, asdict, replace
import numpy as np
from scipy.linalg import eigh
from scipy.signal import welch, find_peaks
from scipy.special import expit


@dataclass
class BeamConfig:
    L: float = 1.0
    n_el: int = 20                   # estimator mesh; sensors/damage are indexed on this grid
    E: float = 70e9
    b: float = 0.05
    h: float = 0.005
    rho: float = 2700.0
    zeta: float = 0.01
    n_modes: int = 8
    damage_el: int | tuple | None = None   # one element or a tuple of adjacent elements
    severity: float = 0.0            # fractional EI loss in the damaged element(s)
    temp_factor: float = 1.0         # global E multiplier (environmental variability)
    fs: float = 1000.0
    T: float = 60.0
    force_rms: float = 1.0           # N, broadband tip excitation
    noise_acc: float = 0.02          # m/s^2
    noise_strain: float = 2e-7       # strain
    ae_rate0: float = 2.0            # background AE hits/s per sensor
    ae_gain: float = 40.0            # crack hits/s per unit severity at reference strain
    ae_eps_ref: float = 3e-5         # reference local strain RMS (set near healthy mid-span RMS at 1 N)
    ae_atten: float = 0.15           # m attenuation length
    crack_active: bool = True        # dormant cracks emit no AE
    faulty_gauge: int | None = None  # index of a strain gauge with gain fault
    fault_gain: float = 1.8
    truth_refine: int = 2            # truth mesh = n_el * truth_refine elements
    truth_root_k: float | None = 2e4 # N m/rad root rotational spring in truth (None = rigid); estimator assumes rigid

    def dict(self):
        return asdict(self)


ACC_NODES = (5, 10, 15, 20)                # accelerometers at (coarse) nodes
GAUGE_ELS = tuple(range(20))               # 20 long-gauge strain sensors (e.g. an FBG array), one per element;
                                           # under tip load the moment is statically determinate, so only a gauge
                                           # spanning the damage sees the local EI loss
AE_POS = (0.15, 0.5, 0.85)                 # acoustic-emission sensor positions (m)

SCENARIOS = {
    "SHM-01": dict(name="Healthy baseline"),
    "SHM-02": dict(name="Mid-span damage 30% EI (el 10)", damage_el=10, severity=0.30),
    "SHM-03": dict(name="Near-root damage 20% EI (el 2)", damage_el=2, severity=0.20),
    "SHM-04": dict(name="Small damage 10% EI, high noise (el 14)", damage_el=14, severity=0.10,
                   noise_strain=8e-7, noise_acc=0.08),
    "SHM-05": dict(name="Healthy beam, faulty strain gauge (gain x1.8)", faulty_gauge=4),
    "SHM-06": dict(name="Healthy beam, -3% stiffness (temperature)", temp_factor=0.97),
    "SHM-07": dict(name="Dormant crack 30% EI (el 10), no AE emission", damage_el=10, severity=0.30,
                   crack_active=False),
    "SHM-08": dict(name="Distributed damage 15% EI over el 6-7", damage_el=(6, 7), severity=0.15),
}


def scenario_config(sid, **over):
    d = {k: v for k, v in SCENARIOS[sid].items() if k != "name"}
    d.update(over)
    return BeamConfig(**d)


def damaged_elements(cfg):
    if cfg.damage_el is None: return ()
    return tuple(int(e) for e in np.atleast_1d(cfg.damage_el))


# ---------------- FE model ----------------
def element_EI(cfg):
    EI = np.full(cfg.n_el, cfg.E*cfg.temp_factor*cfg.b*cfg.h**3/12)
    for e in damaged_elements(cfg):
        EI[e] *= (1 - cfg.severity)
    return EI


def assemble(cfg, refine=1, root_k=None):
    """Hermite beam FE. refine>1 subdivides each element; root_k adds a rotational spring instead of a clamp."""
    ne = cfg.n_el*refine; Le = cfg.L/ne; nd = 2*(ne+1)
    M = np.zeros((nd, nd)); K = np.zeros((nd, nd))
    mA = cfg.rho*cfg.b*cfg.h
    ke0 = np.array([[12, 6*Le, -12, 6*Le], [6*Le, 4*Le**2, -6*Le, 2*Le**2],
                    [-12, -6*Le, 12, -6*Le], [6*Le, 2*Le**2, -6*Le, 4*Le**2]])/Le**3
    me0 = mA*Le/420*np.array([[156, 22*Le, 54, -13*Le], [22*Le, 4*Le**2, 13*Le, -3*Le**2],
                              [54, 13*Le, 156, -22*Le], [-13*Le, -3*Le**2, -22*Le, 4*Le**2]])
    for e, EI in enumerate(np.repeat(element_EI(cfg), refine)):
        s = slice(2*e, 2*e+4)
        K[s, s] += EI*ke0; M[s, s] += me0
    if root_k is None:
        return M[2:, 2:], K[2:, 2:], 2      # clamp w0, theta0
    K[1, 1] += root_k
    return M[1:, 1:], K[1:, 1:], 1          # clamp w0 only


def modal(cfg, truth=False):
    """Estimator model by default (coarse mesh, rigid clamp); truth=True uses the refined, compliant-root model."""
    refine, root_k = (cfg.truth_refine, cfg.truth_root_k) if truth else (1, None)
    M, K, n_fixed = assemble(cfg, refine, root_k)
    w2, phi = eigh(K, M)
    w = np.sqrt(w2[:cfg.n_modes]); phi = phi[:, :cfg.n_modes]   # mass-normalised
    full = np.vstack([np.zeros((n_fixed, cfg.n_modes)), phi])   # re-insert clamped dofs
    return w/(2*np.pi), w, full


def curvature_op(cfg, els, refine=1):
    """Long-gauge strain over coarse element j: mean curvature = (theta_end - theta_start)/L_coarse."""
    Lc = cfg.L/cfg.n_el; nd = 2*(cfg.n_el*refine+1)
    C = np.zeros((len(els), nd))
    for i, e in enumerate(els):
        C[i, 2*e*refine+1] = -1/Lc; C[i, 2*(e+1)*refine+1] = 1/Lc
    return C


# ---------------- response + sensors (truth model) ----------------
def simulate(cfg: BeamConfig, rng: np.random.Generator):
    f_hz, w, phi = modal(cfg, truth=True)
    r = cfg.truth_refine
    n = int(cfg.T*cfg.fs)
    force = rng.normal(0, cfg.force_rms, n)          # broadband tip force
    F = np.fft.rfft(force); om = 2*np.pi*np.fft.rfftfreq(n, 1/cfg.fs)
    tip = 2*cfg.n_el*r
    H = phi[tip][None, :]/(w[None, :]**2 - om[:, None]**2 + 2j*cfg.zeta*w[None, :]*om[:, None])
    Qm = H*F[:, None]                                  # modal displacement spectra
    acc_dofs = [2*k*r for k in ACC_NODES]
    X_acc = -(om[:, None]**2)*(Qm @ phi[acc_dofs].T)
    acc = np.fft.irfft(X_acc, n, axis=0) + rng.normal(0, cfg.noise_acc, (n, len(ACC_NODES)))
    Cg = curvature_op(cfg, GAUGE_ELS, r) @ phi
    strain_clean = np.fft.irfft(Qm @ Cg.T, n, axis=0)*(cfg.h/2)
    strain = strain_clean + rng.normal(0, cfg.noise_strain, strain_clean.shape)
    if cfg.faulty_gauge is not None:
        strain[:, cfg.faulty_gauge] *= cfg.fault_gain
    # AE: background Poisson hits + crack emission only from an ACTIVE crack; rate scales with severity and
    # local strain energy (eps_rms/eps_ref)^2, attenuated exponentially with distance to each sensor
    ae = np.array([rng.poisson(cfg.ae_rate0*cfg.T) for _ in AE_POS], float)
    dmg = damaged_elements(cfg)
    if dmg and cfg.severity > 0 and cfg.crack_active:
        for e in dmg:
            xd = (e+0.5)*cfg.L/cfg.n_el
            eps = strain_clean[:, GAUGE_ELS.index(e)].std()
            src = cfg.ae_gain*cfg.severity*(eps/cfg.ae_eps_ref)**2/len(dmg)
            for i, xs in enumerate(AE_POS):
                ae[i] += rng.poisson(src*np.exp(-abs(xs-xd)/cfg.ae_atten)*cfg.T)
    return dict(t=np.arange(n)/cfg.fs, acc=acc, strain=strain, ae=ae, f_true=f_hz, force=force,
                strain_clean_rms=strain_clean.std(0))


# ---------------- signal-derived features ----------------
def estimate_frequencies(acc, fs, guesses, band=0.12):
    """Peak-pick summed Welch PSD near each guess; parabolic interpolation on log-PSD."""
    f, P = welch(acc, fs=fs, nperseg=min(len(acc), 16384), axis=0)
    S = np.log(P.sum(1))
    out = []
    for g in guesses:
        idx = np.where((f > g*(1-band)) & (f < g*(1+band)))[0]
        i = idx[np.argmax(S[idx])]
        a, b, c = S[i-1], S[i], S[i+1]
        d = 0.5*(a-c)/(a-2*b+c) if (a-2*b+c) != 0 else 0.0
        out.append(f[i] + d*(f[1]-f[0]))
    return np.array(out)


def features(sig, cfg, baseline_guess):
    fr = estimate_frequencies(sig["acc"], cfg.fs, baseline_guess)
    rms = sig["strain"].std(0)
    return dict(freqs=fr, strain_pattern=rms/np.linalg.norm(rms), ae=sig["ae"].copy())


def damage_indices(feat, ref):
    """ref: mean healthy features. Positive = more damage-like."""
    di_modal = float(np.sum((ref["freqs"]-feat["freqs"])/ref["freqs"]))
    di_strain = float(np.max(np.abs(feat["strain_pattern"]/ref["strain_pattern"] - 1)))
    di_ae = float(feat["ae"].sum()/ref["ae"].sum() - 1)
    return np.array([di_modal, di_strain, di_ae])


SOURCES = ("modal", "strain", "AE")
ONE_SIDED = (False, False, True)


# ---------------- calibrated Dempster-Shafer ----------------
def auc(pos, neg):
    pos = np.asarray(pos); neg = np.asarray(neg)
    return float((np.sum(pos[:, None] > neg[None, :]) + 0.5*np.sum(pos[:, None] == neg[None, :]))/(len(pos)*len(neg)))


@dataclass
class Calibration:
    ref: dict
    mu: np.ndarray
    sd: np.ndarray
    reliability: np.ndarray
    z0: np.ndarray


def calibrate(healthy_di, damaged_di, ref):
    healthy_di = np.asarray(healthy_di); damaged_di = np.asarray(damaged_di)
    mu, sd = healthy_di.mean(0), healthy_di.std(0, ddof=1) + 1e-12
    rel = np.array([np.clip(2*(auc(damaged_di[:, j], healthy_di[:, j])-0.5), 0.05, 0.95) for j in range(3)])
    # per-source decision point: halfway (in z units) to the median damaged response, never below 2 sigma
    z0 = np.maximum(0.5*np.median((damaged_di - mu)/sd, 0), 2.0)
    return Calibration(ref=ref, mu=mu, sd=sd, reliability=rel, z0=z0)


def source_masses(di, cal: Calibration):
    """Each source -> (m(H), m(D), m(Theta)); evidence discounted by calibrated reliability."""
    z = (di - cal.mu)/cal.sd
    pD = expit(4.0*(z - cal.z0)/cal.z0)
    m = np.stack([cal.reliability*(1-pD), cal.reliability*pD, 1-cal.reliability], 1)
    # One-sided sources: AE only confirms ACTIVE damage — silence is not evidence of health (dormant cracks
    # are silent), so its "healthy" mass is moved to ignorance.
    for i, one_sided in enumerate(ONE_SIDED):
        if one_sided: m[i, 2] += m[i, 0]; m[i, 0] = 0.0
    return m


def combine(m1, m2):
    """Dempster's rule on frame {H, D}; returns (masses, conflict K)."""
    H1, D1, T1 = m1; H2, D2, T2 = m2
    K = H1*D2 + D1*H2
    H = H1*H2 + H1*T2 + T1*H2
    D = D1*D2 + D1*T2 + T1*D2
    T = T1*T2
    return np.array([H, D, T]), K


def fuse(masses, conflict_threshold=0.5):
    """Sequential Dempster combination; if total conflict exceeds the threshold,
    fall back to Yager's rule (conflict mass assigned to ignorance) and flag it."""
    m = masses[0]; m_y = masses[0]; Ks = []
    for mi in masses[1:]:
        raw, K = combine(m, mi)
        m = raw/(1-K) if K < 1 else np.array([0, 0, 1.0])
        raw_y, K_y = combine(m_y, mi)
        m_y = raw_y + np.array([0, 0, K_y])
        Ks.append(K)
    K_tot = 1 - np.prod([1-k for k in Ks])
    flagged = K_tot > conflict_threshold
    final = m_y if flagged else m
    return dict(m=final, conflict=float(K_tot), flagged=bool(flagged), rule="Yager" if flagged else "Dempster",
                belief_D=float(final[1]), plaus_D=float(final[1]+final[2]))


# ---------------- localization (template matching) ----------------
def strain_templates(cfg: BeamConfig, severity=0.2):
    """Noise-free strain-pattern ratio for damage in each element, computed from the FE model's
    tip-driven modal response (white-force PSD integrated analytically over modes)."""
    base = _strain_pattern_model(cfg)
    T = []
    for e in range(cfg.n_el):
        T.append(_strain_pattern_model(replace(cfg, damage_el=e, severity=severity))/base - 1)
    return np.array(T), base


def _strain_pattern_model(cfg):
    f_hz, w, phi = modal(cfg)
    om = 2*np.pi*np.fft.rfftfreq(int(cfg.T*cfg.fs), 1/cfg.fs)
    H = phi[2*cfg.n_el][None, :]/(w**2 - om[:, None]**2 + 2j*cfg.zeta*w*om[:, None])
    Cg = curvature_op(cfg, GAUGE_ELS) @ phi
    rms = np.sqrt(np.sum(np.abs(H @ Cg.T)**2, 0))
    return rms/np.linalg.norm(rms)


def localize(pattern, ref_pattern, templates):
    r = pattern/ref_pattern - 1
    rn = r - r.mean()
    sc = []
    for tpl in templates:
        tn = tpl - tpl.mean()
        sc.append(float(rn @ tn/(np.linalg.norm(rn)*np.linalg.norm(tn) + 1e-15)))
    sc = np.array(sc)
    return int(np.argmax(sc)), sc


# ---------------- end-to-end pipeline ----------------
def build_reference(cfg_base: BeamConfig, seed=42, n_healthy=12, n_damaged=12):
    """Calibration set (separate seeds from evaluation): healthy runs + random damaged runs."""
    rng = np.random.default_rng(seed + 10_000)
    f_guess, _, _ = modal(cfg_base)
    guesses = f_guess[:3]
    hfeat = [features(simulate(cfg_base, rng), cfg_base, guesses) for _ in range(n_healthy)]
    ref = dict(freqs=np.mean([f["freqs"] for f in hfeat], 0),
               strain_pattern=np.mean([f["strain_pattern"] for f in hfeat], 0),
               ae=np.mean([f["ae"] for f in hfeat], 0), guesses=guesses)
    hdi = [damage_indices(f, ref) for f in hfeat]
    ddi = []
    for _ in range(n_damaged):
        c = replace(cfg_base, damage_el=int(rng.integers(0, cfg_base.n_el)), severity=float(rng.uniform(0.1, 0.4)))
        ddi.append(damage_indices(features(simulate(c, rng), c, guesses), ref))
    cal = calibrate(hdi, ddi, ref)
    templates, _ = strain_templates(cfg_base)
    return dict(cal=cal, templates=templates, hdi=np.array(hdi), ddi=np.array(ddi))


def analyse(cfg: BeamConfig, reference, seed=42):
    rng = np.random.default_rng(seed)
    sig = simulate(cfg, rng)
    cal = reference["cal"]
    feat = features(sig, cfg, cal.ref["guesses"])
    di = damage_indices(feat, cal.ref)
    masses = source_masses(di, cal)
    fused = fuse(masses)
    loc, scores = localize(feat["strain_pattern"], cal.ref["strain_pattern"], reference["templates"])
    return dict(signals=sig, features=feat, di=di, masses=masses, fused=fused, loc=loc, loc_scores=scores,
                declared_damage=fused["belief_D"] > 0.5,
                single_source_declared={s: bool(masses[i][1] > 0.5) for i, s in enumerate(SOURCES)})


# ---------------- scenario-grouped SVM ----------------
def svm_dataset(cfg_base: BeamConfig, reference, seed=42, per_group=16):
    """Groups = operating conditions (excitation level x temperature). Labels: healthy(0) / damaged(1)."""
    rng = np.random.default_rng(seed + 20_000)
    conds = [(fr, tf) for fr in (0.5, 1.0, 2.0) for tf in (0.98, 1.0, 1.02)]
    X, y, g = [], [], []
    for gi, (fr, tf) in enumerate(conds):
        for i in range(per_group):
            dmg = i % 2 == 1
            c = replace(cfg_base, force_rms=fr, temp_factor=tf, T=20.0,
                        damage_el=int(rng.integers(0, cfg_base.n_el)) if dmg else None,
                        severity=float(rng.uniform(0.15, 0.4)) if dmg else 0.0)
            f = features(simulate(c, rng), c, reference["cal"].ref["guesses"])
            X.append(np.r_[damage_indices(f, reference["cal"].ref), f["strain_pattern"]/reference["cal"].ref["strain_pattern"]])
            y.append(int(dmg)); g.append(gi)
    return np.array(X), np.array(y), np.array(g)


def svm_grouped_cv(X, y, groups):
    from sklearn.model_selection import GroupKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    clf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0, gamma="scale"))
    pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=3))
    acc = float((pred == y).mean())
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    return dict(accuracy=acc, tp=tp, fp=fp, fn=fn, tn=tn, n=len(y), pred=pred)
