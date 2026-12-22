"""robot.py - robot policy representations / micro-data policy search, first-pass check (S). CPU.

    python p3/robot.py --model dmp      # dmp promp | black_drops
Movement primitives (DMP, ProMP): synthetic 2D reaching demonstrations generated here (seed 777): minimum-jerk
motion from a start to a goal plus a smooth lateral detour whose size varies by demo (a stand-in for the PushT
demonstration trajectories named in registry 14.16, which are not on this server). 40 training demos; 20 test
demos with new starts / goals. Metric: mean position RMSE to the test demo when the primitive is conditioned on the
test start and goal. Reference: the mean training trajectory (time-normalised, not adapted). Pass: RMSE below it.
Black-DROPS (Chatzilygeroudis et al. 2017): pendulum swing-up (gymnasium Pendulum-v1 equations, own implementation
with the same constants; 200 steps of 0.05 s), Gaussian-process dynamics model (scikit-learn, RBF + noise) from all
data so far, RBF policy (10 centres) optimised by CMA-ES on the mean of 20 model roll-outs sampled from the GP;
1 random episode + 12 learning episodes. S rule of the RL working group: the mean return of the last 3 episodes
clearly above the first (random) episode, reference = random-policy return.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import finish, make_run, seed  # noqa: E402

NOTES = {
    "dmp": "DMP (Ijspeert et al. 2013): discrete DMP per dimension (alpha_z 25, beta_z 6.25, alpha_x 3), 30 Gaussian "
           "basis functions; forcing-term weights = mean of the per-demo fits (goal-scaled), integrated with the "
           "test start / goal",
    "promp": "ProMP (Paraschos et al. 2013): 20 Gaussian basis functions per dimension, Gaussian over weights from "
             "the demos (ridge 1e-6), conditioned on the start and goal via-points (Gaussian conditioning, sigma "
             "1e-4); prediction = conditioned mean",
    "black_drops": "Black-DROPS: GP model + CMA-ES policy search on model roll-outs (black-box, noise-robust); "
                   "Workshop: own pendulum, own small CMA-ES, 20 roll-outs per evaluation",
}
T = 100


def demos(rng, n):
    out = []
    t = np.linspace(0, 1, T)
    mj = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    for _ in range(n):
        s, g = rng.uniform([-1, -0.3], [-0.6, 0.3]), rng.uniform([0.6, -0.3], [1, 0.3])
        d = g - s
        perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        bump = rng.uniform(0.2, 0.4) * np.sin(np.pi * mj) ** 2
        traj = s + mj[:, None] * d + bump[:, None] * perp
        out.append(traj + rng.normal(0, 0.003, traj.shape))
    return np.array(out)


def rbf(x, n, width_scale=1.0):
    c = np.linspace(0, 1, n)
    h = n ** 1.5 / width_scale
    return np.exp(-h * (x[:, None] - c[None]) ** 2)


def dmp_fit(traj, nb=30, az=25.0, bz=6.25, ax=3.0):
    dt = 1.0 / (T - 1)
    y0, g = traj[0], traj[-1]
    yd = np.gradient(traj, dt, axis=0)
    ydd = np.gradient(yd, dt, axis=0)
    x = np.exp(-ax * np.linspace(0, 1, T))
    psi = rbf(x, nb)
    ws = []
    for d in range(traj.shape[1]):
        f = ydd[:, d] - az * (bz * (g[d] - traj[:, d]) - yd[:, d])
        scale = (g[d] - y0[d]) if abs(g[d] - y0[d]) > 1e-3 else 1.0
        A = psi * x[:, None] / psi.sum(1, keepdims=True)
        ws.append(np.linalg.lstsq(A, f / scale, rcond=None)[0])
    return np.array(ws)


def dmp_roll(w, y0, g, az=25.0, bz=6.25, ax=3.0, sub=10):
    dt = 1.0 / (T - 1) / sub
    y, yd, out = y0.copy(), np.zeros_like(y0), []
    for k in range(T * sub):
        tt = k * dt
        x = np.exp(-ax * tt)
        psi = rbf(np.array([x]), w.shape[1])[0]
        f = (psi @ w.T) * x / psi.sum() * np.where(np.abs(g - y0) > 1e-3, g - y0, 1.0)
        ydd = az * (bz * (g - y) - yd) + f
        yd = yd + ydd * dt
        y = y + yd * dt
        if k % sub == 0:
            out.append(y.copy())
    return np.array(out)


def promp(train, test, nb=20):
    t = np.linspace(0, 1, T)
    Phi = rbf(t, nb, 2.0)
    Phi = Phi / Phi.sum(1, keepdims=True)
    D = train.shape[2]
    W = np.array([np.concatenate([np.linalg.solve(Phi.T @ Phi + 1e-6 * np.eye(nb), Phi.T @ tr[:, d])
                                  for d in range(D)]) for tr in train])
    mu, S = W.mean(0), np.cov(W.T) + 1e-6 * np.eye(W.shape[1])
    preds = []
    for te in test:
        m, C = mu.copy(), S.copy()
        for ti, yv in ((0, te[0]), (T - 1, te[-1])):
            Ht = np.zeros((D, nb * D))
            for d in range(D):
                Ht[d, d * nb:(d + 1) * nb] = Phi[ti]
            K = C @ Ht.T @ np.linalg.inv(Ht @ C @ Ht.T + 1e-4 * np.eye(D))
            m = m + K @ (yv - Ht @ m)
            C = C - K @ Ht @ C
        preds.append(np.stack([Phi @ m[d * nb:(d + 1) * nb] for d in range(D)], 1))
    return np.array(preds)


# ------------------------------------------------------------------ Black-DROPS
def pend_step(s, u, dt=0.05):
    th, thd = s
    u = np.clip(u, -2, 2)
    thd = np.clip(thd + (3 * 10.0 / 2 * np.sin(th) + 3.0 * u) * dt, -8, 8)
    return np.array([th + thd * dt, thd])


def reward(s, u):
    th = ((s[0] + np.pi) % (2 * np.pi)) - np.pi
    return -(th ** 2 + 0.1 * s[1] ** 2 + 0.001 * u ** 2)


def feat(s):
    return np.array([np.cos(s[0]), np.sin(s[0]), s[1] / 8])


def policy(p, s, nc=10):
    c, w = p[:nc * 3].reshape(nc, 3), p[nc * 3:nc * 4]
    f = feat(s)
    return 2 * np.tanh((w * np.exp(-((f - c) ** 2).sum(1) / 0.5)).sum())


def episode(pol, rng, H=200):
    s = np.array([np.pi + rng.normal(0, 0.1), 0.0])
    X, Y, R = [], [], 0.0
    for _ in range(H):
        u = pol(s)
        s2 = pend_step(s, u)
        X.append(np.r_[feat(s), u / 2])
        Y.append(s2 - s)
        R += reward(s, u)
        s = s2
    return np.array(X), np.array(Y), R


def cmaes(f, x0, sigma, iters, rng, lam=16):
    n = len(x0)
    mu_n = lam // 2
    w = np.log(mu_n + 0.5) - np.log(np.arange(1, mu_n + 1))
    w /= w.sum()
    mueff = 1 / (w ** 2).sum()
    cc, cs = 4 / (n + 4), (mueff + 2) / (n + mueff + 5)
    c1, cmu = 2 / ((n + 1.3) ** 2 + mueff), min(1 - 2 / ((n + 1.3) ** 2 + mueff),
                                                 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    ds = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, C, pc, ps = x0.copy(), np.eye(n), np.zeros(n), np.zeros(n)
    best = (np.inf, x0)
    for _ in range(iters):
        Dg, B = np.linalg.eigh(C)
        Dg = np.sqrt(np.maximum(Dg, 1e-12))
        zs = rng.normal(size=(lam, n))
        ys = zs @ (B * Dg).T
        xs = m + sigma * ys
        fs = np.array([f(x) for x in xs])
        o = np.argsort(fs)
        if fs[o[0]] < best[0]:
            best = (fs[o[0]], xs[o[0]])
        yw = (w[:, None] * ys[o[:mu_n]]).sum(0)
        m = m + sigma * yw
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (B @ ((B.T @ yw) / Dg))
        hs = np.linalg.norm(ps) / chi < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hs * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (w[:, None, None] *
                                                              np.einsum("ki,kj->kij", ys[o[:mu_n]], ys[o[:mu_n]])).sum(0)
        sigma *= np.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
    return best[1]


def black_drops(run, rng, n_ep=12):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    X, Y, R0 = episode(lambda s: rng.uniform(-2, 2), rng)
    rets = [R0]
    run.log(0, ret=R0)
    p = rng.normal(0, 0.5, 40)
    for ep in range(1, n_ep + 1):
        sel = rng.choice(len(X), min(len(X), 600), replace=False)
        gps = [GaussianProcessRegressor(RBF([1.0] * 4) + WhiteKernel(1e-4), normalize_y=True, random_state=0)
               .fit(X[sel], Y[sel, d]) for d in range(2)]

        def model_return(pp, n_roll=20, H=60):
            g = np.random.default_rng(1)
            s = np.repeat(np.array([[np.pi, 0.0]]), n_roll, 0) + g.normal(0, 0.1, (n_roll, 2)) * [1, 0]
            tot = np.zeros(n_roll)
            for _ in range(H):
                u = np.array([policy(pp, si) for si in s])
                xi = np.c_[np.cos(s[:, 0]), np.sin(s[:, 0]), s[:, 1] / 8, u / 2]
                d = np.stack([gp.predict(xi, return_std=True) for gp in gps])        # 2 (mean, std) n
                s = s + d[:, 0].T + g.normal(size=(n_roll, 2)) * d[:, 1].T
                tot += np.array([reward(si, ui) for si, ui in zip(s, u)])
            return -tot.mean()
        p = cmaes(model_return, p, 0.5, 12, rng)
        Xn, Yn, R = episode(lambda s, pp=p: policy(pp, s), rng)
        X, Y = np.r_[X, Xn], np.r_[Y, Yn]
        rets.append(R)
        run.log(ep, ret=R)
    return rets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--max-min", type=float, default=120)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    m = a.model
    run = make_run(f"rp_{m}", "ROBOT_A", "S-fit" if m != "black_drops" else "S-train", a.max_min)
    if m == "black_drops":
        rets = black_drops(run, rng)
        last = float(np.mean(rets[-3:]))
        ok = last > rets[0] + 0.1 * abs(rets[0])
        return finish(run, "pass" if ok else "fail", "return clearly above the random episode" if ok else
                      "return not clearly above the random episode", "mean return, last 3 episodes", last, rets[0],
                      NOTES[m] + f"; returns {[round(r, 1) for r in rets]}")
    g = np.random.default_rng(777)
    tr, te = demos(g, 40), demos(g, 20)
    mean_traj = tr.mean(0)
    ref = float(np.mean([np.sqrt(((mean_traj - d) ** 2).sum(1).mean()) for d in te]))
    if m == "dmp":
        W = np.mean([dmp_fit(d) for d in tr], 0)
        preds = [dmp_roll(W, d[0], d[-1]) for d in te]
    else:
        preds = promp(tr, te)
    val = float(np.mean([np.sqrt(((p - d) ** 2).sum(1).mean()) for p, d in zip(preds, te)]))
    for i, (p, d) in enumerate(zip(preds, te)):
        run.log(i, rmse=float(np.sqrt(((p - d) ** 2).sum(1).mean())))
    ok = val < ref
    finish(run, "pass" if ok else "fail", "below the mean-trajectory reference" if ok else
           "not below the mean-trajectory reference", "test trajectory RMSE", val, ref,
           NOTES[m] + "; 40 train / 20 test synthetic reaching demos (100 steps)")


if __name__ == "__main__":
    main()
