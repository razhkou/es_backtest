import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

ALPHA = 0.025
FIXED_THR_5 = -0.7
FIXED_THR_01 = -1.8


def simulate_fx_returns(T=1500, n_ccy=5, rho=0.3, nu=5, regime=False, seed=42):
    rng = np.random.default_rng(seed)
    corr = np.full((n_ccy, n_ccy), rho)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    z = rng.standard_t(nu, size=(T, n_ccy))
    z = z / np.sqrt(nu / (nu - 2))
    if regime:
        P = np.array([[0.98, 0.02], [0.05, 0.95]])
        states = np.zeros(T, dtype=int)
        for t in range(1, T):
            states[t] = rng.choice([0, 1], p=P[states[t - 1]])
        vol = np.where(states == 0, 1.0, 2.5)
    else:
        vol = np.ones(T)
    returns = (z @ L.T) * vol[:, None] * 0.01
    return returns


def portfolio_pnl(returns, weights=None):
    if weights is None:
        weights = np.ones(returns.shape[1]) / returns.shape[1]
    return returns @ weights


def fit_normal_rolling(x, window=250, alpha=ALPHA):
    T = len(x)
    loc = np.full(T, np.nan)
    scale = np.full(T, np.nan)
    for t in range(window, T):
        w = x[t - window:t]
        loc[t] = w.mean()
        scale[t] = w.std(ddof=1)
    z = stats.norm.ppf(alpha)
    var = -(loc + scale * z)
    es = -(loc - scale * stats.norm.pdf(z) / alpha)
    return {'loc': loc, 'scale': scale, 'nu': np.full(T, np.nan),
            'var': var, 'es': es, 'dist': 'norm'}


def fit_student_rolling(x, window=250, alpha=ALPHA):
    T = len(x)
    loc = np.full(T, np.nan)
    scale = np.full(T, np.nan)
    nu = np.full(T, np.nan)
    for t in range(window, T):
        w = x[t - window:t]
        try:
            nu_t, loc_t, scale_t = stats.t.fit(w, floc=0)
            if nu_t > 2 and np.isfinite(nu_t) and np.isfinite(scale_t) and scale_t > 0:
                nu[t], loc[t], scale[t] = nu_t, loc_t, scale_t
            else:
                raise ValueError
        except Exception:
            loc[t], scale[t], nu[t] = w.mean(), w.std(ddof=1), 10.0
    var = np.full(T, np.nan)
    es = np.full(T, np.nan)
    for t in range(window, T):
        q = stats.t.ppf(alpha, nu[t])
        var[t] = -(loc[t] + scale[t] * q)
        es_std = (nu[t] + q ** 2) / (nu[t] - 1) * stats.t.pdf(q, nu[t]) / alpha
        es[t] = -(loc[t] - scale[t] * es_std)
    return {'loc': loc, 'scale': scale, 'nu': nu,
            'var': var, 'es': es, 'dist': 't'}


def compute_z2(x, var, es, alpha=ALPHA):
    valid = ~np.isnan(var)
    T = int(valid.sum())
    if T == 0:
        return np.nan, 0, 0
    I = (x + var < 0) & valid
    if I.sum() == 0:
        return 1.0, 0, T  # ИСПРАВЛЕНО: Z2 = 1.0, если нет исключений
    z2 = 1.0 + np.sum(x[I] / es[I]) / (T * alpha)
    return float(z2), int(I.sum()), T


def bootstrap_z2(model, alpha=ALPHA, M=2000, seed=0):
    rng = np.random.default_rng(seed)
    valid = ~np.isnan(model['var'])
    var = model['var'][valid]
    es = model['es'][valid]
    loc = model['loc'][valid]
    scale = model['scale'][valid]
    nu = model['nu'][valid] if model['dist'] == 't' else None

    z2_samples = np.empty(M)
    for i in range(M):
        if model['dist'] == 'norm':
            x_sim = rng.normal(loc, scale)
        else:
            x_sim = loc + scale * rng.standard_t(nu)
        z2_samples[i], _, _ = compute_z2(x_sim, var, es, alpha)

    # Защита от nan на всякий случай
    z2_samples = z2_samples[~np.isnan(z2_samples)]
    return z2_samples


def experiment_A(T=250, alpha=ALPHA, sigma=0.01, n_rep=1000, M_boot=2000):
    z = stats.norm.ppf(alpha)
    var_P = -sigma * z
    es_P = sigma * stats.norm.pdf(z) / alpha
    model = {'loc': np.zeros(T), 'scale': np.full(T, sigma),
             'nu': np.full(T, np.nan),
             'var': np.full(T, var_P), 'es': np.full(T, es_P),
             'dist': 'norm'}

    z2_boot = bootstrap_z2(model, alpha, M_boot, seed=1)
    thr_boot_5 = float(np.quantile(z2_boot, 0.05))
    thr_boot_01 = float(np.quantile(z2_boot, 0.01))

    rng = np.random.default_rng(2)
    z2_h0 = np.array([compute_z2(rng.normal(0, sigma, T),
                                 model['var'], model['es'], alpha)[0]
                      for _ in range(n_rep)])

    power = []
    for gamma in [1.1, 1.2, 1.5]:
        rng = np.random.default_rng(int(100 * gamma))
        z2_h1 = np.array([compute_z2(rng.normal(0, gamma * sigma, T),
                                     model['var'], model['es'], alpha)[0]
                          for _ in range(n_rep)])
        power.append((gamma,
                      float(np.mean(z2_h1 < FIXED_THR_5)),
                      float(np.mean(z2_h1 < thr_boot_5))))

    return {'thr_boot_5': thr_boot_5, 'thr_boot_01': thr_boot_01,
            'size_fixed_5': float(np.mean(z2_h0 < FIXED_THR_5)),
            'size_boot_5': float(np.mean(z2_h0 < thr_boot_5)),
            'size_fixed_01': float(np.mean(z2_h0 < FIXED_THR_01)),
            'size_boot_01': float(np.mean(z2_h0 < thr_boot_01)),
            'power': power, 'z2_boot': z2_boot, 'z2_h0': z2_h0}


def experiment_B(window=250, T_test=250, alpha=ALPHA, M_boot=2000):
    returns = simulate_fx_returns(T=1500, n_ccy=5, nu=5, seed=42)
    pnl = portfolio_pnl(returns)
    results = {}
    for name, fit_fn in [('Normal', fit_normal_rolling),
                         ('Student-t', fit_student_rolling)]:
        model = fit_fn(pnl, window, alpha)
        idx = np.arange(len(pnl) - T_test, len(pnl))
        x_test = pnl[idx]
        z2, n_exc, T = compute_z2(x_test, model['var'][idx], model['es'][idx], alpha)

        sub_model = {k: (v[idx] if isinstance(v, np.ndarray) else v)
                     for k, v in model.items()}
        z2_boot = bootstrap_z2(sub_model, alpha, M_boot, seed=3)
        thr_boot_5 = float(np.quantile(z2_boot, 0.05))
        thr_boot_01 = float(np.quantile(z2_boot, 0.01))

        results[name] = {'z2': z2, 'n_exceptions': n_exc, 'T': T,
                         'thr_boot_5': thr_boot_5, 'thr_boot_01': thr_boot_01,
                         'reject_fixed_5': z2 < FIXED_THR_5,
                         'reject_boot_5': z2 < thr_boot_5,
                         'reject_fixed_01': z2 < FIXED_THR_01,
                         'reject_boot_01': z2 < thr_boot_01,
                         'z2_boot': z2_boot}
    return results, pnl


if __name__ == "__main__":
    print("=" * 72)
    print("ЭКСПЕРИМЕНТ A")
    print("=" * 72)
    A = experiment_A()
    print(f"Bootstrap thresholds: 5% = {A['thr_boot_5']:+.3f}, "
          f"0.01% = {A['thr_boot_01']:+.3f}")
    print(f"Acerbi-Szekely:       5% = {FIXED_THR_5:+.3f}, "
          f"0.01% = {FIXED_THR_01:+.3f}")
    print(f"Size (5%):    fixed = {A['size_fixed_5']:.3f}, "
          f"bootstrap = {A['size_boot_5']:.3f}")
    print(f"Size (0.01%): fixed = {A['size_fixed_01']:.4f}, "
          f"bootstrap = {A['size_boot_01']:.4f}")
    print("Power (5% level):")
    print(f"{'gamma':>8} | {'fixed':>8} | {'bootstrap':>10}")
    print("-" * 32)
    for gamma, pf, pb in A['power']:
        print(f"{gamma:>8.1f} | {pf:>8.3f} | {pb:>10.3f}")

    print()
    print("=" * 72)
    print("ЭКСПЕРИМЕНТ B")
    print("=" * 72)
    B, pnl = experiment_B()
    for name, r in B.items():
        print(f"\n--- {name} model ---")
        print(f"Z2 = {r['z2']:+.3f},  exceptions = {r['n_exceptions']}/{r['T']} "
              f"(ожидалось ~{r['T'] * ALPHA:.1f})")
        print(f"Bootstrap threshold (5%): {r['thr_boot_5']:+.3f}")
        print(f"Fixed threshold (5%):     {FIXED_THR_5:+.3f}")
        print(f"Reject H0 at 5%?  fixed = {r['reject_fixed_5']}, "
              f"bootstrap = {r['reject_boot_5']}")
        print(f"Reject H0 at 0.01%? fixed = {r['reject_fixed_01']}, "
              f"bootstrap = {r['reject_boot_01']}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(A['z2_boot'], bins=50, density=True, alpha=0.6,
                 label='bootstrap H0')
    axes[0].hist(A['z2_h0'], bins=50, density=True, alpha=0.4,
                 label='empirical H0')
    axes[0].axvline(FIXED_THR_5, color='red', ls='--', label='fixed -0.7')
    axes[0].axvline(A['thr_boot_5'], color='blue', ls='--',
                    label=f"boot {A['thr_boot_5']:.2f}")
    axes[0].set_title('Experiment A: Z2 under H0')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    for name, r in B.items():
        axes[1].hist(r['z2_boot'], bins=40, density=True, alpha=0.5,
                     label=f'{name} boot')
        axes[1].axvline(r['z2'], color='red', ls='-',
                        label=f'{name} Z2={r["z2"]:+.2f}')
    axes[1].axvline(FIXED_THR_5, color='black', ls='--', label='fixed -0.7')
    axes[1].set_title('Experiment B: Z2 vs thresholds')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('prototype_results.png', dpi=120)
    print("\nPlot saved: prototype_results.png")