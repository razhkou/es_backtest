import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import yfinance as yf

warnings.filterwarnings("ignore")

ALPHA = 0.025
FIXED_THR_5 = -0.7
FIXED_THR_01 = -1.8


def load_fx_data(start="2015-01-01", end="2024-01-01"):
    try:
        yf.set_tz_cache_location(os.path.expanduser("~/.yfinance_cache_tmp"))
    except Exception:
        pass

    tickers = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "USDCHF=X", "AUDUSD=X"]
    print(f"Загрузка данных с {start} по {end}...")

    data = yf.download(tickers, start=start, end=end, progress=False, threads=False)["Close"]
    data = data.dropna()

    if len(data) == 0:
        raise ValueError("Данные не загружены. Проверьте интернет.")

    logret = np.log(data).diff().dropna()

    for col in ["USDJPY=X", "USDCHF=X"]:
        if col in logret.columns:
            logret[col] = logret[col] * -1

    print(f"Загружено {len(logret)} дней торгов.")
    return logret.values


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
        return 1.0, 0, T
    z2 = 1.0 + np.sum(x[I] / es[I]) / (T * alpha)
    return float(z2), int(I.sum()), T


def bootstrap_z2(model, alpha=ALPHA, M=5000, seed=0):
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

    z2_samples = z2_samples[~np.isnan(z2_samples)]
    return z2_samples


def experiment_real_data(window=250, T_test=500, alpha=ALPHA, M_boot=5000):
    returns = load_fx_data()
    pnl = portfolio_pnl(returns)

    results = {}
    for name, fit_fn in [('Normal', fit_normal_rolling), ('Student-t', fit_student_rolling)]:
        model = fit_fn(pnl, window, alpha)

        idx = np.arange(len(pnl) - T_test, len(pnl))
        x_test = pnl[idx]

        z2, n_exc, T = compute_z2(x_test, model['var'][idx], model['es'][idx], alpha)

        sub_model = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in model.items()}
        z2_boot = bootstrap_z2(sub_model, alpha, M_boot, seed=3)

        thr_boot_5 = float(np.quantile(z2_boot, 0.05))
        thr_boot_01 = float(np.quantile(z2_boot, 0.01))

        # Адаптивный порог, масштабированный по T (база 250 дней)
        adaptive_thr_5 = FIXED_THR_5 * np.sqrt(250 / T)
        adaptive_thr_01 = FIXED_THR_01 * np.sqrt(250 / T)

        results[name] = {
            'z2': z2, 'n_exceptions': n_exc, 'T': T,
            'thr_boot_5': thr_boot_5, 'thr_boot_01': thr_boot_01,
            'thr_adapt_5': adaptive_thr_5, 'thr_adapt_01': adaptive_thr_01,
            'reject_fixed_5': z2 < FIXED_THR_5,
            'reject_boot_5': z2 < thr_boot_5,
            'reject_adapt_5': z2 < adaptive_thr_5,
            'reject_fixed_01': z2 < FIXED_THR_01,
            'reject_boot_01': z2 < thr_boot_01,
            'reject_adapt_01': z2 < adaptive_thr_01,
            'z2_boot': z2_boot
        }
    return results, pnl


if __name__ == "__main__":
    print("=" * 72)
    print("ЭКСПЕРИМЕНТ B: РЕАЛЬНЫЕ ДАННЫЕ (МУЛЬТИВАЛЮТНЫЙ ПОРТФЕЛЬ)")
    print("=" * 72)

    B, pnl = experiment_real_data()

    for name, r in B.items():
        print(f"\n--- {name} model ---")
        print(f"Z2 = {r['z2']:+.3f},  exceptions = {r['n_exceptions']}/{r['T']} "
              f"(ожидалось ~{r['T'] * ALPHA:.1f})")
        print(f"Bootstrap threshold (5%): {r['thr_boot_5']:+.3f}")
        print(f"Fixed threshold (5%):     {FIXED_THR_5:+.3f}")
        print(f"Adaptive threshold (5%):  {r['thr_adapt_5']:+.3f}")
        print(f"Reject H0 at 5%?  fixed = {r['reject_fixed_5']}, "
              f"bootstrap = {r['reject_boot_5']}, adaptive = {r['reject_adapt_5']}")
        print(f"Reject H0 at 0.01%? fixed = {r['reject_fixed_01']}, "
              f"bootstrap = {r['reject_boot_01']}, adaptive = {r['reject_adapt_01']}")

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, r in B.items():
        ax.hist(r['z2_boot'], bins=50, density=True, alpha=0.5, label=f'{name} boot')
        ax.axvline(r['z2'], color='red', ls='-', label=f'{name} Z2={r["z2"]:+.2f}')

    ax.axvline(FIXED_THR_5, color='black', ls='--', linewidth=2, label='fixed -0.7')
    ax.axvline(B['Normal']['thr_adapt_5'], color='green', ls=':', linewidth=2, label='adaptive (T=500)')
    ax.set_title('Real Data: Z2 vs Thresholds')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('real_data_results.png', dpi=120)
    print("\nPlot saved: real_data_results.png")