import os
import warnings
import time
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import yfinance as yf

warnings.filterwarnings("ignore")

ALPHA = 0.025
FIXED_THR_5 = -0.7
FIXED_THR_01 = -1.8
LAMBDA_EWMA = 0.94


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


def fit_ewma(x, window=250, alpha=ALPHA):
    T = len(x)
    loc = np.zeros(T)
    scale = np.full(T, np.nan)
    var = np.full(T, np.nan)
    es = np.full(T, np.nan)

    scale[window] = np.std(x[:window])

    for t in range(window, T):
        if t > window:
            scale[t] = np.sqrt(LAMBDA_EWMA * scale[t - 1] ** 2 + (1 - LAMBDA_EWMA) * x[t - 1] ** 2)

        z = stats.norm.ppf(alpha)
        var[t] = -(loc[t] + scale[t] * z)
        es[t] = -(loc[t] - scale[t] * stats.norm.pdf(z) / alpha)

    return {'loc': loc, 'scale': scale, 'nu': np.full(T, np.nan),
            'var': var, 'es': es, 'dist': 'norm'}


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


def two_stage_bootstrap_z2(model, alpha=ALPHA, M_stage1=200, M_stage2=5000, seed=0):
    rng = np.random.default_rng(seed)
    valid = ~np.isnan(model['var'])
    var = model['var'][valid]
    es = model['es'][valid]
    loc = model['loc'][valid]
    scale = model['scale'][valid]
    nu = model['nu'][valid] if model['dist'] == 't' else None

    z2_samples_1 = np.empty(M_stage1)
    for i in range(M_stage1):
        x_sim = rng.normal(loc, scale) if model['dist'] == 'norm' else loc + scale * rng.standard_t(nu)
        z2_samples_1[i], _, _ = compute_z2(x_sim, var, es, alpha)

    z2_samples_1 = z2_samples_1[~np.isnan(z2_samples_1)]
    p_val_1 = np.mean(z2_samples_1 < model['empirical_z2'])

    total_time = 0
    if 0.01 < p_val_1 < 0.10:
        z2_samples_2 = np.empty(M_stage2)
        for i in range(M_stage2):
            x_sim = rng.normal(loc, scale) if model['dist'] == 'norm' else loc + scale * rng.standard_t(nu)
            z2_samples_2[i], _, _ = compute_z2(x_sim, var, es, alpha)
        z2_samples_2 = z2_samples_2[~np.isnan(z2_samples_2)]
        z2_samples = np.concatenate([z2_samples_1, z2_samples_2])
        final_M = M_stage1 + M_stage2
    else:
        z2_samples = z2_samples_1
        final_M = M_stage1

    return z2_samples, final_M


def experiment_final(window=250, T_test=500, alpha=ALPHA):
    returns = load_fx_data()
    pnl = portfolio_pnl(returns)

    models = [
        ('Normal', fit_normal_rolling),
        ('Student-t', fit_student_rolling),
        ('EWMA', fit_ewma)
    ]

    results = {}
    for name, fit_fn in models:
        model = fit_fn(pnl, window, alpha)
        idx = np.arange(len(pnl) - T_test, len(pnl))
        x_test = pnl[idx]

        z2, n_exc, T = compute_z2(x_test, model['var'][idx], model['es'][idx], alpha)
        sub_model = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in model.items()}
        sub_model['empirical_z2'] = z2

        start_t = time.time()
        z2_boot, M_used = two_stage_bootstrap_z2(sub_model, alpha)
        time_elapsed = time.time() - start_t

        thr_boot_5 = float(np.quantile(z2_boot, 0.05))
        adaptive_thr_5 = FIXED_THR_5 * np.sqrt(250 / T)

        results[name] = {
            'z2': z2, 'n_exceptions': n_exc, 'T': T,
            'thr_boot_5': thr_boot_5, 'thr_adapt_5': adaptive_thr_5,
            'M_used': M_used, 'time_sec': time_elapsed,
            'reject_fixed_5': z2 < FIXED_THR_5,
            'reject_boot_5': z2 < thr_boot_5,
            'reject_adapt_5': z2 < adaptive_thr_5,
            'z2_boot': z2_boot
        }
    return results, pnl


if __name__ == "__main__":
    print("=" * 72)
    print("ФИНАЛЬНЫЙ ЭКСПЕРИМЕНТ: РЕАЛЬНЫЕ ДАННЫЕ")
    print("=" * 72)

    B, pnl = experiment_final()

    for name, r in B.items():
        print(f"\n--- {name} model ---")
        print(f"Z2 = {r['z2']:+.3f}, exceptions = {r['n_exceptions']}/{r['T']} (ожидалось ~{r['T'] * ALPHA:.1f})")
        print(
            f"Bootstrap threshold (5%): {r['thr_boot_5']:+.3f} (использовано симуляций: {r['M_used']}, время: {r['time_sec']:.2f} сек)")
        print(f"Fixed threshold (5%):     {FIXED_THR_5:+.3f}")
        print(f"Adaptive threshold (5%):  {r['thr_adapt_5']:+.3f}")
        print(
            f"Reject H0 at 5%?  fixed={r['reject_fixed_5']}, bootstrap={r['reject_boot_5']}, adaptive={r['reject_adapt_5']}")

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ['skyblue', 'lightsalmon', 'lightgreen']
    for (name, r), color in zip(B.items(), colors):
        ax.hist(r['z2_boot'], bins=50, density=True, alpha=0.5, color=color, label=f'{name} boot')
        ax.axvline(r['z2'], color='red', ls='-', label=f'{name} Z2={r["z2"]:+.2f}')

    ax.axvline(FIXED_THR_5, color='black', ls='--', linewidth=2, label='Fixed -0.7')
    ax.axvline(B['Normal']['thr_adapt_5'], color='green', ls=':', linewidth=2, label='Adaptive -0.495')

    ax.set_title('Final Real Data: Z2 vs Thresholds (Normal, t, EWMA)')
    ax.legend(loc='upper right', fontsize='small')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('final_real_data_results.png', dpi=120)
    print("\nPlot saved: final_real_data_results.png")