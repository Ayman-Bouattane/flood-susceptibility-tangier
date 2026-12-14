"""Validation runner: re-fits K-Means and GMM across multiple seeds and a
leakage-patched configuration, captures metrics, and writes a tidy JSON.

Not part of the production pipeline — purely a re-run audit script for the
article phase. Outputs to validation_results.json + console log.
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

SEEDS_UNPATCHED = [42, 7, 123, 2024]
LEAKAGE_COLS = ['elevation', 'slope', 'tpi']
K_FINAL = 5
N_SAMPLE_GMM = 50000
SIL_SAMPLE = 2000
RISK_NAMES = ['Très Élevé', 'Élevé', 'Modéré', 'Faible', 'Très Faible']

print("Loading preprocessed data...")
df_full = pd.read_csv("tanger_preprocessed_final.csv")
print(f"  Shape: {df_full.shape}")
print(f"  Columns: {df_full.columns.tolist()}")


def assign_risk(centroids_df, n_clusters):
    risk_score = pd.Series(0.0, index=range(n_clusters))
    if 'elevation' in centroids_df.columns:
        risk_score += -centroids_df['elevation'] * 1.5
    if 'slope' in centroids_df.columns:
        risk_score += -centroids_df['slope'] * 1.0
    if 'tpi' in centroids_df.columns:
        risk_score += -centroids_df['tpi'] * 1.0
    if 'ndvi' in centroids_df.columns:
        risk_score += -centroids_df['ndvi'] * 1.5
    sorted_c = risk_score.sort_values(ascending=False).index.tolist()
    return {int(c): RISK_NAMES[i] for i, c in enumerate(sorted_c)}, risk_score


def attach_dropped_means(centroids, labels, dropped_cols):
    """For the leakage-patched runs, compute per-cluster means of the dropped
    columns from the original (unscaled-in-X-but-still-standardised) feature
    space so risk scoring can use them."""
    out = centroids.copy()
    for col in dropped_cols:
        if col in df_full.columns and col not in out.columns:
            means = pd.Series(df_full[col].values).groupby(labels).mean()
            out[col] = means.reindex(range(len(out))).values
    return out


def run_one(model_name, seed, drop_leakage):
    if drop_leakage:
        X_cols = [c for c in df_full.columns if c not in LEAKAGE_COLS]
    else:
        X_cols = list(df_full.columns)
    X = df_full[X_cols].values

    t0 = time.time()
    if model_name == 'kmeans':
        model = KMeans(n_clusters=K_FINAL, random_state=seed, n_init=10)
        labels = model.fit_predict(X)
        centroids = pd.DataFrame(model.cluster_centers_, columns=X_cols)
    else:  # gmm
        rng = np.random.RandomState(seed)
        sample_idx = rng.choice(len(X), min(N_SAMPLE_GMM, len(X)), replace=False)
        X_sample = X[sample_idx]
        model = GaussianMixture(n_components=K_FINAL, random_state=seed,
                                n_init=10, covariance_type='full')
        model.fit(X_sample)
        labels = model.predict(X)
        centroids = pd.DataFrame(model.means_, columns=X_cols)
    fit_time = time.time() - t0

    if drop_leakage:
        centroids = attach_dropped_means(centroids, labels, LEAKAGE_COLS)

    sil = silhouette_score(X, labels, sample_size=SIL_SAMPLE, random_state=42)

    cluster_counts = pd.Series(labels).value_counts().sort_index()
    cluster_pct = {int(k): round(v / len(labels) * 100, 2)
                   for k, v in cluster_counts.items()}

    risk_map, risk_score = assign_risk(centroids, K_FINAL)
    risk_series = pd.Series(labels).map(risk_map)
    risk_counts = risk_series.value_counts()
    risk_pct = {k: round(v / len(risk_series) * 100, 2)
                for k, v in risk_counts.items()}
    risk_pct_ordered = {name: risk_pct.get(name, 0.0) for name in RISK_NAMES}

    return {
        'model': model_name,
        'seed': seed,
        'drop_leakage': drop_leakage,
        'n_features': len(X_cols),
        'fit_time_sec': round(fit_time, 1),
        'silhouette': round(float(sil), 4),
        'cluster_pct': cluster_pct,
        'risk_pct': risk_pct_ordered,
        'risk_map': risk_map,
        'risk_scores': {int(k): round(float(v), 4) for k, v in risk_score.items()},
    }


configs = []
for seed in SEEDS_UNPATCHED:
    configs.append(('kmeans', seed, False))
    configs.append(('gmm', seed, False))
configs.append(('kmeans', 42, True))
configs.append(('gmm', 42, True))

print(f"\nRunning {len(configs)} configurations...")
results = []
for i, (m, s, dl) in enumerate(configs, 1):
    tag = f"[{i}/{len(configs)}] {m} seed={s} drop_leakage={dl}"
    print(f"\n{'=' * 70}\n{tag}\n{'=' * 70}", flush=True)
    r = run_one(m, s, dl)
    print(f"  fit_time: {r['fit_time_sec']}s")
    print(f"  silhouette: {r['silhouette']}")
    print(f"  cluster_pct: {r['cluster_pct']}")
    print(f"  risk_pct: {r['risk_pct']}")
    results.append(r)
    with open("validation_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n✅ Done. {len(results)} runs saved to validation_results.json")
