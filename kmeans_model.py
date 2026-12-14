import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs("figures", exist_ok=True)

df = pd.read_csv("tanger_preprocessed_final.csv")

# Exclure elevation/slope/tpi de X : ces variables servent UNIQUEMENT au scoring
# de risque post-hoc (étape E), pas au clustering, afin que les niveaux de risque
# soient interprétés à partir de features distinctes de celles qui définissent
# les groupes. Voir validation_report_2026-05-16.md.
LEAKAGE_COLS  = ['elevation', 'slope', 'tpi']
X_cols        = [c for c in df.columns if c not in LEAKAGE_COLS]
X             = df[X_cols].values
feature_names = X_cols

print("=" * 55)
print("DONNÉES CHARGÉES")
print("=" * 55)
print(f"Pixels       : {X.shape[0]}")
print(f"Features (X) : {X.shape[1]} (exclus du clustering : {LEAKAGE_COLS})")

# ── ÉTAPE A — CHOIX DU K ────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE A — CHOIX DU K OPTIMAL")
print("=" * 55)

K_range     = range(2, 8)
inertias    = []
silhouettes = []

for k in K_range:
    km     = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    sil = silhouette_score(X, labels, sample_size=2000, random_state=42)
    silhouettes.append(sil)
    print(f"K={k} → Inertia={km.inertia_:10.1f} | Silhouette={sil:.4f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(list(K_range), inertias, 'o-', color='#1565C0', linewidth=2, markersize=7)
ax1.set_xlabel("Nombre de clusters K")
ax1.set_ylabel("Inertie")
ax1.set_title("Méthode Elbow", fontweight='bold')
ax1.grid(True, alpha=0.3)
for k, v in zip(K_range, inertias):
    ax1.annotate(f'{v:.0f}', (k, v), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

ax2.plot(list(K_range), silhouettes, 's-', color='#10B981', linewidth=2, markersize=7)
ax2.set_xlabel("Nombre de clusters K")
ax2.set_ylabel("Silhouette Score")
ax2.set_title("Silhouette Score", fontweight='bold')
ax2.grid(True, alpha=0.3)
best_k = list(K_range)[silhouettes.index(max(silhouettes))]
ax2.axvline(x=best_k, color='red', linestyle='--', alpha=0.6, label=f'Meilleur K={best_k}')
ax2.legend()
for k, v in zip(K_range, silhouettes):
    ax2.annotate(f'{v:.3f}', (k, v), textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)

plt.tight_layout()
plt.savefig("figures/elbow_silhouette.png", dpi=150, bbox_inches='tight')
plt.close()
print(f"\n✅ Meilleur K selon Silhouette : K={best_k}")
print("✅ figures/elbow_silhouette.png")

# ── ÉTAPE B — K-MEANS K=5 ───────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE B — K-MEANS AVEC K=5")
print("=" * 55)

K_FINAL  = 5
km_final = KMeans(n_clusters=K_FINAL, random_state=42, n_init=10)
cluster_labels = km_final.fit_predict(X)
df['cluster'] = cluster_labels

for c in sorted(df['cluster'].unique()):
    n = (df['cluster'] == c).sum()
    print(f"  Cluster {c} : {n} pixels ({n/len(df)*100:.1f}%)")

sil_final = silhouette_score(X, cluster_labels, sample_size=2000, random_state=42)
print(f"\nSilhouette Score : {sil_final:.4f}")

# ── ÉTAPE C — INTERPRÉTATION ────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE C — INTERPRÉTATION")
print("=" * 55)

centroids_df = pd.DataFrame(km_final.cluster_centers_, columns=feature_names)

# Attacher les moyennes par cluster des features exclues (elevation/slope/tpi),
# calculées sur le df original. Elles ne servent pas au clustering, seulement
# au scoring de risque ci-dessous (étape E).
for col in LEAKAGE_COLS:
    if col in df.columns:
        centroids_df[col] = (df[col].groupby(cluster_labels).mean()
                              .reindex(range(K_FINAL)).values)

key_features = [f for f in ['elevation','slope','tpi','ndvi','plan_curvature']
                if f in centroids_df.columns]
print("\nCentroïdes (features clés) :")
print(centroids_df[key_features].round(3).to_string())

# ── ÉTAPE D — PCA ───────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE D — VISUALISATION PCA")
print("=" * 55)

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
var1  = pca.explained_variance_ratio_[0] * 100
var2  = pca.explained_variance_ratio_[1] * 100
print(f"PC1={var1:.1f}% | PC2={var2:.1f}% | Total={var1+var2:.1f}%")

palette = ['#10B981', '#F59E0B', '#EF4444', '#1565C0', '#8B5CF6']

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
ax = axes[0]

n_sample   = min(5000, len(X_pca))
sample_idx = np.random.RandomState(42).choice(len(X_pca), n_sample, replace=False)
clusters_sample = df['cluster'].values[sample_idx]

# ✅ FIX : enumerate pour avoir i=0,1,2 indépendamment de la valeur de c
for i, c in enumerate(sorted(df['cluster'].unique())):
    mask = clusters_sample == c
    ax.scatter(X_pca[sample_idx][mask, 0], X_pca[sample_idx][mask, 1],
               c=palette[i], alpha=0.4, s=8, label=f'Cluster {c}')

ax.set_xlabel(f'PC1 ({var1:.1f}%)', fontsize=11)
ax.set_ylabel(f'PC2 ({var2:.1f}%)', fontsize=11)
ax.set_title('Clusters K-Means (espace PCA)', fontweight='bold')
ax.legend(markerscale=3, fontsize=10)
ax.grid(True, alpha=0.2)

ax2 = axes[1]
heatmap_cols = key_features + [c for c in centroids_df.columns
                                if c.startswith('lulc_') or c.startswith('aspect')]
heatmap_cols = heatmap_cols[:12]
data_heat    = centroids_df[heatmap_cols].values
im = ax2.imshow(data_heat, cmap='RdYlGn', aspect='auto', vmin=-1, vmax=1)
ax2.set_xticks(range(len(heatmap_cols)))
ax2.set_xticklabels(heatmap_cols, rotation=45, ha='right', fontsize=9)
ax2.set_yticks(range(K_FINAL))
ax2.set_yticklabels([f'Cluster {c}' for c in range(K_FINAL)])
ax2.set_title('Profil des centroïdes\n(vert=élevé, rouge=bas)', fontweight='bold')
plt.colorbar(im, ax=ax2)
for i in range(K_FINAL):
    for j in range(len(heatmap_cols)):
        val = data_heat[i, j]
        ax2.text(j, i, f'{val:.2f}', ha='center', va='center',
                 fontsize=8, color='black' if abs(val) < 0.6 else 'white')

plt.tight_layout()
plt.savefig("figures/clusters_pca.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ figures/clusters_pca.png")

# ── ÉTAPE E — RISQUE ────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE E — ASSIGNATION DU RISQUE")
print("=" * 55)

risk_score = pd.Series(0.0, index=range(K_FINAL))
if 'elevation' in centroids_df.columns:
    risk_score += -centroids_df['elevation'] * 1.5
if 'slope'     in centroids_df.columns:
    risk_score += -centroids_df['slope']     * 1.0
if 'tpi'       in centroids_df.columns:
    risk_score += -centroids_df['tpi']       * 1.0
if 'ndvi'      in centroids_df.columns:
    risk_score += -centroids_df['ndvi']      * 1.5

sorted_clusters = risk_score.sort_values(ascending=False).index.tolist()
risk_names = ['Très Élevé', 'Élevé', 'Modéré', 'Faible', 'Très Faible']
risk_map   = {c: risk_names[i] for i, c in enumerate(sorted_clusters)}
df['risk_level'] = df['cluster'].map(risk_map)

print("Score de risque par cluster :")
for c in range(K_FINAL):
    print(f"  Cluster {c} → score={risk_score[c]:+.3f} → {risk_map[c]}")

print("\nDistribution finale :")
for level in risk_names:
    n   = (df['risk_level'] == level).sum()
    pct = n / len(df) * 100
    print(f"  {level:10s} : {n:6d} pixels ({pct:.1f}%)")

# ── SAUVEGARDE ──────────────────────────────────────────────
df.to_csv("tanger_kmeans_results.csv", index=False)

print("\n✅ tanger_kmeans_results.csv")
print(f"🎯 {K_FINAL} zones | Silhouette={sil_final:.4f} | {len(df)} pixels")