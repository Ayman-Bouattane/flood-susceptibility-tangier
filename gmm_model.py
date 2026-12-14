import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs("figures", exist_ok=True)

# ============================================================
# GMM — APPROCHE NON SUPERVISÉE
# Input  : tanger_preprocessed_final.csv  (sans label)
# Output : tanger_gmm_results.csv
#          figures/gmm_bic_aic.png
#          figures/gmm_pca.png
#          figures/gmm_vs_kmeans.png
# ============================================================


# ────────────────────────────────────────────────────────────
# CHARGEMENT
# ────────────────────────────────────────────────────────────
df = pd.read_csv("tanger_preprocessed_final.csv")
X  = df.values
feature_names = df.columns.tolist()

print("=" * 55)
print("DONNÉES CHARGÉES")
print("=" * 55)
print(f"Pixels   : {X.shape[0]}")
print(f"Features : {X.shape[1]}")

# Échantillon pour BIC/AIC (GMM est lent sur 1.2M pixels)
N_SAMPLE   = 50000
np.random.seed(42)
sample_idx = np.random.choice(len(X), min(N_SAMPLE, len(X)), replace=False)
X_sample   = X[sample_idx]
print(f"Échantillon pour BIC/AIC : {len(X_sample)} pixels")


# ────────────────────────────────────────────────────────────
# ÉTAPE A — CHOIX DU K (BIC + AIC + Silhouette)
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE A — CHOIX DU K OPTIMAL (BIC + AIC)")
print("=" * 55)

K_range = range(2, 8)
bics    = []
aics    = []
sils    = []

for k in K_range:
    gmm    = GaussianMixture(n_components=k, random_state=42,
                             n_init=3, covariance_type='full')
    gmm.fit(X_sample)
    labels = gmm.predict(X_sample)
    bics.append(gmm.bic(X_sample))
    aics.append(gmm.aic(X_sample))
    sil = silhouette_score(X_sample, labels, sample_size=2000, random_state=42)
    sils.append(sil)
    print(f"K={k} → BIC={gmm.bic(X_sample):12.1f} | AIC={gmm.aic(X_sample):12.1f} | Silhouette={sil:.4f}")

best_k_bic = list(K_range)[bics.index(min(bics))]
best_k_aic = list(K_range)[aics.index(min(aics))]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

ax1 = axes[0]
ax1.plot(list(K_range), bics, 'o-', color='#1565C0', linewidth=2, markersize=7)
ax1.set_xlabel("Nombre de composantes K", fontsize=11)
ax1.set_ylabel("BIC", fontsize=11)
ax1.set_title("BIC (plus bas = meilleur)", fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.axvline(x=best_k_bic, color='red', linestyle='--', alpha=0.6, label=f'Meilleur K={best_k_bic}')
ax1.legend()
for k, v in zip(K_range, bics):
    ax1.annotate(f'{v:.0f}', (k, v), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)

ax2 = axes[1]
ax2.plot(list(K_range), aics, 's-', color='#10B981', linewidth=2, markersize=7)
ax2.set_xlabel("Nombre de composantes K", fontsize=11)
ax2.set_ylabel("AIC", fontsize=11)
ax2.set_title("AIC (plus bas = meilleur)", fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.axvline(x=best_k_aic, color='red', linestyle='--', alpha=0.6, label=f'Meilleur K={best_k_aic}')
ax2.legend()
for k, v in zip(K_range, aics):
    ax2.annotate(f'{v:.0f}', (k, v), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)

ax3 = axes[2]
ax3.plot(list(K_range), sils, '^-', color='#F59E0B', linewidth=2, markersize=7)
ax3.set_xlabel("Nombre de composantes K", fontsize=11)
ax3.set_ylabel("Silhouette Score", fontsize=11)
ax3.set_title("Silhouette Score", fontsize=12, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.axvline(x=5, color='blue', linestyle='--', alpha=0.6, label='Choix K=5')
ax3.legend()
for k, v in zip(K_range, sils):
    ax3.annotate(f'{v:.3f}', (k, v), textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)

plt.suptitle("GMM — Choix du nombre de composantes", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/gmm_bic_aic.png", dpi=150, bbox_inches='tight')
plt.close()

print(f"\nMeilleur K selon BIC        : K={best_k_bic}")
print(f"Meilleur K selon AIC        : K={best_k_aic}")
print(f"K retenu (compromis)        : K=5")
print("✅ figures/gmm_bic_aic.png")


# ────────────────────────────────────────────────────────────
# ÉTAPE B — GMM AVEC K=5
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE B — GMM AVEC K=5 (compromis BIC/Silhouette)")
print("=" * 55)

K_FINAL = 5

print(f"Entraînement sur {len(X_sample)} pixels...")
gmm_final = GaussianMixture(n_components=K_FINAL, random_state=42,
                             n_init=10, covariance_type='full')
gmm_final.fit(X_sample)

print(f"Prédiction sur {len(X)} pixels...")
gmm_labels = gmm_final.predict(X)
probas     = gmm_final.predict_proba(X)

df['gmm_cluster'] = gmm_labels
for k in range(K_FINAL):
    df[f'proba_cluster_{k}'] = probas[:, k]

sil_final = silhouette_score(X, gmm_labels, sample_size=2000, random_state=42)

print(f"\nBIC (K=5) : {gmm_final.bic(X_sample):.1f}")
print(f"AIC (K=5) : {gmm_final.aic(X_sample):.1f}")
print(f"Silhouette Score : {sil_final:.4f}")

print(f"\nDistribution des clusters :")
for c in sorted(df['gmm_cluster'].unique()):
    n = (df['gmm_cluster'] == c).sum()
    print(f"  Cluster {c} : {n} pixels ({n/len(df)*100:.1f}%)")

max_proba   = probas.max(axis=1)
n_uncertain = (max_proba < 0.7).sum()
print(f"\nPixels incertains (proba < 70%) : {n_uncertain} ({n_uncertain/len(df)*100:.1f}%)")
for c in range(K_FINAL):
    mean_p = df[df['gmm_cluster'] == c][f'proba_cluster_{c}'].mean()
    print(f"  Cluster {c} : confiance moyenne = {mean_p*100:.1f}%")


# ────────────────────────────────────────────────────────────
# ÉTAPE C — INTERPRÉTATION
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE C — INTERPRÉTATION DES CLUSTERS")
print("=" * 55)

means_df     = pd.DataFrame(gmm_final.means_, columns=feature_names)
key_features = [f for f in ['elevation', 'slope', 'tpi', 'ndvi', 'plan_curvature']
                if f in means_df.columns]

print("\nMoyennes des composantes (features clés) :")
print(means_df[key_features].round(3).to_string())

# Score de risque pondéré
risk_score = pd.Series(0.0, index=range(K_FINAL))
if 'elevation' in means_df.columns:
    risk_score += -means_df['elevation'] * 1.5
if 'slope'     in means_df.columns:
    risk_score += -means_df['slope']     * 1.0
if 'tpi'       in means_df.columns:
    risk_score += -means_df['tpi']       * 1.0
if 'ndvi'      in means_df.columns:
    risk_score += -means_df['ndvi']      * 1.5

sorted_clusters = risk_score.sort_values(ascending=False).index.tolist()
risk_names      = ['Très Élevé', 'Élevé', 'Modéré', 'Faible', 'Très Faible']
risk_map        = {c: risk_names[i] for i, c in enumerate(sorted_clusters)}
df['gmm_risk']  = df['gmm_cluster'].map(risk_map)

print("\nInterprétation des clusters :")
for c in sorted_clusters:
    n      = (df['gmm_cluster'] == c).sum()
    risk   = risk_map[c]
    mean_p = df[df['gmm_cluster'] == c][f'proba_cluster_{c}'].mean()
    ndvi_v = means_df.loc[c, 'ndvi'] if 'ndvi' in means_df.columns else 'N/A'
    emoji  = ('🔴' if risk == 'Très Élevé' else
              '🟠' if risk == 'Élevé'      else
              '🟡' if risk == 'Modéré'     else
              '🟢' if risk == 'Faible'     else '💚')
    print(f"\n  {emoji} {risk} — Cluster {c} ({n} px, {n/len(df)*100:.1f}%)")
    print(f"     ndvi={ndvi_v:.3f} | score={risk_score[c]:+.3f} | confiance={mean_p*100:.1f}%")

print("\nDistribution finale du risque :")
print("-" * 45)
for level in risk_names:
    n   = (df['gmm_risk'] == level).sum()
    pct = n / len(df) * 100
    print(f"  {level:15s} : {n:7d} pixels ({pct:.1f}%)")


# ────────────────────────────────────────────────────────────
# ÉTAPE D — VISUALISATION PCA
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE D — VISUALISATION PCA")
print("=" * 55)

pca   = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_sample)
var1  = pca.explained_variance_ratio_[0] * 100
var2  = pca.explained_variance_ratio_[1] * 100
print(f"PC1={var1:.1f}% | PC2={var2:.1f}% | Total={var1+var2:.1f}%")

risk_colors = {
    'Très Élevé'  : '#FF0000',
    'Élevé'       : '#FF8C00',
    'Modéré'      : '#FFD700',
    'Faible'      : '#32CD32',
    'Très Faible' : '#1E90FF'
}

gmm_risk_sample  = df['gmm_risk'].values[sample_idx]
max_proba_sample = max_proba[sample_idx]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax1 = axes[0]
for risk, color in risk_colors.items():
    mask = gmm_risk_sample == risk
    ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                c=color, s=4, alpha=0.4, label=risk)
ax1.set_xlabel(f'PC1 ({var1:.1f}% variance)', fontsize=11)
ax1.set_ylabel(f'PC2 ({var2:.1f}% variance)', fontsize=11)
ax1.set_title('GMM — Zones de risque (espace PCA)', fontsize=12, fontweight='bold')
ax1.legend(markerscale=3, fontsize=9)
ax1.grid(True, alpha=0.2)

ax2 = axes[1]
scatter = ax2.scatter(X_pca[:, 0], X_pca[:, 1],
                      c=max_proba_sample, cmap='RdYlGn',
                      s=4, alpha=0.5, vmin=0.5, vmax=1.0)
plt.colorbar(scatter, ax=ax2, label="Probabilité d'appartenance")
ax2.set_xlabel(f'PC1 ({var1:.1f}% variance)', fontsize=11)
ax2.set_ylabel(f'PC2 ({var2:.1f}% variance)', fontsize=11)
ax2.set_title("GMM — Certitude d'assignation\n(vert=certain, rouge=incertain)",
              fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.2)

plt.tight_layout()
plt.savefig("figures/gmm_pca.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ figures/gmm_pca.png")


# ────────────────────────────────────────────────────────────
# ÉTAPE E — COMPARAISON GMM vs K-MEANS
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE E — COMPARAISON GMM vs K-MEANS")
print("=" * 55)

try:
    df_km = pd.read_csv("tanger_kmeans_results.csv")
    df['kmeans_risk'] = df_km['risk_level'].values
    has_kmeans = True
except:
    has_kmeans = False
    print("⚠️ tanger_kmeans_results.csv non trouvé")

if has_kmeans:
    cross  = pd.crosstab(df['kmeans_risk'], df['gmm_risk'], margins=True)
    accord = (df['kmeans_risk'] == df['gmm_risk']).sum()
    print("\nTableau croisé K-Means vs GMM :")
    print(cross.to_string())
    print(f"\nAccord K-Means / GMM : {accord} pixels ({accord/len(df)*100:.1f}%)")

    kmeans_risk_sample = df['kmeans_risk'].values[sample_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    ax1 = axes[0]
    for risk, color in risk_colors.items():
        mask = kmeans_risk_sample == risk
        ax1.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=color, s=4, alpha=0.4, label=risk)
    ax1.set_title('K-Means (K=5)', fontsize=13, fontweight='bold')
    ax1.set_xlabel(f'PC1 ({var1:.1f}%)')
    ax1.set_ylabel(f'PC2 ({var2:.1f}%)')
    ax1.legend(markerscale=3, fontsize=9)
    ax1.grid(True, alpha=0.2)

    ax2 = axes[1]
    for risk, color in risk_colors.items():
        mask = gmm_risk_sample == risk
        ax2.scatter(X_pca[mask, 0], X_pca[mask, 1],
                    c=color, s=4, alpha=0.4, label=risk)
    ax2.set_title('GMM (K=5)', fontsize=13, fontweight='bold')
    ax2.set_xlabel(f'PC1 ({var1:.1f}%)')
    ax2.set_ylabel(f'PC2 ({var2:.1f}%)')
    ax2.legend(markerscale=3, fontsize=9)
    ax2.grid(True, alpha=0.2)

    plt.suptitle('Comparaison K-Means vs GMM — Tanger (K=5)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig("figures/gmm_vs_kmeans.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ figures/gmm_vs_kmeans.png")

    km_sil = 0.2010  # Silhouette K-Means avec K=5
    print(f"\n{'Modèle':<15} {'Silhouette':>12}   Avantage principal")
    print("-" * 60)
    print(f"{'K-Means':<15} {km_sil:>12.4f}   Simplicité + interprétabilité")
    print(f"{'GMM':<15} {sil_final:>12.4f}   Probabilités + clusters flexibles")


# ────────────────────────────────────────────────────────────
# SAUVEGARDE
# ────────────────────────────────────────────────────────────
output_cols = ['gmm_cluster', 'gmm_risk',
               'proba_cluster_0', 'proba_cluster_1', 'proba_cluster_2',
               'proba_cluster_3', 'proba_cluster_4']
if has_kmeans:
    output_cols += ['kmeans_risk']

df[output_cols].to_csv("tanger_gmm_results.csv", index=False)

print("\n" + "=" * 55)
print("FICHIERS GÉNÉRÉS")
print("=" * 55)
print("✅ tanger_gmm_results.csv")
print("✅ figures/gmm_bic_aic.png")
print("✅ figures/gmm_pca.png")
if has_kmeans:
    print("✅ figures/gmm_vs_kmeans.png")
print(f"\n🎯 GMM : 5 zones de risque | Silhouette={sil_final:.4f} | {len(df)} pixels")
print(f"   Pixels incertains = {n_uncertain} ({n_uncertain/len(df)*100:.1f}%)")