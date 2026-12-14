import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
os.makedirs("figures", exist_ok=True)

# ============================================================
# CARTE DE RISQUE — BASÉE SUR GMM
# ============================================================

risk_colors = {
    'Très Élevé'  : '#FF0000',
    'Élevé'       : '#FF8C00',
    'Modéré'      : '#FFD700',
    'Faible'      : '#32CD32',
    'Très Faible' : '#1E90FF'
}

# ────────────────────────────────────────────────────────────
# CHARGEMENT
# ────────────────────────────────────────────────────────────
coords   = pd.read_csv("tanger_final_map.csv")[['lon', 'lat']]
gmm      = pd.read_csv("tanger_gmm_results.csv")

n_min    = min(len(coords), len(gmm))
df_map   = coords.head(n_min).copy().reset_index(drop=True)
df_map['risk_level'] = gmm['gmm_risk'].values[:n_min]

print("Distribution du risque (GMM) :")
for level in risk_colors.keys():
    n   = (df_map['risk_level'] == level).sum()
    pct = n / len(df_map) * 100
    print(f"  {level:15s} : {n:7,d} pixels ({pct:.1f}%)")

# Échantillon pour le rendu
N_PLOT   = min(200000, len(df_map))
plot_idx = np.random.RandomState(42).choice(len(df_map), N_PLOT, replace=False)
df_plot  = df_map.iloc[plot_idx]

# ────────────────────────────────────────────────────────────
# CARTE PRINCIPALE GMM
# ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(1, 1, figsize=(14, 10))

for level, color in risk_colors.items():
    mask = df_plot['risk_level'] == level
    n    = (df_map['risk_level'] == level).sum()
    ax.scatter(
        df_plot[mask]['lon'],
        df_plot[mask]['lat'],
        c=color, s=1, alpha=0.7,
        label=f'{level} ({n:,} px, {n/len(df_map)*100:.1f}%)',
        linewidths=0
    )

ax.set_xlabel('Longitude', fontsize=12)
ax.set_ylabel('Latitude', fontsize=12)
ax.set_title(
    'Carte de Risque d\'Inondation — Tanger, Maroc\n'
    'Méthode : GMM (K=5) | Résolution : 30m/pixel',
    fontsize=14, fontweight='bold', pad=15
)
ax.legend(
    title='Niveau de Risque', title_fontsize=11,
    fontsize=10, loc='upper right',
    framealpha=0.9, edgecolor='gray',
    markerscale=5
)
ax.grid(True, alpha=0.2, linestyle='--')
ax.set_facecolor('#F0F4F8')
ax.text(
    0.02, 0.02,
    f'Modèle : Gaussian Mixture Model\n'
    f'Total : {len(df_map):,} pixels\n'
    f'Source : SRTM DEM + Landsat-8 (GEE)',
    transform=ax.transAxes, fontsize=9,
    verticalalignment='bottom',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

plt.tight_layout()
plt.savefig("figures/carte_risque_gmm.png", dpi=200, bbox_inches='tight')
plt.close()
print("\n✅ figures/carte_risque_gmm.png")

# ────────────────────────────────────────────────────────────
# CARTE COMPARAISON CÔTE À CÔTE : K-Means vs GMM
# ────────────────────────────────────────────────────────────
kmeans = pd.read_csv("tanger_kmeans_results.csv")
df_km  = coords.head(n_min).copy().reset_index(drop=True)
df_km['risk_level'] = kmeans['risk_level'].values[:n_min]

plot_km  = df_km.iloc[plot_idx]
plot_gmm = df_map.iloc[plot_idx]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))

for ax, df_plot_, title in [
    (ax1, plot_km,  'K-Means (K=5)'),
    (ax2, plot_gmm, 'GMM (K=5)')
]:
    for level, color in risk_colors.items():
        mask = df_plot_['risk_level'] == level
        n    = (df_map['risk_level'] == level).sum() if ax == ax2 else (df_km['risk_level'] == level).sum()
        ax.scatter(
            df_plot_[mask]['lon'],
            df_plot_[mask]['lat'],
            c=color, s=0.8, alpha=0.7,
            label=f'{level} ({n/len(df_map)*100:.1f}%)',
            linewidths=0
        )
    ax.set_title(f'Méthode : {title}', fontsize=13, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=10)
    ax.set_ylabel('Latitude', fontsize=10)
    ax.legend(title='Niveau de Risque', fontsize=9,
              loc='upper right', markerscale=5, framealpha=0.9)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_facecolor('#F0F4F8')

plt.suptitle(
    'Comparaison K-Means vs GMM — Carte de Risque d\'Inondation · Tanger',
    fontsize=14, fontweight='bold'
)
plt.tight_layout()
plt.savefig("figures/carte_comparaison_kmeans_gmm.png", dpi=200, bbox_inches='tight')
plt.close()
print("✅ figures/carte_comparaison_kmeans_gmm.png")