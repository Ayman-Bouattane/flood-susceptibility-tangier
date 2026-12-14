import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs("figures", exist_ok=True)

# ============================================================
# CARTE DE RISQUE — PALETTE AMÉLIORÉE
# 5 niveaux bien contrastés et lisibles
# ============================================================

# Nouvelle palette — bien contrastée et intuitive
risk_colors = {
    'Très Élevé'  : '#FF0000',   # Rouge vif
    'Élevé'       : '#FF8C00',   # Orange foncé
    'Modéré'      : '#FFD700',   # Jaune doré
    'Faible'      : '#32CD32',   # Vert lime
    'Très Faible' : '#1E90FF'    # Bleu dodger (haute élévation / végétation dense)
}

# ────────────────────────────────────────────────────────────
# CHARGEMENT
# ────────────────────────────────────────────────────────────
coords = pd.read_csv("tanger_coords_aligned.csv")
kmeans = pd.read_csv("tanger_kmeans_results.csv")

n_min  = min(len(coords), len(kmeans))
df_map = coords.head(n_min).copy().reset_index(drop=True)
df_map['risk_level'] = kmeans['risk_level'].values[:n_min]

print("Distribution du risque :")
for level in risk_colors.keys():
    n   = (df_map['risk_level'] == level).sum()
    pct = n / len(df_map) * 100
    print(f"  {level:15s} : {n:7,d} pixels ({pct:.1f}%)")

# Échantillon pour le rendu
N_PLOT   = min(200000, len(df_map))
plot_idx = np.random.RandomState(42).choice(len(df_map), N_PLOT, replace=False)
df_plot  = df_map.iloc[plot_idx]


# ────────────────────────────────────────────────────────────
# CARTE PRINCIPALE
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
    'Méthode : K-Means (K=5) | Résolution : 30m/pixel',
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
    f'Silhouette Score = 0.267\n'
    f'Total : {len(df_map):,} pixels\n'
    f'Source : SRTM DEM + Landsat-8 (GEE)',
    transform=ax.transAxes, fontsize=9,
    verticalalignment='bottom',
    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
)

plt.tight_layout()
plt.savefig("figures/carte_risque_tanger.png", dpi=200, bbox_inches='tight')
plt.close()
print("\n✅ figures/carte_risque_tanger.png")


# ────────────────────────────────────────────────────────────
# CARTE PAR ZONE (5 zones)
# ────────────────────────────────────────────────────────────
zones = [
    ('Très Élevé',  '#FF0000', 'Risque Très Élevé\n(Zones très basses / Imperméable)'),
    ('Élevé',       '#FF8C00', 'Risque Élevé\n(Zones basses / Sol nu)'),
    ('Modéré',      '#FFD700', 'Risque Modéré\n(Terrain intermédiaire)'),
    ('Faible',      '#32CD32', 'Risque Faible\n(Végétation modérée)'),
    ('Très Faible', '#1E90FF', 'Risque Très Faible\n(Haute élévation / Végétation dense)'),
]

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes_flat = axes.flatten()

for i, (level, color, title) in enumerate(zones):
    ax = axes_flat[i]
    # Fond gris
    ax.scatter(df_plot['lon'], df_plot['lat'],
               c='#E5E7EB', s=0.3, alpha=0.2, linewidths=0)
    # Zone ciblée
    mask = df_plot['risk_level'] == level
    n    = (df_map['risk_level'] == level).sum()
    ax.scatter(df_plot[mask]['lon'], df_plot[mask]['lat'],
               c=color, s=1.5, alpha=0.8, linewidths=0)
    ax.set_title(f'{title}\n{n:,} pixels ({n/len(df_map)*100:.1f}%)',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Longitude', fontsize=8)
    ax.set_ylabel('Latitude', fontsize=8)
    ax.grid(True, alpha=0.2, linestyle='--')
    ax.set_facecolor('#F8FAFC')

# Masquer le 6ème subplot (vide)
axes_flat[5].set_visible(False)

plt.suptitle('Cartographie du Risque d\'Inondation par Zone — Tanger, Maroc',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/carte_risque_zones.png", dpi=200, bbox_inches='tight')
plt.close()
print("✅ figures/carte_risque_zones.png")


# ────────────────────────────────────────────────────────────
# LÉGENDE COULEURS — pour référence dans le rapport
# ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 3))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

patches = [mpatches.Patch(color=color, label=level)
           for level, color in risk_colors.items()]
ax.legend(handles=patches, loc='center', fontsize=13,
          title='Niveaux de Risque d\'Inondation',
          title_fontsize=14, framealpha=1,
          edgecolor='gray', ncol=1)
ax.set_title('Palette de couleurs — Carte de risque Tanger',
             fontsize=11, pad=10)

plt.tight_layout()
plt.savefig("figures/legende_couleurs.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ figures/legende_couleurs.png")

print("\n🎨 Palette utilisée :")
for level, color in risk_colors.items():
    print(f"  {level:15s} → {color}")