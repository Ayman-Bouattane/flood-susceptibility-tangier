import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold

# ============================================================
# PRÉTRAITEMENT — DONNÉES GÉOSPATIALES (NON SUPERVISÉ)
#
# Approche entièrement non supervisée, sans label arbitraire.
# K-Means et GMM identifieront eux-mêmes les zones similaires
# à partir des caractéristiques géomorphologiques et d'occupation
# du sol.
#
# Input  : tanger_full_dataset.csv  (lon, lat + 9 features)
# Output : tanger_preprocessed_final.csv  (features normalisées)
#          tanger_coords_aligned.csv      (lon, lat dans le même ordre)
# ============================================================


# ────────────────────────────────────────────────────────────
# ÉTAPE 1 : CHARGEMENT
# ────────────────────────────────────────────────────────────
print("=" * 55)
print("ÉTAPE 1 — CHARGEMENT")
print("=" * 55)

df = pd.read_csv("tanger_full_dataset.csv")

# Sauvegarder les coordonnées séparément (pour la carte finale)
coords = df[['lon', 'lat']].copy()
df = df.drop(columns=['lon', 'lat'])

print(f"Shape     : {df.shape}")
print(f"Colonnes  : {df.columns.tolist()}")
print(f"Nulls     : {df.isnull().sum().sum()}")

# Supprimer les lignes avec NaN
n_before = len(df)
mask_valid = df.notna().all(axis=1)
df = df[mask_valid].reset_index(drop=True)
coords = coords[mask_valid].reset_index(drop=True)
print(f"Pixels valides : {len(df)} (supprimés : {n_before - len(df)})")


# ────────────────────────────────────────────────────────────
# ÉTAPE 2 : CORRECTION DES OUTLIERS
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE 2 — OUTLIERS")
print("=" * 55)

n_elev = (df['elevation'] < 0).sum()
df['elevation'] = df['elevation'].clip(lower=0)
print(f"✅ elevation < 0  : {n_elev} pixels clampés à 0")

n_ndvi = (df['ndvi'] < -0.1).sum()
df['ndvi'] = df['ndvi'].clip(lower=-0.1)
print(f"✅ ndvi < -0.1    : {n_ndvi} pixels clampés à -0.1")


# ────────────────────────────────────────────────────────────
# ÉTAPE 3 : ENCODAGE
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE 3 — ENCODAGE")
print("=" * 55)

# Aspect : variable circulaire → sin/cos
df['aspect_sin'] = np.sin(np.radians(df['aspect']))
df['aspect_cos'] = np.cos(np.radians(df['aspect']))
df.drop(columns=['aspect'], inplace=True)
print("✅ aspect → aspect_sin + aspect_cos (encodage circulaire)")

# LULC : catégorielle → one-hot
lulc_dummies = pd.get_dummies(df['lulc'], prefix='lulc', dtype=int)
df = pd.concat([df.drop(columns=['lulc']), lulc_dummies], axis=1)
print(f"✅ lulc → {lulc_dummies.columns.tolist()}")

# Soil type : catégorielle → one-hot
soil_dummies = pd.get_dummies(df['soil_type'], prefix='soil', dtype=int)
df = pd.concat([df.drop(columns=['soil_type']), soil_dummies], axis=1)
print(f"✅ soil_type → {soil_dummies.columns.tolist()}")


# ────────────────────────────────────────────────────────────
# ÉTAPE 4 : VARIANCE THRESHOLD
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE 4 — VARIANCE THRESHOLD")
print("=" * 55)

selector = VarianceThreshold(threshold=0.0)
selector.fit(df)
cols_dropped = [c for c, keep in zip(df.columns, selector.get_support()) if not keep]

if cols_dropped:
    df.drop(columns=cols_dropped, inplace=True)
    print(f"⚠️  Colonnes constantes supprimées : {cols_dropped}")
else:
    print("✅ Aucune colonne constante")


# ────────────────────────────────────────────────────────────
# ÉTAPE 5 : NORMALISATION
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("ÉTAPE 5 — NORMALISATION (StandardScaler)")
print("=" * 55)

scaler = StandardScaler()
df[df.columns] = scaler.fit_transform(df)
print(f"✅ StandardScaler appliqué sur {len(df.columns)} features")
print(f"   Moyenne ≈ 0 et écart-type ≈ 1 pour chaque feature")


# ────────────────────────────────────────────────────────────
# RÉSUMÉ FINAL + SAUVEGARDE
# ────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("RÉSUMÉ FINAL")
print("=" * 55)

print(f"Pixels         : {len(df)}")
print(f"Features (X)   : {len(df.columns)}")
print(f"Nulls          : {df.isnull().sum().sum()}")
print(f"\nColonnes finales : {df.columns.tolist()}")

print(f"\nAperçu (3 premières lignes) :")
print(df.head(3).round(3).to_string())

# Sauvegarde
df.to_csv("tanger_preprocessed_final.csv", index=False)
coords.to_csv("tanger_coords_aligned.csv", index=False)

print(f"\n✅ tanger_preprocessed_final.csv ({len(df)} × {len(df.columns)})")
print(f"✅ tanger_coords_aligned.csv ({len(coords)} pixels avec lon/lat)")
print(f"\n🚀 Prêt pour : K-Means → GMM → Carte de risque")