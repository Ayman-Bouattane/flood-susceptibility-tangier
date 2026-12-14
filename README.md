# Flood Susceptibility Mapping, Tangier

Which parts of the Tanger-Assilah province look most prone to flooding, when there is no public flood inventory to train on? This project groups **1,215,544 pixels at 30 m resolution** with unsupervised learning, then ranks the groups by terrain and vegetation.

![Susceptibility map](figures/carte_risque_tanger.png)

*Susceptibility from red (very high) to blue (very low), K-Means with K = 5. Figure labels are in French.*

## Data

Extracted from Google Earth Engine: SRTM elevation, Landsat-8 NDVI, ESA WorldCover land cover and OpenLandMap soil type. Nine raw variables become 18 features after encoding.

## Method

1. **Preprocess** (`preprocessing.py`): clip outliers, encode aspect as sine and cosine, one-hot encode land cover and soil, standardise.
2. **K-Means** (`kmeans_model.py`): clusters on 15 features. Elevation, slope and TPI are held back for the ranking step.
3. **Gaussian Mixture** (`gmm_model.py`): fitted on a 50,000-pixel sample and applied to every pixel. It uses all 18 features and gives a membership probability per pixel.
4. **Rank the clusters:** score = −1.5 × elevation − slope − TPI − 1.5 × NDVI. Low, flat, bare ground ranks highest.
5. **Map** (`generate_map.py`, `gmm_map.py`).

## Results

| Susceptibility | K-Means | GMM |
|---|---|---|
| Very high | 5.7% | 6.9% |
| High | 17.2% | 25.3% |
| Moderate | 25.6% | 53.1% |
| Low | 37.1% | 0.2% |
| Very low | 14.5% | 14.5% |
| **Silhouette** | **0.267** | **0.154** |

K-Means is the reference map.

![K-Means and GMM compared](figures/carte_comparaison_kmeans_gmm.png)

## How far can you trust it?

We re-ran both models with four random seeds (`validation_runner.py`, 18 features) to find out:

| Class share across seeds | K-Means | GMM |
|---|---|---|
| Very high | 0.9–6.6% | 1.3–6.9% |
| High | 5.7–43.0% | 5.7–25.4% |
| Moderate | 0.1–42.2% | 16.3–78.3% |
| Low | 37.1% | 0.2–37.1% |
| Very low | 13.8–14.1% | 14.5–18.1% |

- **The two lowest K-Means classes are stable. The three highest are not,** so their exact percentages shouldn't be quoted as findings.
- Holding back elevation, slope and TPI raised the K-Means silhouette from 0.201 to 0.267. The 15-feature version was only tested with one seed.
- Silhouette scores are low, so the clusters overlap.
- There is no ground truth. The map shows relative susceptibility, not flood probability, and uses no rainfall or drainage data.
- The ranking weights were chosen by hand.

Next steps would be consensus clustering across many seeds, and a check against recorded flood locations.

## Run it

```bash
pip install -r requirements.txt
python preprocessing.py
python kmeans_model.py
python gmm_model.py
python generate_map.py
python gmm_map.py
```

The scripts expect `tanger_full_dataset.csv` (178 MB) in this folder. It is too large for GitHub and the Earth Engine export script is not included, so the dataset is available on request. Its columns are `lon, lat, elevation, slope, aspect, plan_curvature, profile_curvature, tpi, ndvi, lulc, soil_type`.

## Authors

Ayman Bouattane, Hanae Talebi and Imane Maliki. Research project, Euromed University of Fez, 2026.
