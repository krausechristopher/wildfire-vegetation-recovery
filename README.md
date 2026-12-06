# Post-Fire Vegetation Recovery in Portugal: Seeders vs. Resprouters

Does burn severity alone predict how forests recover after wildfire?
This pipeline derives Landsat-based recovery metrics for 64 wildfires in mainland Portugal (2016–2020) and models them with a Random Forest under leave-one-fire-out cross-validation.

**Main result:** burn severity on its own has no out-of-fire predictive skill (LOFO R² = −0.013).
Climate and pre-fire vegetation state add most of the explained variance, but even the full model reaches only a LOFO R² of 0.25, so most of the variation remains unexplained.

Developed for the *Scientific Writing* course (summer term 2026, Leipzig University). The analysis was written up as a two-author research paper (Krause & Nebelung, 2026, unpublished; not included here).

**Status:** research prototype. The full pipeline was run on the real data, but it was built within a single course and has known limitations (see [Critical assessment](#critical-assessment)). After the course, the code was tidied for publication (bug fixes, a new study area figure and a management sensitivity check); the model results are unchanged.

![Study area: location of Portugal, the 64 modelled fires by year and an example fire with sample points by regeneration strategy](figures/study_area_overview.png)

*Fire perimeters from ICNF. Panel c shows the August 2018 Monchique fire (Algarve), one of the largest European wildfires that year; satellite maps of the event are available from [Copernicus EMS (EMSR303)](https://mapping.emergency.copernicus.eu/activations/EMSR303/). Projection PT-TM06 (EPSG:3763); hillshade produced using Copernicus WorldDEM-30 © DLR e.V. 2010–2014 and © Airbus Defence and Space GmbH 2014–2018, provided under COPERNICUS by the European Union and ESA; all rights reserved.*

## Approach

**Fires and sampling.** ICNF burned-area perimeters (2016–2020) were filtered to fires of at least 500 ha, at least 50 % forest (Portuguese land-cover map COS2015) and no re-burn within five years.
COS polygons were typed by post-fire regeneration strategy (seeder = pines, mostly maritime pine; resprouter = oaks, plus a few chestnut points) using BROT 2.0 plant traits, plus stand origin (planted/semi-natural, native, agroforestry). Eucalyptus plantations (no BROT trait data) and generic classes could not be typed and were not sampled, so the results refer to pine and oak stands.
Sample points were drawn at random inside burned forest, stratified by fire (at most 200 per fire, at least 90 m apart); after quality control (dNBR ≥ 100, enough cloud-free observations, at least 10 points per fire), 9,583 points in 64 fires remained (8,265 seeder, 1,318 resprouter).

**Recovery metric.** From Landsat Collection 2 surface reflectance (growing season, DOY 90–180) in Google Earth Engine:

- V<sub>pre</sub>: mean NDVI of the two growing seasons before the fire
- V<sub>post</sub>: NDVI of the first post-fire growing season
- V<sub>rec</sub>: mean NDVI of post-fire years 3–5

The primary response is **R80P = V<sub>rec</sub> / (0.8 · V<sub>pre</sub>)**, which compares the recovered NDVI with 80 % of its pre-fire level: R80P = 1 means NDVI is back at 80 % of its pre-fire value, values above 1 mean higher. For example, a stand whose NDVI is back at 90 % of its pre-fire value has R80P = 0.9 / 0.8 ≈ 1.13. R80P is simply the recovery ratio RVI = V<sub>rec</sub> / V<sub>pre</sub>, rescaled so that the 80 % threshold sits at 1; RVI therefore gives practically the same model results (LOFO R² 0.250 vs 0.252). The relative recovery index RRI = (V<sub>rec</sub> − V<sub>post</sub>) / (V<sub>pre</sub> − V<sub>post</sub>), the share of the fire-induced loss that has returned, and EVI/NBR variants serve as robustness checks.

![Recovery metric schematic: pre-fire, post-fire and recovered NDVI and the 80 % recovery level](figures/fig0_metric_schematic.png)

*Schematic drawn at the dataset means: V<sub>pre</sub> = 0.681, V<sub>post</sub> = 0.399, V<sub>rec</sub> = 0.612. NDVI drops by 0.283 after the fire and recovers to about 90 % of its pre-fire value (RVI = 0.898, R80P = 1.123, RRI = 0.755); the median R80P of individual points is 1.15.*

**Predictors** (six blocks):

| Block | Predictors | Source |
|---|---|---|
| Severity | dNBR | Landsat C2 |
| Ecosystem state | pre-fire NDVI | Landsat C2 |
| Climate | aridity (P/PET), PDSI during establishment and recovery | TerraClimate |
| Topography | elevation, slope, northness, eastness | Copernicus GLO-30 DEM |
| Landscape | distance to fire edge, fire size (log) | ICNF perimeters |
| Functional | regeneration strategy, stand origin | COS2015 + BROT 2.0 |

A Landsat-based screen flags points whose NBR drops after the fire and stays low (likely clearing or salvage logging): 3.7 % of the points. They are kept in the main model and excluded in a sensitivity run.

**Model.** Random Forest regression (300 trees, min. 5 samples per leaf, ⅓ of predictors per split).
Performance is the out-of-fold R² under **leave-one-fire-out (LOFO)** cross-validation, with leave-one-year-out (LOYO) as a robustness check because 2017 dominates the fire record.
Blocks are added sequentially to measure their gain in LOFO R² (ΔR²), complemented by order-independent block permutation importance (each block permuted within the held-out fire) and SHAP.

## Results

| Block added | Model inputs | Cumulative LOFO R² | ΔR² | Permutation importance |
|---|---|---|---|---|
| Severity | 1 | −0.013 | −0.013 | 0.107 |
| + Ecosystem state | 2 | 0.070 | 0.082 | 0.030 |
| + Climate | 5 | 0.215 | 0.146 | 0.000 |
| + Topography | 9 | 0.220 | 0.005 | 0.008 |
| + Landscape | 11 | 0.249 | 0.029 | −0.002 |
| + Functional | 14 | 0.250 | 0.001 | 0.001 |

Full model: LOFO R² = 0.25, LOYO R² = 0.20.
Robustness: similar with NBR-based R80P (0.25) and with each fire weighted equally (0.23), much weaker with RRI (0.06; unstable where the fire-induced loss is small) and EVI-based R80P (0.10); across hyperparameter settings R² varies by only 0.005. Excluding the management-flagged points raises LOFO R² slightly to 0.28, so management adds some noise but does not change the conclusions. Across NDVI-, NBR- and EVI-based R80P, severity, moisture and pre-fire NDVI remain the leading predictors with unchanged directions (with EVI, pre-fire NDVI ranks fifth).

![Gain in LOFO R² per predictor block](figures/fig8_deltaR2_blocks.png)

- **Burn severity** is the most important predictor in the full model (SHAP and permutation importance), but has no predictive skill on its own. Predicted R80P drops from about 1.20 at low to about 1.02 at the highest severity.
- **Moisture availability** (P/PET, higher = wetter) has the opposite effect: recovery rises sharply between P/PET ≈ 0.8 and 1.1, then levels off. Wetter sites regrow faster; aridity also tracks the north–south gradient in productivity and vegetation type, so its effect is not purely climatic.
- **Pre-fire NDVI** acts nonlinearly: predicted recovery declines markedly between pre-fire NDVI ≈ 0.45 and 0.63.
- **Regeneration strategy** adds little: seeders and resprouters decline almost in parallel with severity.
- Interactions are weak overall (strongest: severity × aridity), so effects are mostly additive.

![SHAP summary of the Random Forest model](figures/fig5_shap_beeswarm.png)

## Critical assessment

- **Modest fit.** R² = 0.25 leaves most of the variance unexplained, and predictions regress towards the mean (high recovery underestimated, low recovery overestimated).
- **Climate at fire level.** Climate enters as one value per fire (TerraClimate, ~4 km, aggregated per fire), although large fires span several 4 km cells. It can therefore only explain differences between fires, not within them. This is also why its permutation importance is 0.000 (permuting identical values within a fire changes nothing), although climate adds the largest ΔR².
- **Shared term in predictor and response.** Pre-fire NDVI is a predictor and also the denominator of R80P. Overall the ratio normalises as intended (Spearman r = 0.69 between pre-fire and recovered NDVI, but only −0.03 between pre-fire NDVI and R80P). In sparse stands, however, the small denominator inflates R80P, which is where the strongest pre-fire NDVI effects appear. Pre-fire NDVI keeps its negative effect for NBR- and EVI-based R80P, where it is not the denominator, so the effect is not purely arithmetic.
- **Severity includes early regrowth.** dNBR compares the pre-fire composite with the first post-fire growing season (extended assessment), so fast-regrowing resprouters can appear less severely burned.
- **Imbalanced strategies.** Seeders outnumber resprouters about 6:1, and resprouter points sit on much drier sites (median P/PET 0.58 vs 0.97) at similar slope and slightly lower elevation (268 vs 342 m). Strategy is therefore largely confounded with aridity, and its low importance reflects this dataset, not ecological irrelevance.
- **Data limits.** COS2015 predates the fires by up to five years and gives one dominant class per polygon (≥ 1 ha), so mixed or recently changed stands are mislabelled; the re-burn check only looks at later fires, not at fires shortly before the study fire. Fuel type and load were not measured directly; pre-fire NDVI is only a rough proxy. Spectrally, NDVI saturates in dense canopy and greens up quickly with shrubs and grasses. Temporally, 2017 dominates the fire record, and the recovery windows include drought years such as 2022 (partly covered by the PDSI predictor).
- **Spatial structure.** Out-of-fold residuals cluster geographically. LOFO separates fires but not regions, so spatially blocked validation would be the stricter test.
- **Management and spectral recovery.** The screen only catches clearing with a lasting spectral signal; planting or early salvage logging can go undetected. Recovered NDVI also does not mean the pre-fire forest community has returned.

What I would do differently: trajectory-based recovery metrics (e.g. LandTrendr) instead of fixed time windows, severity from images taken shortly after the fire (initial assessment), a land-cover map closer to each fire date (e.g. COS2018), a land-cover change check between COS editions and a check for earlier fires, climate sampled at each point instead of per fire, spatially blocked cross-validation, more fires from southern Portugal and from resprouter-dominated stands, and field or higher-resolution data to separate natural regeneration from management.

## Running it

The environment is managed with [pixi](https://pixi.sh) (`pixi.toml`, `pixi.lock`; locked for Linux, on Windows use WSL); the `burnrec` package in `src/` is installed in editable mode.

```bash
pixi install
pixi run earthengine authenticate
pixi run python code/scripts/00_cos_to_geoparquet.py   # run all scripts from the repository root, in numerical order
```

| Step | Script(s) | Runs on |
|---|---|---|
| 00 | `cos_to_geoparquet`, `get_brot_data`, `type_vegetation`: type COS polygons with BROT traits | local |
| 01–02 | fire inventory from ICNF, clip typed forest to fires | local |
| 03 | sanity check of the Landsat recovery metrics and dNBR (one fire per year) | GEE |
| 04 | stratified, spaced sample points | local |
| 05 | compute the recovery metrics and dNBR and sample them, with topography, at the points (`05_extract_GEE_file_conversion` prepares the asset upload) | GEE |
| 06 | post-fire management screen, merge flags | GEE |
| 07 | TerraClimate aridity and PDSI | GEE |
| 08 | landscape predictors | local |
| 09–11 | EDA, nested Random Forest (LOFO, LOYO, block importance), severity × strategy interaction | local |
| 12–15 | results and sensitivity checks, maps, figures, tables | local |
| 13a | optional: 200 m DEM for the hillshade in the study area figure | GEE |

Notes:

- The GEE scripts (03, 05, 06, 07) use the placeholder `your-gee-project` (in `EE_PROJECT` and the asset paths); replace it with your own Earth Engine project (13a reads it from the `EE_PROJECT` environment variable).
- The GEE scripts read the fire perimeters and sample points as Earth Engine assets; `05_extract_GEE_file_conversion.py` converts them for upload (see the docstring of `05_extract.py`). GEE exports are written to Google Drive and have to be downloaded into `data/processed/portugal/`.
- The figures in `figures/` are the pipeline's own outputs; some were redesigned for the paper.
- `src/burnrec/recovery/sentinel.py` is a Sentinel-2 variant of the recovery metrics. It was tested but not used, because Sentinel-2 coverage was too sparse for the 2016–2020 fires.

## Data

The data are not included (about 3 GB). Sources:

- **ICNF burned areas** (Instituto da Conservação da Natureza e das Florestas), annual shapefiles, downloaded by `01_fire_inventory.py`
- **COS2015 v2** land-cover map (Direção-Geral do Território; specifications in DGT, 2018), shapefile downloaded manually into `data/raw/portugal/cos/`
- **BROT 2.0** plant trait database, downloaded by `00_get_brot_data.py`
- **[GADM 4.1](https://gadm.org)** boundaries of Portugal, `data/boundaries/gadm41_PRT.gpkg` (maps only)
- **[Natural Earth](https://www.naturalearthdata.com)** country boundaries for the location panel, downloaded automatically by `13_maps.py`
- **Landsat Collection 2, Copernicus GLO-30 DEM, TerraClimate**, accessed through Google Earth Engine

## Repository structure

```
code/scripts/   numbered pipeline (00–15)
src/burnrec/    package: COS/BROT typing, ICNF fire scoping, Landsat recovery metrics,
                sampling, climate, modelling and plotting
figures/        figures written by scripts 09 and 12–14
tables/         tables written by script 15 (CSV + LaTeX)
pixi.toml, pixi.lock, pyproject.toml
```

## References

Abatzoglou, J. T., Dobrowski, S. Z., Parks, S. A., & Hegewisch, K. C. (2018). TerraClimate, a high-resolution global dataset of monthly climate and climatic water balance from 1958–2015. *Scientific Data, 5*, 170191. https://doi.org/10.1038/sdata.2017.191

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

De Keersmaecker, W., Rodríguez-Sánchez, P., Milenković, M., Herold, M., Reiche, J., & Verbesselt, J. (2022). Evaluating recovery metrics derived from optical time series over tropical forest ecosystems. *Remote Sensing of Environment, 274*, 112991. https://doi.org/10.1016/j.rse.2022.112991

Direção-Geral do Território. (2018). *Especificações técnicas da Carta de Uso e Ocupação do Solo de Portugal Continental para 1995, 2007, 2010 e 2015* [Technical specifications of the land use and land cover map of mainland Portugal for 1995, 2007, 2010 and 2015; technical report]. Direção-Geral do Território.

Earth Resources Observation and Science (EROS) Center. (2020). *Landsat 8-9 Operational Land Imager / Thermal Infrared Sensor Level-2, Collection 2* [Data set]. U.S. Geological Survey. https://doi.org/10.5066/P9OGBGM6

European Space Agency. (2024). *Copernicus DEM – Global Digital Elevation Model (GLO-30, release 2024_1; based on TanDEM-X data acquired 2011–2015)* [Data set]. https://doi.org/10.5270/ESA-c5d3d65

GADM. (2022). *GADM database of global administrative areas, version 4.1* [Data set]. https://gadm.org

Gorelick, N., Hancher, M., Dixon, M., Ilyushchenko, S., Thau, D., & Moore, R. (2017). Google Earth Engine: Planetary-scale geospatial analysis for everyone. *Remote Sensing of Environment, 202*, 18–27. https://doi.org/10.1016/j.rse.2017.06.031

Huete, A., Didan, K., Miura, T., Rodriguez, E. P., Gao, X., & Ferreira, L. G. (2002). Overview of the radiometric and biophysical performance of the MODIS vegetation indices. *Remote Sensing of Environment, 83*(1–2), 195–213. https://doi.org/10.1016/S0034-4257(02)00096-2

Instituto da Conservação da Natureza e das Florestas. (n.d.). *Áreas ardidas (desde 1975)* [Burned areas (since 1975); data set]. https://dados.gov.pt/en/datasets/areas-ardidas-desde-1975

Key, C. H., & Benson, N. C. (2006). Landscape assessment (LA). In D. C. Lutes (Tech. Ed.), *FIREMON: Fire effects monitoring and inventory system* (Gen. Tech. Rep. RMRS-GTR-164-CD, pp. LA-1–LA-55). USDA Forest Service, Rocky Mountain Research Station. https://research.fs.usda.gov/treesearch/24066

Krause, C., & Nebelung, S. (2026). *Burn severity alone does not predict post-fire vegetation recovery?* [Unpublished master's module research paper]. Institute for Earth System Science and Remote Sensing, Leipzig University.

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30*, 4765–4774. https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

Pausas, J. G., & Keeley, J. E. (2014). Evolutionary ecology of resprouting and seeding in fire-prone ecosystems. *New Phytologist, 204*(1), 55–65. https://doi.org/10.1111/nph.12921

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Tavşanoğlu, Ç., & Pausas, J. G. (2018). A functional trait database for Mediterranean Basin plants. *Scientific Data, 5*, 180135. https://doi.org/10.1038/sdata.2018.135

Tucker, C. J. (1979). Red and photographic infrared linear combinations for monitoring vegetation. *Remote Sensing of Environment, 8*(2), 127–150. https://doi.org/10.1016/0034-4257(79)90013-0

## License

Code: MIT License (see `LICENSE`).

## Author

Christopher Krause (project development and code), M.Sc. student in Earth System Data Science and Remote Sensing, Leipzig University
