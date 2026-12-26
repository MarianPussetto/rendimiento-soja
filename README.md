# Soybean yield prediction by department in Argentina

I predict soybean yield (kg/ha) for 143 Argentine departments at the end of February, before harvest, using only the weather that has already happened during the growing season.

## Problem

Soybean yield in Argentina swings widely from one season to the next. The 2022/23 drought pushed the average of the departments I model down to 1,746 kg/ha, while 2018/19 reached 3,374. Grain elevators, cooperatives and insurers need to know whether a bad harvest is coming weeks before the official figures are out.

By the end of February the weather from sowing through flowering and grain filling has already happened and is measured. The question is: **given the weather so far, how much will the soybeans that have not been harvested yet yield?**

## Data

| Source | Content | Period |
|---|---|---|
| [Estimaciones agrícolas](https://datos.gob.ar/dataset/estimaciones-agricolas), Secretaría de Agricultura, Ganadería y Pesca | Planted and harvested area, production and yield by crop, season and department | Seasons 2000/01 to 2024/25 |
| [NASA POWER](https://power.larc.nasa.gov/) monthly and daily API | Precipitation, mean and maximum temperature, root-zone soil wetness | September 2000 to March 2026 |
| [API Georef](https://datosgobar.github.io/georef-ar-api/) (datos.gob.ar) | Department centroids, used to query the weather | Current |

I keep the departments with all 25 seasons and at least 20,000 ha planted on average: 143 departments covering about 93% of the country's soybean area, 3,575 rows with no missing values.

`data/` contains the processed CSVs, so the notebooks run without downloading anything. `src/descargar_datos.py` rebuilds them from the official sources.

## Approach

1. **Exploratory analysis** (`notebooks/01_analisis_exploratorio.ipynb`). Department explains 40% of the variance in yield and season explains 25%. The seasonal signal lives in January and February, when the crop flowers and fills grain. The effect of water is curved: a dry summer costs much more than a wet one adds. Last season's yield says almost nothing about the next one (autocorrelation 0.05).
2. **Features.** Five weather variables known at the end of February: rainfall October to December, rainfall January and February, soil wetness January and February, and mean and maximum temperature January and February. I dropped evapotranspiration, because it partly reflects the crop itself, and December soil wetness, because its VIF with January to February wetness was about 32. I also use the department (one-hot) and the season year, which captures the long-term technology trend.
3. **Validation.** Temporal split: I train on 2000/01 to 2016/17 and test on 2017/18 to 2024/25. The test period includes two severe droughts and the best season on record. Hyperparameters are tuned with `GridSearchCV` using `TimeSeriesSplit` over whole seasons, so a season is never split between training and validation.
4. **Models.** Baseline: each department's historical average. Base model: multiple linear regression. Compared model: polynomial features of degree 1 or 2 with Ridge, Lasso or ElasticNet, over 13 values of alpha. Preprocessing lives in a `Pipeline` with a `ColumnTransformer` fitted on training data only.

## Results

Test set: 8 seasons (2017/18 to 2024/25), 1,144 department-season rows the model never saw.

| Model | MAE (kg/ha) | Relative error | RMSE (kg/ha) | R² |
|---|---|---|---|---|
| Baseline: department average | 550 | 21.3% | 698 | 0.18 |
| Linear regression | 454 | 17.6% | 584 | 0.42 |
| **Polynomial degree 2 + Ridge (alpha = 1)** | **419** | **16.2%** | **540** | **0.51** |

Relative error is the MAE divided by the mean yield in the test set (2,586 kg/ha).

- The selected model cuts the mean absolute error by 24% and beats the baseline in all 8 test seasons.
- Retraining every year with all previous seasons gives similar results: MAE 413, R² 0.52, again 8 out of 8 seasons.
- On the national average weighted by harvested area, the error drops from 390 kg/ha (16% of the actual value, baseline) to 164 kg/ha (7%). Department errors partly cancel out when averaged.
- In cross-validation, degree 2 and the best linear model were practically tied (RMSE 632 vs 634). I kept the search's choice, made before looking at the test set, and the test set confirmed the gain (419 vs 454).

### What I tried that did not help

After the test evaluation I tried two ideas to lower the error. To keep the test set out of the decision, I fixed the rule beforehand: compare only with cross-validation on 2000/01 to 2016/17, same hyperparameter grid, and adopt a variant only if it lowers the validation RMSE by at least 2%.

| Variant | Validation RMSE | Change |
|---|---|---|
| A: current model | 632.4 | — |
| B: + daily weather (longest dry spell, days at 35 °C or more, January and February) | 633.7 | +0.2% |
| C: + rainfall and soil wetness slopes by zone (six zones) | 637.7 | +0.8% |
| D: B and C together | 635.0 | +0.4% |

None helped, so the model stays as it was. A third daily variable, soil wetness in the second half of February, was dropped before the comparison because its VIF with January to February wetness was about 24.

![National average yield: actual vs predicted](outputs/real_vs_predicho_nacional.png)

![Error by test season](outputs/error_por_campania.png)

## Interpretation

Within the same department, the linear model gives these effects:

- About +10 kg/ha per extra 10 mm of rain, both from October to December and in January and February.
- About +31 kg/ha per extra 0.01 of soil wetness in January and February.
- About −14 kg/ha per extra 1 °C of maximum temperature and −31 kg/ha per extra 1 °C of mean temperature in January and February.
- A trend of roughly +25 kg/ha per year.

The polynomial model shows that the rainfall effect flattens out: once a summer is wetter than usual, extra rain adds less and less.

![Effect of each weather variable in the selected model](outputs/efectos_clima.png)

I also predict the **2025/26 season**: 2,611 kg/ha on average (weighted by planted area). Its weather is already known but the official yield has not been published yet, so this prediction can be checked later. For the 2026/27 season I export nine scenarios (dry, normal or wet summer, combined with cool, normal or hot) to `outputs/soja_web.json`, which feeds the interactive page.

## Limitations and next steps

- **Extreme droughts.** The model underestimates them. In 2022/23 it anticipated a sharp drop but still overestimated the national average by 550 to 680 kg/ha.
- **Few independent seasons.** There are only 25 seasons. When the model fails it fails across many departments at once, because weather is shared within a season.
- **Weather data.** It comes from a reanalysis at each department's centroid, not from weather stations, and monthly rainfall can differ noticeably from other sources such as ERA5.
- **What is left out.** Hail, frost, crop management, genetics and soils are not included. Fields that are not harvested at all are invisible, because the official yield only covers harvested area.
- **Next steps:** check the 2025/26 prediction once the official data is out and extend the same approach to maize. Daily weather indices and zone-specific slopes did not improve validation, so lowering the error further probably needs a different kind of data: weather closer to the fields (stations or satellite) or the share of second-crop soybean in each department.

## How to run

```bash
pip install -r requirements.txt
python src/descargar_datos.py   # optional: rebuilds data/ from the official sources
```

Then run `notebooks/01_analisis_exploratorio.ipynb` and `notebooks/02_modelado.ipynb` in order. The second one writes the figures and `soja_web.json` to `outputs/`. Tested with Python 3.12.

```
data/        processed CSVs (raw downloads go to data/crudos/, not versioned)
notebooks/   exploratory analysis and modeling, executed
outputs/     figures and JSON for the web page
src/         download script, feature construction and model pipeline
```

## Data sources and licenses

- Estimaciones agrícolas: Secretaría de Agricultura, Ganadería y Pesca, published on datos.gob.ar under CC BY 4.0.
- Department centroids: API Georef, datos.gob.ar.
- Weather data were obtained from the NASA Langley Research Center POWER Project, funded through the NASA Earth Science Directorate Applied Science Program.

The code is released under the MIT license.

---

## Resumen en español

Predigo el rendimiento de la soja (kg/ha) de 143 departamentos de Argentina a fin de febrero, antes de la cosecha, usando solo el clima que ya ocurrió en la campaña: lluvia, humedad del suelo y temperatura, de NASA POWER. Los rendimientos son las estimaciones agrícolas de la Secretaría de Agricultura (datos.gob.ar), campañas 2000/01 a 2024/25.

Entreno hasta 2016/17 y evalúo en las ocho campañas siguientes, que incluyen las sequías de 2017/18 y 2022/23. El modelo elegido, una regresión polinómica de grado 2 con Ridge, baja el error medio de 550 kg/ha (promedio histórico de cada departamento, 21% del rendimiento medio) a 419 kg/ha (16%). En el promedio del país, el error baja del 16% al 7%. Le gana a ese baseline en las ocho campañas, también si se lo reentrena cada año. Lo que más pesa es el agua de enero y febrero, con un efecto curvo: la sequía castiga mucho más de lo que premia la abundancia.

Probé sumar variables de clima diario (racha seca y días de calor extremo) y pendientes distintas por zona. Con la regla fijada de antemano y comparando solo en validación cruzada, ninguna mejoró, así que el modelo quedó igual. La limitación principal es que subestima las sequías extremas. También publico una predicción para la campaña 2025/26, que todavía no tiene dato oficial, y nueve escenarios de clima para 2026/27 que alimentan la versión web.
