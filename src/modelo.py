import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler

VARIABLES_MODELO = [
    "lluvia_oct_dic",
    "lluvia_ene_feb",
    "humedad_ene_feb",
    "temp_maxima_ene_feb",
    "temp_media_ene_feb",
]
VARIABLES_AGUA = ["lluvia_oct_dic", "lluvia_ene_feb", "humedad_ene_feb"]
VARIABLES_CALOR = ["temp_maxima_ene_feb", "temp_media_ene_feb"]
COLUMNAS_ENTRADA = VARIABLES_MODELO + ["campania_inicio", "departamento_id"]
VARIABLES_DIARIAS = ["racha_seca_ene_feb", "dias_calor_ene_feb"]
VARIABLES_SENSIBLES = ["lluvia_ene_feb", "humedad_ene_feb"]
ZONAS = ["buenos_aires", "cordoba", "santa_fe", "entre_rios", "la_pampa", "norte"]

PERCENTILES_ESCENARIO = {"bajo": 0.15, "normal": 0.50, "alto": 0.85}


def interacciones_por_zona(datos):
    """Una columna por zona y variable: vale la variable dentro de la zona y cero fuera de ella."""
    return np.column_stack([
        (datos["zona"] == zona).to_numpy() * datos[variable].to_numpy()
        for zona in ZONAS
        for variable in VARIABLES_SENSIBLES
    ])


def construir_pipeline(modelo=None, grado=1, variables=VARIABLES_MODELO, por_zona=False):
    clima = Pipeline([
        ("polinomio", PolynomialFeatures(degree=grado, include_bias=False)),
        ("escalado", StandardScaler()),
    ])
    ramas = [
        ("clima", clima, variables),
        ("tendencia", StandardScaler(), ["campania_inicio"]),
        ("departamento", OneHotEncoder(handle_unknown="ignore"), ["departamento_id"]),
    ]
    if por_zona:
        sensibilidad = Pipeline([
            ("interacciones", FunctionTransformer(interacciones_por_zona)),
            ("escalado", StandardScaler()),
        ])
        ramas.append(("zona", sensibilidad, ["zona"] + VARIABLES_SENSIBLES))
    preprocesamiento = ColumnTransformer(ramas)
    return Pipeline([
        ("preprocesamiento", preprocesamiento),
        ("modelo", modelo if modelo is not None else LinearRegression()),
    ])


def particiones_por_campania(datos, n_particiones=5):
    """TimeSeriesSplit sobre campañas completas: cada validación usa solo campañas posteriores."""
    campanias = np.sort(datos["campania_inicio"].unique())
    particiones = []
    for entrenamiento, validacion in TimeSeriesSplit(n_splits=n_particiones).split(campanias):
        particiones.append((
            np.flatnonzero(datos["campania_inicio"].isin(campanias[entrenamiento])),
            np.flatnonzero(datos["campania_inicio"].isin(campanias[validacion])),
        ))
    return particiones


def metricas(real, prediccion):
    return {
        "MAE": mean_absolute_error(real, prediccion),
        "RMSE": mean_squared_error(real, prediccion) ** 0.5,
        "R2": r2_score(real, prediccion),
    }


def promedio_ponderado(valores, pesos):
    return float(np.average(valores, weights=pesos))


def escenarios_clima(historico, campania, nivel_agua, nivel_calor):
    """Clima de cada departamento según percentiles de su propia historia."""
    por_departamento = historico.groupby("departamento_id")
    escenario = por_departamento[VARIABLES_MODELO].median()
    escenario[VARIABLES_AGUA] = por_departamento[VARIABLES_AGUA].quantile(PERCENTILES_ESCENARIO[nivel_agua])
    escenario[VARIABLES_CALOR] = por_departamento[VARIABLES_CALOR].quantile(PERCENTILES_ESCENARIO[nivel_calor])
    escenario = escenario.reset_index()
    escenario["campania_inicio"] = campania
    return escenario[COLUMNAS_ENTRADA]


def curva_efecto(modelo, historico, variable, campania, puntos=25):
    """Rendimiento medio predicho al alejar una variable de lo habitual en cada departamento.

    Las demás variables quedan en la mediana de cada departamento.
    """
    por_departamento = historico.groupby("departamento_id")
    medianas = por_departamento[VARIABLES_MODELO].median().reset_index()
    medianas["campania_inicio"] = campania
    anomalias = historico[variable] - por_departamento[variable].transform("median")
    cambios = np.linspace(anomalias.quantile(0.05), anomalias.quantile(0.95), puntos)

    filas = []
    for cambio in cambios:
        entrada = medianas.copy()
        entrada[variable] = entrada[variable] + cambio
        filas.append({"cambio": cambio, "rendimiento": modelo.predict(entrada[COLUMNAS_ENTRADA]).mean()})
    return pd.DataFrame(filas)
