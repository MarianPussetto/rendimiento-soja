"""Descarga los datos crudos y arma los CSV procesados de data/.

Fuentes:
- Estimaciones agrícolas por departamento, Secretaría de Agricultura (datos.gob.ar).
- Centroides de departamentos, API Georef (datos.gob.ar).
- Clima mensual y diario por punto, NASA POWER (power.larc.nasa.gov).
"""

import json
import time
import urllib.request
from calendar import monthrange
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

URL_ESTIMACIONES = (
    "https://datos.magyp.gob.ar/dataset/9e1e77ba-267e-4eaa-a59f-3296e86b5f36/resource/"
    "95d066e6-8a0f-4a80-b59d-6f28f88eacd5/download/estimaciones-agricolas-2026-03.csv"
)
URL_GEOREF = (
    "https://apis.datos.gob.ar/georef/api/departamentos"
    "?max=600&campos=id,nombre,centroide,provincia.nombre"
)
URL_NASA = (
    "https://power.larc.nasa.gov/api/temporal/monthly/point"
    "?parameters=PRECTOTCORR,T2M,T2M_MAX,GWETROOT,EVPTRNS&community=AG"
    "&longitude={lon:.3f}&latitude={lat:.3f}&start={inicio}&end={fin}&format=JSON"
)
URL_NASA_DIARIO = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
    "?parameters=PRECTOTCORR,T2M_MAX,GWETROOT&community=AG"
    "&longitude={lon:.3f}&latitude={lat:.3f}&start={inicio}&end={fin}&format=JSON"
)

PRIMERA_CAMPANIA = 2000
ULTIMA_CAMPANIA = 2024
CAMPANIA_A_PREDECIR = 2025
VALOR_FALTANTE_NASA = -999
SUPERFICIE_MINIMA_HA = 20_000
MESES_CAMPANIA = [9, 10, 11, 12, 1, 2, 3]
CODIGOS_GEOREF = {"06217": "06218"}
LLUVIA_DIA_SECO_MM = 1
TEMPERATURA_CALOR_EXTREMO = 35
DIA_INICIO_FIN_FEBRERO = 15

RAIZ = Path(__file__).resolve().parents[1]
CRUDOS = RAIZ / "data" / "crudos"
PROCESADOS = RAIZ / "data"


def leer_url(url, intentos=5):
    for intento in range(intentos):
        try:
            with urllib.request.urlopen(url, timeout=300) as respuesta:
                return respuesta.read()
        except OSError:
            if intento == intentos - 1:
                raise
            time.sleep(5 * (intento + 1))


def descargar(url, destino):
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(leer_url(url))
    return destino


def cargar_rendimientos():
    ruta = descargar(URL_ESTIMACIONES, CRUDOS / "estimaciones_agricolas.csv")
    datos = pd.read_csv(ruta, dtype={"provincia_id": str, "departamento_id": str}, low_memory=False)
    soja = datos[(datos["cultivo"] == "soja total") & datos["anio"].between(PRIMERA_CAMPANIA, ULTIMA_CAMPANIA)].copy()

    numericas = ["superficie_sembrada_ha", "superficie_cosechada_ha", "produccion_tm", "rendimiento_kgxha"]
    soja[numericas] = soja[numericas].apply(pd.to_numeric, errors="coerce")
    soja["departamento_id"] = soja["departamento_id"].str.zfill(5)

    resumen = soja.groupby("departamento_id").agg(
        campanias=("anio", "nunique"), superficie_media=("superficie_sembrada_ha", "mean")
    )
    elegidos = resumen[
        (resumen["campanias"] == ULTIMA_CAMPANIA - PRIMERA_CAMPANIA + 1)
        & (resumen["superficie_media"] >= SUPERFICIE_MINIMA_HA)
    ].index

    soja = soja[soja["departamento_id"].isin(elegidos)]
    return soja.rename(columns={"anio": "campania_inicio", "rendimiento_kgxha": "rendimiento"})[
        ["departamento_id", "provincia", "departamento", "campania", "campania_inicio",
         "superficie_sembrada_ha", "superficie_cosechada_ha", "produccion_tm", "rendimiento"]
    ]


def cargar_centroides():
    ruta = descargar(URL_GEOREF, CRUDOS / "departamentos_georef.json")
    departamentos = json.loads(ruta.read_text(encoding="utf-8"))["departamentos"]
    centroides = {d["id"]: (d["centroide"]["lat"], d["centroide"]["lon"]) for d in departamentos}
    for codigo_viejo, codigo_nuevo in CODIGOS_GEOREF.items():
        centroides[codigo_viejo] = centroides[codigo_nuevo]
    return centroides


def descargar_clima_departamento(departamento_id, lat, lon):
    ruta = CRUDOS / "nasa_power" / f"{departamento_id}.json"
    if not ruta.exists():
        url = URL_NASA.format(lat=lat, lon=lon, inicio=PRIMERA_CAMPANIA, fin=CAMPANIA_A_PREDECIR + 1)
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(leer_url(url))

    parametros = json.loads(ruta.read_text(encoding="utf-8"))["properties"]["parameter"]
    filas = []
    for clave in parametros["T2M"]:
        anio, mes = int(clave[:4]), int(clave[4:])
        if mes == 13:
            continue
        filas.append({
            "departamento_id": departamento_id,
            "anio": anio,
            "mes": mes,
            "lluvia_mm": parametros["PRECTOTCORR"][clave] * monthrange(anio, mes)[1],
            "temp_media": parametros["T2M"][clave],
            "temp_maxima": parametros["T2M_MAX"][clave],
            "humedad_suelo": parametros["GWETROOT"][clave],
            "evapotranspiracion": parametros["EVPTRNS"][clave],
        })
    return filas


def cargar_clima(departamentos, centroides):
    with ThreadPoolExecutor(max_workers=4) as ejecutor:
        resultados = ejecutor.map(
            lambda d: descargar_clima_departamento(d, *centroides[d]), departamentos
        )
    clima = pd.DataFrame([fila for filas in resultados for fila in filas])

    clima["campania_inicio"] = clima["anio"].where(clima["mes"] >= 7, clima["anio"] - 1)
    clima = clima[
        clima["mes"].isin(MESES_CAMPANIA)
        & clima["campania_inicio"].between(PRIMERA_CAMPANIA, CAMPANIA_A_PREDECIR)
    ]
    if clima.eq(VALOR_FALTANTE_NASA).any().any():
        raise ValueError("NASA POWER devolvió meses sin datos dentro del período pedido")
    return clima.drop(columns="anio").round(3)


def racha_mas_larga(condicion):
    grupos = (~condicion).cumsum()
    return int(condicion.groupby(grupos).sum().max())


def indices_diarios_departamento(departamento_id, lat, lon):
    ruta = CRUDOS / "nasa_power_diario" / f"{departamento_id}.json"
    if not ruta.exists():
        url = URL_NASA_DIARIO.format(
            lat=lat, lon=lon, inicio=f"{PRIMERA_CAMPANIA}0901", fin=f"{CAMPANIA_A_PREDECIR + 1}0331"
        )
        ruta.parent.mkdir(parents=True, exist_ok=True)
        ruta.write_bytes(leer_url(url))

    parametros = json.loads(ruta.read_text(encoding="utf-8"))["properties"]["parameter"]
    diario = pd.DataFrame({
        "fecha": pd.to_datetime(list(parametros["PRECTOTCORR"]), format="%Y%m%d"),
        "lluvia_mm": list(parametros["PRECTOTCORR"].values()),
        "temp_maxima": list(parametros["T2M_MAX"].values()),
        "humedad_suelo": list(parametros["GWETROOT"].values()),
    })
    if diario.eq(VALOR_FALTANTE_NASA).any().any():
        raise ValueError(f"NASA POWER devolvió días sin datos para {departamento_id}")

    verano = diario[diario["fecha"].dt.month.isin([1, 2])].copy()
    verano["campania_inicio"] = verano["fecha"].dt.year - 1
    filas = []
    for campania, dias in verano.groupby("campania_inicio"):
        fin_febrero = dias[(dias["fecha"].dt.month == 2) & (dias["fecha"].dt.day >= DIA_INICIO_FIN_FEBRERO)]
        filas.append({
            "departamento_id": departamento_id,
            "campania_inicio": campania,
            "racha_seca_ene_feb": racha_mas_larga(dias["lluvia_mm"] < LLUVIA_DIA_SECO_MM),
            "dias_calor_ene_feb": int((dias["temp_maxima"] >= TEMPERATURA_CALOR_EXTREMO).sum()),
            "humedad_fin_feb": fin_febrero["humedad_suelo"].mean(),
        })
    return filas


def cargar_indices_diarios(departamentos, centroides):
    with ThreadPoolExecutor(max_workers=4) as ejecutor:
        resultados = ejecutor.map(
            lambda d: indices_diarios_departamento(d, *centroides[d]), departamentos
        )
    indices = pd.DataFrame([fila for filas in resultados for fila in filas])
    indices = indices[indices["campania_inicio"].between(PRIMERA_CAMPANIA, CAMPANIA_A_PREDECIR)]
    return indices.round(3)


def main():
    rendimientos = cargar_rendimientos()
    centroides = cargar_centroides()
    departamentos = sorted(rendimientos["departamento_id"].unique())

    faltantes = [d for d in departamentos if d not in centroides]
    if faltantes:
        raise ValueError(f"Departamentos sin centroide: {faltantes}")

    clima = cargar_clima(departamentos, centroides)
    indices = cargar_indices_diarios(departamentos, centroides)

    ubicaciones = pd.DataFrame(
        [(d, *centroides[d]) for d in departamentos], columns=["departamento_id", "lat", "lon"]
    )
    rendimientos = rendimientos.merge(ubicaciones, on="departamento_id")

    rendimientos.to_csv(PROCESADOS / "rendimiento_soja.csv", index=False)
    clima.to_csv(PROCESADOS / "clima_mensual.csv", index=False)
    indices.to_csv(PROCESADOS / "clima_diario_indices.csv", index=False)
    print(f"Rendimientos: {len(rendimientos)} filas, {len(departamentos)} departamentos")
    print(f"Clima: {len(clima)} filas")
    print(f"Índices diarios: {len(indices)} filas")


if __name__ == "__main__":
    main()
