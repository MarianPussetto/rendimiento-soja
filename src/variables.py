from pathlib import Path

import pandas as pd

DATOS = Path(__file__).resolve().parents[1] / "data"

ZONA_POR_PROVINCIA = {
    "Buenos Aires": "buenos_aires",
    "Córdoba": "cordoba",
    "Santa Fe": "santa_fe",
    "Entre Ríos": "entre_rios",
    "La Pampa": "la_pampa",
}

VARIABLES_CLIMA = [
    "lluvia_oct_dic",
    "lluvia_ene_feb",
    "humedad_dic",
    "humedad_ene_feb",
    "temp_maxima_ene_feb",
    "temp_media_ene_feb",
    "evapotranspiracion_ene_feb",
]


def cargar_rendimientos():
    return pd.read_csv(DATOS / "rendimiento_soja.csv", dtype={"departamento_id": str})


def cargar_clima_mensual():
    return pd.read_csv(DATOS / "clima_mensual.csv", dtype={"departamento_id": str})


def variables_campania(clima):
    """Resume el clima de cada campaña con lo que ya se conoce a fin de febrero."""
    mensual = clima.pivot_table(
        index=["departamento_id", "campania_inicio"],
        columns="mes",
        values=["lluvia_mm", "temp_media", "temp_maxima", "humedad_suelo", "evapotranspiracion"],
    )
    variables = pd.DataFrame({
        "lluvia_oct_dic": mensual["lluvia_mm"][[10, 11, 12]].sum(axis=1),
        "lluvia_ene_feb": mensual["lluvia_mm"][[1, 2]].sum(axis=1),
        "humedad_dic": mensual["humedad_suelo"][12],
        "humedad_ene_feb": mensual["humedad_suelo"][[1, 2]].mean(axis=1),
        "temp_maxima_ene_feb": mensual["temp_maxima"][[1, 2]].mean(axis=1),
        "temp_media_ene_feb": mensual["temp_media"][[1, 2]].mean(axis=1),
        "evapotranspiracion_ene_feb": mensual["evapotranspiracion"][[1, 2]].mean(axis=1),
    })
    return variables.reset_index()


def cargar_indices_diarios():
    return pd.read_csv(DATOS / "clima_diario_indices.csv", dtype={"departamento_id": str})


def cargar_datos():
    rendimientos = cargar_rendimientos()
    rendimientos["zona"] = rendimientos["provincia"].map(ZONA_POR_PROVINCIA).fillna("norte")
    variables = variables_campania(cargar_clima_mensual()).merge(
        cargar_indices_diarios(), on=["departamento_id", "campania_inicio"], validate="one_to_one"
    )
    return rendimientos.merge(variables, on=["departamento_id", "campania_inicio"], validate="one_to_one")
