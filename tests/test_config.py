"""
Pruebas unitarias para el módulo config.py y la validación de reglas.yaml.
Verifica la detección de claves faltantes, rangos inválidos, perfiles y el hash SHA256.
"""

import copy
import pytest
from pathlib import Path
from config import (
    cargar_config,
    validar_configuracion,
    ErrorConfiguracion,
    ReglasConfig,
)


def test_cargar_config_default_exitoso():
    cfg = cargar_config("reglas.yaml")
    assert isinstance(cfg, ReglasConfig)
    assert cfg.perfil == "default"

    # Tablero 7x7 por defecto
    assert cfg.tablero.tamano == 7
    assert cfg.tablero.inicio_raton == (0, 0)
    assert cfg.tablero.inicio_gato == (1, 5)
    assert cfg.tablero.salida == (6, 6)
    assert "A" in cfg.tablero.mapas
    assert "B" in cfg.tablero.mapas

    # Giro
    assert cfg.giro.cooldown == 4
    assert cfg.giro.costo == -3
    assert cfg.giro.consume_turno is True

    # Gato
    assert cfg.gato.politica == "bfs_mapa_actual"
    assert cfg.gato.prob_movimiento_aleatorio == 0.58
    assert cfg.gato.mueve_cada == 1

    # Orden y captura
    assert cfg.orden_turno == ["raton", "gato"]
    assert cfg.captura.misma_casilla is True
    assert cfg.captura.cruce_de_posiciones is True

    # Recompensas
    assert cfg.recompensas.salida == 100
    assert cfg.recompensas.captura == -100
    assert cfg.recompensas.paso == -1
    assert cfg.recompensas.choque_pared == -2
    assert cfg.recompensas.tiempo_agotado == -20

    # Límite y terminales
    assert cfg.limite_pasos == 100
    assert cfg.terminales["tiempo_agotado"] == "truncado"

    # Hiperparámetros
    assert cfg.hiperparametros.alpha == 0.1
    assert cfg.hiperparametros.gamma == 0.95
    assert cfg.hiperparametros.epsilon_inicio == 1.0
    assert cfg.hiperparametros.epsilon_min == 0.05

    # Experimento
    assert len(cfg.experimento.semillas) == 10
    assert cfg.experimento.episodios["nivel0"] == 30000

    # Hash SHA256
    assert isinstance(cfg.hash_sha256, str)
    assert len(cfg.hash_sha256) == 64
    assert all(c in "0123456789abcdef" for c in cfg.hash_sha256)

    assert isinstance(cfg.hash_archivo, str)
    assert len(cfg.hash_archivo) == 64

    # Determinismo del hash
    cfg2 = cargar_config("reglas.yaml")
    assert cfg.hash_sha256 == cfg2.hash_sha256
    assert cfg.hash_archivo == cfg2.hash_archivo


def test_cargar_perfil_prototipo_5x5():
    cfg_5x5 = cargar_config("reglas.yaml", perfil="prototipo_5x5")
    assert isinstance(cfg_5x5, ReglasConfig)
    assert cfg_5x5.perfil == "prototipo_5x5"

    # Tablero 5x5
    assert cfg_5x5.tablero.tamano == 5
    assert cfg_5x5.tablero.inicio_raton == (0, 0)
    assert cfg_5x5.tablero.inicio_gato == (4, 0)
    assert cfg_5x5.tablero.salida == (4, 4)

    # Parámetros ajustados para el prototipo
    assert cfg_5x5.giro.cooldown == 2
    assert cfg_5x5.giro.costo == -2
    assert cfg_5x5.limite_pasos == 50
    assert len(cfg_5x5.experimento.semillas) == 3

    # El hash debe ser válido y diferente al del perfil default
    cfg_default = cargar_config("reglas.yaml")
    assert len(cfg_5x5.hash_sha256) == 64
    assert cfg_5x5.hash_sha256 != cfg_default.hash_sha256


def test_perfil_inexistente():
    with pytest.raises(ErrorConfiguracion) as excinfo:
        cargar_config("reglas.yaml", perfil="perfil_inexistente_123")
    assert "no está definido en la sección 'perfiles'" in str(excinfo.value)


def test_archivo_inexistente():
    with pytest.raises(FileNotFoundError):
        cargar_config("archivo_no_existente_999.yaml")


def test_error_clave_faltante():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    # Eliminar una sección obligatoria
    del datos["recompensas"]
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "Falta la sección obligatoria 'recompensas'" in str(excinfo.value)

    # Eliminar un campo obligatorio dentro de una sección
    datos2 = copy.deepcopy(cfg.raw_dict)
    del datos2["gato"]["prob_movimiento_aleatorio"]
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos2)
    assert "Falta la clave requerida 'prob_movimiento_aleatorio'" in str(excinfo.value)


def test_error_probabilidad_invalida():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    # Probabilidad > 1.0
    datos["gato"]["prob_movimiento_aleatorio"] = 1.5
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "prob_movimiento_aleatorio' debe estar en [0.0, 1.0]" in str(excinfo.value)

    # Probabilidad negativa
    datos["gato"]["prob_movimiento_aleatorio"] = -0.1
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "prob_movimiento_aleatorio' debe estar en [0.0, 1.0]" in str(excinfo.value)


def test_error_coordenadas_fuera_de_rango():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    # Posición de inicio fuera de límites (tamano = 7)
    datos["tablero"]["inicio_raton"] = [7, 0]
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "fuera del rango" in str(excinfo.value)


def test_error_aristas_no_adyacentes():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    # Arista diagonal o no adyacente
    datos["tablero"]["mapas"]["A"] = [[[0, 0], [1, 1]]]
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "no son adyacentes" in str(excinfo.value)


def test_error_hiperparametros_rango():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    # epsilon_min mayor que epsilon_inicio
    datos["hiperparametros"]["epsilon_inicio"] = 0.1
    datos["hiperparametros"]["epsilon_min"] = 0.5
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "no puede ser mayor que 'epsilon_inicio'" in str(excinfo.value)


def test_error_tamano_tablero_invalido():
    cfg = cargar_config("reglas.yaml")
    datos = copy.deepcopy(cfg.raw_dict)

    datos["tablero"]["tamano"] = 2
    with pytest.raises(ErrorConfiguracion) as excinfo:
        validar_configuracion(datos)
    assert "debe ser un entero >= 3" in str(excinfo.value)
