"""
Módulo cargador de configuración en el paquete 'entornos'.
Reexporta y enlaza con config.py en la raíz del proyecto para mantener
compatibilidad y modularidad.
"""

from typing import Optional, Union
from pathlib import Path

# Importar desde el módulo central config.py
from config import (
    cargar_config,
    validar_configuracion,
    ReglasConfig,
    TableroConfig,
    GiroConfig,
    GatoConfig,
    CapturaConfig,
    RecompensasConfig,
    HabilidadesConfig,
    HiperparametrosConfig,
    ExperimentoConfig,
    RutasConfig,
    ErrorConfiguracion,
)

# Alias para compatibilidad de nomenclatura
ConfiguracionJuego = ReglasConfig


def cargar_configuracion(
    ruta_archivo: Union[str, Path] = "reglas.yaml", perfil: Optional[str] = None
) -> ReglasConfig:
    """Carga y valida la configuración oficial utilizando el validador central de config.py."""
    return cargar_config(ruta_archivo=ruta_archivo, perfil=perfil)
