"""
Módulo cargador, validador y de hash para la configuración de Calles y Avenidas.
Constituye el punto de acceso central a 'reglas.yaml', la única fuente de verdad.
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import yaml


class ErrorConfiguracion(ValueError):
    """Excepción específica para errores de carga o validación en reglas.yaml."""
    pass


@dataclass
class TableroConfig:
    tamano: int
    inicio_raton: Tuple[int, int]
    inicio_gato: Tuple[int, int]
    salida: Tuple[int, int]
    mapas: Dict[str, List[Tuple[Tuple[int, int], Tuple[int, int]]]]

    @property
    def aristas_a(self) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
        return set(self.mapas.get("A", []))

    @property
    def aristas_b(self) -> Set[Tuple[Tuple[int, int], Tuple[int, int]]]:
        return set(self.mapas.get("B", []))


@dataclass
class GiroConfig:
    cooldown: int
    costo: float
    consume_turno: bool


@dataclass
class GatoConfig:
    politica: str
    prob_movimiento_aleatorio: float
    mueve_cada: int


@dataclass
class CapturaConfig:
    misma_casilla: bool
    cruce_de_posiciones: bool


@dataclass
class RecompensasConfig:
    salida: float
    captura: float
    paso: float
    choque_pared: float
    tiempo_agotado: float
    habilidad: float


@dataclass
class HabilidadDetalle:
    activa: bool
    cargas: int


@dataclass
class HabilidadesConfig:
    tunel: HabilidadDetalle
    sprint: HabilidadDetalle


@dataclass
class HiperparametrosConfig:
    alpha: float
    gamma: float
    epsilon_inicio: float
    epsilon_min: float
    epsilon_decay: str
    mc_paso: str = "promedio"
    alpha_schedule: str = "constante"


@dataclass
class ExperimentoConfig:
    semillas: List[int]
    episodios: Dict[str, int]
    snapshots: List[Union[int, str]]
    evaluar_cada: int
    partidas_evaluacion: int


@dataclass
class RutasConfig:
    resultados: str


@dataclass
class ReglasConfig:
    tablero: TableroConfig
    giro: GiroConfig
    gato: GatoConfig
    orden_turno: List[str]
    captura: CapturaConfig
    recompensas: RecompensasConfig
    limite_pasos: int
    terminales: Dict[str, str]
    habilidades: HabilidadesConfig
    niebla: Dict[str, bool]
    hiperparametros: HiperparametrosConfig
    experimento: ExperimentoConfig
    rutas: RutasConfig
    perfil: str = "default"
    hash_sha256: str = ""
    hash_archivo: str = ""
    raw_dict: Dict[str, Any] = field(default_factory=dict)


def _calcular_hash_sha256_dict(datos: Dict[str, Any]) -> str:
    """Calcula el hash SHA256 canónico de un diccionario serializado en JSON ordenado."""
    json_bytes = json.dumps(datos, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(json_bytes).hexdigest()


def _calcular_hash_archivo(ruta_archivo: Union[str, Path]) -> str:
    """Calcula el hash SHA256 del contenido binario del archivo en disco."""
    hasher = hashlib.sha256()
    with open(ruta_archivo, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validar_aristas(
    lista_aristas: Any, tamano: int, nombre_mapa: str
) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """Valida y normaliza una lista de aristas de pared."""
    if not isinstance(lista_aristas, list):
        raise ErrorConfiguracion(
            f"La sección 'tablero.mapas.{nombre_mapa}' debe ser una lista de aristas, se obtuvo {type(lista_aristas).__name__}."
        )

    aristas_normalizadas = []
    for idx, arista in enumerate(lista_aristas):
        if not (isinstance(arista, (list, tuple)) and len(arista) == 2):
            raise ErrorConfiguracion(
                f"La arista #{idx} en 'tablero.mapas.{nombre_mapa}' debe ser un par de casillas [[r1, c1], [r2, c2]]."
            )
        c1, c2 = arista[0], arista[1]
        if not (isinstance(c1, (list, tuple)) and len(c1) == 2 and isinstance(c2, (list, tuple)) and len(c2) == 2):
            raise ErrorConfiguracion(
                f"Las casillas de la arista #{idx} en 'tablero.mapas.{nombre_mapa}' deben tener coordenadas [r, c]."
            )
        r1, col1, r2, col2 = int(c1[0]), int(c1[1]), int(c2[0]), int(c2[1])

        # Verificar límites
        for r, c, tag in [(r1, col1, "origen"), (r2, col2, "destino")]:
            if not (0 <= r < tamano and 0 <= c < tamano):
                raise ErrorConfiguracion(
                    f"Coordenada {tag} [{r}, {c}] de arista #{idx} en 'tablero.mapas.{nombre_mapa}' fuera de rango para tamaño {tamano}x{tamano}."
                )

        # Verificar adyacencia Manhattan
        dist_manhattan = abs(r1 - r2) + abs(col1 - col2)
        if dist_manhattan != 1:
            raise ErrorConfiguracion(
                f"Las casillas [{r1}, {col1}] y [{r2}, {col2}] en 'tablero.mapas.{nombre_mapa}' no son adyacentes (distancia = {dist_manhattan})."
            )

        par_canonico = (min((r1, col1), (r2, col2)), max((r1, col1), (r2, col2)))
        aristas_normalizadas.append(par_canonico)

    return aristas_normalizadas


def validar_seccion_tablero(tab: Dict[str, Any]) -> TableroConfig:
    for campo in ["tamano", "inicio_raton", "inicio_gato", "salida", "mapas"]:
        if campo not in tab:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'tablero'.")

    tam = tab["tamano"]
    if not isinstance(tam, int) or tam < 3:
        raise ErrorConfiguracion(f"El valor de 'tablero.tamano' debe ser un entero >= 3, se obtuvo {tam}.")

    for pos_clave in ["inicio_raton", "inicio_gato", "salida"]:
        pos = tab[pos_clave]
        if not (isinstance(pos, (list, tuple)) and len(pos) == 2):
            raise ErrorConfiguracion(f"La posición 'tablero.{pos_clave}' debe ser una lista de 2 enteros [fila, col].")
        r, c = pos[0], pos[1]
        if not (isinstance(r, int) and isinstance(c, int)):
            raise ErrorConfiguracion(f"Las coordenadas de 'tablero.{pos_clave}' deben ser enteros.")
        if not (0 <= r < tam and 0 <= c < tam):
            raise ErrorConfiguracion(
                f"La coordenada 'tablero.{pos_clave}' [{r}, {c}] está fuera del rango [0, {tam - 1}]."
            )

    mapas = tab["mapas"]
    if not isinstance(mapas, dict):
        raise ErrorConfiguracion("La clave 'tablero.mapas' debe ser un diccionario con mapas A y B.")
    if "A" not in mapas or "B" not in mapas:
        raise ErrorConfiguracion("La sección 'tablero.mapas' debe contener obligatoriamente las claves 'A' y 'B'.")

    aristas_a = _validar_aristas(mapas["A"], tam, "A")
    aristas_b = _validar_aristas(mapas["B"], tam, "B")

    return TableroConfig(
        tamano=tam,
        inicio_raton=(tab["inicio_raton"][0], tab["inicio_raton"][1]),
        inicio_gato=(tab["inicio_gato"][0], tab["inicio_gato"][1]),
        salida=(tab["salida"][0], tab["salida"][1]),
        mapas={"A": aristas_a, "B": aristas_b},
    )


def validar_seccion_giro(g: Dict[str, Any]) -> GiroConfig:
    for campo in ["cooldown", "costo", "consume_turno"]:
        if campo not in g:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'giro'.")

    cooldown = g["cooldown"]
    if not isinstance(cooldown, int) or cooldown < 0:
        raise ErrorConfiguracion(f"El valor de 'giro.cooldown' debe ser un entero >= 0, se obtuvo {cooldown}.")

    costo = g["costo"]
    if not isinstance(costo, (int, float)):
        raise ErrorConfiguracion(f"El valor de 'giro.costo' debe ser numérico, se obtuvo {costo}.")

    consume = g["consume_turno"]
    if not isinstance(consume, bool):
        raise ErrorConfiguracion(f"El valor de 'giro.consume_turno' debe ser booleano, se obtuvo {consume}.")

    return GiroConfig(cooldown=cooldown, costo=float(costo), consume_turno=consume)


def validar_seccion_gato(gt: Dict[str, Any]) -> GatoConfig:
    for campo in ["politica", "prob_movimiento_aleatorio", "mueve_cada"]:
        if campo not in gt:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'gato'.")

    pol = str(gt["politica"]).strip()
    if not pol:
        raise ErrorConfiguracion("La clave 'gato.politica' no puede estar vacía.")

    prob = gt["prob_movimiento_aleatorio"]
    if not isinstance(prob, (int, float)) or not (0.0 <= prob <= 1.0):
        raise ErrorConfiguracion(
            f"La probabilidad 'gato.prob_movimiento_aleatorio' debe estar en [0.0, 1.0], se obtuvo {prob}."
        )

    mueve = gt["mueve_cada"]
    if not isinstance(mueve, int) or mueve < 1:
        raise ErrorConfiguracion(f"El valor de 'gato.mueve_cada' debe ser un entero >= 1, se obtuvo {mueve}.")

    return GatoConfig(politica=pol, prob_movimiento_aleatorio=float(prob), mueve_cada=mueve)


def validar_seccion_captura(cap: Dict[str, Any]) -> CapturaConfig:
    for campo in ["misma_casilla", "cruce_de_posiciones"]:
        if campo not in cap:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'captura'.")
        if not isinstance(cap[campo], bool):
            raise ErrorConfiguracion(f"El valor de 'captura.{campo}' debe ser booleano, se obtuvo {cap[campo]}.")

    return CapturaConfig(
        misma_casilla=bool(cap["misma_casilla"]),
        cruce_de_posiciones=bool(cap["cruce_de_posiciones"]),
    )


def validar_seccion_recompensas(rec: Dict[str, Any]) -> RecompensasConfig:
    campos_requeridos = ["salida", "captura", "paso", "choque_pared", "tiempo_agotado", "habilidad"]
    for campo in campos_requeridos:
        if campo not in rec:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'recompensas'.")
        val = rec[campo]
        if not isinstance(val, (int, float)):
            raise ErrorConfiguracion(
                f"El valor de 'recompensas.{campo}' debe ser numérico, se obtuvo {type(val).__name__}."
            )

    # Validaciones semánticas razonables
    if rec["salida"] <= 0:
        raise ErrorConfiguracion(f"La recompensa de 'salida' debe ser positiva, se obtuvo {rec['salida']}.")
    if rec["captura"] >= 0:
        raise ErrorConfiguracion(f"La recompensa de 'captura' debe ser negativa (penalización), se obtuvo {rec['captura']}.")

    return RecompensasConfig(
        salida=float(rec["salida"]),
        captura=float(rec["captura"]),
        paso=float(rec["paso"]),
        choque_pared=float(rec["choque_pared"]),
        tiempo_agotado=float(rec["tiempo_agotado"]),
        habilidad=float(rec["habilidad"]),
    )


def validar_seccion_habilidades(hab: Dict[str, Any]) -> HabilidadesConfig:
    for h in ["tunel", "sprint"]:
        if h not in hab:
            raise ErrorConfiguracion(f"Falta la habilidad requerida '{h}' en la sección 'habilidades'.")
        detalle = hab[h]
        if not isinstance(detalle, dict) or "activa" not in detalle or "cargas" not in detalle:
            raise ErrorConfiguracion(f"La habilidad '{h}' debe ser un diccionario con 'activa' (bool) y 'cargas' (int).")
        if not isinstance(detalle["activa"], bool):
            raise ErrorConfiguracion(f"El valor de 'habilidades.{h}.activa' debe ser booleano.")
        if not isinstance(detalle["cargas"], int) or detalle["cargas"] < 0:
            raise ErrorConfiguracion(f"El valor de 'habilidades.{h}.cargas' debe ser un entero >= 0.")

    return HabilidadesConfig(
        tunel=HabilidadDetalle(activa=hab["tunel"]["activa"], cargas=hab["tunel"]["cargas"]),
        sprint=HabilidadDetalle(activa=hab["sprint"]["activa"], cargas=hab["sprint"]["cargas"]),
    )


def validar_seccion_hiperparametros(hp: Dict[str, Any]) -> HiperparametrosConfig:
    for campo in ["alpha", "gamma", "epsilon_inicio", "epsilon_min", "epsilon_decay"]:
        if campo not in hp:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'hiperparametros'.")

    alpha = hp["alpha"]
    if not isinstance(alpha, (int, float)) or not (0.0 < alpha <= 1.0):
        raise ErrorConfiguracion(f"El hiperparámetro 'alpha' debe estar en (0.0, 1.0], se obtuvo {alpha}.")

    gamma = hp["gamma"]
    if not isinstance(gamma, (int, float)) or not (0.0 <= gamma <= 1.0):
        raise ErrorConfiguracion(f"El hiperparámetro 'gamma' debe estar en [0.0, 1.0], se obtuvo {gamma}.")

    eps_ini = hp["epsilon_inicio"]
    if not isinstance(eps_ini, (int, float)) or not (0.0 <= eps_ini <= 1.0):
        raise ErrorConfiguracion(f"El hiperparámetro 'epsilon_inicio' debe estar en [0.0, 1.0], se obtuvo {eps_ini}.")

    eps_min = hp["epsilon_min"]
    if not isinstance(eps_min, (int, float)) or not (0.0 <= eps_min <= 1.0):
        raise ErrorConfiguracion(f"El hiperparámetro 'epsilon_min' debe estar en [0.0, 1.0], se obtuvo {eps_min}.")

    if eps_min > eps_ini:
        raise ErrorConfiguracion(
            f"'epsilon_min' ({eps_min}) no puede ser mayor que 'epsilon_inicio' ({eps_ini})."
        )

    decay = str(hp["epsilon_decay"]).strip()
    if not decay:
        raise ErrorConfiguracion("La clave 'epsilon_decay' no puede estar vacía.")

    # Opciones de Monte Carlo y TD(0)
    mc_paso = "promedio"
    if "mc" in hp and isinstance(hp["mc"], dict) and "paso" in hp["mc"]:
        mc_paso = str(hp["mc"]["paso"]).strip()
    elif "mc_paso" in hp:
        mc_paso = str(hp["mc_paso"]).strip()

    alpha_sched = str(hp.get("alpha_schedule", "constante")).strip()

    return HiperparametrosConfig(
        alpha=float(alpha),
        gamma=float(gamma),
        epsilon_inicio=float(eps_ini),
        epsilon_min=float(eps_min),
        epsilon_decay=decay,
        mc_paso=mc_paso,
        alpha_schedule=alpha_sched,
    )


def validar_seccion_experimento(exp: Dict[str, Any]) -> ExperimentoConfig:
    for campo in ["semillas", "episodios", "snapshots", "evaluar_cada", "partidas_evaluacion"]:
        if campo not in exp:
            raise ErrorConfiguracion(f"Falta la clave requerida '{campo}' en la sección 'experimento'.")

    semillas = exp["semillas"]
    if not (isinstance(semillas, list) and len(semillas) > 0 and all(isinstance(s, int) for s in semillas)):
        raise ErrorConfiguracion("La clave 'experimento.semillas' debe ser una lista no vacía de enteros.")

    episodios = exp["episodios"]
    if not (isinstance(episodios, dict) and all(isinstance(v, int) and v >= 0 for v in episodios.values())):
        raise ErrorConfiguracion("La clave 'experimento.episodios' debe ser un diccionario de enteros no negativos.")

    snapshots = exp["snapshots"]
    if not (isinstance(snapshots, list) and len(snapshots) > 0):
        raise ErrorConfiguracion("La clave 'experimento.snapshots' debe ser una lista no vacía.")

    eval_cada = exp["evaluar_cada"]
    if not isinstance(eval_cada, int) or eval_cada < 1:
        raise ErrorConfiguracion(f"'experimento.evaluar_cada' debe ser un entero >= 1, se obtuvo {eval_cada}.")

    partidas_eval = exp["partidas_evaluacion"]
    if not isinstance(partidas_eval, int) or partidas_eval < 1:
        raise ErrorConfiguracion(f"'experimento.partidas_evaluacion' debe ser un entero >= 1, se obtuvo {partidas_eval}.")

    return ExperimentoConfig(
        semillas=list(semillas),
        episodios={k: int(v) for k, v in episodios.items()},
        snapshots=list(snapshots),
        evaluar_cada=eval_cada,
        partidas_evaluacion=partidas_eval,
    )


def validar_configuracion(datos: Dict[str, Any], perfil_nombre: str = "default") -> ReglasConfig:
    """
    Valida exhaustivamente un diccionario de configuración y construye
    el objeto canónico ReglasConfig con su hash SHA256.
    """
    secciones_principales = [
        "tablero",
        "giro",
        "gato",
        "orden_turno",
        "captura",
        "recompensas",
        "limite_pasos",
        "terminales",
        "habilidades",
        "niebla",
        "hiperparametros",
        "experimento",
        "rutas",
    ]
    for sec in secciones_principales:
        if sec not in datos:
            raise ErrorConfiguracion(f"Falta la sección obligatoria '{sec}' en la configuración.")

    tablero_cfg = validar_seccion_tablero(datos["tablero"])
    giro_cfg = validar_seccion_giro(datos["giro"])
    gato_cfg = validar_seccion_gato(datos["gato"])

    orden_turno = datos["orden_turno"]
    if not (isinstance(orden_turno, list) and len(orden_turno) == 2 and "raton" in orden_turno and "gato" in orden_turno):
        raise ErrorConfiguracion("La sección 'orden_turno' debe ser una lista con ['raton', 'gato'].")

    captura_cfg = validar_seccion_captura(datos["captura"])
    recompensas_cfg = validar_seccion_recompensas(datos["recompensas"])

    limite_pasos = datos["limite_pasos"]
    if not isinstance(limite_pasos, int) or limite_pasos < 1:
        raise ErrorConfiguracion(f"'limite_pasos' debe ser un entero >= 1, se obtuvo {limite_pasos}.")

    terminales = datos["terminales"]
    if not isinstance(terminales, dict) or "tiempo_agotado" not in terminales:
        raise ErrorConfiguracion("La sección 'terminales' debe contener la clave 'tiempo_agotado'.")
    if terminales["tiempo_agotado"] not in ["truncado", "terminal"]:
        raise ErrorConfiguracion(
            f"El valor de 'terminales.tiempo_agotado' debe ser 'truncado' o 'terminal', se obtuvo '{terminales['tiempo_agotado']}'."
        )

    habilidades_cfg = validar_seccion_habilidades(datos["habilidades"])

    niebla = datos["niebla"]
    if not isinstance(niebla, dict) or "activa" not in niebla or not isinstance(niebla["activa"], bool):
        raise ErrorConfiguracion("La sección 'niebla' debe ser un diccionario con 'activa' (bool).")

    hiperparametros_cfg = validar_seccion_hiperparametros(datos["hiperparametros"])
    experimento_cfg = validar_seccion_experimento(datos["experimento"])

    rutas = datos["rutas"]
    if not isinstance(rutas, dict) or "resultados" not in rutas:
        raise ErrorConfiguracion("La sección 'rutas' debe contener 'resultados'.")

    rutas_cfg = RutasConfig(resultados=str(rutas["resultados"]))

    # Cálculo del hash SHA256 canónico del contenido validado
    hash_sha256 = _calcular_hash_sha256_dict(datos)

    return ReglasConfig(
        tablero=tablero_cfg,
        giro=giro_cfg,
        gato=gato_cfg,
        orden_turno=[str(x) for x in orden_turno],
        captura=captura_cfg,
        recompensas=recompensas_cfg,
        limite_pasos=limite_pasos,
        terminales={k: str(v) for k, v in terminales.items()},
        habilidades=habilidades_cfg,
        niebla={"activa": bool(niebla["activa"])},
        hiperparametros=hiperparametros_cfg,
        experimento=experimento_cfg,
        rutas=rutas_cfg,
        perfil=perfil_nombre,
        hash_sha256=hash_sha256,
        raw_dict=datos,
    )


def cargar_config(ruta_archivo: Union[str, Path] = "reglas.yaml", perfil: Optional[str] = None) -> ReglasConfig:
    """
    Carga, valida y genera el hash SHA256 de las reglas del juego.
    Soporta seleccionar perfiles alternativos (ej: 'prototipo_5x5') definidos en el mismo archivo.
    """
    path = Path(ruta_archivo)
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo de configuración en: {ruta_archivo}")

    with open(path, "r", encoding="utf-8") as f:
        data_completa = yaml.safe_load(f)

    if not isinstance(data_completa, dict):
        raise ErrorConfiguracion(f"El archivo {ruta_archivo} no contiene un documento YAML válido en formato diccionario.")

    hash_archivo_disco = _calcular_hash_archivo(path)

    # Si se solicita un perfil específico
    if perfil is not None:
        perfiles = data_completa.get("perfiles", {})
        if perfil not in perfiles:
            raise ErrorConfiguracion(
                f"El perfil '{perfil}' no está definido en la sección 'perfiles' de {ruta_archivo}. "
                f"Perfiles disponibles: {list(perfiles.keys())}"
            )
        datos_a_validar = perfiles[perfil]
        perfil_seleccionado = perfil
    else:
        # Perfil por defecto (raíz de reglas.yaml excluyendo la clave 'perfiles')
        datos_a_validar = {k: v for k, v in data_completa.items() if k != "perfiles"}
        perfil_seleccionado = "default"

    config_obj = validar_configuracion(datos_a_validar, perfil_nombre=perfil_seleccionado)
    config_obj.hash_archivo = hash_archivo_disco
    return config_obj
