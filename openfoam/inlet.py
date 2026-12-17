# =============================================================================
# Pacotes importados
# =============================================================================

import ast
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
from scipy.optimize import brentq


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"
PROJECT_FOLDER: Path = Path(__file__).resolve().parents[1]
CASE_FILE: Path = PROJECT_FOLDER / "characteristics" / "cases" / f"{CASE_NAME}.toml"
BOUNDARY_FOLDER: Path = (
    PROJECT_FOLDER / "characteristics" / "results" / CASE_NAME / "boundary"
)
MESH_SCRIPT: Path = PROJECT_FOLDER / "geometry" / "2-mesh.py"
OUTPUT_FILE: Path = PROJECT_FOLDER / "openfoam" / "inlet.txt"


# =============================================================================
# Funções auxiliares
# =============================================================================

def read_mesh_parameter(file: Path, name: str) -> float:
    """Lê uma constante numérica sem executar o script gerador de malhas.

    O comprimento do duto e a posição axial do lábio são definidos no script
    de malha, não no TOML do método das características.
    """
    tree = ast.parse(file.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        elif isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        else:
            continue
        if any(isinstance(target, ast.Name) and target.id == name for target in targets):
            try:
                result = float(ast.literal_eval(value))
            except (ValueError, TypeError) as error:
                raise ValueError(f"{name} deve ser uma constante numérica em {file}.") from error
            if not np.isfinite(result):
                raise ValueError(f"{name} deve ser finito.")
            return result
    raise ValueError(f"Parâmetro {name} não encontrado em {file}.")


def project_to_section(
        point: np.ndarray,
        direction: np.ndarray,
        axial_position: float,
    ) -> np.ndarray:
    """Intersecta uma parede paralela ao duto com uma seção normal."""
    return point + (axial_position - np.dot(point, direction)) * direction


def revolution_area(inner: np.ndarray, outer: np.ndarray) -> float:
    """Área da superfície cônica anular, para uma revolução completa."""
    if not 0.0 <= inner[1] < outer[1]:
        raise ValueError("A seção deve possuir raios ordenados e não negativos.")
    return float(np.pi * (inner[1] + outer[1]) * np.linalg.norm(outer - inner))


def area_mach(mach: float, gamma: float) -> float:
    """Retorna A/A* para um gás perfeito caloricamente perfeito."""
    return (
        (2.0 / (gamma + 1.0) * (1.0 + 0.5 * (gamma - 1.0) * mach**2))
        ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))
        / mach
    )


def inlet_mach(
        inlet_area: float,
        lip_area: float,
        lip_mach: float,
        gamma: float,
    ) -> float:
    """Resolve a relação área–Mach no mesmo ramo supersônico do lábio."""
    target = inlet_area / lip_area * area_mach(lip_mach, gamma)
    if target < 1.0:
        raise ValueError("Área do inlet menor que A*: não existe solução isentrópica.")
    upper = max(2.0, lip_mach)
    while area_mach(upper, gamma) < target:
        upper *= 2.0
    return float(brentq(lambda mach: area_mach(mach, gamma) - target, 1.0, upper))


def static_state(
        mach: float,
        p0: float,
        T0: float,
        gamma: float,
        gas_constant: float,
    ) -> dict[str, float]:
    """Calcula propriedades estáticas a partir do Mach e da estagnação."""
    factor = 1.0 + 0.5 * (gamma - 1.0) * mach**2
    temperature = T0 / factor
    pressure = p0 * factor ** (-gamma / (gamma - 1.0))
    sound_speed = np.sqrt(gamma * gas_constant * temperature)
    return {
        "Mach": mach,
        "T [K]": temperature,
        "p [Pa]": pressure,
        "rho [kg/m3]": pressure / (gas_constant * temperature),
        "a [m/s]": float(sound_speed),
        "|U| [m/s]": float(mach * sound_speed),
    }


# =============================================================================
# Código principal
# =============================================================================

# 1. Leitura do caso e dos resultados geométricos das características.
with CASE_FILE.open("rb") as stream:
    case = tomllib.load(stream)
flow = case["flow"]
gamma = float(flow["gamma"])
gas_constant = float(flow["R"])
p0, T0 = float(flow["p0"]), float(flow["T0"])
mach_lip = float(case["geometry"]["mach_init"])
if not all(np.isfinite([gamma, gas_constant, p0, T0, mach_lip])):
    raise ValueError("Os parâmetros físicos devem ser finitos.")
if gamma <= 1.0 or min(gas_constant, p0, T0) <= 0.0 or mach_lip <= 1.0:
    raise ValueError("São necessários gamma > 1, R/p0/T0 > 0 e mach_init > 1.")

surface = pd.read_csv(BOUNDARY_FOLDER / "surface.csv")
boundary = pd.read_csv(BOUNDARY_FOLDER / "inlet.csv")
points = surface[["x", "r"]].to_numpy(dtype=float)
if len(points) < 2 or boundary.empty or not np.all(np.isfinite(points)):
    raise ValueError("Os resultados geométricos estão vazios ou inválidos.")
start, tip = points[0], points[-1]
lip_x = read_mesh_parameter(MESH_SCRIPT, "SPIKE_LIP_X")
duct_fraction = read_mesh_parameter(MESH_SCRIPT, "DUCT_LENGTH_MULTIPLE")
lip = np.array([lip_x, float(case["geometry"]["radius_lip"])])
if not np.isclose(float(boundary.iloc[0]["r"]), lip[1]):
    raise ValueError("Raio do lábio inconsistente: regere os resultados do caso.")

# Usa a mesma inclinação que 2-mesh.py, obtida do primeiro ponto de inlet.csv.
# Esse ângulo é geométrico; o Mach alvo é mach_init do TOML, antes da expansão.
theta = float(boundary.iloc[0]["theta"])
if not np.isfinite(theta) or np.cos(theta) <= 0.0:
    raise ValueError("Inclinação do duto inválida.")
direction = np.array([np.cos(theta), np.sin(theta)])
spike_length = float(tip[0] - lip_x)
duct_length = duct_fraction * spike_length
if spike_length <= 0.0 or duct_length <= 0.0:
    raise ValueError("Os comprimentos do spike e do duto devem ser positivos.")

# 2. Seções normais ao duto no inlet e no lábio.
inlet_position = 0.5 * (start @ direction + lip @ direction) - duct_length
lip_position = float(lip @ direction)
inner_inlet = project_to_section(start, direction, inlet_position)
outer_inlet = project_to_section(lip, direction, inlet_position)
inner_lip = project_to_section(start, direction, lip_position)
if inlet_position >= min(start @ direction, lip_position):
    raise ValueError("O inlet deve ficar a montante das duas extremidades do duto.")
if lip_position > start @ direction + 1.0e-12:
    raise ValueError("A seção do lábio intersecta o spike curvo, não o duto reto.")

# 3. Áreas de revolução e solução supersônica da relação área–Mach.
area_inlet = revolution_area(inner_inlet, outer_inlet)
area_lip = revolution_area(inner_lip, lip)
mach_inlet = inlet_mach(area_inlet, area_lip, mach_lip, gamma)
state_inlet = static_state(mach_inlet, p0, T0, gamma, gas_constant)
state_lip = static_state(mach_lip, p0, T0, gamma, gas_constant)
mass_flow = state_inlet["rho [kg/m3]"] * state_inlet["|U| [m/s]"] * area_inlet
mass_flow_lip = state_lip["rho [kg/m3]"] * state_lip["|U| [m/s]"] * area_lip
if not np.isclose(mass_flow, mass_flow_lip, rtol=1.0e-9):
    raise RuntimeError("A solução não conserva a vazão mássica.")

# 4. Relatório das condições para aplicação ao inlet do OpenFOAM.
lines = [
    f"Caso: {CASE_NAME}",
    f"Parâmetros físicos: {CASE_FILE}",
    f"Geometria: {BOUNDARY_FOLDER}",
    f"Parâmetros do duto: {MESH_SCRIPT}",
    "Modelo: quase unidimensional, isentrópico, gás perfeito, ramo supersônico.",
    "Áreas e vazão referentes à revolução completa (360 graus).",
    "Para um setor, multiplicar áreas e vazão por angulo_do_setor / 360.",
    "O Mach local no lábio deve ser verificado na solução CFD.",
    "",
    f"p0 [Pa]: {p0:.12g}",
    f"T0 [K]: {T0:.12g}",
    f"gamma: {gamma:.12g}",
    f"R [J/(kg K)]: {gas_constant:.12g}",
    f"theta [rad]: {theta:.12g}",
    f"Comprimento do spike [m]: {spike_length:.12g}",
    f"Comprimento do duto [m]: {duct_length:.12g}",
]
for name, point in [
    ("Inlet interno", inner_inlet), ("Inlet externo", outer_inlet),
    ("Seção do lábio interna", inner_lip), ("Lábio", lip),
]:
    lines.append(f"{name} (x, r) [m]: ({point[0]:.12g}, {point[1]:.12g})")
lines.extend([
    f"Área inlet [m2]: {area_inlet:.12g}",
    f"Área lábio [m2]: {area_lip:.12g}",
    f"Área inlet / área lábio: {area_inlet / area_lip:.12g}",
    f"Vazão mássica [kg/s]: {mass_flow:.12g}",
])
for name, state in [("INLET", state_inlet), ("LÁBIO (ALVO)", state_lip)]:
    lines.extend(["", name])
    lines.extend(f"{key}: {value:.12g}" for key, value in state.items())
speed = state_inlet["|U| [m/s]"]
lines.extend([
    "",
    "VELOCIDADE NO INLET",
    f"u axial [m/s]: {speed * direction[0]:.12g}",
    f"v radial [m/s]: {speed * direction[1]:.12g}",
    f"Velocidade normal externa no inlet [m/s]: {-speed:.12g}",
    "A velocidade normal negativa impõe entrada no domínio computacional.",
])
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE.unlink(missing_ok=True)
OUTPUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Mach inlet: {mach_inlet:.8f}; Mach alvo no lábio: {mach_lip:g}")
print(f"Condições salvas em {OUTPUT_FILE}")
