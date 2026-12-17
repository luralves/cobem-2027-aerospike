# =============================================================================
# Pacotes importados
# =============================================================================

from pathlib import Path
import re
import shutil
import tomllib

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"
N: int = 100

ROOT_FOLDER: Path = Path(__file__).parents[1]
CASE_FILE: Path = ROOT_FOLDER / "cases" / f"{CASE_NAME}.toml"
RESULTS_FOLDER: Path = ROOT_FOLDER / "results" / CASE_NAME
CHARACTERISTICS_FOLDER: Path = RESULTS_FOLDER / "characteristics"
BOUNDARY_FOLDER: Path = RESULTS_FOLDER / "boundary"
SURFACE_FILE: Path = BOUNDARY_FOLDER / "surface.csv"
INLET_FILE: Path = BOUNDARY_FOLDER / "inlet.csv"
FORCES_FILE: Path = RESULTS_FOLDER / "forces.txt"

# Os arquivos de fronteira e forças devem corresponder à execução atual.
if BOUNDARY_FOLDER.exists():
    shutil.rmtree(BOUNDARY_FOLDER)
if FORCES_FILE.exists():
    FORCES_FILE.unlink()


# =============================================================================
# Funções auxiliares
# =============================================================================

def read_characteristic_files(
        folder: Path,
    ) -> list[tuple[int, pd.DataFrame]]:
    """Lê e ordena os arquivos C0.csv, C1.csv, ... da pasta do caso."""
    files = list(folder.glob("C*.csv"))
    numbered_files: list[tuple[int, Path]] = []
    pattern = re.compile(r"^C(\d+)$")
    for file in files:
        match = pattern.match(file.stem)
        if match is not None:
            numbered_files.append((int(match.group(1)), file))
    if not numbered_files:
        raise FileNotFoundError(f"Nenhum arquivo de característica em {folder}.")

    characteristics = []
    for number, file in sorted(numbered_files):
        characteristics.append((number, pd.read_csv(file)))
    return characteristics


def calculate_flow_properties(
        mach: np.ndarray,
        theta: np.ndarray,
        p_total: float,
        T_total: float,
        gamma: float,
        gas_constant: float,
    ) -> pd.DataFrame:
    """Calcula propriedades termodinâmicas e componentes da velocidade."""
    mach = np.asarray(mach, dtype=float)
    theta = np.asarray(theta, dtype=float)
    factor = 1.0 + 0.5 * (gamma - 1.0) * mach**2
    temperature = T_total / factor
    pressure = p_total * factor ** (-gamma / (gamma - 1.0))
    density = pressure / (gas_constant * temperature)
    sound_speed = np.sqrt(gamma * gas_constant * temperature)
    velocity = mach * sound_speed
    return pd.DataFrame({
        "mach": mach,
        "pressure": pressure,
        "temperature": temperature,
        "density": density,
        "theta": theta,
        "u": velocity * np.cos(theta),
        "v": velocity * np.sin(theta),
    })


def interpolate_surface(
        endpoint_data: pd.DataFrame,
        number_of_points: int,
    ) -> pd.DataFrame:
    """Interpola a superfície em x igualmente espaçado.

    Os dados são organizados de montante para a ponta. A condição de contorno
    aplicada na ponta é dr/dx = 0; no inlet é usada uma condição natural para
    a segunda derivada de r(x).
    """
    ordered = endpoint_data.sort_values("x").reset_index(drop=True)
    x_control = ordered["x"].to_numpy(dtype=float)
    r_control = ordered["r"].to_numpy(dtype=float)
    if np.any(np.diff(x_control) <= 0.0):
        raise ValueError("Os pontos finais não possuem x estritamente crescente.")

    radius_spline = CubicSpline(
        x_control,
        r_control,
        bc_type=((2, 0.0), (1, 0.0)),
    )
    x_surface = np.linspace(x_control[0], x_control[-1], number_of_points)
    radius_surface = radius_spline(x_surface)

    interpolated = pd.DataFrame({
        "x": x_surface,
        "r": radius_surface,
    })
    for column in ("mach", "theta"):
        interpolator = PchipInterpolator(
            x_control,
            ordered[column].to_numpy(dtype=float),
        )
        interpolated[column] = interpolator(x_surface)
    return interpolated


def integrate_inlet_force(
        inlet: pd.DataFrame,
        ambient_pressure: float,
    ) -> dict[str, float]:
    """Integra fluxo de momento e pressão no inlet axissimétrico.

    A curva vai do lábio à parede. Sua normal esquerda aponta para jusante.
    Retorna a contribuição positiva ao empuxo: integral de
    [rho*u*(V.n) + (p-pa)*n_x] dA, com dA = 2*pi*r*dl.
    A mesma expressão se aplica à seção terminal orientada do lábio ao eixo.
    O sinal representa empuxo positivo, não a força vetorial sobre o motor
    no eixo x do escoamento. As resultantes transversais anulam-se em 2*pi.
    """
    x = inlet["x"].to_numpy(dtype=float)
    radius = inlet["r"].to_numpy(dtype=float)
    u = inlet["u"].to_numpy(dtype=float)
    v = inlet["v"].to_numpy(dtype=float)
    density = inlet["density"].to_numpy(dtype=float)
    pressure = inlet["pressure"].to_numpy(dtype=float)

    dx = np.diff(x)
    dr = np.diff(radius)
    segment_length = np.sqrt(dx**2 + dr**2)
    radius_mid = 0.5 * (radius[:-1] + radius[1:])
    u_mid = 0.5 * (u[:-1] + u[1:])
    v_mid = 0.5 * (v[:-1] + v[1:])
    density_mid = 0.5 * (density[:-1] + density[1:])
    pressure_mid = 0.5 * (pressure[:-1] + pressure[1:])
    normal_x = -dr / segment_length
    normal_r = dx / segment_length
    velocity_normal = u_mid * normal_x + v_mid * normal_r
    area = 2.0 * np.pi * radius_mid * segment_length

    momentum_x = density_mid * u_mid * velocity_normal * area
    pressure_x = (pressure_mid - ambient_pressure) * normal_x * area
    return {
        "momentum_x": float(np.sum(momentum_x)),
        "momentum_r": 0.0,
        "pressure_x": float(np.sum(pressure_x)),
        "pressure_r": 0.0,
        "total_x": float(np.sum(momentum_x + pressure_x)),
        "total_r": 0.0,
    }


def integrate_surface_pressure(
        surface: pd.DataFrame,
        ambient_pressure: float,
    ) -> dict[str, float]:
    """Integra a força de pressão sobre a superfície do spike.

    A integral axial é F_x = - integral((p-pa) 2 pi r dr), com a superfície
    orientada do inlet para a ponta do spike.
    """
    x = surface["x"].to_numpy(dtype=float)
    radius = surface["r"].to_numpy(dtype=float)
    pressure = surface["pressure"].to_numpy(dtype=float)
    pressure_relative = pressure - ambient_pressure
    force_x = -np.trapezoid(
        2.0 * np.pi * radius * pressure_relative,
        radius,
    )
    return {
        "pressure_x": float(force_x),
        "pressure_r": 0.0,
        "total_x": float(force_x),
        "total_r": 0.0,
    }


def save_boundary_data(
        coordinates: pd.DataFrame,
        properties: pd.DataFrame,
        file: Path,
    ) -> None:
    """Salva coordenadas e propriedades de uma fronteira em CSV."""
    output = pd.concat(
        [coordinates.reset_index(drop=True), properties.reset_index(drop=True)],
        axis=1,
    )
    output.to_csv(file, index=False)


# =============================================================================
# Código principal
# =============================================================================

with CASE_FILE.open("rb") as file:
    case = tomllib.load(file)

gamma = float(case["flow"]["gamma"])
gas_constant = float(case["flow"]["R"])
p_total = float(case["flow"]["p0"])
T_total = float(case["flow"]["T0"])
p_ambient = float(case["flow"]["pa"])

characteristic_files = read_characteristic_files(CHARACTERISTICS_FOLDER)
BOUNDARY_FOLDER.mkdir(parents=True, exist_ok=True)
endpoint_rows = []
for number, characteristic in characteristic_files:
    endpoint = characteristic.iloc[-1]
    endpoint_rows.append({
        "characteristic": number,
        "x": float(endpoint["x"]),
        "r": float(endpoint["r"]),
        "mach": float(endpoint["mach"]),
        "theta": float(endpoint["theta"]),
    })
endpoint_data = pd.DataFrame(endpoint_rows)

surface_coordinates = interpolate_surface(endpoint_data, N)
surface_properties = calculate_flow_properties(
    surface_coordinates["mach"].to_numpy(),
    surface_coordinates["theta"].to_numpy(),
    p_total,
    T_total,
    gamma,
    gas_constant,
)
save_boundary_data(
    surface_coordinates[["x", "r"]],
    surface_properties,
    SURFACE_FILE,
)

last_number, last_characteristic = characteristic_files[-1]
inlet_coordinates = last_characteristic[["x", "r"]].copy()
inlet_properties = calculate_flow_properties(
    last_characteristic["mach"].to_numpy(),
    last_characteristic["theta"].to_numpy(),
    p_total,
    T_total,
    gamma,
    gas_constant,
)
save_boundary_data(inlet_coordinates, inlet_properties, INLET_FILE)

surface_force = integrate_surface_pressure(
    surface_properties.assign(
        x=surface_coordinates["x"],
        r=surface_coordinates["r"],
    ),
    p_ambient,
)
inlet_force = integrate_inlet_force(
    inlet_coordinates.join(inlet_properties),
    p_ambient,
)

terminal_number, terminal = characteristic_files[0]
if terminal_number != 0:
    raise ValueError("C0 é necessária para verificar o balanço de empuxo.")
terminal_properties = calculate_flow_properties(
    terminal["mach"].to_numpy(),
    terminal["theta"].to_numpy(),
    p_total,
    T_total,
    gamma,
    gas_constant,
)
terminal_force = integrate_inlet_force(
    terminal[["x", "r"]].join(terminal_properties), p_ambient,
)
total_thrust = inlet_force["total_x"] + surface_force["total_x"]
balance_error = total_thrust - terminal_force["total_x"]
balance_error_percent = 100.0 * balance_error / terminal_force["total_x"]

forces = (
    f"case = {CASE_NAME}\n"
    f"inlet_characteristic = C{last_number}\n"
    "# Convenção: contribuições ao empuxo positivo; pressão relativa a pa.\n"
    "# Componentes transversais resultantes nulas por simetria de revolução.\n"
    f"\n[inlet]\n"
    f"momentum_x = {inlet_force['momentum_x']:.12e} N\n"
    f"momentum_r = {inlet_force['momentum_r']:.12e} N\n"
    f"pressure_x = {inlet_force['pressure_x']:.12e} N\n"
    f"pressure_r = {inlet_force['pressure_r']:.12e} N\n"
    f"total_x = {inlet_force['total_x']:.12e} N\n"
    f"total_r = {inlet_force['total_r']:.12e} N\n"
    f"\n[surface]\n"
    f"pressure_x = {surface_force['pressure_x']:.12e} N\n"
    f"pressure_r = {surface_force['pressure_r']:.12e} N\n"
    f"total_x = {surface_force['total_x']:.12e} N\n"
    f"total_r = {surface_force['total_r']:.12e} N\n"
    f"\n[terminal]\n"
    f"momentum_x = {terminal_force['momentum_x']:.12e} N\n"
    f"pressure_x = {terminal_force['pressure_x']:.12e} N\n"
    f"total_x = {terminal_force['total_x']:.12e} N\n"
    f"\n[balance]\n"
    f"total_x = {total_thrust:.12e} N\n"
    f"error_x = {balance_error:.12e} N\n"
    f"error_percent = {balance_error_percent:.12e} %\n"
)
FORCES_FILE.write_text(forces, encoding="utf-8")
print(forces)
