# =============================================================================
# Pacotes importados
# =============================================================================

import matplotlib.pyplot as plt
import shutil
import tomllib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.interpolate import interp1d
from scipy.optimize import brentq, least_squares, minimize_scalar, root


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"
CASE_FILE: Path = Path(__file__).parents[1] / "cases" / f"{CASE_NAME}.toml"
RESULTS_FOLDER: Path = Path(__file__).parents[1] / "results" / CASE_NAME
CHARACTERISTICS_FOLDER: Path = RESULTS_FOLDER / "characteristics"

# Cada execução deve produzir um caso limpo, sem arquivos de uma execução
# anterior com outra discretização ou outro número de características.
if RESULTS_FOLDER.exists():
    shutil.rmtree(RESULTS_FOLDER)


# =============================================================================
# Funções auxiliares
# =============================================================================

def prandtl_meyer(M: float, gamma: float) -> float:
    """Retorna o ângulo de Prandtl–Meyer para um escoamento supersônico."""
    if M < 1.0:
        raise ValueError("O número de Mach deve ser maior que 1.")
    a = np.sqrt(M * M - 1.0)
    b = np.sqrt((gamma + 1.0) / (gamma - 1.0))
    return float(b * np.arctan(a / b) - np.arctan(a))


def inverse_prandtl_meyer(
        nu: float,
        gamma: float,
    ) -> float:
    """Calcula o número de Mach correspondente a um ângulo de Prandtl–Meyer."""
    nu_max = 0.5 * np.pi * (np.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)
    if not 0.0 <= nu < nu_max:
        raise ValueError(f"nu={nu} está fora do domínio de Prandtl–Meyer.")
    return brentq(lambda M: prandtl_meyer(M, gamma) - nu, 1.0, 100.0)


def mach_from_pressure_ratio(
        p_total: float,
        p_static: float,
        gamma: float,
    ) -> float:
    """Calcula Mach pela relação isentrópica de pressão."""
    ratio = (p_total / p_static) ** ((gamma - 1.0) / gamma)
    return float(np.sqrt(2.0 * (ratio - 1.0) / (gamma - 1.0)))


def static_pressure(
        M: float,
        p_total: float,
        gamma: float,
    ) -> float:
    """Calcula a pressão estática a partir da pressão de estagnação."""
    return p_total * (1.0 + 0.5 * (gamma - 1.0) * M * M) ** (
        -gamma / (gamma - 1.0)
    )


def static_temperature(
        M: float,
        T_total: float,
        gamma: float,
    ) -> float:
    """Calcula a temperatura estática a partir da temperatura de estagnação."""
    return T_total / (1.0 + 0.5 * (gamma - 1.0) * M * M)


def density_from_state(
        pressure: float,
        temperature: float,
        gas_constant: float,
    ) -> float:
    """Calcula a densidade usando a lei dos gases ideais."""
    return pressure / (gas_constant * temperature)


def axisymmetric_source(
        theta: float,
        nu: float,
        radius: float,
        gamma: float,
    ) -> float:
    """Retorna o termo-fonte das compatibilidades axissimétricas."""
    Mach = inverse_prandtl_meyer(nu, gamma)
    mu = np.arcsin(1.0 / Mach)
    return np.sin(mu) * np.sin(theta) / (radius + 1e-3)


class Characteristic:
    """Armazena os pontos e interpoladores de uma característica."""

    def __init__(
            self,
            x: np.ndarray,
            radius: np.ndarray,
            theta: np.ndarray,
            nu: np.ndarray,
            connection: np.ndarray,
            gamma: float,
        ) -> None:
        # Parâmetros de entradas
        self.x = np.asarray(x, dtype=float)
        self.radius = np.asarray(radius, dtype=float)
        self.theta = np.asarray(theta, dtype=float)
        self.nu = np.asarray(nu, dtype=float)
        self.connection = np.asarray(connection, dtype=float)

        # Parâmetros calculados
        self.Mach = np.array([inverse_prandtl_meyer(value, gamma) for value in self.nu])
        self.mu = np.arcsin(1.0 / self.Mach)

        ds = np.sqrt(np.diff(self.x) ** 2 + np.diff(self.radius) ** 2)
        arc_length = np.concatenate(([0.0], np.cumsum(ds)))
        self.s = arc_length / arc_length[-1]

        interpolation_kind = "cubic" if len(self.x) >= 4 else "linear"

        self.x_call = interp1d(self.s, self.x, kind=interpolation_kind)
        self.radius_call = interp1d(self.s, self.radius, kind=interpolation_kind)
        self.theta_call = interp1d(self.s, self.theta, kind=interpolation_kind)
        self.nu_call = interp1d(self.s, self.nu, kind=interpolation_kind)
        self.Mach_call = interp1d(self.s, self.Mach, kind=interpolation_kind)

        return


def planar_lip_point(
        previous: Characteristic,
        delta_theta: float,
        theta_init: float,
        nu_init: float,
        radius_lip: float,
        epsilon: float,
        gamma: float,
    ) -> tuple[float, float, float, float, float]:
    """Calcula o ponto adjacente ao lábio pela formulação bidimensional."""
    theta_lip = theta_init + delta_theta
    nu_lip = nu_init + delta_theta
    Mach_lip = inverse_prandtl_meyer(nu_lip, gamma)
    mu_lip = np.arcsin(1.0 / Mach_lip)

    x_lip = 0.0
    r_lip = radius_lip
    x_previous = float(previous.x_call(epsilon))
    r_previous = float(previous.radius_call(epsilon))
    theta_previous = float(previous.theta_call(epsilon))
    nu_previous = float(previous.nu_call(epsilon))
    Mach_previous = float(previous.Mach_call(epsilon))
    mu_previous = np.arcsin(1.0 / Mach_previous)

    slope_lip = np.tan(theta_lip - mu_lip)
    slope_previous = np.tan(theta_previous + mu_previous)
    intercept_lip = r_lip - slope_lip * x_lip
    intercept_previous = r_previous - slope_previous * x_previous
    x_point = (intercept_previous - intercept_lip) / (slope_lip - slope_previous)
    r_point = intercept_lip + slope_lip * x_point

    K_plus = theta_lip + nu_lip
    K_minus = theta_previous - nu_previous
    theta_point = 0.5 * (K_plus + K_minus)
    nu_point = 0.5 * (K_plus - K_minus)
    return x_point, r_point, theta_point, nu_point, epsilon


def intersect_axisymmetric(
        point_a: np.ndarray,
        point_b: np.ndarray,
        gamma: float,
    ) -> np.ndarray:
    """Resolve a interseção C-(A)/C+(B) com compatibilidade axissimétrica."""
    x_a, r_a, theta_a, nu_a = point_a
    x_b, r_b, theta_b, nu_b = point_b
    M_a = inverse_prandtl_meyer(nu_a, gamma)
    M_b = inverse_prandtl_meyer(nu_b, gamma)
    mu_a = np.arcsin(1.0 / M_a)
    mu_b = np.arcsin(1.0 / M_b)

    direction_minus_a = np.array([
        np.cos(theta_a - mu_a),
        np.sin(theta_a - mu_a),
    ])
    direction_plus_b = np.array([
        np.cos(theta_b + mu_b),
        np.sin(theta_b + mu_b),
    ])
    matrix = np.column_stack([direction_minus_a, -direction_plus_b])
    lengths = np.linalg.solve(
        matrix,
        np.array([x_b - x_a, r_b - r_a]),
    )
    xy_guess = np.array([x_a, r_a]) + lengths[0] * direction_minus_a
    K_plus = theta_a + nu_a
    K_minus = theta_b - nu_b
    guess = np.array([
        xy_guess[0],
        xy_guess[1],
        0.5 * (K_plus + K_minus),
        0.5 * (K_plus - K_minus),
    ])

    source_a = axisymmetric_source(theta_a, nu_a, r_a, gamma)
    source_b = axisymmetric_source(theta_b, nu_b, r_b, gamma)

    def residual(state: np.ndarray) -> np.ndarray:
        x, radius, theta, nu = state
        if radius <= 0.0 or nu <= 0.0:
            return np.full(4, 1.0e6)

        Mach = inverse_prandtl_meyer(nu, gamma)
        mu = np.arcsin(1.0 / Mach)
        direction_minus = np.array([
            np.cos(theta - mu),
            np.sin(theta - mu),
        ])
        direction_plus = np.array([
            np.cos(theta + mu),
            np.sin(theta + mu),
        ])
        average_minus = 0.5 * (direction_minus_a + direction_minus)
        average_plus = 0.5 * (direction_plus_b + direction_plus)
        displacement_a = np.array([x - x_a, radius - r_a])
        displacement_b = np.array([x - x_b, radius - r_b])
        ds_minus = np.dot(displacement_a, average_minus) / np.dot(
            average_minus,
            average_minus,
        )
        ds_plus = np.dot(displacement_b, average_plus) / np.dot(
            average_plus,
            average_plus,
        )
        source = axisymmetric_source(theta, nu, radius, gamma)
        return np.array([
            displacement_a[0] * average_minus[1]
            - displacement_a[1] * average_minus[0],
            displacement_b[0] * average_plus[1]
            - displacement_b[1] * average_plus[0],
            theta + nu - K_plus
            - 0.5 * (source_a + source) * ds_minus,
            theta - nu - K_minus
            + 0.5 * (source_b + source) * ds_plus,
        ])

    solution = root(residual, guess, method="hybr")
    if not solution.success or np.max(np.abs(residual(solution.x))) > 1.0e-8:
        bounded_guess = guess.copy()
        if bounded_guess[1] <= 0.0:
            bounded_guess[1] = max(0.5 * (r_a + r_b), 1.0e-8)
        if bounded_guess[3] <= 0.0:
            bounded_guess[3] = max(0.5 * (nu_a + nu_b), 1.0e-8)
        solution = least_squares(
            residual,
            bounded_guess,
            bounds=(
                [-np.inf, np.finfo(float).eps, -np.inf, np.finfo(float).eps],
                [np.inf, np.inf, np.inf, np.inf],
            ),
            xtol=1.0e-12,
            ftol=1.0e-12,
            gtol=1.0e-12,
            max_nfev=1000,
        )
    error = np.max(np.abs(residual(solution.x)))
    if not solution.success or error > 1.0e-7:
        raise RuntimeError(f"Falha na interseção axissimétrica: erro={error:.3e}")
    
    return solution.x


def build_characteristic(
        previous: Characteristic,
        delta_theta: float,
        theta_init: float,
        nu_init: float,
        radius_lip: float,
        s_max: float,
        number_of_points: int,
        epsilon: float,
        gamma: float,
    ) -> Characteristic:
    """Constrói uma característica completa a partir da anterior."""
    first = planar_lip_point(
        previous,
        delta_theta,
        theta_init,
        nu_init,
        radius_lip,
        epsilon,
        gamma,
    )
    x_values = [0.0, first[0]]
    radius_values = [radius_lip, first[1]]
    theta_values = [theta_init + delta_theta, first[2]]
    nu_values = [nu_init + delta_theta, first[3]]
    connections = [np.nan, first[4]]

    s_values = np.linspace(epsilon, s_max, number_of_points - 1)
    for s_value in s_values[1:]:
        point_a = np.array([
            x_values[-1],
            radius_values[-1],
            theta_values[-1],
            nu_values[-1],
        ])
        point_b = np.array([
            float(previous.x_call(s_value)),
            float(previous.radius_call(s_value)),
            float(previous.theta_call(s_value)),
            float(previous.nu_call(s_value)),
        ])
        point = intersect_axisymmetric(point_a, point_b, gamma)
        x_values.append(point[0])
        radius_values.append(point[1])
        theta_values.append(point[2])
        nu_values.append(point[3])
        connections.append(s_value)

    return Characteristic(
        np.asarray(x_values),
        np.asarray(radius_values),
        np.asarray(theta_values),
        np.asarray(nu_values),
        np.asarray(connections),
        gamma,
    )


def characteristic_mass_flow(
        characteristic: Characteristic,
        p_total: float,
        T_total: float,
        gas_constant: float,
        gamma: float,
    ) -> float:
    """Integra a vazão através de uma característica."""
    nu_mid = 0.5 * (characteristic.nu[:-1] + characteristic.nu[1:])
    Mach_mid = np.array([
        inverse_prandtl_meyer(value, gamma) for value in nu_mid
    ])
    pressure_mid = static_pressure(Mach_mid, p_total, gamma)
    temperature_mid = static_temperature(Mach_mid, T_total, gamma)
    density_mid = pressure_mid / (gas_constant * temperature_mid)
    sound_speed_mid = np.sqrt(gamma * gas_constant * temperature_mid)
    radius_mid = 0.5 * (
        characteristic.radius[:-1] + characteristic.radius[1:]
    )
    segment_length = np.sqrt(
        np.diff(characteristic.x) ** 2
        + np.diff(characteristic.radius) ** 2
    )
    return float(np.sum(
        2.0 * np.pi * density_mid * sound_speed_mid
        * radius_mid * segment_length
    ))


def save_characteristic(
        characteristic: Characteristic,
        number: int,
        folder: Path,
    ) -> None:
    """Salva uma característica em CSV."""
    data = pd.DataFrame({
        "x": characteristic.x,
        "r": characteristic.radius,
        "theta": characteristic.theta,
        "nu": characteristic.nu,
        "mach": characteristic.Mach,
        "mu": characteristic.mu,
        "connection": characteristic.connection,
    })
    data.to_csv(folder / f"C{number}.csv", index=False)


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
radius_lip = float(case["geometry"]["radius_lip"])
Mach_init = float(case["geometry"]["mach_init"])
number_of_characteristics = int(case["discretization"]["N_char"])
number_of_points = int(case["discretization"]["N_points"])
theta_min_fraction = float(case["discretization"]["theta_min_fraction"])
theta_max_fraction = float(case["discretization"]["theta_max_fraction"])
minimum_radius = 1.0e-8              # Margem numérica para r > 0 [m]

Mach_exit = mach_from_pressure_ratio(p_total, p_ambient, gamma)
nu_exit = prandtl_meyer(Mach_exit, gamma)
nu_init = prandtl_meyer(Mach_init, gamma)
delta_theta_max = nu_exit - nu_init
theta_init = -delta_theta_max
theta_min = theta_min_fraction * delta_theta_max
theta_max = theta_max_fraction * delta_theta_max
mu_exit = np.arcsin(1.0 / Mach_exit)
spike_length = radius_lip / np.tan(mu_exit)

terminal = Characteristic(
    np.array([0.0, spike_length]),
    np.array([radius_lip, 0.0]),
    np.array([0.0, 0.0]),
    np.array([nu_exit, nu_exit]),
    np.array([np.nan, np.nan]),
    gamma,
)
characteristics = [terminal]

pressure_exit = static_pressure(Mach_exit, p_total, gamma)
temperature_exit = static_temperature(Mach_exit, T_total, gamma)
density_exit = density_from_state(pressure_exit, temperature_exit, gas_constant)
sound_speed_exit = np.sqrt(gamma * gas_constant * temperature_exit)
terminal_length = np.sqrt(spike_length**2 + radius_lip**2)
mass_flow_terminal = 2.0 * np.pi * density_exit * sound_speed_exit * 0.5 * radius_lip * terminal_length

delta_thetas = np.linspace(theta_max, theta_min, number_of_characteristics)
mass_flows = [mass_flow_terminal]

for number, delta_theta in enumerate(delta_thetas, start=1):
    previous = characteristics[-1]

    def mass_flow_error(s_max: float) -> float:
        try:
            candidate = build_characteristic(
                previous,
                delta_theta,
                theta_init,
                nu_init,
                radius_lip,
                s_max,
                number_of_points,
                1.0e-2,
                gamma,
            )
            if not np.all(np.isfinite(candidate.radius)):
                return np.inf
            if np.any(candidate.radius <= minimum_radius):
                return np.inf

            flow = characteristic_mass_flow(
                candidate,
                p_total,
                T_total,
                gas_constant,
                gamma,
            )
            return (flow - mass_flow_terminal) ** 2
        except (RuntimeError, ValueError, FloatingPointError):
            return np.inf

    optimization = minimize_scalar(
        mass_flow_error,
        bounds=(0.05, 0.99),
        method="bounded",
        options={"xatol": 1.0e-5},
    )
    if not optimization.success or not np.isfinite(optimization.fun):
        raise RuntimeError(f"Não foi possível construir C{number}.")

    current = build_characteristic(
        previous,
        delta_theta,
        theta_init,
        nu_init,
        radius_lip,
        optimization.x,
        number_of_points,
        1.0e-2,
        gamma,
    )
    characteristics.append(current)
    mass_flows.append(characteristic_mass_flow(
        current,
        p_total,
        T_total,
        gas_constant,
        gamma,
    ))

    ######################################################################
    plt.figure()
    for char in characteristics:
        plt.plot(char.x, char.radius)
    # plt.plot([0.0, L_spike], [0.0, 0.0], "k--")
    plt.xlabel("x [m]")
    plt.ylabel("r [m]")
    plt.axis("equal")
    plt.grid()
    plt.tight_layout()
    plt.show()
    ######################################################################

RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
CHARACTERISTICS_FOLDER.mkdir(parents=True, exist_ok=True)
for number, characteristic in enumerate(characteristics):
    save_characteristic(characteristic, number, CHARACTERISTICS_FOLDER)

mass_flow_errors = 100.0 * (
    np.asarray(mass_flows) / mass_flow_terminal - 1.0
)
thrust = mass_flow_terminal * Mach_exit * sound_speed_exit
summary = (
    f"case = {CASE_NAME}\n"
    f"mass_flow = {mass_flow_terminal:.12e} kg/s\n"
    f"mass_flow_error_min = {mass_flow_errors.min():.12e} %\n"
    f"mass_flow_error_max = {mass_flow_errors.max():.12e} %\n"
    f"thrust = {thrust:.12e} N\n"
    f"theta_init = {theta_init:.12e} rad\n"
    f"theta_min_fraction = {theta_min_fraction:.12e}\n"
    f"theta_max_fraction = {theta_max_fraction:.12e}\n"
    f"spike_length = {spike_length:.12e} m\n"
    f"mach_exit = {Mach_exit:.12e}\n"
    f"number_of_characteristics = {number_of_characteristics}\n"
)
(RESULTS_FOLDER / "summary.txt").write_text(summary, encoding="utf-8")
print(summary)
