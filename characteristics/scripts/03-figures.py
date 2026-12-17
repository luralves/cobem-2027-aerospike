# =============================================================================
# Pacotes importados
# =============================================================================

from pathlib import Path
import re
import shutil
import tomllib

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.path import Path as BoundaryPath
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd
from scipy.interpolate import griddata


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"

ROOT_FOLDER: Path = Path(__file__).parents[1]
RESULTS_FOLDER: Path = ROOT_FOLDER / "results" / CASE_NAME
CHARACTERISTICS_FOLDER: Path = RESULTS_FOLDER / "characteristics"
BOUNDARY_FOLDER: Path = RESULTS_FOLDER / "boundary"
FIGURES_FOLDER: Path = RESULTS_FOLDER / "figures"

# Remove figuras antigas para evitar resultados obsoletos no caso atual.
if FIGURES_FOLDER.exists():
    shutil.rmtree(FIGURES_FOLDER)


# =============================================================================
# Funções auxiliares
# =============================================================================

def save_figure(
        figure: plt.Figure,
        folder: Path,
        name: str,
    ) -> None:
    """Salva uma figura em PNG e PDF."""
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / f"{name}.png", bbox_inches="tight")
    figure.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def read_characteristics(
        folder: Path,
    ) -> list[tuple[int, pd.DataFrame]]:
    """Lê os CSVs das características em ordem numérica."""
    pattern = re.compile(r"^C(\d+)\.csv$")
    files = []
    for file in folder.glob("C*.csv"):
        match = pattern.match(file.name)
        if match is not None:
            files.append((int(match.group(1)), file))
    if not files:
        raise FileNotFoundError(f"Nenhuma característica encontrada em {folder}.")
    return [
        (number, pd.read_csv(file))
        for number, file in sorted(files)
    ]


def load_forces(
        file: Path,
    ) -> dict[str, dict[str, float]]:
    """Lê o arquivo forces.txt no formato de seções usado pelo script 02."""
    result: dict[str, dict[str, float]] = {}
    section = "general"
    result[section] = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#"):
            continue
        if not line or line.startswith("case =") or line.startswith("inlet_characteristic"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            result[section] = {}
            continue
        if "=" not in line:
            continue
        key, value = [part.strip() for part in line.split("=", 1)]
        result[section][key] = float(value.split()[0])
    return result


def add_flow_properties(
        data: pd.DataFrame,
        p_total: float,
        T_total: float,
        gamma: float,
        gas_constant: float,
    ) -> pd.DataFrame:
    """Adiciona propriedades termodinâmicas aos pontos das características."""
    output = data.copy()
    mach = output["mach"].to_numpy(dtype=float)
    theta = output["theta"].to_numpy(dtype=float)
    factor = 1.0 + 0.5 * (gamma - 1.0) * mach**2
    output["temperature"] = T_total / factor
    output["pressure"] = p_total * factor ** (-gamma / (gamma - 1.0))
    output["density"] = output["pressure"] / (
        gas_constant * output["temperature"]
    )
    sound_speed = np.sqrt(gamma * gas_constant * output["temperature"])
    velocity = mach * sound_speed
    output["u"] = velocity * np.cos(theta)
    output["v"] = velocity * np.sin(theta)
    return output


def plot_surface_with_extended_inlet(
        surface: pd.DataFrame,
        inlet: pd.DataFrame,
        radius_lip: float,
    ) -> plt.Figure:
    """Plota a superfície e a extensão geométrica do inlet."""
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axis.plot(surface.x, surface.r, color="black", lw=2.0, label="Superfície")

    inlet_edges = np.array([
        [0.0, radius_lip],
        [surface.x.iloc[0], surface.r.iloc[0]],
    ])
    direction_angle = float(inlet.theta.iloc[0])
    direction = np.array([
        np.cos(direction_angle),
        np.sin(direction_angle),
    ])
    inlet_length = np.linalg.norm(inlet_edges[1] - inlet_edges[0])
    middle = inlet_edges.mean(axis=0)
    distances = inlet_length + (inlet_edges - middle) @ direction
    extended_edges = inlet_edges - distances[:, None] * direction
    
    for start, end in zip(inlet_edges, extended_edges):
        axis.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color="#94a3b8",
            lw=1.2,
        )
    axis.plot(
        extended_edges[:, 0],
        extended_edges[:, 1],
        color="#475569",
        lw=1.5,
        label="Extensão da saída",
    )
    arrow_start = extended_edges.mean(axis=0) + 0.2 * inlet_length * direction
    arrow_end = arrow_start + 0.5 * inlet_length * direction
    axis.annotate(
        "",
        xy=arrow_end,
        xytext=arrow_start,
        arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 1.5},
    )
    axis.scatter([0.0], [radius_lip], marker="s", color="#1d4ed8", label="Lábio")
    axis.set(
        xlabel="$x$ [m]",
        ylabel="$r$ [m]",
        title="Superfície do spike e saída estendida",
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    return figure


def plot_characteristics(
        characteristics: list[tuple[int, pd.DataFrame]],
        surface: pd.DataFrame,
    ) -> plt.Figure:
    """Plota C-, C+, C0 e a superfície interpolada."""
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    previous_by_number = {
        number: data for number, data in characteristics
    }
    for number, current in characteristics:
        if number == 0:
            axis.plot(
                current.x,
                current.r,
                color="#16a34a",
                lw=2.0,
                label="C0 terminal",
            )
            continue

        axis.plot(
            current.x,
            current.r,
            color="#2563eb",
            lw=0.8,
            alpha=0.85,
            label="C-" if number == 1 else None,
        )
        previous = previous_by_number[number - 1]
        previous_s = np.linspace(0.0, 1.0, len(previous))
        for index in range(1, len(current)):
            connection = current.connection.iloc[index]
            x_previous = np.interp(connection, previous_s, previous.x)
            r_previous = np.interp(connection, previous_s, previous.r)
            axis.plot(
                [current.x.iloc[index], x_previous],
                [current.r.iloc[index], r_previous],
                color="#ef4444",
                lw=0.35,
                alpha=0.45,
                label="C+" if number == 1 and index == 1 else None,
            )

    axis.plot(
        surface.x,
        surface.r,
        color="black",
        lw=2.0,
        label="Superfície interpolada",
    )
    axis.set(
        xlabel="$x$ [m]",
        ylabel="$r$ [m]",
        title="Características axissimétricas",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    return figure


def plot_control_volume(
        characteristics: list[tuple[int, pd.DataFrame]],
        surface: pd.DataFrame,
    ) -> plt.Figure:
    """Plota o volume de controle meridional."""
    terminal = characteristics[0][1][["x", "r"]].to_numpy()
    inlet = characteristics[-1][1][["x", "r"]].to_numpy()
    wall = surface[["x", "r"]].to_numpy()
    boundary = np.vstack([wall, terminal[::-1], inlet[::-1]])

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    axis.fill(
        boundary[:, 0],
        boundary[:, 1],
        color="#dbeafe",
        alpha=0.7,
        label="Volume de controle",
    )
    axis.plot(wall[:, 0], wall[:, 1], color="black", lw=2.0, label="Superfície")
    axis.plot(
        terminal[:, 0],
        terminal[:, 1],
        color="#16a34a",
        lw=2.0,
        label="C0 terminal",
    )
    axis.plot(
        inlet[:, 0],
        inlet[:, 1],
        color="#7c3aed",
        lw=1.8,
        label="Inlet",
    )

    for section in (terminal, inlet):
        middle = len(section) // 2
        tangent = section[min(middle + 1, len(section) - 1)] - section[
            max(middle - 1, 0)
        ]
        normal = np.array([-tangent[1], tangent[0]])
        normal /= np.linalg.norm(normal)
        axis.annotate(
            "",
            xy=section[middle] + 0.08 * normal,
            xytext=section[middle],
            arrowprops={"arrowstyle": "->", "color": "#7c3aed", "lw": 1.5},
        )

    axis.set(
        xlabel="$x$ [m]",
        ylabel="$r$ [m]",
        title="Superfície de controle",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    return figure


def plot_force_bars(
        forces: dict[str, dict[str, float]],
    ) -> plt.Figure:
    """Plota a decomposição das forças por região e tipo."""
    labels = [
        "Momento\ninlet",
        "Pressão\ninlet",
        "Total\ninlet",
        "Pressão\nsuperfície",
        "Soma\ninlet + superfície",
        "Terminal\nC0",
    ]
    values = [
        forces["inlet"]["momentum_x"],
        forces["inlet"]["pressure_x"],
        forces["inlet"]["total_x"],
        forces["surface"]["pressure_x"],
        forces["balance"]["total_x"],
        forces["terminal"]["total_x"],
    ]
    colors = ["#2563eb", "#60a5fa", "#94a3b8", "#b45309", "#475569", "#16a34a"]
    figure, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    bars = axis.bar(labels, values, color=colors)
    axis.bar_label(bars, fmt="%.3g", padding=3, fontsize=8)
    axis.set_ylabel("Força axial [N]")
    axis.set_title(
        "Contribuições ao empuxo — diferença relativa à terminal: "
        f"{forces['balance']['error_percent']:.4f}%"
    )
    axis.margins(y=0.15)
    axis.grid(axis="y", alpha=0.2)
    return figure


def plot_sampled_field(
        characteristics: list[tuple[int, pd.DataFrame]],
        surface: pd.DataFrame,
        column: str,
        label: str,
        folder: Path,
    ) -> None:
    """Interpola e plota uma grandeza em uma superfície 2D.

    A característica terminal C0 participa explicitamente da interpolação.
    Os valores fora do volume de controle são mascarados.
    """
    sampled_data = pd.concat(
        [data[["x", "r", column]] for _, data in characteristics]
        + [surface[["x", "r", column]]],
        ignore_index=True,
    )
    sampled_data = sampled_data.dropna().drop_duplicates(subset=["x", "r"])
    points = sampled_data[["x", "r"]].to_numpy(dtype=float)
    values = sampled_data[column].to_numpy(dtype=float)

    terminal = characteristics[0][1][["x", "r"]].to_numpy()
    inlet = characteristics[-1][1][["x", "r"]].to_numpy()
    wall = surface[["x", "r"]].to_numpy()
    boundary = np.vstack([wall, terminal[::-1], inlet[::-1]])

    x_grid = np.linspace(points[:, 0].min(), points[:, 0].max(), 320)
    r_grid = np.linspace(points[:, 1].min(), points[:, 1].max(), 180)
    grid_x, grid_r = np.meshgrid(x_grid, r_grid)
    grid_values = griddata(
        points,
        values,
        (grid_x, grid_r),
        method="linear",
    )
    inside = BoundaryPath(boundary).contains_points(
        np.column_stack([grid_x.ravel(), grid_r.ravel()])
    ).reshape(grid_x.shape)
    grid_values = np.ma.masked_where(~inside | ~np.isfinite(grid_values), grid_values)

    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    image = axis.contourf(
        grid_x,
        grid_r,
        grid_values,
        levels=30,
        cmap="viridis",
    )
    axis.plot(surface.x, surface.r, color="black", lw=1.8, label="Superfície")
    axis.plot(
        terminal[:, 0],
        terminal[:, 1],
        color="#16a34a",
        lw=1.8,
        label="C0 terminal",
    )
    axis.set(
        xlabel="$x$ [m]",
        ylabel="$r$ [m]",
        title=f"Campo interpolado de {label}",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.15)
    axis.legend(fontsize=8)
    figure.colorbar(image, ax=axis, label=label)
    save_figure(figure, folder, column)


def plot_surface_parameter(
        surface: pd.DataFrame,
        characteristic_endpoints: pd.DataFrame,
        column: str,
        label: str,
        folder: Path,
    ) -> None:
    """Plota a interpolação e os pontos reais da superfície."""
    figure, axis = plt.subplots(figsize=(8, 4), constrained_layout=True)
    axis.plot(
        surface.x,
        surface[column],
        color="#1d4ed8",
        lw=1.7,
        label="Superfície interpolada",
    )
    axis.scatter(
        characteristic_endpoints.x,
        characteristic_endpoints[column],
        s=28,
        facecolor="white",
        edgecolor="#b91c1c",
        linewidth=1.2,
        zorder=3,
        label="Últimos pontos das características",
    )
    axis.set(
        xlabel="$x$ [m]",
        ylabel=label,
        title=f"{label} na superfície do spike",
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    save_figure(figure, folder, column)


# =============================================================================
# Código principal
# =============================================================================

with (ROOT_FOLDER / "cases" / f"{CASE_NAME}.toml").open("rb") as file:
    case = tomllib.load(file)
flow = case["flow"]
p_total = float(flow["p0"])
T_total = float(flow["T0"])
gamma = float(flow["gamma"])
gas_constant = float(flow["R"])

characteristics = [
    (
        number,
        add_flow_properties(
            data,
            p_total,
            T_total,
            gamma,
            gas_constant,
        ),
    )
    for number, data in read_characteristics(CHARACTERISTICS_FOLDER)
]
surface = pd.read_csv(BOUNDARY_FOLDER / "surface.csv")
inlet = pd.read_csv(BOUNDARY_FOLDER / "inlet.csv")
forces = load_forces(RESULTS_FOLDER / "forces.txt")
characteristic_endpoints = pd.DataFrame([
    data.iloc[-1].to_dict()
    for _, data in characteristics
])

try:
    radius_lip = float(inlet.r.iloc[0])
except (AttributeError, IndexError):
    radius_lip = 0.0

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 180,
})

save_figure(
    plot_surface_with_extended_inlet(surface, inlet, radius_lip),
    FIGURES_FOLDER / "geometry",
    "geometry",
)
save_figure(
    plot_characteristics(characteristics, surface),
    FIGURES_FOLDER / "characteristics",
    "characteristics",
)
save_figure(
    plot_control_volume(characteristics, surface),
    FIGURES_FOLDER / "control_volume",
    "control_volume",
)
save_figure(
    plot_force_bars(forces),
    FIGURES_FOLDER / "forces",
    "forces",
)

field_parameters = [
    ("mach", "Mach"),
    ("temperature", "Temperatura [K]"),
    ("pressure", "Pressão [Pa]"),
    ("density", "Densidade [kg/m³]"),
]
for column, label in field_parameters:
    plot_sampled_field(
        characteristics,
        surface,
        column,
        label,
        FIGURES_FOLDER / "fields",
    )

surface_parameters = [
    ("mach", "Mach"),
    ("pressure", "Pressão [Pa]"),
    ("temperature", "Temperatura [K]"),
    ("density", "Densidade [kg/m³]"),
]
for column, label in surface_parameters:
    plot_surface_parameter(
        surface,
        characteristic_endpoints,
        column,
        label,
        FIGURES_FOLDER / "surface",
    )

print(f"Figuras salvas em {FIGURES_FOLDER}")
