# =============================================================================
# Pacotes importados
# =============================================================================

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"
TRUNCATION_PERCENTAGES: list[float] = [25.0, 50.0, 75.0]
NUMBER_OF_CUT_POINTS: int = 20
NUMBER_OF_ARC_POINTS: int = 40

PROJECT_FOLDER: Path = Path(__file__).parents[1]
SOURCE_FILE: Path = (
    PROJECT_FOLDER
    / "characteristics"
    / "results"
    / CASE_NAME
    / "boundary"
    / "surface.csv"
)
SPIKES_FOLDER: Path = PROJECT_FOLDER / "geometry" / "spikes"
POINTS_FOLDER: Path = SPIKES_FOLDER / "points"
FIGURES_FOLDER: Path = SPIKES_FOLDER / "figures"


# =============================================================================
# Funções auxiliares
# =============================================================================

def read_spike_surface(
    file: Path,
) -> pd.DataFrame:
    """Lê a superfície interpolada e mantém somente as coordenadas espaciais."""
    if not file.exists():
        raise FileNotFoundError(f"Superfície não encontrada: {file}")

    surface = pd.read_csv(file)[["x", "r"]].copy()
    surface = surface.sort_values("x").drop_duplicates("x")
    surface = surface.reset_index(drop=True)
    if len(surface) < 3:
        raise ValueError("A superfície precisa de pelo menos três pontos.")
    if np.any(np.diff(surface["x"]) <= 0.0):
        raise ValueError("As coordenadas x da superfície devem ser crescentes.")

    # O ponto no eixo deve ser exatamente r=0 para o mesher.
    surface.loc[surface.index[-1], "r"] = 0.0
    return surface


def interpolate_cut_point(
    surface: pd.DataFrame,
    cut_x: float,
) -> tuple[float, float, float]:
    """Calcula raio e derivada da superfície no plano de corte."""
    x = surface["x"].to_numpy(dtype=float)
    radius = surface["r"].to_numpy(dtype=float)
    spline = CubicSpline(x, radius, bc_type=((2, 0.0), (1, 0.0)))
    return cut_x, float(spline(cut_x)), float(spline(cut_x, 1))


def add_cut_segment(
    cut_point: tuple[float, float, float],
    number_of_points: int,
) -> np.ndarray:
    """Cria uma terminação plana vertical no plano de corte."""
    cut_x, cut_radius, _ = cut_point
    radius = np.linspace(cut_radius, 0.0, number_of_points)
    return np.column_stack((np.full_like(radius, cut_x), radius))


def add_rounded_tip(
    cut_point: tuple[float, float, float],
    number_of_points: int,
) -> np.ndarray:
    """Cria um arco circular tangente ao spike e ao eixo de revolução.

    O centro do arco está sobre o eixo de simetria. A condição de tangência
    determina sua posição a partir da derivada local m=dr/dx:

        center_x = cut_x + cut_radius * m

    O arco termina no ponto do eixo localizado à direita do centro. Como o
    centro é deslocado horizontalmente pela inclinação da superfície, seu
    raio é a distância exata entre o centro e o ponto de corte.
    """
    cut_x, cut_radius, derivative = cut_point
    center_x = cut_x + cut_radius * derivative
    arc_radius = cut_radius * np.sqrt(1.0 + derivative**2)
    start_angle = np.arctan2(cut_radius, cut_x - center_x)
    end_angle = 0.0
    angles = np.linspace(start_angle, end_angle, number_of_points)
    arc = np.column_stack(
        (center_x + arc_radius * np.cos(angles),
         arc_radius * np.sin(angles))
    )
    arc[-1] = [center_x + arc_radius, 0.0]
    return arc


def create_truncated_spike(
    surface: pd.DataFrame,
    truncation_percentage: float,
    rounded: bool,
) -> np.ndarray:
    """Cria um spike truncado simples ou com terminação arredondada."""
    if not 0.0 < truncation_percentage < 100.0:
        raise ValueError("A porcentagem de corte deve estar entre 0 e 100.")

    x = surface["x"].to_numpy(dtype=float)
    x_start = x[0]
    x_tip = x[-1]
    removed_length = (truncation_percentage / 100.0) * (x_tip - x_start)
    cut_x = x_tip - removed_length
    cut_x, cut_radius, derivative = interpolate_cut_point(surface, cut_x)
    cut_point = (cut_x, cut_radius, derivative)

    keep = x < cut_x
    wall = surface.loc[keep, ["x", "r"]].to_numpy(dtype=float)
    wall = np.vstack((wall, [cut_x, cut_radius]))

    if rounded:
        termination = add_rounded_tip(cut_point, NUMBER_OF_ARC_POINTS)
    else:
        termination = add_cut_segment(cut_point, NUMBER_OF_CUT_POINTS)

    # O primeiro ponto da terminação coincide com o último ponto da parede.
    geometry = np.vstack((wall, termination[1:]))
    geometry[-1, 1] = 0.0
    return geometry


def save_geometry(
    geometry: np.ndarray,
    file: Path,
) -> None:
    """Salva uma geometria meridional em CSV."""
    data = pd.DataFrame(geometry, columns=["x", "r"])
    data.to_csv(file, index=False)


def save_geometry_figure(
    geometries: list[tuple[str, np.ndarray]],
    folder: Path,
) -> None:
    """Salva uma figura comparando todas as geometrias geradas."""
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for name, geometry in geometries:
        axis.plot(
            geometry[:, 0],
            geometry[:, 1],
            lw=1.7,
            label=name,
        )
    axis.set(
        xlabel="$x$ [m]",
        ylabel="$r$ [m]",
        title="Geometrias de spikes",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    folder.mkdir(parents=True, exist_ok=True)
    figure.savefig(folder / "spikes.png", dpi=180, bbox_inches="tight")
    figure.savefig(folder / "spikes.pdf", bbox_inches="tight")
    plt.close(figure)


# =============================================================================
# Código principal
# =============================================================================

surface = read_spike_surface(SOURCE_FILE)
SPIKES_FOLDER.mkdir(parents=True, exist_ok=True)
for old_file in SPIKES_FOLDER.glob("*.csv"):
    old_file.unlink()
for folder in (POINTS_FOLDER, FIGURES_FOLDER):
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)

full_geometry = surface[["x", "r"]].to_numpy(dtype=float).copy()
full_geometry[-1, 1] = 0.0
geometries = [("Spike completo", full_geometry)]
save_geometry(full_geometry, POINTS_FOLDER / "spike_full.csv")

for percentage in TRUNCATION_PERCENTAGES:
    percentage_label = f"{percentage:g}".replace(".", "p")
    sharp_geometry = create_truncated_spike(
        surface,
        percentage,
        rounded=False,
    )
    rounded_geometry = create_truncated_spike(
        surface,
        percentage,
        rounded=True,
    )
    geometries.extend([
        (f"Truncado {percentage:g}%", sharp_geometry),
        (f"Truncado {percentage:g}% arredondado", rounded_geometry),
    ])
    save_geometry(
        sharp_geometry,
        POINTS_FOLDER / f"spike_truncated_{percentage_label}pct.csv",
    )
    save_geometry(
        rounded_geometry,
        POINTS_FOLDER / f"spike_truncated_{percentage_label}pct_rounded.csv",
    )

save_geometry_figure(geometries, FIGURES_FOLDER)
print(f"Pontos salvos em {POINTS_FOLDER}")
print(f"Figuras salvas em {FIGURES_FOLDER}")
