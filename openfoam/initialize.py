# =============================================================================
# Pacotes importados
# =============================================================================

import re
import shutil
from pathlib import Path
import tomllib

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from matplotlib.path import Path as PolygonPath
import matplotlib.pyplot as plt


# =============================================================================
# Definição dos parâmetros
# =============================================================================

CASE_NAME: str = "reference"
PROJECT_FOLDER: Path = Path(__file__).resolve().parents[1]

CHARACTERISTICS_FOLDER: Path = (
    PROJECT_FOLDER / "characteristics" / "results" / CASE_NAME / "characteristics"
)
BOUNDARY_FOLDER: Path = (
    PROJECT_FOLDER / "characteristics" / "results" / CASE_NAME / "boundary"
)
CASE_FILE: Path = PROJECT_FOLDER / "characteristics" / "cases" / f"{CASE_NAME}.toml"
INLET_REPORT: Path = PROJECT_FOLDER / "openfoam" / "inlet.txt"

OPENFOAM_CASE: Path = (
    PROJECT_FOLDER / "openfoam" / "validation" / "characteristics"
)
POLY_MESH_FOLDER: Path = OPENFOAM_CASE / "constant" / "polyMesh"
REFERENCE_TIME_FOLDER: Path = OPENFOAM_CASE / "0"
OUTPUT_TIME_FOLDER: Path = OPENFOAM_CASE / "0-moc"
FIGURES_FOLDER: Path = OPENFOAM_CASE / "initialization"

# Número máximo de pontos usados pelo RBF em cada interpolação local.
RBF_NEIGHBORS: int = 40
RBF_SMOOTHING: float = 1.0e-8

# =============================================================================
# Funções auxiliares
# =============================================================================

def read_openfoam_body(file: Path) -> str:
    """Lê um arquivo OpenFOAM e remove comentários C/C++."""
    text = file.read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//.*", "", text)


def read_points(file: Path) -> np.ndarray:
    """Lê pontos de um arquivo OpenFOAM vectorField."""
    body = read_openfoam_body(file)
    vectors = re.findall(
        r"\(\s*([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s*\)",
        body,
    )
    if not vectors:
        raise ValueError(f"Nenhum ponto encontrado em {file}.")
    return np.asarray(vectors, dtype=float)


def read_faces(file: Path) -> list[np.ndarray]:
    """Lê a lista de faces do arquivo OpenFOAM faceList."""
    body = read_openfoam_body(file)
    start = body.find("\n(")
    if start < 0:
        raise ValueError(f"Lista de faces não encontrada em {file}.")
    lines = body[start:].splitlines()[1:]
    faces: list[np.ndarray] = []
    for line in lines:
        match = re.match(r"\s*\d+\s*\(([^)]*)\)", line)
        if match:
            values = [int(value) for value in match.group(1).split()]
            faces.append(np.asarray(values, dtype=int))
    if not faces:
        raise ValueError(f"Nenhuma face encontrada em {file}.")
    return faces


def read_labels(file: Path) -> np.ndarray:
    """Lê uma lista OpenFOAM de inteiros, como owner ou neighbour."""
    body = read_openfoam_body(file)
    start = body.find("\n(")
    if start < 0:
        raise ValueError(f"Lista de índices não encontrada em {file}.")
    values = re.findall(r"[-+]?\d+", body[start:])
    return np.asarray([int(value) for value in values], dtype=int)


def read_boundary_patches(file: Path) -> dict[str, tuple[int, int]]:
    """Lê o intervalo de faces associado a cada patch da malha."""
    body = read_openfoam_body(file)
    patches: dict[str, tuple[int, int]] = {}
    pattern = re.compile(
        r"(?P<name>[A-Za-z0-9_]+)\s*\{.*?"
        r"nFaces\s+(?P<nfaces>\d+)\s*;.*?"
        r"startFace\s+(?P<start>\d+)\s*;.*?\}",
        flags=re.DOTALL,
    )
    for match in pattern.finditer(body):
        patches[match["name"]] = (
            int(match["start"]),
            int(match["nfaces"]),
        )
    return patches


def patch_meridional_points(
        mesh_folder: Path,
        patch_name: str,
    ) -> np.ndarray:
    """Retorna pontos únicos (x, r) de um patch axissimétrico."""
    points = read_points(mesh_folder / "points")
    faces = read_faces(mesh_folder / "faces")
    patches = read_boundary_patches(mesh_folder / "boundary")
    if patch_name not in patches:
        raise ValueError(f"Patch {patch_name} não encontrado na malha.")
    start, number_of_faces = patches[patch_name]
    vertex_ids = np.unique(np.concatenate(
        faces[start:start + number_of_faces]
    ))
    coordinates = points[vertex_ids]
    return np.unique(
        np.column_stack([
            coordinates[:, 0],
            np.hypot(coordinates[:, 1], coordinates[:, 2]),
        ]),
        axis=0,
    )


def read_inlet_report(file: Path) -> dict[str, float]:
    """Lê o estado uniforme calculado por openfoam/inlet.py."""
    text = file.read_text(encoding="utf-8")
    patterns = {
        "mach": r"INLET\s*\nMach:\s*([-+0-9.eE]+)",
        "temperature": r"INLET.*?T \[K\]:\s*([-+0-9.eE]+)",
        "pressure": r"INLET.*?p \[Pa\]:\s*([-+0-9.eE]+)",
        "density": r"INLET.*?rho \[kg/m3\]:\s*([-+0-9.eE]+)",
        "theta": r"theta \[rad\]:\s*([-+0-9.eE]+)",
        "u": r"u axial \[m/s\]:\s*([-+0-9.eE]+)",
        "v": r"v radial \[m/s\]:\s*([-+0-9.eE]+)",
    }
    state: dict[str, float] = {}
    for name, pattern in patterns.items():
        match = re.search(pattern, text, flags=re.DOTALL)
        if match is None:
            raise ValueError(f"Parâmetro {name} não encontrado em {file}.")
        state[name] = float(match.group(1))
    state["speed"] = float(np.hypot(state["u"], state["v"]))
    return state


def uniform_boundary_frame(
        points: np.ndarray,
        state: dict[str, float],
    ) -> pd.DataFrame:
    """Cria dados de escoamento uniformes sobre uma fronteira."""
    frame = pd.DataFrame({"x": points[:, 0], "r": points[:, 1]})
    for column in [
        "mach", "theta", "pressure", "temperature", "density", "u", "v",
        "speed",
    ]:
        frame[column] = state[column]
    return frame


def remove_repeated_points(points: np.ndarray) -> np.ndarray:
    """Remove pontos consecutivos repetidos de uma curva fechada."""
    if len(points) < 2:
        return points
    keep = np.r_[True, np.any(np.diff(points, axis=0) != 0.0, axis=1)]
    return points[keep]


def cell_centers_from_mesh(mesh_folder: Path) -> np.ndarray:
    """Calcula centros aproximados das células a partir da conectividade."""
    points = read_points(mesh_folder / "points")
    faces = read_faces(mesh_folder / "faces")
    owners = read_labels(mesh_folder / "owner")
    neighbours = read_labels(mesh_folder / "neighbour")
    number_of_cells = int(max(owners) + 1)
    if len(neighbours):
        number_of_cells = max(number_of_cells, int(max(neighbours) + 1))

    cell_vertices: list[list[int]] = [[] for _ in range(number_of_cells)]
    for face_number, face in enumerate(faces):
        owner = int(owners[face_number])
        cell_vertices[owner].extend(face.tolist())
        if face_number < len(neighbours):
            cell_vertices[int(neighbours[face_number])].extend(face.tolist())

    centers = np.empty((number_of_cells, 3), dtype=float)
    for cell_number, vertices in enumerate(cell_vertices):
        unique_vertices = np.unique(vertices)
        if unique_vertices.size == 0:
            raise ValueError(f"A célula {cell_number} não possui vértices.")
        centers[cell_number] = points[unique_vertices].mean(axis=0)
    return centers


def static_properties_from_mach(
        mach: np.ndarray,
        p0: float,
        T0: float,
        gamma: float,
        gas_constant: float,
    ) -> pd.DataFrame:
    """Calcula pressão, temperatura, densidade e velocidade a partir de Mach."""
    factor = 1.0 + 0.5 * (gamma - 1.0) * mach**2
    temperature = T0 / factor
    pressure = p0 * factor ** (-gamma / (gamma - 1.0))
    density = pressure / (gas_constant * temperature)
    speed = mach * np.sqrt(gamma * gas_constant * temperature)
    return pd.DataFrame({
        "pressure": pressure,
        "temperature": temperature,
        "density": density,
        "speed": speed,
    })


def read_known_points(
        characteristics_folder: Path,
        boundary_folder: Path,
        p0: float,
        T0: float,
        gamma: float,
        gas_constant: float,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lê pontos conhecidos e retorna também os pontos da característica C0."""
    frames: list[pd.DataFrame] = []
    characteristic_files = sorted(
        characteristics_folder.glob("C*.csv"),
        key=lambda file: int(file.stem[1:]),
    )
    if not characteristic_files:
        raise FileNotFoundError("Nenhum arquivo de característica foi encontrado.")

    terminal = pd.read_csv(characteristic_files[0])
    for file in characteristic_files:
        data = pd.read_csv(file)
        properties = static_properties_from_mach(
            data["mach"].to_numpy(float), p0, T0, gamma, gas_constant
        )
        frame = pd.DataFrame({
            "x": data["x"],
            "r": data["r"],
            "mach": data["mach"],
            "theta": data["theta"],
            **{column: properties[column] for column in properties},
        })
        frame["u"] = frame["speed"] * np.cos(frame["theta"])
        frame["v"] = frame["speed"] * np.sin(frame["theta"])
        frames.append(frame)

    for file in (boundary_folder / "inlet.csv", boundary_folder / "surface.csv"):
        data = pd.read_csv(file)
        frames.append(data.rename(columns={
            "pressure": "pressure",
            "temperature": "temperature",
        })[[
            "x", "r", "mach", "theta", "pressure", "temperature", "density",
            "u", "v",
        ]].assign(
            speed=lambda frame: np.hypot(frame["u"], frame["v"]),
        ))

    known = pd.concat(frames, ignore_index=True)
    known = known.replace([np.inf, -np.inf], np.nan).dropna()
    known = known.drop_duplicates(subset=["x", "r"])
    if len(known) < 4:
        raise ValueError("São necessários pelo menos quatro pontos conhecidos.")
    return known, terminal


def build_interpolators(
        known: pd.DataFrame,
        columns: list[str],
        neighbors: int,
        smoothing: float,
    ) -> dict[str, RBFInterpolator]:
    """Cria um interpolador RBF local para cada variável do escoamento."""
    points = known[["x", "r"]].to_numpy(float)
    scale = np.ptp(points, axis=0)
    scale[scale == 0.0] = 1.0
    scaled_points = points / scale
    actual_neighbors = min(neighbors, len(known))
    return {
        column: RBFInterpolator(
            scaled_points,
            known[column].to_numpy(float),
            neighbors=actual_neighbors,
            smoothing=smoothing,
        )
        for column in columns
    }, scale


def boundary_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Converte um CSV de fronteira no formato usado pelo interpolador."""
    frame = data[[
        "x", "r", "mach", "theta", "pressure", "temperature", "density",
        "u", "v",
    ]].copy()
    frame["speed"] = np.hypot(frame["u"], frame["v"])
    return frame


def make_nozzle_samples(
        inlet: pd.DataFrame,
        radius_lip: float,
        number_of_points: int,
    ) -> pd.DataFrame:
    """Cria pontos auxiliares na parede superior do bocal.

    Os CSVs disponíveis descrevem a curva C10, que é a fronteira inferior do
    bocal. A parede superior é adicionada com o estado do lábio para evitar
    que o RBF extrapole uma curva unidimensional para a região do bocal.
    """
    x_min = float(inlet["x"].min())
    x_lip = float(inlet.iloc[0]["x"])
    lip_state = inlet.iloc[0]
    x_top = np.linspace(x_min, x_lip, number_of_points)
    top = pd.DataFrame({
        "x": x_top,
        "r": radius_lip,
    })
    for column in [
        "mach", "theta", "pressure", "temperature", "density", "u", "v",
    ]:
        top[column] = float(lip_state[column])
    top["speed"] = np.hypot(top["u"], top["v"])
    return pd.concat([inlet, top], ignore_index=True).drop_duplicates(
        subset=["x", "r"]
    )


def plot_initialization_fields(
        grid_x: np.ndarray,
        grid_r: np.ndarray,
        region_id: np.ndarray,
        mach: np.ndarray,
        speed: np.ndarray,
        surface: np.ndarray,
        inlet: np.ndarray,
        terminal: np.ndarray,
        horizontal_radius: float,
        folder: Path,
    ) -> None:
    """Salva mapas da classificação e dos campos interpolados."""
    folder.mkdir(parents=True, exist_ok=True)
    region_figure, region_axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
    region_image = region_axis.pcolormesh(
        grid_x, grid_r, region_id, shading="auto", cmap="Set1", vmin=1, vmax=4
    )
    region_axis.plot(surface[:, 0], surface[:, 1], "k", lw=1.5)
    region_axis.plot(inlet[:, 0], inlet[:, 1], "k", lw=1.2)
    region_axis.plot(terminal[:, 0], terminal[:, 1], "g", lw=1.5)
    region_axis.axhline(horizontal_radius, color="gray", ls="--", lw=0.8)
    region_axis.set(xlabel="x [m]", ylabel="r [m]", title="Regiões usadas na inicialização")
    region_axis.set_aspect("equal", adjustable="box")
    region_figure.colorbar(
        region_image,
        ax=region_axis,
        ticks=[1.375, 2.125, 2.875, 3.625],
        label="Região",
    ).ax.set_yticklabels([
        "1: bocal", "2: MOC", "3: terminal", "4: ambiente"
    ])
    region_figure.savefig(folder / "regions.png", dpi=180)
    plt.close(region_figure)

    for name, field, label in [
        ("mach", mach, "Mach"),
        ("speed", speed, "|U| [m/s]"),
    ]:
        figure, axis = plt.subplots(figsize=(11, 5), constrained_layout=True)
        image = axis.pcolormesh(
            grid_x, grid_r, field, shading="auto", cmap="viridis"
        )
        axis.plot(surface[:, 0], surface[:, 1], "k", lw=1.5)
        axis.plot(inlet[:, 0], inlet[:, 1], "k", lw=1.2)
        axis.plot(terminal[:, 0], terminal[:, 1], "g", lw=1.5)
        axis.axhline(horizontal_radius, color="gray", ls="--", lw=0.8)
        axis.set(xlabel="x [m]", ylabel="r [m]", title=f"Campo inicial de {label}")
        axis.set_aspect("equal", adjustable="box")
        figure.colorbar(image, ax=axis, label=label)
        figure.savefig(folder / f"{name}.png", dpi=180)
        plt.close(figure)


def plot_duct_zoom(
        grid_x: np.ndarray,
        grid_r: np.ndarray,
        speed: np.ndarray,
        surface: np.ndarray,
        inlet: np.ndarray,
        terminal: np.ndarray,
        radius_lip: float,
        folder: Path,
    ) -> None:
    """Salva uma figura com resolução dedicada à região do bocal."""
    figure, axis = plt.subplots(figsize=(9, 6), constrained_layout=True)
    image = axis.pcolormesh(
        grid_x,
        grid_r,
        speed,
        shading="auto",
        cmap="viridis",
    )
    axis.plot(
        surface[:, 0],
        surface[:, 1],
        color="black",
        lw=1.8,
        label="superfície",
    )
    axis.plot(
        inlet[:, 0],
        inlet[:, 1],
        color="black",
        lw=1.4,
        label="C10 / inlet",
    )
    axis.plot(
        terminal[:, 0],
        terminal[:, 1],
        color="green",
        lw=1.6,
        label="C0 terminal",
    )
    axis.axhline(
        radius_lip,
        color="gray",
        ls="--",
        lw=0.9,
        label="linha do lábio",
    )
    axis.set(
        xlabel="x [m]",
        ylabel="r [m]",
        title="Campo inicial de velocidade — região do bocal",
    )
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.15)
    axis.legend(fontsize=8, loc="lower right")
    figure.colorbar(image, ax=axis, label="|U| [m/s]")
    figure.savefig(folder / "duct_zoom.png", dpi=220)
    plt.close(figure)


def replace_internal_field(
        template: str,
        values: np.ndarray,
        vector: bool,
    ) -> str:
    """Substitui internalField uniform pelo campo não uniforme calculado."""
    if vector:
        entries = "\n".join(
            f"({value[0]:.12e} {value[1]:.12e} {value[2]:.12e})"
            for value in values
        )
    else:
        entries = "\n".join(f"{value:.12e}" for value in values)
    field_type = "vector" if vector else "scalar"
    replacement = (
        f"internalField nonuniform List<{field_type}>\n"
        f"{len(values)}\n(\n{entries}\n);"
    )
    pattern = r"internalField\s+uniform\s+[^;]+;"
    result, substitutions = re.subn(pattern, replacement, template, count=1)
    if substitutions != 1:
        raise ValueError("internalField uniforme não encontrado no arquivo template.")
    return result


def expand_para_viewer_constants(template: str) -> str:
    """Substitui variáveis que o leitor do ParaView não expande."""
    replacements = {
        "$TAmbient": "1119.0264861307464",
        "$TInlet": "1691.58745542",
        "$UAmbient": "(0 0 0)",
        "$normalUInlet": "-1274.40213514",
        "$pAmbient": "30000",
        "$pInlet": "127412.06936",
        "$gamma": "1.4",
    }
    for variable, value in replacements.items():
        template = template.replace(variable, value)
    return template


def terminal_state(
        terminal: pd.DataFrame,
        state: str,
        p_ambient: float,
        T_ambient: float,
        gas_constant: float,
        p0: float,
        T0: float,
        gamma: float,
    ) -> dict[str, float]:
    """Obtém o estado usado nas células fora da região das características."""
    if state == "ambient":
        return {
            "pressure": p_ambient,
            "temperature": T_ambient,
            "density": p_ambient / (gas_constant * T_ambient),
            "mach": 0.0,
            "theta": 0.0,
            "u": 0.0,
            "v": 0.0,
        }
    if state != "terminal":
        raise ValueError("O estado deve ser 'terminal' ou 'ambient'.")
    point = terminal.iloc[-1]
    mach = float(point["mach"])
    factor = 1.0 + 0.5 * (gamma - 1.0) * mach**2
    temperature = T0 / factor
    pressure = p0 * factor ** (-gamma / (gamma - 1.0))
    return {
        "pressure": pressure,
        "temperature": temperature,
        "density": pressure / (gas_constant * temperature),
        "mach": mach,
        "theta": float(point["theta"]),
        "u": float(mach * np.sqrt(gamma * gas_constant * temperature)
                   * np.cos(point["theta"])),
        "v": float(mach * np.sqrt(gamma * gas_constant * temperature)
                   * np.sin(point["theta"])),
    }


# =============================================================================
# Código principal
# =============================================================================

with CASE_FILE.open("rb") as stream:
    case = tomllib.load(stream)
flow = case["flow"]
gamma = float(flow["gamma"])
gas_constant = float(flow["R"])
p0 = float(flow["p0"])
T0 = float(flow["T0"])
p_ambient = float(flow["pa"])
T_ambient = T0 * (p_ambient / p0) ** ((gamma - 1.0) / gamma)

known_points, terminal = read_known_points(
    CHARACTERISTICS_FOLDER,
    BOUNDARY_FOLDER,
    p0,
    T0,
    gamma,
    gas_constant,
)
interpolated_columns = [
    "mach", "theta", "pressure", "temperature", "density", "u", "v"
]

# -----------------------------------------------------------------------------
# Definição geométrica das quatro regiões
# -----------------------------------------------------------------------------

surface_data = boundary_frame(pd.read_csv(BOUNDARY_FOLDER / "surface.csv"))
inlet_data = boundary_frame(pd.read_csv(BOUNDARY_FOLDER / "inlet.csv"))
surface = surface_data[["x", "r"]].to_numpy(float)
inlet = inlet_data[["x", "r"]].to_numpy(float)
terminal_points = terminal[["x", "r"]].to_numpy(float)
radius_lip = float(case["geometry"]["radius_lip"])

# A característica terminal C0 é usada como uma fronteira geométrica. Para
# cada raio, terminal_x_at_radius[r] fornece a posição de C0. Assim, a região
# à direita de C0 não depende de um plano vertical no final da característica.
terminal_order = np.argsort(terminal_points[:, 1])
terminal_radius = terminal_points[terminal_order, 1]
terminal_x = terminal_points[terminal_order, 0]

# Região 2: volume coberto diretamente pelo método das características.
moc_polygon = PolygonPath(
    np.vstack([surface, terminal_points[::-1], inlet[::-1]])
)

# Região 1: quadrilátero físico do duto. Seus quatro lados são o inlet,
# duct_top, C10 (última característica) e duct_bottom.
mesh_inlet = patch_meridional_points(POLY_MESH_FOLDER, "inlet")
duct_top = patch_meridional_points(POLY_MESH_FOLDER, "duct_top")
duct_bottom = patch_meridional_points(POLY_MESH_FOLDER, "duct_bottom")
inlet_state = read_inlet_report(INLET_REPORT)
inlet_mesh_data = uniform_boundary_frame(mesh_inlet, inlet_state)

# A ordenação é feita para percorrer o quadrilátero continuamente:
# A -> B pelo inlet, B -> C pelo duct_top, C -> D por C10 e D -> A
# pelo duct_bottom.
inlet_side = mesh_inlet[np.argsort(mesh_inlet[:, 1])]
top_side = duct_top[np.argsort(duct_top[:, 0])]
bottom_side = duct_bottom[np.argsort(duct_bottom[:, 0])[::-1]]
c10_side = inlet_data.sort_values("x", ascending=False)[["x", "r"]].to_numpy()
duct_boundary = remove_repeated_points(np.vstack([
    inlet_side,
    top_side,
    c10_side,
    bottom_side,
]))
duct_polygon = PolygonPath(duct_boundary)

duct_samples = pd.concat([
    inlet_mesh_data,
    inlet_data,
], ignore_index=True).drop_duplicates(subset=["x", "r"])
duct_interpolators, duct_scale = build_interpolators(
    duct_samples,
    interpolated_columns,
    RBF_NEIGHBORS,
    RBF_SMOOTHING,
)
moc_points = known_points[["x", "r"]].to_numpy(float)
moc_inside_points = moc_polygon.contains_points(moc_points, radius=1.0e-9)
moc_samples = known_points.loc[moc_inside_points].copy()
if len(moc_samples) < 4:
    raise ValueError("Não há pontos suficientes para interpolar a região MOC.")
moc_interpolators, moc_scale = build_interpolators(
    moc_samples,
    interpolated_columns,
    RBF_NEIGHBORS,
    RBF_SMOOTHING,
)

terminal_uniform = terminal_state(
    terminal,
    "terminal",
    p_ambient,
    T_ambient,
    gas_constant,
    p0,
    T0,
    gamma,
)
ambient_stagnant = terminal_state(
    terminal,
    "ambient",
    p_ambient,
    T_ambient,
    gas_constant,
    p0,
    T0,
    gamma,
)

centers = cell_centers_from_mesh(POLY_MESH_FOLDER)
meridional_points = np.column_stack([
    centers[:, 0], np.hypot(centers[:, 1], centers[:, 2])
])


def classify_regions(points: np.ndarray) -> np.ndarray:
    """Classifica pontos nas quatro regiões do campo inicial."""
    region = np.full(len(points), 4, dtype=int)
    below_lip = points[:, 1] < radius_lip

    terminal_x_at_radius = np.interp(
        np.clip(points[:, 1], terminal_radius[0], terminal_radius[-1]),
        terminal_radius,
        terminal_x,
    )
    right_of_terminal = points[:, 0] > terminal_x_at_radius
    region[below_lip & right_of_terminal] = 3
    region[
        below_lip
        & ~right_of_terminal
        & moc_polygon.contains_points(points)
    ] = 2
    region[duct_polygon.contains_points(points)] = 1
    return region


def interpolate_regions(
        points: np.ndarray,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Classifica pontos e aplica o interpolador correspondente a cada região."""
    region = classify_regions(points)
    masks = {number: region == number for number in (1, 2, 3, 4)}
    result: dict[str, np.ndarray] = {
        column: np.full(len(points), ambient_stagnant[column], dtype=float)
        for column in interpolated_columns
    }
    for column in interpolated_columns:
        result[column][masks[3]] = terminal_uniform[column]
        if masks[2].any():
            result[column][masks[2]] = moc_interpolators[column](
                points[masks[2]] / moc_scale
            )
        if masks[1].any():
            result[column][masks[1]] = duct_interpolators[column](
                points[masks[1]] / duct_scale
            )

    # Reconstrói a velocidade a partir de Mach, temperatura e theta para
    # manter consistência termodinâmica entre as variáveis interpoladas.
    result["temperature"] = np.maximum(result["temperature"], 1.0)
    result["pressure"] = np.maximum(result["pressure"], 1.0)
    result["density"] = result["pressure"] / (
        gas_constant * result["temperature"]
    )
    speed = result["mach"] * np.sqrt(
        gamma * gas_constant * result["temperature"]
    )
    result["u"] = speed * np.cos(result["theta"])
    result["v"] = speed * np.sin(result["theta"])
    return region, result


region_id, values = interpolate_regions(meridional_points)

if np.any(~np.isfinite(np.column_stack(list(values.values())))):
    raise ValueError("A interpolação produziu valores não finitos.")

# Gera mapas regulares para inspecionar a classificação e a interpolação.
grid_x_values = np.linspace(
    meridional_points[:, 0].min(), meridional_points[:, 0].max(), 320
)
grid_r_values = np.linspace(
    0.0, meridional_points[:, 1].max(), 180
)
grid_x, grid_r = np.meshgrid(grid_x_values, grid_r_values)
grid_points = np.column_stack([grid_x.ravel(), grid_r.ravel()])
grid_region, grid_values = interpolate_regions(grid_points)
plot_initialization_fields(
    grid_x,
    grid_r,
    grid_region.reshape(grid_x.shape),
    grid_values["mach"].reshape(grid_x.shape),
    np.hypot(
        grid_values["u"], grid_values["v"]
    ).reshape(grid_x.shape),
    surface,
    inlet,
    terminal_points,
    radius_lip,
    FIGURES_FOLDER,
)

duct_x = np.linspace(
    float(inlet[:, 0].min()) - 0.02,
    float(inlet[:, 0].max()) + 0.02,
    320,
)
duct_r = np.linspace(
    max(0.0, float(inlet[:, 1].min()) - 0.03),
    radius_lip + 0.03,
    240,
)
duct_grid_x, duct_grid_r = np.meshgrid(duct_x, duct_r)
duct_points = np.column_stack([
    duct_grid_x.ravel(),
    duct_grid_r.ravel(),
])
_, duct_values = interpolate_regions(duct_points)
plot_duct_zoom(
    duct_grid_x,
    duct_grid_r,
    np.hypot(duct_values["u"], duct_values["v"]).reshape(duct_grid_x.shape),
    surface,
    inlet,
    terminal_points,
    radius_lip,
    FIGURES_FOLDER,
)

OUTPUT_TIME_FOLDER.parent.mkdir(parents=True, exist_ok=True)
if OUTPUT_TIME_FOLDER.exists():
    shutil.rmtree(OUTPUT_TIME_FOLDER)
OUTPUT_TIME_FOLDER.mkdir()

u_template = expand_para_viewer_constants(
    (REFERENCE_TIME_FOLDER / "U").read_text(encoding="utf-8")
)
p_template = expand_para_viewer_constants(
    (REFERENCE_TIME_FOLDER / "p").read_text(encoding="utf-8")
)
T_template = expand_para_viewer_constants(
    (REFERENCE_TIME_FOLDER / "T").read_text(encoding="utf-8")
)

u_values = np.column_stack([values["u"], values["v"], np.zeros(len(centers))])
(OUTPUT_TIME_FOLDER / "U").write_text(
    replace_internal_field(u_template, u_values, vector=True), encoding="utf-8"
)
(OUTPUT_TIME_FOLDER / "p").write_text(
    replace_internal_field(p_template, values["pressure"], vector=False),
    encoding="utf-8",
)
(OUTPUT_TIME_FOLDER / "T").write_text(
    replace_internal_field(T_template, values["temperature"], vector=False),
    encoding="utf-8",
)

print(f"Condição inicial salva em: {OUTPUT_TIME_FOLDER}")
print(f"Células: {len(centers)}")
for region_number in (1, 2, 3, 4):
    print(
        f"Região {region_number}: "
        f"{np.count_nonzero(region_id == region_number)} células"
    )
