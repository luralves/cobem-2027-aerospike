# =============================================================================
# Pacotes importados
# =============================================================================

from pathlib import Path
import shutil
import tomllib

import numpy as np
import pandas as pd

from meshlab.core import Contour, Curve, Front, Mesh, Point, Refinement
from meshlab.operations import (
    advance_front,
    compute_normals,
    initialize_front,
    insert_contour,
    smooth_normals,
)
from meshlab.export import export_mesh


# =============================================================================
# Definição dos parâmetros
# =============================================================================

PROJECT_FOLDER: Path = Path(__file__).parents[1]
SPIKE_POINTS_FOLDER: Path = PROJECT_FOLDER / "geometry" / "spikes" / "points"
MESH_FOLDER: Path = PROJECT_FOLDER / "geometry" / "mesh"
INLET_FILE: Path = (
    PROJECT_FOLDER
    / "characteristics"
    / "results"
    / "reference"
    / "boundary"
    / "inlet.csv"
)
CASE_FILE: Path = PROJECT_FOLDER / "characteristics" / "cases" / "reference.toml"

# Nesta etapa, a malha é gerada somente para o spike completo.
GEOMETRIES: list[str] = [
    "spike_full",
    "spike_truncated_25pct",
    "spike_truncated_25pct_rounded",
    "spike_truncated_50pct",
    "spike_truncated_50pct_rounded",
    "spike_truncated_75pct",
    "spike_truncated_75pct_rounded",
]

# Dimensões geométricas relativas ao comprimento do spike completo.
DOMAIN_LENGTH_MULTIPLE: float = 5.0
DOMAIN_HEIGHT_MULTIPLE: float = 4.0
DUCT_LENGTH_MULTIPLE: float = 0.15
AMBIENT_INLET_DISTANCE_MULTIPLE: float = 0.10
DUCT_WALL_THICKNESS_MULTIPLE: float = 0.005
SPIKE_LIP_X: float = 0.0

# Discretização das curvas e da camada de contorno.
SPIKE_SURFACE_ELEMENT_SIZE: float = 0.02
EXTERNAL_DUCT_ELEMENT_SIZE: float = 0.04
AMBIENT_SURFACE_ELEMENT_SIZE: float = 0.30
DUCT_WALL_THICKNESS_ELEMENT_SIZE: float = 0.0025
SHARP_CORNER_MIN_TURN_ANGLE: float = 20.0
NEAR_VERTICAL_TOLERANCE: float = 0.10
NUMBER_OF_LAYERS: int = 5
FIRST_LAYER_HEIGHT: float = 2.0e-3
LAYER_GROWTH_RATE: float = 1.1
NORMAL_SMOOTHING_STEPS: int = 3
NORMAL_RELAXATION: float = 0.5

# Parâmetros da exportação para o Gmsh.
WEDGE_ANGLE: float = np.deg2rad(5.0)
MESH_SIZE: float = 1.0
LIP_REFINEMENT_SIZE: float = 0.05
LIP_REFINEMENT_DISTANCE: float = 0.20
LIP_REFINEMENT_TRANSITION: float = 0.50
VERTICES_CAPACITY: int = 20_000
CELLS_CAPACITY: int = 20_000
SHOW_GMSH: bool = False


# =============================================================================
# Funções auxiliares
# =============================================================================

def read_spike_points(
        file: Path,
    ) -> np.ndarray:
    """Lê um arquivo de pontos e garante a condição final no eixo."""
    if not file.exists():
        raise FileNotFoundError(f"Geometria não encontrada: {file}")

    points = pd.read_csv(file)[["x", "r"]].to_numpy(dtype=float)
    if len(points) < 2:
        raise ValueError(f"A geometria {file.name} precisa de dois pontos.")
    if np.any(points[:, 1] < -1.0e-12):
        raise ValueError(f"A geometria {file.name} possui raios negativos.")

    points[-1, 1] = 0.0
    return points


def read_inlet_reference(
        inlet_file: Path,
        case_file: Path,
    ) -> tuple[float, float]:
    """Lê o raio do lábio e calcula theta_init para a parede superior."""
    if not inlet_file.exists():
        raise FileNotFoundError(f"Dados do inlet não encontrados: {inlet_file}")

    inlet = pd.read_csv(inlet_file)
    if inlet.empty or "r" not in inlet.columns:
        raise ValueError("O arquivo inlet.csv deve conter a coluna r.")
    with case_file.open("rb") as stream:
        case = tomllib.load(stream)
    gamma = float(case["flow"]["gamma"])
    p_total = float(case["flow"]["p0"])
    p_ambient = float(case["flow"]["pa"])
    mach_init = float(case["geometry"]["mach_init"])
    mach_exit = np.sqrt(
        2.0 * ((p_total / p_ambient) ** ((gamma - 1.0) / gamma) - 1.0)
        / (gamma - 1.0)
    )

    def prandtl_meyer(mach: float) -> float:
        a = np.sqrt(mach**2 - 1.0)
        b = np.sqrt((gamma + 1.0) / (gamma - 1.0))
        return float(b * np.arctan(a / b) - np.arctan(a))

    theta_init = -(
        prandtl_meyer(mach_exit) - prandtl_meyer(mach_init)
    )
    return float(inlet.iloc[0]["r"]), theta_init


def intersect_lines(
        point_a: np.ndarray,
        direction_a: np.ndarray,
        point_b: np.ndarray,
        direction_b: np.ndarray,
    ) -> np.ndarray:
    """Calcula a interseção de duas retas no plano meridional."""
    matrix = np.column_stack((direction_a, -direction_b))
    if abs(np.linalg.det(matrix)) < 1.0e-12:
        raise ValueError("As paredes do duto são paralelas e não se intersectam.")
    parameter = np.linalg.solve(matrix, point_b - point_a)
    return point_a + parameter[0] * direction_a


def upstream_spike_tangent(spike_points: np.ndarray) -> np.ndarray:
    """Retorna a direção da tangente do spike apontando para montante."""
    tangent_to_tip = spike_points[1] - spike_points[0]
    norm = np.linalg.norm(tangent_to_tip)
    if norm <= 0.0:
        raise ValueError("Não foi possível calcular a tangente inicial do spike.")
    return -tangent_to_tip / norm


def discretize_segment(
        start: np.ndarray,
        end: np.ndarray,
        element_size_start: float,
        element_size_end: float | None = None,
        minimum_elements: int = 1,
    ) -> np.ndarray:
    """Discretiza um segmento com tamanho uniforme ou progressivo."""
    length = float(np.linalg.norm(end - start))
    if length <= 0.0:
        return np.vstack((start, end))
    if minimum_elements < 1:
        raise ValueError("O número mínimo de elementos deve ser positivo.")
    if element_size_start <= 0.0:
        raise ValueError("O tamanho inicial do elemento deve ser positivo.")

    if element_size_end is None:
        element_size_end = element_size_start
    if element_size_end <= 0.0:
        raise ValueError("O tamanho final do elemento deve ser positivo.")

    if np.isclose(element_size_start, element_size_end):
        number_of_elements = max(
            minimum_elements,
            int(np.ceil(length / element_size_start)),
        )
        distances = np.linspace(0.0, length, number_of_elements + 1)
    else:
        mean_size = np.sqrt(element_size_start * element_size_end)
        number_of_elements = max(
            minimum_elements,
            2,
            int(np.ceil(length / mean_size)),
        )
        ratio = (element_size_end / element_size_start) ** (
            1.0 / (number_of_elements - 1)
        )
        element_lengths = element_size_start * ratio ** np.arange(
            number_of_elements,
            dtype=float,
        )
        element_lengths *= length / element_lengths.sum()
        distances = np.r_[0.0, np.cumsum(element_lengths)]
        distances[-1] = length

    parameter = distances / length
    return start + parameter[:, None] * (end - start)


def discretize_polyline(
        points: np.ndarray,
        element_size: float,
    ) -> np.ndarray:
    """Reamostra uma curva pelo seu comprimento acumulado."""
    if element_size <= 0.0:
        raise ValueError("O tamanho do elemento deve ser positivo.")

    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative_length = np.r_[0.0, np.cumsum(segment_lengths)]
    total_length = float(cumulative_length[-1])
    number_of_elements = max(1, int(np.ceil(total_length / element_size)))
    target_lengths = np.linspace(0.0, total_length, number_of_elements + 1)
    return np.column_stack([
        np.interp(target_lengths, cumulative_length, points[:, coordinate])
        for coordinate in range(points.shape[1])
    ])


def find_sharp_corners(
        points: np.ndarray,
        minimum_turn_angle: float,
        near_vertical_tolerance: float,
    ) -> list[int]:
    """Identifica cantos associados a uma mudança brusca de direção.

    O critério vertical diferencia o canto de um truncamento plano das
    pequenas mudanças de direção naturais da superfície curva do spike.
    """
    corners: list[int] = []
    for index in range(1, len(points) - 1):
        incoming = points[index] - points[index - 1]
        outgoing = points[index + 1] - points[index]
        incoming_length = np.linalg.norm(incoming)
        outgoing_length = np.linalg.norm(outgoing)
        if incoming_length == 0.0 or outgoing_length == 0.0:
            continue

        incoming /= incoming_length
        outgoing /= outgoing_length
        turn_angle = np.degrees(
            np.arccos(np.clip(np.dot(incoming, outgoing), -1.0, 1.0))
        )
        incoming_is_vertical = abs(incoming[0]) <= near_vertical_tolerance
        outgoing_is_vertical = abs(outgoing[0]) <= near_vertical_tolerance
        if turn_angle >= minimum_turn_angle and (
            incoming_is_vertical or outgoing_is_vertical
        ):
            corners.append(index)
    return corners


def discretize_polyline_preserving_corners(
        points: np.ndarray,
        element_size: float,
        minimum_turn_angle: float,
        near_vertical_tolerance: float,
    ) -> np.ndarray:
    """Reamostra uma curva mantendo os cantos de truncamentos planos."""
    corner_indices = [0, *find_sharp_corners(
        points,
        minimum_turn_angle,
        near_vertical_tolerance,
    ), len(points) - 1]
    corner_indices = sorted(set(corner_indices))

    sections: list[np.ndarray] = []
    for start, end in zip(corner_indices[:-1], corner_indices[1:]):
        section = discretize_polyline(points[start:end + 1], element_size)
        if sections:
            section = section[1:]
        sections.append(section)
    return np.vstack(sections)


def create_contour(
        spike_points: np.ndarray,
        reference_spike_length: float,
        radius_lip: float,
        duct_angle: float,
        domain_length_multiple: float,
        domain_height_multiple: float,
        duct_length_multiple: float,
        ambient_inlet_distance_multiple: float,
        duct_wall_thickness_multiple: float,
        spike_lip_x: float,
        spike_mesh_size: float,
        external_duct_mesh_size: float,
        ambient_mesh_size: float,
        duct_wall_thickness_mesh_size: float,
    ) -> tuple[Contour, np.ndarray]:
    """Cria o contorno com duto inclinado e entrada ambiente horizontal."""
    spike_tip = spike_points[-1]
    spike_start = spike_points[0]
    if reference_spike_length <= 0.0:
        raise ValueError("O comprimento de referência do spike deve ser positivo.")
    domain_length = spike_lip_x + domain_length_multiple * reference_spike_length
    domain_height = domain_height_multiple * reference_spike_length
    duct_length = duct_length_multiple * reference_spike_length
    ambient_inlet_distance = (
        ambient_inlet_distance_multiple * reference_spike_length
    )
    duct_wall_thickness = (
        duct_wall_thickness_multiple * reference_spike_length
    )

    if radius_lip <= spike_start[1]:
        raise ValueError("O raio do lábio deve ser maior que o raio da parede.")
    if spike_start[1] >= domain_height:
        raise ValueError("DOMAIN_HEIGHT deve ser maior que o raio da entrada.")

    lip = np.array([spike_lip_x, radius_lip])
    duct_direction = np.array([np.cos(duct_angle), np.sin(duct_angle)])
    wall_normal = np.array([-np.sin(duct_angle), np.cos(duct_angle)])
    bottom_direction = upstream_spike_tangent(spike_points)
    lip_outer = lip + duct_wall_thickness * wall_normal

    # A parede superior começa no inlet e termina no lábio. A parede inferior
    # começa no spike e segue a tangente local do spike para montante.
    outer_duct_start = lip - duct_length * duct_direction
    inner_duct_start = intersect_lines(
        spike_start,
        bottom_direction,
        outer_duct_start,
        -wall_normal,
    )
    if np.dot(inner_duct_start - spike_start, bottom_direction) <= 0.0:
        raise ValueError("A parede inferior não se estendeu para montante.")
    if np.dot(inner_duct_start - outer_duct_start, -wall_normal) <= 0.0:
        raise ValueError("A seção do inlet ficou fora do duto.")
    # A parede externa é paralela à parede interna superior e permanece
    # deslocada pela espessura do duto. Após essa extensão inclinada, ela
    # encontra o ambient_inlet por um trecho horizontal.
    outer_wall_end = lip_outer - (
        duct_length + ambient_inlet_distance
    ) * duct_direction
    ambient_inlet_start = np.array([
        outer_wall_end[0] - ambient_inlet_distance,
        outer_wall_end[1],
    ])
    ambient_start = np.array([ambient_inlet_start[0], domain_height])
    ambient_end = np.array([domain_length, domain_height])
    outlet_end = np.array([domain_length, 0.0])

    # A superfície externa do duto permanece inclinada. Depois do comprimento
    # definido para o duto, ela segue horizontalmente até o ambient_inlet.
    if outer_duct_start[1] >= domain_height:
        raise ValueError("A altura do domínio deve conter o duto inclinado.")

    # A curva do spike é invertida para que o contorno siga a mesma orientação
    # do tutorial: ponta -> parede -> ducto -> ambiente -> eixo.
    spike_curve = Curve("spike", spike_points[::-1])
    curves = [
        spike_curve,
        Curve("duct_bottom", discretize_segment(spike_start, inner_duct_start, spike_mesh_size)),
        Curve("inlet", discretize_segment(inner_duct_start, outer_duct_start, spike_mesh_size)),
        Curve(
            "duct_top",
            discretize_segment(
                outer_duct_start,
                lip,
                spike_mesh_size,
                duct_wall_thickness_mesh_size,
            ),
        ),
        Curve(
            "duct_wall_thickness",
            discretize_segment(
                lip,
                lip_outer,
                duct_wall_thickness_mesh_size,
                minimum_elements=2,
            ),
        ),
        Curve(
            "outer_lip",
            discretize_segment(
                lip_outer,
                outer_wall_end,
                duct_wall_thickness_mesh_size,
                external_duct_mesh_size,
            ),
        ),
        Curve(
            "ambient_extension",
            discretize_segment(
                outer_wall_end,
                ambient_inlet_start,
                external_duct_mesh_size,
            ),
        ),
        Curve(
            "ambient_inlet",
            discretize_segment(
                ambient_inlet_start,
                ambient_start,
                external_duct_mesh_size,
                ambient_mesh_size,
            ),
        ),
        Curve(
            "ambient_top",
            discretize_segment(ambient_start, ambient_end, ambient_mesh_size),
        ),
        Curve(
            "ambient_outlet",
            discretize_segment(ambient_end, outlet_end, ambient_mesh_size),
        ),
        Curve(
            "axis",
            discretize_segment(
                outlet_end,
                spike_tip,
                ambient_mesh_size,
                spike_mesh_size,
            ),
        ),
    ]
    return Contour("aerospike", curves), lip


def triangulate_axis_junction(mesh: Mesh) -> Mesh:
    """Divide quadriláteros com um único vértice no eixo de revolução.

    Ao revolver esses quadriláteros, o Gmsh cria hexaedros com uma aresta
    colapsada. A diagonal entre o vértice axial e seu oposto produz dois
    triângulos, permitindo a exportação como pirâmides de volume positivo.
    As fronteiras e os pontos das camadas permanecem os mesmos.
    """
    result = Mesh(
        dim=mesh.dim,
        vertices_capacity=max(1, mesh.num_vertices),
        cells_capacity=max(1, mesh.num_cells * 2),
    )
    for point in mesh.points:
        result.add_vertex(point)
    for name, indices in mesh.boundaries.items():
        result.boundaries[name] = indices.copy()
    for cell in mesh.cells.triangle.connectivity:
        result.add_cell("triangle", cell)

    split_count = 0
    for cell in mesh.cells.quadrilateral.connectivity:
        axial = np.flatnonzero(np.abs(mesh.points[cell, 1]) <= 1.0e-12)
        if len(axial) == 1:
            a, b, c, d = np.roll(cell, -int(axial[0]))
            result.add_cell("triangle", [a, b, c])
            result.add_cell("triangle", [a, c, d])
            split_count += 1
        else:
            result.add_cell("quadrilateral", cell)
    print(f"Transição no eixo: {split_count} quadrilátero(s) dividido(s).")
    return result


def create_refinements(
        lip_point: np.ndarray,
        refinement_size: float,
        refinement_distance: float,
        refinement_transition: float,
    ) -> list[Refinement]:
    """Cria os refinamentos locais usados na exportação da malha."""
    return [
        Refinement(
            geometry=Point("lip_resolution", lip_point),
            size=refinement_size,
            distance=refinement_distance,
            transition=refinement_transition,
        )
    ]


# =============================================================================
# Código principal
# =============================================================================

if MESH_FOLDER.exists():
    shutil.rmtree(MESH_FOLDER)
MESH_FOLDER.mkdir(parents=True, exist_ok=True)

# Todos os múltiplos geométricos usam o comprimento axial do spike completo,
# independentemente da geometria selecionada abaixo.
full_spike_file = SPIKE_POINTS_FOLDER / "spike_full.csv"
full_spike_points = read_spike_points(full_spike_file)
reference_spike_length = float(
    full_spike_points[-1, 0] - SPIKE_LIP_X
)
if reference_spike_length <= 0.0:
    raise ValueError("O comprimento axial do spike completo deve ser positivo.")

for geometry in GEOMETRIES:
    # -------------------------------------------------------------------------
    # 1. Leitura e criação dos pontos do spike
    # -------------------------------------------------------------------------
    spike_file = SPIKE_POINTS_FOLDER / f"{geometry}.csv"
    spike_points = read_spike_points(spike_file)
    spike_points = discretize_polyline_preserving_corners(
        spike_points,
        SPIKE_SURFACE_ELEMENT_SIZE,
        SHARP_CORNER_MIN_TURN_ANGLE,
        NEAR_VERTICAL_TOLERANCE,
    )
    radius_lip, duct_angle = read_inlet_reference(INLET_FILE, CASE_FILE)

    # -------------------------------------------------------------------------
    # 2. Definição do contorno fechado do domínio fluido
    # -------------------------------------------------------------------------
    contour, lip_point = create_contour(
        spike_points,
        reference_spike_length,
        radius_lip,
        duct_angle,
        DOMAIN_LENGTH_MULTIPLE,
        DOMAIN_HEIGHT_MULTIPLE,
        DUCT_LENGTH_MULTIPLE,
        AMBIENT_INLET_DISTANCE_MULTIPLE,
        DUCT_WALL_THICKNESS_MULTIPLE,
        SPIKE_LIP_X,
        SPIKE_SURFACE_ELEMENT_SIZE,
        EXTERNAL_DUCT_ELEMENT_SIZE,
        AMBIENT_SURFACE_ELEMENT_SIZE,
        DUCT_WALL_THICKNESS_ELEMENT_SIZE,
    )

    # -------------------------------------------------------------------------
    # 3. Criação da superfície bidimensional inicial
    # -------------------------------------------------------------------------
    mesh = Mesh(
        dim=2,
        vertices_capacity=VERTICES_CAPACITY,
        cells_capacity=CELLS_CAPACITY,
    )
    insert_contour(mesh, contour)

    # -------------------------------------------------------------------------
    # 4. Definição das superfícies das camadas limites
    # -------------------------------------------------------------------------
    body_front = Front("body_front", int_dtype=mesh.int_dtype)
    outer_front = Front("outer_front", int_dtype=mesh.int_dtype)
    initialize_front(
        mesh,
        body_front,
        curves=["spike", "duct_bottom"],
        guides=["axis", "inlet"],
    )
    initialize_front(
        mesh,
        outer_front,
        curves=["duct_top", "duct_wall_thickness", "outer_lip", "ambient_extension"],
        guides=["inlet", "ambient_inlet"],
    )
    fronts = [body_front, outer_front]

    # -------------------------------------------------------------------------
    # 5. Crescimento das camadas limites
    # -------------------------------------------------------------------------
    layer_height = FIRST_LAYER_HEIGHT
    for _ in range(NUMBER_OF_LAYERS):
        for front in fronts:
            normals = compute_normals(mesh, front, method="bisector")
            for _ in range(NORMAL_SMOOTHING_STEPS):
                normals, _ = smooth_normals(
                    mesh,
                    front,
                    normals,
                    NORMAL_RELAXATION,
                )
            advance_front(mesh, front, normals, layer_height)
        layer_height *= LAYER_GROWTH_RATE

    # -------------------------------------------------------------------------
    # 6. Definição dos refinamentos locais
    # -------------------------------------------------------------------------
    refinements = create_refinements(
        lip_point,
        LIP_REFINEMENT_SIZE,
        LIP_REFINEMENT_DISTANCE,
        LIP_REFINEMENT_TRANSITION,
    )

    # -------------------------------------------------------------------------
    # 7. Preenchimento da região restante e exportação axissimétrica
    # -------------------------------------------------------------------------
    # Corrige a topologia local da revolução na junção spike–eixo.
    mesh = triangulate_axis_junction(mesh)
    output_file = MESH_FOLDER / f"{geometry}.msh"
    export_mesh(
        mesh,
        filename=output_file,
        mode="axisymmetric",
        axis="axis",
        angle=WEDGE_ANGLE,
        mesh_size=MESH_SIZE,
        refinements=refinements,
        show=SHOW_GMSH,
    )
    print(f"Malha salva em {output_file}")
