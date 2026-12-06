import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


# ============================================================
# USER SETTINGS
# ============================================================

OUTPUT_DIR = "sign_selection_figures_fixed_reference"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# Two bbar runs from the first experiment,
# two converged cbar runs from the convergence experiment.
RUNS = [
    {
        "key": "bbar_plus",
        "label": r"$\bar b$, + initial curvature",
        "short_label": r"$\bar b$, + seed",
        "root": "sign_selection_output",
        "sim_name": "bbar_positive_initial",
        "final_iteration": 1500,
        "row": 0,
        "col": 0,
    },
    {
        "key": "bbar_minus",
        "label": r"$\bar b$, - initial curvature",
        "short_label": r"$\bar b$, - seed",
        "root": "sign_selection_output",
        "sim_name": "bbar_negative_initial",
        "final_iteration": 1500,
        "row": 0,
        "col": 1,
    },
    {
        "key": "cbar_plus",
        "label": r"$\bar c$, + initial curvature",
        "short_label": r"$\bar c$, + seed",
        "root": "cbar_convergence_output",
        "sim_name": "cbar_positive_convergence",
        "final_iteration": 1695,
        "row": 1,
        "col": 0,
    },
    {
        "key": "cbar_minus",
        "label": r"$\bar c$, - initial curvature",
        "short_label": r"$\bar c$, - seed",
        "root": "cbar_convergence_output",
        "sim_name": "cbar_negative_convergence",
        "final_iteration": 1695,
        "row": 1,
        "col": 1,
    },
]


# ------------------------------------------------------------
# Shape-rendering settings
# ------------------------------------------------------------

# This is NOT the actual shell thickness.
# It is just a small graphical offset used to make
# the two sides of the midsurface visible.
VISUAL_HALF_THICKNESS = 0.015

TOP_COLOR = "cornflowerblue"
BOTTOM_COLOR = "lightcoral"

VIEW_ELEVATION = 24
VIEW_AZIMUTH = -55

SHOW_MESH_EDGES = True

# Analytical reduced-model prediction used only as
# a visual guide in figure 1.
SHOW_PREDICTED_CURVATURES = True

BBAR_TARGET = 1.0
CBAR_PREDICTED = 0.878


# ============================================================
# FILE READING
# ============================================================

def read_faces_file(path):
    """
    Read the shell Faces file.

    Returns
    -------
    faces : array, shape (Nfaces, 10)
    triangles : array, shape (Nfaces, 3)
        Vertex indices for each triangular face.
    interior : boolean array
        True for faces with all three neighboring faces present.
    """

    faces = np.loadtxt(
        path,
        skiprows=1,
        dtype=int
    )

    triangles = faces[:, 1:4]

    # Columns 7,8,9 contain neighboring face indices.
    interior = np.all(
        faces[:, 7:10] >= 0,
        axis=1
    )

    return faces, triangles, interior

def read_material_coordinates(path):
    """
    Read the original material coordinates (u,v) from the Vertices file.
    """

    data = np.loadtxt(
        path,
        skiprows=1
    )

    # Sort by node index.
    order = np.argsort(
        data[:, 0].astype(int)
    )

    data = data[order]

    return data[:, 1:3]


def read_form_snapshots(path, nfaces):
    """
    Read the appended EFGLMN file and split it into snapshots.

    Columns:
      0 face
      1 u
      2 v
      3 E
      4 F
      5 G
      6 L
      7 M
      8 N
      9 c11
     10 c12
     11 c22
     ...
    """

    data = np.loadtxt(path)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    if len(data) % nfaces != 0:
        raise RuntimeError(
            f"{path}: number of EFGLMN rows ({len(data)}) "
            f"is not divisible by number of faces ({nfaces})."
        )

    nsnap = len(data) // nfaces

    snapshots = data.reshape(
        nsnap,
        nfaces,
        data.shape[1]
    )

    return snapshots


def read_node_snapshots(path):
    """
    Read node-state .dat file.

    Each row is:
        node_index, X, Y, Z, snapshot_counter

    Returns a list of N x 3 arrays.
    """

    data = np.loadtxt(path)

    if data.ndim == 1:
        data = data.reshape(1, -1)

    snapshot_ids = np.unique(
        data[:, 4].astype(int)
    )

    snapshots = []

    for sid in snapshot_ids:

        rows = data[
            data[:, 4].astype(int) == sid
        ]

        # Ensure nodes are in node-index order.
        rows = rows[
            np.argsort(rows[:, 0])
        ]

        snapshots.append(
            rows[:, 1:4].copy()
        )

    return snapshots


def read_saved_iterations(path, final_iteration):
    """
    The .energy file contains:
      - normal saved rows with 6 columns:
          iteration E Es Eb Ec Eg
      - one-column adjustment rows
      - one final 7-column row

    We use the regular 6-column rows and append the known
    final iteration for the final geometry dump.
    """

    iterations = []

    with open(path, "r") as f:
        for line in f:

            pieces = line.split()

            if len(pieces) == 6:
                iterations.append(
                    int(float(pieces[0]))
                )

    # The final state is dumped separately after optimization.
    iterations.append(final_iteration)

    return np.array(iterations, dtype=int)


# ============================================================
# GEOMETRY UTILITIES
# ============================================================

def center_positions(xyz):
    """
    Remove overall translation.
    Does not rotate or otherwise alter the shape.
    """

    return xyz - np.mean(
        xyz,
        axis=0,
        keepdims=True
    )


def _normalize(v, name):
    """Return a unit vector, with a clear error if the direction is degenerate."""
    n = np.linalg.norm(v)
    if n < 1e-14:
        raise RuntimeError(f"Cannot construct material frame: {name} is degenerate.")
    return v / n


def canonical_reference_positions(material_uv, kappa_ref=0.20):
    """
    One fixed, non-planar canonical reference used for EVERY run and snapshot.

    Why non-planar?
    A flat reference has no information about which side is +normal, so a
    least-squares rigid alignment can have an out-of-plane sign ambiguity.
    A weak +kappa cylinder removes that ambiguity while keeping the material
    directions explicit:

        +u = cylinder direction of bending
        +v = straight transverse direction
        +normal = +du r x +dv r

    This reference is used only to remove irrelevant rigid-body translation
    and rotation from the plotted shapes.  It does not alter curvature or
    strain.
    """

    u = material_uv[:, 0]
    v = material_uv[:, 1]

    k = float(kappa_ref)

    return np.column_stack([
        np.sin(k * u) / k,
        v,
        (1.0 - np.cos(k * u)) / k,
    ])


def align_to_fixed_material_reference(xyz, material_uv):
    """
    Rigidly align a snapshot to the SAME canonical material reference.

    A proper Kabsch rotation is used (det R = +1), so reflections are
    forbidden.  Node correspondence is preserved exactly.  Consequently the
    +u, +v and +material-normal directions cannot be re-decided independently
    from one snapshot to the next.
    """

    X = xyz - np.mean(xyz, axis=0, keepdims=True)

    reference = canonical_reference_positions(material_uv)
    P = reference - np.mean(reference, axis=0, keepdims=True)

    # Solve min_R || X R - P || with R a proper rotation.
    H = X.T @ P
    U, _, Vt = np.linalg.svd(H)
    R = U @ Vt

    # Absolutely forbid reflections.
    if np.linalg.det(R) < 0.0:
        U[:, -1] *= -1.0
        R = U @ Vt

    aligned = X @ R

    return aligned


def compute_material_vertex_normals(xyz, triangles, material_uv):
    """
    Area-weighted vertex normals with a MATERIAL-defined sign.

    A raw 3D triangle cross product changes sign if the triangle vertex order
    changes.  That was the source of the inconsistent red/blue sides in the
    earlier plotting code.

    Here each face normal is compared with the orientation of the same triangle
    in material (u,v) coordinates.  We flip the raw 3D normal when necessary so
    that every contribution represents

        + partial_u r x partial_v r.

    Thus blue is permanently attached to one material side of the sheet across
    all meshes, all runs, and all snapshots.
    """

    normals = np.zeros_like(xyz)

    for tri in triangles:
        i, j, k = tri

        p0 = xyz[i]
        p1 = xyz[j]
        p2 = xyz[k]

        uv0 = material_uv[i]
        uv1 = material_uv[j]
        uv2 = material_uv[k]

        # Signed area/orientation in material coordinates.
        duv1 = uv1 - uv0
        duv2 = uv2 - uv0
        material_orientation = (
            duv1[0] * duv2[1]
            - duv1[1] * duv2[0]
        )

        n = np.cross(
            p1 - p0,
            p2 - p0
        )

        # Make the 3D face normal correspond to +du r x +dv r,
        # independent of how Triangle/MeshPy ordered the vertices.
        if material_orientation < 0.0:
            n = -n

        normals[i] += n
        normals[j] += n
        normals[k] += n

    lengths = np.linalg.norm(normals, axis=1)
    good = lengths > 1e-14
    normals[good] /= lengths[good, None]

    return normals


def make_two_sides(xyz, triangles, material_uv):
    """
    Construct graphical + and - material-side surfaces.

    BLUE = +partial_u r x partial_v r
    RED  = the opposite material side
    """

    normals = compute_material_vertex_normals(
        xyz,
        triangles,
        material_uv
    )

    plus_side = xyz + VISUAL_HALF_THICKNESS * normals
    minus_side = xyz - VISUAL_HALF_THICKNESS * normals

    return plus_side, minus_side


def boundary_edges(triangles):
    """Return mesh edges that belong to exactly one triangle."""

    counts = {}

    for tri in triangles:
        i, j, k = [int(x) for x in tri]

        for a, b in ((i, j), (j, k), (k, i)):
            key = tuple(sorted((a, b)))
            counts[key] = counts.get(key, 0) + 1

    return [edge for edge, count in counts.items() if count == 1]


def plot_two_sided_sheet(
    ax,
    xyz,
    triangles,
    material_uv,
    title=None
):
    """
    Render a thin two-sided sheet as ONE Poly3DCollection.

    This is important.  Earlier versions used two independent plot_trisurf
    objects (one blue, one red).  Matplotlib depth-sorts 3D collections only
    approximately, so an entire red surface could be painted on top of a blue
    surface even when the red surface was physically behind it.

    Here every blue triangle, red triangle, and boundary wall is placed in one
    polygon collection.  Matplotlib can therefore sort the individual faces by
    depth, so the material-side colors remain geometrically consistent.
    """

    plus_side, minus_side = make_two_sides(
        xyz,
        triangles,
        material_uv
    )

    polygons = []
    facecolors = []

    # Add both material skins triangle-by-triangle to the SAME collection.
    for tri in triangles:
        i, j, k = [int(x) for x in tri]

        # + material side: blue
        polygons.append([
            plus_side[i],
            plus_side[j],
            plus_side[k],
        ])
        facecolors.append(TOP_COLOR)

        # - material side: red
        # Reverse polygon order only for a consistent outward convention.
        polygons.append([
            minus_side[k],
            minus_side[j],
            minus_side[i],
        ])
        facecolors.append(BOTTOM_COLOR)

    # Close the artificial visual thickness along the free boundary.
    # Neutral gray avoids assigning a third material-side meaning to the rim.
    for i, j in boundary_edges(triangles):
        polygons.append([
            plus_side[i],
            plus_side[j],
            minus_side[j],
            minus_side[i],
        ])
        facecolors.append("0.75")

    collection = Poly3DCollection(
        polygons,
        facecolors=facecolors,
        edgecolors=("0.25" if SHOW_MESH_EDGES else "none"),
        linewidths=(0.18 if SHOW_MESH_EDGES else 0.0),
        alpha=1.0,
        zsort="average"
    )

    ax.add_collection3d(collection)

    ax.view_init(
        elev=VIEW_ELEVATION,
        azim=VIEW_AZIMUTH
    )

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")

    if title is not None:
        ax.set_title(
            title,
            fontsize=10
        )


def set_axes_equal_and_common(
    axes,
    all_xyz
):
    """
    Give all 3D panels exactly the same spatial scale.
    """

    xyz = np.vstack(all_xyz)

    mins = xyz.min(axis=0)
    maxs = xyz.max(axis=0)

    centers = 0.5 * (mins + maxs)

    span = np.max(
        maxs - mins
    )

    # Small margin
    half = 0.56 * span

    for ax in axes:

        ax.set_xlim(
            centers[0] - half,
            centers[0] + half
        )

        ax.set_ylim(
            centers[1] - half,
            centers[1] + half
        )

        ax.set_zlim(
            centers[2] - half,
            centers[2] + half
        )

        try:
            ax.set_box_aspect((1, 1, 1))
        except Exception:
            pass


# ============================================================
# LOAD ALL FOUR RUNS
# ============================================================

all_runs = {}


for run in RUNS:

    sim_name = run["sim_name"]
    run_dir = os.path.join(
        run["root"],
        sim_name
    )

    vertices_file = os.path.join(
        run_dir,
        f"{sim_name}_Vertices"
    )

    faces_file = os.path.join(
        run_dir,
        f"{sim_name}_Faces"
    )

    forms_file = (
        faces_file + ".EFGLMN"
    )

    nodes_file = (
        vertices_file + ".dat"
    )

    energy_file = (
        vertices_file + ".energy"
    )


    print()
    print("=" * 70)
    print("Loading:", run["label"])
    print("=" * 70)


    faces, triangles, interior = (
        read_faces_file(
            faces_file
        )
    )

    material_uv = read_material_coordinates(
        vertices_file
    )

    nfaces = len(faces)

    forms = read_form_snapshots(
        forms_file,
        nfaces
    )

    nodes = read_node_snapshots(
        nodes_file
    )

    iterations = read_saved_iterations(
        energy_file,
        run["final_iteration"]
    )


    # --------------------------------------------------------
    # Consistency checks
    # --------------------------------------------------------

    if len(forms) != len(iterations):
        raise RuntimeError(
            f"{sim_name}: {len(forms)} form snapshots "
            f"but {len(iterations)} iteration labels."
        )

    if len(nodes) != len(iterations):
        raise RuntimeError(
            f"{sim_name}: {len(nodes)} node snapshots "
            f"but {len(iterations)} iteration labels."
        )


    # --------------------------------------------------------
    # Mean forms on interior faces
    # --------------------------------------------------------

    mean_L = []
    mean_M = []
    mean_N = []

    mean_c11 = []
    mean_c12 = []
    mean_c22 = []

    mean_E = []
    mean_F = []
    mean_G = []


    for snapshot in forms:

        f = snapshot[interior]

        mean_E.append(
            np.mean(f[:, 3])
        )

        mean_F.append(
            np.mean(f[:, 4])
        )

        mean_G.append(
            np.mean(f[:, 5])
        )

        mean_L.append(
            np.mean(f[:, 6])
        )

        mean_M.append(
            np.mean(f[:, 7])
        )

        mean_N.append(
            np.mean(f[:, 8])
        )

        mean_c11.append(
            np.mean(f[:, 9])
        )

        mean_c12.append(
            np.mean(f[:, 10])
        )

        mean_c22.append(
            np.mean(f[:, 11])
        )


    all_runs[run["key"]] = {
        **run,
        "triangles": triangles,
        "material_uv": material_uv,
        "interior": interior,
        "iterations": iterations,
        "forms": forms,
        "nodes": nodes,
        "L": np.array(mean_L),
        "M": np.array(mean_M),
        "N": np.array(mean_N),
        "c11": np.array(mean_c11),
        "c12": np.array(mean_c12),
        "c22": np.array(mean_c22),
        "E": np.array(mean_E),
        "F": np.array(mean_F),
        "G": np.array(mean_G),
    }


    print(
        "snapshots:",
        len(iterations)
    )

    print(
        "iterations:",
        iterations
    )

    print(
        "final L =",
        mean_L[-1]
    )

    print(
        "final c11 =",
        mean_c11[-1]
    )


# ============================================================
# EXPORT EXTRACTED DATA TO CSV
# ============================================================

csv_path = os.path.join(
    OUTPUT_DIR,
    "sign_selection_extracted_data.csv"
)


with open(
    csv_path,
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "run",
        "iteration",
        "mean_E",
        "mean_F",
        "mean_G",
        "mean_L",
        "mean_M",
        "mean_N",
        "mean_c11",
        "mean_c12",
        "mean_c22",
    ])

    for run in RUNS:

        d = all_runs[
            run["key"]
        ]

        for i in range(
            len(d["iterations"])
        ):

            writer.writerow([
                run["key"],
                d["iterations"][i],
                d["E"][i],
                d["F"][i],
                d["G"][i],
                d["L"][i],
                d["M"][i],
                d["N"][i],
                d["c11"][i],
                d["c12"][i],
                d["c22"][i],
            ])


print()
print(
    "Saved extracted data to:",
    csv_path
)


# ============================================================
# FIGURE 1
# MEAN L VS OPTIMIZER ITERATION
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.2, 5.2)
)


# Use line style as an additional distinction:
# solid = positive seed
# dashed = negative seed
for run in RUNS:

    d = all_runs[
        run["key"]
    ]

    linestyle = (
        "-"
        if "plus" in run["key"]
        else "--"
    )

    ax.plot(
        d["iterations"],
        d["L"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        linestyle=linestyle,
        label=run["label"]
    )


if SHOW_PREDICTED_CURVATURES:

    ax.axhline(
        BBAR_TARGET,
        linestyle=":",
        linewidth=1,
        alpha=0.55
    )

    ax.axhline(
        +CBAR_PREDICTED,
        linestyle=":",
        linewidth=1,
        alpha=0.35
    )

    ax.axhline(
        -CBAR_PREDICTED,
        linestyle=":",
        linewidth=1,
        alpha=0.35
    )


ax.axhline(
    0,
    linewidth=0.8,
    alpha=0.45
)

ax.set_xlabel(
    "Optimizer iteration"
)

ax.set_ylabel(
    r"Mean signed curvature $\langle L\rangle$"
)

ax.set_title(
    r"Curvature selection: $\bar b$ versus $\bar c$"
)

ax.legend(
    fontsize=9
)

ax.grid(
    alpha=0.2
)

fig.tight_layout()


path = os.path.join(
    OUTPUT_DIR,
    "01_L_vs_iteration.png"
)

fig.savefig(
    path,
    dpi=250
)

plt.close(fig)

print(
    "Saved:",
    path
)


# ============================================================
# FIGURE 2
# PHASE PORTRAIT: L VS c11
# ============================================================

fig, ax = plt.subplots(
    figsize=(7.2, 5.6)
)


for run in RUNS:

    d = all_runs[
        run["key"]
    ]

    linestyle = (
        "-"
        if "plus" in run["key"]
        else "--"
    )

    line, = ax.plot(
        d["L"],
        d["c11"],
        marker="o",
        markersize=4,
        linewidth=1.8,
        linestyle=linestyle,
        label=run["label"]
    )

    # Add a few arrows to show direction through minimization.
    color = line.get_color()

    for i in range(
        len(d["L"]) - 1
    ):

        ax.annotate(
            "",
            xy=(
                d["L"][i + 1],
                d["c11"][i + 1]
            ),
            xytext=(
                d["L"][i],
                d["c11"][i]
            ),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=0.8,
                alpha=0.6,
                shrinkA=5,
                shrinkB=5
            )
        )


ax.axvline(
    0,
    linewidth=0.8,
    alpha=0.4
)

ax.set_xlabel(
    r"Mean signed curvature $\langle L\rangle$"
)

ax.set_ylabel(
    r"Mean third-form component $\langle c_{11}\rangle$"
)

ax.set_title(
    r"Minimization trajectories in $(\langle L\rangle,\langle c_{11}\rangle)$"
)

ax.legend(
    fontsize=9
)

ax.grid(
    alpha=0.2
)

fig.tight_layout()


path = os.path.join(
    OUTPUT_DIR,
    "02_phase_L_vs_c11.png"
)

fig.savefig(
    path,
    dpi=250
)

plt.close(fig)

print(
    "Saved:",
    path
)


# ============================================================
# FIGURE 3
# FINAL SHAPES: 2 x 2 PANEL
# ============================================================

fig = plt.figure(
    figsize=(10, 8)
)


axes = []
all_final_xyz = []


for run in RUNS:

    d = all_runs[
        run["key"]
    ]

    ax = fig.add_subplot(
        2,
        2,
        1 + 2 * run["row"] + run["col"],
        projection="3d"
    )

    axes.append(ax)

    xyz = align_to_fixed_material_reference(
        d["nodes"][-1],
        d["material_uv"]
    )

    all_final_xyz.append(
        xyz
    )

    final_L = d["L"][-1]
    final_c11 = d["c11"][-1]

    title = (
        run["short_label"]
        + "\n"
        + rf"$\langle L\rangle={final_L:+.3f}$, "
        + rf"$\langle c_{{11}}\rangle={final_c11:.3f}$"
    )

    plot_two_sided_sheet(
        ax,
        xyz,
        d["triangles"],
        d["material_uv"],
        title=title
    )


set_axes_equal_and_common(
    axes,
    all_final_xyz
)


fig.suptitle(
    "Final relaxed shapes\n"
    r"blue = $+\partial_u r\times\partial_v r$, red = opposite material side",
    fontsize=13
)

fig.tight_layout(
    rect=[0, 0, 1, 0.93]
)


path = os.path.join(
    OUTPUT_DIR,
    "03_final_shapes_2x2.png"
)

fig.savefig(
    path,
    dpi=250
)

plt.close(fig)

print(
    "Saved:",
    path
)


# ============================================================
# FIGURE 4
# EVOLUTION OF ALL FOUR SHAPES
# ============================================================

# Four stages for each simulation.
TARGET_FRACTIONS = [
    0.0,
    1.0 / 3.0,
    2.0 / 3.0,
    1.0
]


selected_indices = {}


for run in RUNS:

    d = all_runs[
        run["key"]
    ]

    final_iter = d[
        "iterations"
    ][-1]

    indices = []

    for frac in TARGET_FRACTIONS:

        target_iter = (
            frac * final_iter
        )

        index = int(
            np.argmin(
                np.abs(
                    d["iterations"]
                    - target_iter
                )
            )
        )

        indices.append(index)

    # Remove accidental duplicate indices if a run had few snapshots.
    # For our current data there should be enough snapshots.
    selected_indices[
        run["key"]
    ] = indices


fig = plt.figure(
    figsize=(14, 12)
)


axes = []
all_sequence_xyz = []


for row, run in enumerate(RUNS):

    d = all_runs[
        run["key"]
    ]

    indices = selected_indices[
        run["key"]
    ]

    for col, idx in enumerate(indices):

        ax = fig.add_subplot(
            4,
            4,
            row * 4 + col + 1,
            projection="3d"
        )

        axes.append(ax)

        xyz = align_to_fixed_material_reference(
            d["nodes"][idx],
            d["material_uv"]
        )

        all_sequence_xyz.append(
            xyz
        )

        iteration = d[
            "iterations"
        ][idx]

        L_here = d[
            "L"
        ][idx]

        if col == 0:

            title = (
                run["short_label"]
                + "\n"
                + f"iter {iteration}"
                + "\n"
                + rf"$\langle L\rangle={L_here:+.3f}$"
            )

        else:

            title = (
                f"iter {iteration}"
                + "\n"
                + rf"$\langle L\rangle={L_here:+.3f}$"
            )

        plot_two_sided_sheet(
            ax,
            xyz,
            d["triangles"],
            d["material_uv"],
            title=title
        )


set_axes_equal_and_common(
    axes,
    all_sequence_xyz
)


fig.suptitle(
    "Shape evolution during minimization\n"
    r"blue = $+\partial_u r\times\partial_v r$, red = opposite material side",
    fontsize=14
)

fig.tight_layout(
    rect=[0, 0, 1, 0.96]
)


path = os.path.join(
    OUTPUT_DIR,
    "04_shape_evolution_4x4.png"
)

fig.savefig(
    path,
    dpi=250
)

plt.close(fig)

print(
    "Saved:",
    path
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 70)
print("DONE")
print("=" * 70)

print(
    "Created four figure options in:",
    OUTPUT_DIR
)

print()

for filename in [
    "01_L_vs_iteration.png",
    "02_phase_L_vs_c11.png",
    "03_final_shapes_2x2.png",
    "04_shape_evolution_4x4.png",
]:
    print(
        "  ",
        os.path.join(
            OUTPUT_DIR,
            filename
        )
    )