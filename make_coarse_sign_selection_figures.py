"""Plot matched coarse-to-fine sign-selection runs. Run from repository root.
The coarse snapshots contain positions and energies only, not fundamental forms.
Do not assign artificial iteration numbers or estimate missing curvature data.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

OUTPUT_DIR = Path("sign_selection_figures_coarse")
RUNS = [
    ("bbar_coarse_output", "bbar_positive_initial", r"$\bar b$, + seed", +0.3),
    ("bbar_coarse_output", "bbar_negative_initial", r"$\bar b$, - seed", -0.3),
    ("cbar_coarse_output", "cbar_positive_flat_start", r"$\bar c$, + seed", +0.3),
    ("cbar_coarse_output", "cbar_negative_flat_start", r"$\bar c$, - seed", -0.3),
]
STAGES = ["Initial", "Cubic modes", "Quintic modes", "Full BFGS2"]
VISUAL_HALF_THICKNESS = 0.015
TOP_COLOR = "cornflowerblue"
BOTTOM_COLOR = "lightcoral"
VIEW_ELEVATION = 24
VIEW_AZIMUTH = -55
SHOW_MESH_EDGES = True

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



def ordered_nodes(rows, column, n, path):
    rows = rows[np.argsort(rows[:, column])]
    if len(rows) != n or not np.array_equal(rows[:, column], np.arange(n)):
        raise ValueError(f"{path}: unexpected node numbering or incomplete snapshot")
    return rows


def load_run(root, name, label, seed):
    folder = Path(root) / name
    vertices = folder / f"{name}_Vertices"
    faces_path = folder / f"{name}_Faces"
    vertex_data = np.loadtxt(vertices, skiprows=1, ndmin=2)
    n = len(vertex_data)
    # C++ uses vertex file row order. Generated meshes use consecutive IDs.
    if not np.array_equal(vertex_data[:, 0], np.arange(n)):
        raise ValueError(f"{vertices}: expected consecutive row-ordered node IDs")
    if not np.all(vertex_data[:, 3] == -2):
        raise ValueError(f"{vertices}: expected all nodes free")
    uv = vertex_data[:, 1:3]
    faces = np.loadtxt(faces_path, skiprows=1, dtype=int, ndmin=2)
    triangles = faces[:, 1:4]
    if np.any(triangles < 0) or np.any(triangles >= n):
        raise ValueError(f"{faces_path}: invalid vertex indices")
    interior = np.all(faces[:, 7:10] >= 0, axis=1)
    if not np.any(interior):
        raise ValueError(f"{faces_path}: no interior faces")

    coarse_path = Path(str(vertices) + ".coarse")
    coarse = np.loadtxt(coarse_path, ndmin=2)
    if coarse.shape[1] != 6 or not np.array_equal(np.unique(coarse[:,0]), [0, 1, 2]):
        raise ValueError(f"{coarse_path}: expected three stages, each with six columns")
    xyz, energies = [], []
    for stage in range(3):
        rows = ordered_nodes(coarse[coarse[:, 0] == stage], 1, n, coarse_path)
        if not np.allclose(rows[:, 5], rows[0, 5], rtol=1e-12, atol=0):
            raise ValueError(f"{coarse_path}: inconsistent stage energy")
        xyz.append(rows[:, 2:5])
        energies.append(rows[0, 5])

    node_path = Path(str(vertices) + ".dat")
    nodes = np.loadtxt(node_path, ndmin=2)
    last = ordered_nodes(nodes[nodes[:,4] == np.max(nodes[:,4])], 0, n, node_path)
    xyz.append(last[:, 1:4])
    forms_path = Path(str(faces_path) + ".EFGLMN")
    forms = np.loadtxt(forms_path, ndmin=2)
    if len(forms) % len(faces) or forms.shape[1] < 12:
        raise ValueError(f"{forms_path}: incomplete or unexpected forms data")
    if len(forms) // len(faces) != len(np.unique(nodes[:,4])):
        raise ValueError(f"{forms_path}: geometry and form snapshot counts differ")
    final_forms = forms[-len(faces):]
    if not np.array_equal(final_forms[:, 0], faces[:, 0]):
        raise ValueError(f"{forms_path}: face order mismatch")
    mean = np.mean(final_forms[interior, 3:12], axis=0)

    energy_path = Path(str(vertices) + ".energy")
    records = [line.split() for line in energy_path.read_text().splitlines() if line.strip()]
    if not records or len(records[-1]) != 7:
        raise ValueError(f"{energy_path}: no final seven-column energy record")
    energies.append(float(records[-1][1]))
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(mean)) or any(not np.all(np.isfinite(a)) for a in xyz):
        raise ValueError(f"{folder}: nonfinite results")
    return dict(name=name, label=label, seed=seed, uv=uv, triangles=triangles,
                xyz=[align_to_fixed_material_reference(a,uv) for a in xyz],
                energy=np.array(energies), mean=mean)


def save(fig, filename):
    path=OUTPUT_DIR / filename
    fig.savefig(path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("Saved:",path)


def main():
    runs=[load_run(*entry) for entry in RUNS]
    OUTPUT_DIR.mkdir(exist_ok=True)
    common_xyz=[a for run in runs for a in run["xyz"]]
    # The same successful rendering convention and scale for all panels.
    fig=plt.figure(figsize=(14,12))
    axes=[]
    for row,run in enumerate(runs):
        for col,stage in enumerate(STAGES):
            ax=fig.add_subplot(4,4,row*4+col+1,projection="3d")
            axes.append(ax)
            title=stage+"\n"+rf"$E={run['energy'][col]*1e5:.4f}\times10^{{-5}}$"
            if col==0:
                title=run["label"]+"\n"+title+"\n"+rf"$\kappa_0={run['seed']:+.1f}$"
            elif col==3:
                title+="\n"+rf"$\langle L\rangle={run['mean'][3]:+.3f}$"
            plot_two_sided_sheet(ax,run["xyz"][col],run["triangles"],run["uv"],title=title)
    set_axes_equal_and_common(axes,common_xyz)
    fig.suptitle("Shape evolution: coarse-to-fine optimization\n"
                 r"Blue = $+\partial_u r\times\partial_v r$; red = opposite material side",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.94])
    save(fig,"01_shape_evolution_4x4.png")

    fig=plt.figure(figsize=(10,8))
    axes=[]
    for i,run in enumerate(runs):
        ax=fig.add_subplot(2,2,i+1,projection="3d")
        axes.append(ax)
        title=run["label"]+"\n"+rf"$\langle L\rangle={run['mean'][3]:+.3f}$, $\langle c_{{11}}\rangle={run['mean'][6]:.3f}$"
        plot_two_sided_sheet(ax,run["xyz"][-1],run["triangles"],run["uv"],title=title)
    set_axes_equal_and_common(axes,common_xyz)
    fig.suptitle("Final relaxed shapes\n"
                 r"Blue = $+\partial_u r\times\partial_v r$; red = opposite material side",fontsize=14)
    fig.tight_layout(rect=[0,0,1,.92])
    save(fig,"02_final_shapes_2x2.png")

    fig,ax=plt.subplots(figsize=(8,5))
    for i,run in enumerate(runs):
        ax.plot(range(4),run["energy"],marker="o",linestyle="-" if i%2==0 else "--",
                label=run["label"])
    ax.set_xticks(range(4),STAGES)
    ax.set_ylabel("Total elastic energy")
    ax.set_xlabel("Optimization stage (not iteration count)")
    ax.set_title("Energy at the end of each optimization stage")
    ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    ax.grid(alpha=.2)
    ax.legend()
    fig.tight_layout()
    save(fig,"03_energy_by_stage.png")

    with (OUTPUT_DIR/"stage_energies.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["run","stage","energy"])
        for run in runs:
            for stage,e in zip(STAGES,run["energy"]): writer.writerow([run["name"],stage,e])
    with (OUTPUT_DIR/"final_forms.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["run","initial_curvature","energy","E","F","G","L","M","N","c11","c12","c22"])
        for run in runs:
            writer.writerow([run["name"],run["seed"],run["energy"][-1],*run["mean"]])
    print("\nFINAL FORMS (interior face means)")
    print(f"{'run':32s} {'L':>12s} {'M':>12s} {'N':>12s} {'c11':>12s} {'energy':>15s}")
    for run in runs:
        L,M,N,c11=run["mean"][3:7]
        print(f"{run['name']:32s} {L:+12.6f} {M:+12.6f} {N:+12.6f} {c11:12.6f} {run['energy'][-1]:15.9e}")

if __name__=="__main__":
    main()
