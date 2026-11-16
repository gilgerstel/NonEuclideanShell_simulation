from generate_inputs import create_input_files, make_in_file

import os
import shutil
import subprocess
import csv
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

thicknesses = [0.02]

root_dir = "thickness_sweep_output"

domain_params = (-0.6, 0.6, -0.6, 0.6)

max_area = 0.01

loops = 3000
save_every = 300

os.makedirs(root_dir, exist_ok=True)


# ============================================================
# 1. CREATE ONE MESH ONLY
#
# Every thickness must use exactly the same triangulation.
# Otherwise mesh-to-mesh differences could contaminate the
# comparison.
# ============================================================

base_dir = os.path.join(root_dir, "base_mesh")

os.makedirs(base_dir, exist_ok=True)

base_name = "base"

create_input_files(
    sim_name=base_name,
    output_dir=base_dir,
    domain_params=domain_params,
    max_area=max_area,
    tols=(0.0, 0.0)
)

base_vertices = os.path.join(
    base_dir,
    f"{base_name}_Vertices"
)

base_faces = os.path.join(
    base_dir,
    f"{base_name}_Faces"
)


# ============================================================
# HELPER
# ============================================================

def h_label(h):
    return str(h).replace(".", "p")


# ============================================================
# 2. GENERATE AND RUN EACH THICKNESS
# ============================================================

run_info = []


for h in thicknesses:

    label = h_label(h)

    sim_name = f"incompatible_h_{label}"

    run_dir = os.path.join(
        root_dir,
        f"h_{label}"
    )

    os.makedirs(
        run_dir,
        exist_ok=True
    )

    vertices_file = os.path.join(
        run_dir,
        f"{sim_name}_Vertices"
    )

    faces_file = os.path.join(
        run_dir,
        f"{sim_name}_Faces"
    )

    # --------------------------------------------------------
    # Copy EXACTLY the same mesh into every run directory.
    # --------------------------------------------------------

    shutil.copy2(
        base_vertices,
        vertices_file
    )

    shutil.copy2(
        base_faces,
        faces_file
    )


    # --------------------------------------------------------
    # Physics
    # --------------------------------------------------------

    params = {

        "vertices_file": vertices_file,
        "faces_file": faces_file,

        "loops": loops,
        "save_every": save_every,


        # Flat reference metric
        "abar": [
            "1", "0",
            "0", "1"
        ],


        # Spherical preferred second fundamental form
        #
        # This is incompatible with abar = I.
        "bbar": [
            "1", "0",
            "0", "1"
        ],


        # Third-form energy OFF
        "cbar": [
            "0", "0",
            "0", "0"
        ],

        "c_prefactor": "0",

        "K1111": "0",
        "K1112": "0",
        "K1122": "0",
        "K1212": "0",
        "K1222": "0",
        "K2222": "0",


        # Only this quantity changes in the sweep
        "thickness": str(h),

        "E": "1.0",
        "nu": "0.3",


        # Same shallow dome initial condition for all h
        "pos0": [
            "u",
            "v",
            "0.075*(u*u+v*v)"
        ],


        # Connection energy OFF
        "eta": "0",
        "lambdaG": "0",
        "muG": "0",

        "gamma": [
            [
                ["0", "0"],
                ["0", "0"]
            ],
            [
                ["0", "0"],
                ["0", "0"]
            ]
        ],


        "thickness_adjust": "1",
        "metric_adjust": "1",
        "connection_adjust": "1",

        "restart": 0,
    }


    input_file = make_in_file(
        params=params,
        output_dir=run_dir,
        sim_name=sim_name
    )


    print()
    print("=" * 70)
    print(f"RUNNING h = {h}")
    print("=" * 70)
    print()


    # --------------------------------------------------------
    # Run RunShell while showing its output in Terminal.
    # Also save the terminal output in a log file.
    # --------------------------------------------------------

    log_file = os.path.join(
        run_dir,
        "RunShell.log"
    )

    with open(input_file, "r") as fin, \
         open(log_file, "w") as flog:

        process = subprocess.Popen(
            ["./RunShell"],
            stdin=fin,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )

        for line in process.stdout:
            print(line, end="")
            flog.write(line)

        return_code = process.wait()


    if return_code != 0:
        raise RuntimeError(
            f"RunShell failed for h={h}"
        )


    run_info.append(
        {
            "h": h,
            "sim_name": sim_name,
            "run_dir": run_dir,
            "vertices_file": vertices_file,
            "faces_file": faces_file,
        }
    )


# ============================================================
# 3. ANALYZE FINAL STATES
# ============================================================

summary = []


for info in run_info:

    h = info["h"]

    vertices_file = info["vertices_file"]
    faces_file = info["faces_file"]

    node_history_file = (
        vertices_file + ".dat"
    )

    forms_file = (
        faces_file + ".EFGLMN"
    )


    # --------------------------------------------------------
    # Read mesh
    # --------------------------------------------------------

    vertices = np.loadtxt(
        vertices_file,
        skiprows=1
    )

    faces = np.loadtxt(
        faces_file,
        skiprows=1,
        dtype=int
    )

    nfaces = len(faces)


    # --------------------------------------------------------
    # Final node positions
    # --------------------------------------------------------

    history = np.loadtxt(
        node_history_file
    )

    final_counter = int(
        np.max(history[:, 4])
    )

    final_rows = history[
        history[:, 4] == final_counter
    ]

    final_rows = final_rows[
        np.argsort(final_rows[:, 0])
    ]

    X = final_rows[:, 1]
    Y = final_rows[:, 2]
    Z = final_rows[:, 3]


    # --------------------------------------------------------
    # Final forms
    # --------------------------------------------------------

    forms = np.loadtxt(
        forms_file
    )

    final_forms = forms[
        -nfaces:, :
    ]


    # --------------------------------------------------------
    # Energies
    #
    # EFGLMN columns:
    #
    # 16 Es
    # 17 Eb
    # 18 Ec
    # 19 Eg
    #
    # Python uses zero-based indexing.
    # --------------------------------------------------------

    Es = np.sum(
        final_forms[:, 16]
    )

    Eb = np.sum(
        final_forms[:, 17]
    )

    Ec = np.sum(
        final_forms[:, 18]
    )

    Eg = np.sum(
        final_forms[:, 19]
    )

    Etot = Es + Eb + Ec + Eg


    # --------------------------------------------------------
    # Interior faces only for geometric statistics.
    # --------------------------------------------------------

    interior = np.all(
        faces[:, 7:10] >= 0,
        axis=1
    )

    f = final_forms[
        interior
    ]


    # First fundamental form
    E = f[:, 3]
    F = f[:, 4]
    G = f[:, 5]


    # Second fundamental form
    L = f[:, 6]
    M = f[:, 7]
    N = f[:, 8]


    # --------------------------------------------------------
    # Gaussian curvature
    #
    # K = det(b) / det(a)
    # --------------------------------------------------------

    det_a = E*G - F*F

    det_b = L*N - M*M

    K = det_b / det_a


    # --------------------------------------------------------
    # Metric mismatch from abar = I
    #
    # Frobenius-type measure:
    #
    # sqrt[(E-1)^2 + 2F^2 + (G-1)^2]
    # --------------------------------------------------------

    metric_error = np.sqrt(
        (E - 1.0)**2
        + 2.0*F**2
        + (G - 1.0)**2
    )


    # --------------------------------------------------------
    # Principal curvatures
    #
    # Eigenvalues of a^{-1} b
    # --------------------------------------------------------

    kappa1 = []
    kappa2 = []


    for Ei, Fi, Gi, Li, Mi, Ni in zip(
        E, F, G, L, M, N
    ):

        a = np.array([
            [Ei, Fi],
            [Fi, Gi]
        ])

        b = np.array([
            [Li, Mi],
            [Mi, Ni]
        ])

        S = np.linalg.solve(
            a,
            b
        )

        eig = np.linalg.eigvals(
            S
        ).real

        eig = np.sort(eig)[::-1]

        kappa1.append(eig[0])
        kappa2.append(eig[1])


    kappa1 = np.array(kappa1)
    kappa2 = np.array(kappa2)


    result = {

        "h": h,

        "Etot": Etot,
        "Es": Es,
        "Eb": Eb,

        "Es_fraction": Es / Etot,
        "Eb_fraction": Eb / Etot,

        "Es_over_h": Es / h,
        "Eb_over_h3": Eb / h**3,

        "metric_error": np.mean(
            metric_error
        ),

        "Emean": np.mean(E),
        "Fmean": np.mean(F),
        "Gmean": np.mean(G),

        "Lmean": np.mean(L),
        "Mmean": np.mean(M),
        "Nmean": np.mean(N),

        "Kmean": np.mean(K),
        "Kmedian": np.median(K),

        "kappa1": np.mean(kappa1),
        "kappa2": np.mean(kappa2),

        "X": X,
        "Y": Y,
        "Z": Z,

        "triangles": faces[:, 1:4],
    }


    summary.append(result)


# Sort from thin to thick for plots
summary.sort(
    key=lambda r: r["h"]
)


# ============================================================
# 4. PRINT SUMMARY
# ============================================================

print()
print()
print("=" * 95)
print("THICKNESS SWEEP SUMMARY")
print("=" * 95)

print()

header = (
    f"{'h':>7} "
    f"{'Etotal':>13} "
    f"{'Es':>13} "
    f"{'Eb':>13} "
    f"{'metric err':>13} "
    f"{'k1':>10} "
    f"{'k2':>10} "
    f"{'K':>10}"
)

print(header)

print("-" * len(header))


for r in summary:

    print(
        f"{r['h']:7.3f} "
        f"{r['Etot']:13.6e} "
        f"{r['Es']:13.6e} "
        f"{r['Eb']:13.6e} "
        f"{r['metric_error']:13.6e} "
        f"{r['kappa1']:10.5f} "
        f"{r['kappa2']:10.5f} "
        f"{r['Kmean']:10.5f}"
    )


# ============================================================
# 5. SAVE CSV
# ============================================================

csv_file = os.path.join(
    root_dir,
    "thickness_sweep_summary.csv"
)


with open(
    csv_file,
    "w",
    newline=""
) as fcsv:

    writer = csv.writer(
        fcsv
    )

    writer.writerow([
        "h",
        "Etotal",
        "Es",
        "Eb",
        "Es_fraction",
        "Eb_fraction",
        "Es_over_h",
        "Eb_over_h3",
        "metric_error",
        "E_mean",
        "F_mean",
        "G_mean",
        "L_mean",
        "M_mean",
        "N_mean",
        "kappa1_mean",
        "kappa2_mean",
        "K_mean",
        "K_median",
    ])


    for r in summary:

        writer.writerow([
            r["h"],
            r["Etot"],
            r["Es"],
            r["Eb"],
            r["Es_fraction"],
            r["Eb_fraction"],
            r["Es_over_h"],
            r["Eb_over_h3"],
            r["metric_error"],
            r["Emean"],
            r["Fmean"],
            r["Gmean"],
            r["Lmean"],
            r["Mmean"],
            r["Nmean"],
            r["kappa1"],
            r["kappa2"],
            r["Kmean"],
            r["Kmedian"],
        ])


print()
print("Saved summary:")
print(csv_file)


# ============================================================
# 6. PLOT: PRINCIPAL CURVATURES + GAUSSIAN CURVATURE
# ============================================================

hs = np.array([
    r["h"]
    for r in summary
])

k1 = np.array([
    r["kappa1"]
    for r in summary
])

k2 = np.array([
    r["kappa2"]
    for r in summary
])

Ks = np.array([
    r["Kmean"]
    for r in summary
])


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    hs,
    k1,
    marker="o",
    label=r"$\langle\kappa_1\rangle$"
)

plt.plot(
    hs,
    k2,
    marker="o",
    label=r"$\langle\kappa_2\rangle$"
)

plt.plot(
    hs,
    Ks,
    marker="o",
    label=r"$\langle K\rangle$"
)

plt.axhline(
    1.0,
    linestyle="--",
    label="reference value = 1"
)

plt.xlabel(
    "Thickness h"
)

plt.ylabel(
    "Curvature"
)

plt.title(
    r"Incompatible $\bar a$-$\bar b$ shell: realized curvature"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        root_dir,
        "curvature_vs_thickness.png"
    ),
    dpi=200
)


# ============================================================
# 7. PLOT: METRIC ERROR
# ============================================================

metric_error = np.array([
    r["metric_error"]
    for r in summary
])


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    hs,
    metric_error,
    marker="o"
)

plt.xlabel(
    "Thickness h"
)

plt.ylabel(
    r"Mean $\|a-\bar a\|$"
)

plt.title(
    "Metric deviation vs thickness"
)

plt.yscale(
    "log"
)

plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        root_dir,
        "metric_error_vs_thickness.png"
    ),
    dpi=200
)


# ============================================================
# 8. PLOT: ENERGY PARTITION
# ============================================================

Es_fraction = np.array([
    r["Es_fraction"]
    for r in summary
])

Eb_fraction = np.array([
    r["Eb_fraction"]
    for r in summary
])


plt.figure(
    figsize=(8, 5)
)

plt.plot(
    hs,
    Es_fraction,
    marker="o",
    label=r"$E_s/E$"
)

plt.plot(
    hs,
    Eb_fraction,
    marker="o",
    label=r"$E_b/E$"
)

plt.xlabel(
    "Thickness h"
)

plt.ylabel(
    "Fraction of final energy"
)

plt.title(
    "Final energy partition"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    os.path.join(
        root_dir,
        "energy_partition_vs_thickness.png"
    ),
    dpi=200
)


# ============================================================
# 9. PLOT FINAL SHAPES
# ============================================================

fig = plt.figure(
    figsize=(12, 10)
)


for i, r in enumerate(summary):

    ax = fig.add_subplot(
        2,
        2,
        i + 1,
        projection="3d"
    )

    ax.plot_trisurf(
        r["X"],
        r["Y"],
        r["Z"],
        triangles=r["triangles"],
        linewidth=0.2,
        edgecolor="k",
        alpha=0.9
    )

    ax.set_title(
        f"h = {r['h']}"
    )

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")


plt.tight_layout()

plt.savefig(
    os.path.join(
        root_dir,
        "final_shapes_vs_thickness.png"
    ),
    dpi=200
)


print()
print("Saved plots in:")
print(root_dir)
print()

plt.show()