import os
import numpy as np


root = "cbar_convergence_output"

cases = [
    "cbar_positive_convergence",
    "cbar_negative_convergence",
]


print()
print("SIGN-SELECTION RESULTS")
print("=" * 72)

print(
    f"{'case':30s}"
    f"{'L':>12s}"
    f"{'M':>12s}"
    f"{'N':>12s}"
    f"{'c11':>12s}"
)


for name in cases:

    run_dir = os.path.join(
        root,
        name
    )

    faces_file = os.path.join(
        run_dir,
        f"{name}_Faces"
    )

    forms_file = (
        faces_file + ".EFGLMN"
    )


    faces = np.loadtxt(
        faces_file,
        skiprows=1,
        dtype=int
    )

    forms = np.loadtxt(
        forms_file
    )

    nfaces = len(faces)

    final = forms[
        -nfaces:, :
    ]


    # Interior faces only
    interior = np.all(
        faces[:, 7:10] >= 0,
        axis=1
    )

    f = final[interior]


    L = np.mean(f[:, 6])
    M = np.mean(f[:, 7])
    N = np.mean(f[:, 8])

    c11 = np.mean(f[:, 9])


    print(
        f"{name:30s}"
        f"{L:12.6f}"
        f"{M:12.6f}"
        f"{N:12.6f}"
        f"{c11:12.6f}"
    )