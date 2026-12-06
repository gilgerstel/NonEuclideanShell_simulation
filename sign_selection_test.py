from generate_inputs import create_input_files, make_in_file

import os
import shutil


# ============================================================
# SIGN-SELECTION TEST
#
# Compare:
#
#   1. bbar = diag(1,0)
#   2. cbar = diag(1,0)
#
# Starting from both +kappa and -kappa cylinders.
# ============================================================


root_dir = "sign_selection_output"

os.makedirs(root_dir, exist_ok=True)


# ------------------------------------------------------------
# Geometry / material
# ------------------------------------------------------------

domain_params = (
    -0.75, 0.75,
    -0.5, 0.5
)

max_area = 0.01

h = 0.1
Y = 1.0
nu = 0.3

kappa_initial = 0.30

loops = 1500
save_every = 150


# ------------------------------------------------------------
# c-energy strength
#
# For h=0.1, Y=1, nu=0.3:
#
# B = Y h^3 / [24(1-nu^2)]
#   ~ 4.58e-5
#
# Choosing C = 5e-4 predicts
#
# kappa* ~ +/-0.977
# ------------------------------------------------------------

c_prefactor = 5.0e-4


# ============================================================
# CREATE ONE COMMON MESH
# ============================================================

mesh_dir = os.path.join(
    root_dir,
    "mesh"
)

os.makedirs(
    mesh_dir,
    exist_ok=True
)

mesh_name = "common_mesh"


create_input_files(
    sim_name=mesh_name,
    output_dir=mesh_dir,
    domain_params=domain_params,
    max_area=max_area,
    tols=(0.0, 0.0)
)


base_vertices = os.path.join(
    mesh_dir,
    f"{mesh_name}_Vertices"
)

base_faces = os.path.join(
    mesh_dir,
    f"{mesh_name}_Faces"
)


# ============================================================
# HELPER: signed cylinder
# ============================================================

def cylinder_position(kappa):

    k = str(kappa)

    return [
        f"sin(({k})*u)/({k})",
        "v",
        f"(1-cos(({k})*u))/({k})"
    ]


# ============================================================
# FOUR CASES
# ============================================================

cases = [

    # --------------------------------------------------------
    # Classical bbar memory
    # --------------------------------------------------------

    {
        "name": "bbar_positive_initial",
        "kind": "bbar",
        "kappa_initial": +kappa_initial,
    },

    {
        "name": "bbar_negative_initial",
        "kind": "bbar",
        "kappa_initial": -kappa_initial,
    },


    # --------------------------------------------------------
    # cbar memory
    # --------------------------------------------------------

    {
        "name": "cbar_positive_initial",
        "kind": "cbar",
        "kappa_initial": +kappa_initial,
    },

    {
        "name": "cbar_negative_initial",
        "kind": "cbar",
        "kappa_initial": -kappa_initial,
    },
]


for case in cases:

    sim_name = case["name"]

    run_dir = os.path.join(
        root_dir,
        sim_name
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


    # Use exactly the same triangulation in all four tests.
    shutil.copy2(
        base_vertices,
        vertices_file
    )

    shutil.copy2(
        base_faces,
        faces_file
    )


    # --------------------------------------------------------
    # Select reference memory
    # --------------------------------------------------------

    if case["kind"] == "bbar":

        bbar = [
            "1", "0",
            "0", "0"
        ]

        cbar = [
            "0", "0",
            "0", "0"
        ]

        cpref = "0"

        K1111 = "0"
        K1112 = "0"
        K1122 = "0"
        K1212 = "0"
        K1222 = "0"
        K2222 = "0"


    elif case["kind"] == "cbar":

        bbar = [
            "0", "0",
            "0", "0"
        ]

        cbar = [
            "1", "0",
            "0", "0"
        ]

        cpref = str(c_prefactor)

        # Positive-definite diagonal c-stiffness.
        #
        # Along the desired cylinder only K1111 matters,
        # but the other diagonal entries suppress unwanted
        # c12 and c22 modes.
        K1111 = "1"
        K1112 = "0"
        K1122 = "0"
        K1212 = "1"
        K1222 = "0"
        K2222 = "1"


    params = {

        "vertices_file": vertices_file,
        "faces_file": faces_file,

        "loops": loops,
        "save_every": save_every,


        # ----------------------------------------------------
        # Flat reference metric
        # ----------------------------------------------------

        "abar": [
            "1", "0",
            "0", "1"
        ],


        "bbar": bbar,

        "cbar": cbar,


        "c_prefactor": cpref,

        "K1111": K1111,
        "K1112": K1112,
        "K1122": K1122,
        "K1212": K1212,
        "K1222": K1222,
        "K2222": K2222,


        # ----------------------------------------------------
        # Material
        # ----------------------------------------------------

        "thickness": str(h),
        "E": str(Y),
        "nu": str(nu),


        # ----------------------------------------------------
        # Initial signed cylinder
        # ----------------------------------------------------

        "pos0": cylinder_position(
            case["kappa_initial"]
        ),


        # ----------------------------------------------------
        # Connection energy OFF
        # ----------------------------------------------------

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
    print(sim_name)
    print("=" * 70)

    print(
        "initial kappa =",
        case["kappa_initial"]
    )

    print(
        "input:",
        input_file
    )


print()
print("Created all four sign-selection tests.")
print()