from generate_inputs import create_input_files, make_in_file
import os


# ------------------------------------------------------------
# Incompatible abar + bbar test
#
# abar = I
#
# bbar = [[1,0],
#         [0,1]]
#
# abar is intrinsically flat: K = 0
# bbar would correspond locally to K = 1.
#
# Therefore abar and bbar cannot be realized simultaneously.
# ------------------------------------------------------------

sim_name = "thin_cylinder_seed"
output_dir = "thin_cylinder_seed_output"

os.makedirs(output_dir, exist_ok=True)


# Square sheet
domain_params = (-0.6, 0.6, -0.6, 0.6)


create_input_files(
    sim_name=sim_name,
    output_dir=output_dir,
    domain_params=domain_params,
    max_area=0.01,
    tols=(0.0, 0.0)
)


vertices_file = os.path.join(
    output_dir,
    f"{sim_name}_Vertices"
)

faces_file = os.path.join(
    output_dir,
    f"{sim_name}_Faces"
)


params = {

    "vertices_file": vertices_file,
    "faces_file": faces_file,

    # --------------------------------------------------------
    # Optimization
    # --------------------------------------------------------

    "loops": 1000,
    "save_every": 100,


    # --------------------------------------------------------
    # Reference metric: flat Euclidean metric
    # --------------------------------------------------------

    "abar": [
        "1", "0",
        "0", "1"
    ],


    # --------------------------------------------------------
    # Reference second fundamental form:
    # wants curvature 1 in BOTH directions
    # --------------------------------------------------------

    "bbar": [
        "1", "0",
        "0", "1"
    ],


    # --------------------------------------------------------
    # Third fundamental form OFF
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Material
    # --------------------------------------------------------

    "thickness": "0.02",
    "E": "1.0",
    "nu": "0.3",


    # --------------------------------------------------------
    # Initial state:
    #
    # A very shallow dome.
    #
    # z = 0.075 (u^2 + v^2)
    #
    # Near the center this has roughly
    # k1 ~ k2 ~ 0.15.
    #
    # We deliberately do NOT start at the desired curvature.
    # --------------------------------------------------------

    "pos0": [
        "sin(1.3*u)/1.3",
        "v",
        "(1-cos(1.3*u))/1.3"
    ],


    # --------------------------------------------------------
    # Connection energy OFF
    # --------------------------------------------------------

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
    output_dir=output_dir,
    sim_name=sim_name
)


print()
print("Created incompatible abar-bbar simulation.")
print("Vertices:", vertices_file)
print("Faces:   ", faces_file)
print("Input:   ", input_file)

print()
print("Run with:")
print(f"./RunShell < {input_file}")