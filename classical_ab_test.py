from generate_inputs import create_input_files, make_in_file
import os

# ------------------------------------------------------------
# Classical abar + bbar test
#
# abar = I
# bbar = [[1,0],
#         [0,0]]
#
# Expected stress-free shape:
# cylinder of radius R = 1, bending in the u direction.
# ------------------------------------------------------------

sim_name = "classical_ab_test"
output_dir = "classical_ab_output"

os.makedirs(output_dir, exist_ok=True)

domain_params = (-0.75, 0.75, -0.5, 0.5)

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

    # Optimization
    "loops": 1000,
    "save_every": 100,

    # --------------------------------------------------------
    # Classical reference first fundamental form
    # --------------------------------------------------------
    "abar": [
        "1", "0",
        "0", "1"
    ],

    # --------------------------------------------------------
    # Classical reference second fundamental form
    #
    # Preferred curvature kappa = +1 in u direction.
    # --------------------------------------------------------
    "bbar": [
        "1", "0",
        "0", "0"
    ],

    # --------------------------------------------------------
    # Third-form energy completely OFF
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

    # Use a somewhat thicker sheet for this first demonstration
    # so the bending forces are numerically easy to see.
    "thickness": "0.1",
    "E": "1.0",
    "nu": "0.3",

    # --------------------------------------------------------
    # Initial state:
    # exact cylinder with kappa0 = 0.15.
    #
    # r(u,v) =
    # ( sin(k u)/k,
    #   v,
    #   (1-cos(k u))/k )
    #
    # This has a = I exactly in the continuum.
    # --------------------------------------------------------
    "pos0": [
        "sin(0.15*u)/0.15",
        "v",
        "(1-cos(0.15*u))/0.15"
    ],

    # --------------------------------------------------------
    # Connection energy completely OFF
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
print("Created classical abar-bbar simulation.")
print("Vertices:", vertices_file)
print("Faces:   ", faces_file)
print("Input:   ", input_file)
print()
print("Run with:")
print(f"./RunShell < {input_file}")