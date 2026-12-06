"""Write tests/bal_reference.hpp: values of torch-piazzi's BAL problems that the C++ port must reproduce.

- A tiny BAL problem, written here (2 cameras, 3 points, 5 observations: not one of BAL's), with its ambient
  starting vector, its residuals there, and the gradient of 0.5 |r|^2 with respect to the ambient vector, from
  torch-piazzi's functions of src/piazzi/benchmark/_bal.py. Its text is in the header, so that the test needs no
  download.
- SE3(side="left").plus and .minus of torch-piazzi's manifolds at a point off the identity.
- For each problem of piazzi.benchmark's "bal" family whose file is present: its sizes (cameras, points,
  observations, the degrees of freedom and the residuals), its title, its best known cost, its first four
  residuals and its cost at the start.

Run it with torch-piazzi installed, from a clone in local_sandbox/ (see AGENTS.md), after downloading the BAL files
(cmake -P scripts/download_bal.cmake), and point torch-piazzi at them so that it does not download them again:

    cd local_sandbox/torch-piazzi && uv sync
    PIAZZI_DATA_DIR=data/downloads uv run --project local_sandbox/torch-piazzi python scripts/bal_reference.py \
        > tests/bal_reference.hpp
"""

import bz2
import math
import subprocess
import sys

import numpy as np
import piazzi
import piazzi.benchmark as benchmark
import torch
from piazzi.benchmark import _bal

# BAL's format: header, observations (camera, point, x, y), then 9 values per camera and 3 per point, one per line.
TINY_CAMERAS = [
    [0.01, -0.02, 0.03, 0.1, -0.2, 0.3, 500.0, 1e-3, -2e-6],
    [-0.15, 0.08, -0.05, 1.5, 0.4, -0.6, 480.0, -5e-4, 1e-6],
]
TINY_POINTS = [[0.5, -0.3, -10.0], [-1.0, 0.8, -12.0], [2.0, 1.5, -9.0]]
TINY_OBSERVATIONS = [(0, 0, -25.0, 18.0), (0, 1, 40.5, -33.25), (0, 2, -98.0, -71.0), (1, 0, -12.0, 9.5),
                     (1, 2, -150.0, -60.0)]


def tiny_text() -> str:
    lines = [f"{len(TINY_CAMERAS)} {len(TINY_POINTS)} {len(TINY_OBSERVATIONS)}"]
    lines += [f"{c} {p}     {x:.6e} {y:.6e}" for c, p, x, y in TINY_OBSERVATIONS]
    lines += [f"{v:.16e}" for camera in TINY_CAMERAS for v in camera]
    lines += [f"{v:.16e}" for point in TINY_POINTS for v in point]
    return "\n".join(lines) + "\n"


def bytes_array(name: str, data: bytes) -> str:
    """A C++ array of bytes, twelve per line."""
    rows = ["    " + " ".join(f"0x{b:02x}," for b in data[i : i + 12]) for i in range(0, len(data), 12)]
    return f"inline constexpr std::array<unsigned char, {len(data)}> {name}{{\n" + "\n".join(rows) + "\n};\n"


def cpp(values) -> str:
    return "{" + ", ".join(f"{float(v)!r}" for v in values) + "}"


def wrap(name: str, values) -> str:
    """A C++ initialiser that cpplint accepts: one value per line."""
    body = "".join(f"    {float(v)!r},\n" for v in values)
    return f"inline const std::vector<double> {name}{{\n{body}}};\n"


def tiny() -> str:
    cameras = np.array(TINY_CAMERAS)
    points = np.array(TINY_POINTS)
    obs = np.array(TINY_OBSERVATIONS)
    ci, pi, uv = obs[:, 0].astype(int), obs[:, 1].astype(int), obs[:, 2:]
    x0 = _bal.initial_vector(cameras, points, torch.float64, "cpu")
    fun = _bal.make_residuals(ci, pi, uv, len(cameras), len(points))
    x = x0.clone().requires_grad_(True)
    r = fun(x)
    (0.5 * r.square().sum()).backward()
    text = tiny_text().encode()
    half = text.index(b"\n", len(text) // 2) + 1
    return (
        "// The tiny problem: a BAL file of 2 cameras, 3 points and 5 observations,\n"
        "// as text, compressed with bzip2, and as two bzip2 streams one after the\n"
        "// other (as pbzip2 writes), each of half the text.\n"
        f'inline constexpr std::string_view tiny_bal_text = R"({tiny_text()})";\n'
        + bytes_array("tiny_bal_bz2", bz2.compress(text))
        + bytes_array("tiny_bal_bz2_two_streams", bz2.compress(text[:half]) + bz2.compress(text[half:]))
        + wrap("tiny_x0", x0)
        + wrap("tiny_residuals", r.detach())
        + wrap("tiny_gradient", x.grad)
    )


def se3() -> str:
    manifold = piazzi.SE3(side="left")
    T = torch.eye(4, dtype=torch.float64)
    T[:3, :3] = piazzi.so3_exp(torch.tensor([0.3, -0.5, 0.8], dtype=torch.float64))
    T[:3, 3] = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    T = T.reshape(-1)
    delta = torch.tensor([0.05, -0.1, 0.2, 0.4, -0.3, 0.6], dtype=torch.float64)
    y = manifold.plus(T, delta)
    other = manifold.plus(T, torch.tensor([0.1, 0.2, -0.3, -0.2, 0.1, 0.25], dtype=torch.float64))
    return (
        "// SE3(side=\"left\"): plus(se3_x, se3_delta) and minus(se3_other, se3_x).\n"
        + wrap("se3_x", T)
        + wrap("se3_delta", delta)
        + wrap("se3_plus", y)
        + wrap("se3_other", other)
        + wrap("se3_minus", manifold.minus(other, T))
    )


def problems() -> str:
    entries = []
    for name in benchmark.list_problems("bal"):
        try:
            _bal.read_bal_data(name.removeprefix("bal."))
        except (OSError, ValueError) as err:
            print(f"{name}: skipped ({err})", file=sys.stderr)
            continue
        problem = benchmark.get_problem(name)
        meta = problem.metadata
        x0 = problem.starts[0]
        r = problem.fun(x0)
        cost = 0.5 * r.square().sum().item()
        nvar = problem.manifold.tangent_size(x0)
        assert math.isfinite(cost)
        title = problem.title.replace(": ", ":\"\n     \" ")  # split, to keep lines short
        entries.append(
            f'    {{"{name}",\n'
            f'     "{title}",\n'
            f'     {meta["n_cameras"]}, {meta["n_points"]}, {meta["n_observations"]}, {nvar}, {r.numel()},\n'
            f'     {meta["best_known_cost"]!r},\n'
            f"     {cpp(r[:2])[:-1]},\n      {cpp(r[2:4])[1:]},\n"
            f"     {cost!r}}},"
        )
    return (
        "struct BalReference {\n"
        "  std::string_view name;\n"
        "  std::string_view title;\n"
        "  int n_cameras;\n"
        "  int n_points;\n"
        "  int n_observations;\n"
        "  int nvar;\n"
        "  int m;\n"
        "  double best_known_cost;\n"
        "  std::array<double, 4> first_residuals;\n"
        "  double initial_cost;\n"
        "};\n\n"
        "// clang-format off\n"
        "inline const std::vector<BalReference> bal_reference{\n" + "\n".join(entries) + "\n};\n"
        "// clang-format on\n"
    )


def main():
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=piazzi.__path__[0], check=True
    ).stdout.strip()
    print(
        f"// Generated by scripts/bal_reference.py from torch-piazzi {commit}\n"
        f"// (torch {torch.__version__}): do not edit.\n"
        "#pragma once\n\n"
        "// NOLINTBEGIN\n\n"
        "#include <array>\n#include <string_view>\n#include <vector>\n\n"
        "namespace bal_reference_values {\n\n"
        + tiny()
        + "\n"
        + se3()
        + "\n"
        + problems()
        + "\n}  // namespace bal_reference_values\n\n// NOLINTEND"
    )


if __name__ == "__main__":
    main()
