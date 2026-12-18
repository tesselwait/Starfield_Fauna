"""Map softmax confusion with weighted metric multidimensional scaling (MDS).

Install: python -m pip install numpy matplotlib
Run:     python softmax_map.py distribution.txt --show
Errors:  python softmax_map.py distribution.txt --errors-only --output errors

The default includes every record supplied. An errors-only file estimates how
the model distributes probability GIVEN a mistake, not the overall error rate.
Use unrounded percentages if available. Printed zeros lose weak associations.
"""
import argparse
import csv
from pathlib import Path
import re
import sys
import os

import numpy as np
import matplotlib.pyplot as plt

HEADER = re.compile(r"(.+?)\s+-{3,}\s*$")
IMAGE = re.compile(r"(.+?),\s*Prediction:\s*(.+)$", re.I)
SCORE = re.compile(r"([^,:]+):\s*([0-9.]+(?:[eE][+-]?\d+)?)\s*%")


def records(path):
    """Stream one image at a time, including the final unterminated record."""
    truth = prediction = None
    scores = {}
    start = 0
    with path.open(encoding="utf-8-sig") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.strip()
            if not line:
                continue
            header, image = HEADER.fullmatch(line), IMAGE.fullmatch(line)
            if header or image:
                if prediction is not None:
                    yield start, truth, prediction, scores
                    prediction, scores = None, {}
                if header:
                    truth = header[1].replace("\\", "/").rstrip("/").split("/")[-1]
                else:
                    if not truth:
                        raise ValueError(f"Line {number} has no category heading")
                    prediction, start = image[2].strip(), number
            elif prediction is not None and (":" in line or "%" in line):
                # The sample prefixes each continuation line with a dash.
                for field in line.lstrip("-").strip().rstrip(",").split(","):
                    match = SCORE.fullmatch(field.strip())
                    if not match:
                        raise ValueError(f"Line {number}, invalid score {field!r}")
                    name, value = match[1].strip(), float(match[2])
                    if name in scores or not 0 <= value <= 100:
                        raise ValueError(f"Line {number}, duplicate or invalid {name}")
                    scores[name] = value
    if prediction is not None:
        yield start, truth, prediction, scores


def summarize(path, errors_only, classes):
    names = []
    for line, truth, prediction, scores in records(path):
        if len(scores) != classes:
            raise ValueError(f"Image at line {line} has {len(scores)} scores, expected {classes}")
        if not names:
            names = list(scores)
            index = {name: i for i, name in enumerate(names)}
            totals = np.zeros((classes, classes))
            counts = np.zeros(classes, dtype=int)
        if scores.keys() != index.keys() or truth not in index or prediction not in index:
            raise ValueError(f"Inconsistent category names at line {line}")
        p = np.array([scores[name] for name in names])
        # Rounded percentages need not sum to exactly 100.
        if p.sum() <= 0:
            raise ValueError(f"No probability mass at line {line}")
        if errors_only and truth == prediction:
            continue
        i = index[truth]
        totals[i] += p / p.sum()
        counts[i] += 1
    if not names or not counts.any():
        raise ValueError("No matching images. Check input format and filter.")
    means = totals / np.maximum(counts[:, None], 1)
    means[counts == 0] = np.nan
    return names, counts, means


def constraints(means):
    """Average the available directions, giving both classes equal influence."""
    observed = np.isfinite(means).astype(float)
    directions = observed + observed.T
    values = np.nan_to_num(means)
    similarity = (values + values.T) / np.maximum(directions, 1)
    similarity[directions == 0] = np.nan
    np.fill_diagonal(similarity, 1)
    # A logarithmic scale expands small differences near zero. The floor
    # is a tuning choice of 1/10 of uniform probability, not an observation.
    floor = 0.1 / len(means)
    distance = np.log((1 + floor) / (similarity + floor)) / np.log1p(1 / floor)
    # Emphasize close pairs so the many unrelated pairs don't dominate.
    # One measured direction gets half weight. Unknown pairs get none.
    weights = directions / (2 * np.maximum(np.nan_to_num(distance), 0.10)**2)
    np.fill_diagonal(weights, 0)
    return similarity, distance, weights

def constraints3d(means, starts=12, seed=42):
    """
    Calculate category similarity and optimize category
    coordinates in three-dimensional Euclidean space.

    Returns:
        similarity : NxN similarity matrix
        distance   : NxN target distance matrix
        weights    : NxN constraint weight matrix
        xyz        : Nx3 optimized coordinates
        stress     : weighted relative fitting error
    """

    similarity, distance, weights = constraints(means)

    xyz, stress = fit(
        distance,
        weights,
        starts=starts,
        seed=seed,
        dimensions=3
    )

    return similarity, distance, weights, xyz, stress

def pairwise(x):
    return np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)


def fit(distance, weights, starts=12, seed=42, dimensions=2):
    """Weighted SMACOF minimizes sum w_ij (||x_i - x_j|| - d_ij)^2.

    Each iteration projects the desired lengths along the current pair
    directions and solves a weighted least-squares problem for new points.
    Multiple initial layouts reduce the risk of a poor local minimum.
    """
    target = np.nan_to_num(distance)
    inverse = np.linalg.pinv(np.diag(weights.sum(axis=1)) - weights, hermitian=True)
    rng = np.random.default_rng(seed)
    best = np.inf
    scale = (weights * target**2).sum()
    if scale == 0:
        return np.zeros((len(target), dimensions)), 0.0
    for _ in range(starts):
        x = rng.normal(size=(len(target), dimensions))
        actual = pairwise(x)
        previous = np.inf
        for _ in range(600):
            ratio = weights * target / np.maximum(actual, 1e-12)
            x = inverse @ (ratio.sum(axis=1)[:, None] * x - ratio @ x)
            actual = pairwise(x)
            loss = (weights * (actual - target)**2).sum()
            if previous - loss <= 1e-9 * scale:
                break
            previous = loss
        if loss < best:
            best, layout = loss, x.copy()
    return layout, np.sqrt(best / scale)


def plot(names, counts, x, stress, output, errors_only):
    n = len(names)
    colors = plt.get_cmap("turbo")(np.linspace(.04, .96, n))
    fig = plt.figure(figsize=(16, 11))
    ax = fig.add_axes([.035, .08, .59, .81])
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.margins(.075)
    fig.text(.045, .94, "Category similarity", fontsize=24, weight="bold")
    mode = "Misclassified images" if errors_only else "Supplied images"
    fig.text(.045, .902, f"{mode}  {counts.sum():,}     |     True categories  "
             f"{np.count_nonzero(counts)}/{n}     |     Weighted relative error  {stress:.1%}",
             fontsize=12, color="#425466")
    fig.text(.045, .048, "Closer points indicate stronger average cross-class scores. "
             "The axes have no intrinsic meaning.", fontsize=11)
    if np.any(counts == 0):
        fig.text(.045, .022, "Hollow points have no true examples. Their positions rely "
                 "only on incoming scores and may be arbitrary.", color="#a23c11")
    rows = (n + 1) // 2
    for i, (name, color, (a, b)) in enumerate(zip(names, colors, x)):
        filled = counts[i] > 0
        ink = "white" if filled and color[:3] @ [.299, .587, .114] < .50 else "#101820"
    #    ax.scatter(a, b, s=425, facecolors=[color] if filled else "white",
    #               edgecolors="white" if filled else [color], linewidths=1.8)
    #    ax.text(a, b, str(i+1), ha="center", va="center", color=ink,
    #            fontsize=9, weight="bold")
        # Optional PNG markers. Comment out ax.scatter and ax.text above
        # and uncomment this block. Use icons/angler.png, icons/maw.png, etc.
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage
        icon = plt.imread(Path("icons")/ (name + ".png"))
        thumbnail = OffsetImage(icon, zoom=80 / max(icon.shape[:2]))#28
        ax.add_artist(AnnotationBbox(thumbnail, (a, b), frameon=False))
        ax.update_datalim([(a, b)])
        ax.autoscale_view()

        col, row = divmod(i, rows)
        left, top = .645 + .176 * col, .863 - row * .795 / rows
        fig.text(left, top, "●", color=color, fontsize=14, va="center")
        fig.text(left + .018, top, f"{i+1:02d}   {name}", va="center", fontsize=10)
    fig.savefig(output / "map.png", dpi=200)

def plot3d(
    names,
    counts,
    xyz,
    stress,
    output,
    errors_only,
    show=True,
    icon_dir="icons",
    icon_size=0.075
):
    import pyvista as pv

    from vtkmodules.vtkRenderingCore import (
        vtkFollower,
        vtkPolyDataMapper
    )

    xyz = np.asarray(xyz, dtype=float)

    # Determine image size relative to the coordinate space.
    span = np.ptp(xyz, axis=0).max() or 1.0

    size = span * icon_size

    # --------------------------------------------------
    # Initialize PyVista window
    # --------------------------------------------------

    plotter = pv.Plotter(
        off_screen=not show,
        window_size=(1400, 950)
    )

    plotter.set_background("white")

    # Orthographic projection.
    plotter.enable_parallel_projection()

    # Interactive XYZ orientation indicator.
    plotter.add_axes()

    # --------------------------------------------------
    # Create shared image plane geometry
    # --------------------------------------------------

    plane = pv.Plane(
        direction=(0, 0, 1),
        i_resolution=1,
        j_resolution=1
    )

    mapper = vtkPolyDataMapper()

    mapper.SetInputData(plane)
    mapper.ScalarVisibilityOff()

    # --------------------------------------------------
    # Create camera-facing PNG textures
    # --------------------------------------------------

    for name, point in zip(names, xyz):

        image_path = Path(icon_dir) / f"{name}.png"

        texture = pv.read_texture(image_path)

        # Smooth texture interpolation.
        texture.InterpolateOn()

        # Preserve original image aspect ratio.
        width, height = (
            texture.GetInput().GetDimensions()[:2]
        )

        scale = size / max(width, height)

        # Automatically face the camera.
        actor = vtkFollower()

        actor.SetMapper(mapper)
        actor.SetTexture(texture)
        actor.SetCamera(plotter.camera)

        # Position at optimized MDS coordinates.
        actor.SetPosition(*point)

        # Scale image while preserving aspect ratio.
        actor.SetScale(
            width * scale,
            height * scale,
            1
        )

        # Preserve original image colors.
        actor.GetProperty().LightingOff()

        plotter.add_actor(
            actor,
            name=name,
            reset_camera=False,
            render=False
        )

    # --------------------------------------------------
    # Optional coordinate grid
    # --------------------------------------------------

    #plotter.show_grid(
    #    color="gray",
    #    font_size=10
    #)

    # --------------------------------------------------
    # Optional category text labels
    # --------------------------------------------------

    #plotter.add_point_labels(
    #    xyz,
    #    names,
    #    font_size=12,
    #    text_color="black",
    #    show_points=False,
    #    shape=None,
    #    always_visible=True
    #)

    # --------------------------------------------------
    # Display statistics
    # --------------------------------------------------

    mode = (
        "Misclassified images"
        if errors_only
        else "All supplied images"
    )

    plotter.add_text(
        f"{mode} | "
        f"{counts.sum():,} images | "
        f"{np.count_nonzero(counts)}/{len(names)} classes | "
        f"Stress {stress:.2%}",
        font_size=12,
        color="black"
    )

    # --------------------------------------------------
    # Initial camera position
    # --------------------------------------------------

    plotter.view_isometric()
    plotter.reset_camera()

    # Optional initial zoom.
    plotter.camera.zoom(1.25)

    # --------------------------------------------------
    # Display and save
    # --------------------------------------------------

    plotter.show(
        screenshot=str(Path(output) / "map3d.png")
    )

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("--errors-only", action="store_true", help="Skip correct predictions")
    parser.add_argument("--classes", type=int, default=50, help="Expected scores per image")
    parser.add_argument("--output", type=Path, default=Path("softmax_results"))
    parser.add_argument("--show", action="store_true", help="Open interactive Matplotlib window")
    args = parser.parse_args()
    if args.classes < 2:
        parser.error("At least two classes required")
    try:
        names, counts, means = summarize(args.input, args.errors_only, args.classes)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if np.any(counts == 0):
        print(f"Warning: {sum(counts == 0)} categories lack true examples. "
              "Their mutual distances are unconstrained.", file=sys.stderr)
    sim, distance, weights = constraints(means)
    x, stress = fit(distance, weights)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (out / "coordinates.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "category", "images", "x", "y"])
        for i, name in enumerate(names):
            writer.writerow([i+1, name, counts[i], *x[i]])
    actual = pairwise(x)
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["A", "B", "mean_B_given_A", "mean_A_given_B",
                         "similarity", "target_distance", "map_distance", "weight"])
        for i, j in zip(*np.triu_indices(len(names), 1)):
            writer.writerow([names[i], names[j], means[i,j], means[j,i], sim[i,j],
                             distance[i,j], actual[i,j], weights[i,j]])
    plot(names, counts, x, stress, out, args.errors_only)
    print(f"{counts.sum()} images | weighted relative error {stress:.2%} | {out.resolve()}")

    # --------------------------------------------------
    # Three-dimensional constraint optimization
    # --------------------------------------------------
    sim3d, distance3d, weights3d, xyz, stress3d = constraints3d(
        means,
        starts=12,
        seed=42
    )
    plot3d(
        names,
        counts,
        xyz,
        stress3d,
        out,
        args.errors_only,
        show=args.show,
        icon_dir="icons",
        icon_size=0.2
    )
    # Save three-dimensional coordinates.
    with (out / "coordinates3d.csv").open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.writer(f)
        writer.writerow([
            "id",
            "category",
            "images",
            "x",
            "y",
            "z"
        ])
        for i, name in enumerate(names):
            writer.writerow([
                i + 1,
                name,
                counts[i],
                *xyz[i]
            ])
    # Calculate actual three-dimensional distances.
    actual3d = pairwise(xyz)
    # Compare constraint satisfaction.
    print(f"2D weighted relative error: {stress:.4%}")
    print(f"3D weighted relative error: {stress3d:.4%}")
    if stress > 0:
        improvement = (stress - stress3d) / stress
        print(f"Relative error reduction: {improvement:.4%}")
    if args.show:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()
