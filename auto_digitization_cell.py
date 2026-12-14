# ===== 4. AUTOMATIC VISUAL DIGITIZATION — X-STEP IN PIXELS =====
# Run AFTER the calibration cell (and optional calibration-table cell).
# This cell digitizes the ORIGINAL, unmarked JPEGs using OpenCV.
# It displays point overlays and keeps numerical points in `digitized_points`.
# It deliberately does NOT export CSV files yet.

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from IPython.display import display, Image as ShowImage

# ------------------------- USER-CONFIGURABLE SETTINGS -------------------------
DX_PIXELS = 18                 # horizontal distance between regular sample columns
CURVE_DARK_THRESHOLD = 125     # curves are dark; pale grid lines are excluded
PLOT_EDGE_MARGIN = 7           # ignore the thick plot frame/axes
OC_EXPECTED_CURVE_COUNT = 4    # current OC image has four distinct output curves
COLUMN_SEARCH_RADIUS = 2       # search +/- pixels around each X-step column
MIN_COMPONENT_AREA = 500       # suppress text and small non-curve marks

# The earlier calibration cell must have created `calibration` and imported `wm`.
for required_name in ("calibration", "wm", "BASE", "PART", "TEMP"):
    if required_name not in globals():
        raise RuntimeError(
            f"Missing `{required_name}`. Run the datasheet extraction and calibration cells first."
        )


def _make_plot_curve_mask(gray, rect):
    """Keep dark curve ink inside the calibrated plot; discard axes/frame and pale grids."""
    xl, yt, xr, yb = map(int, rect)
    crop = gray[yt:yb + 1, xl:xr + 1]
    mask = (crop < CURVE_DARK_THRESHOLD).astype(np.uint8)
    m = PLOT_EDGE_MARGIN
    mask[:m, :] = 0
    mask[-m:, :] = 0
    mask[:, :m] = 0
    mask[:, -m:] = 0
    return crop, mask


def _vertical_clusters(mask, x_px, radius=COLUMN_SEARCH_RADIUS):
    """Return centre-Y candidates where dark curve pixels cross a narrow X strip."""
    x0 = max(0, int(x_px) - radius)
    x1 = min(mask.shape[1], int(x_px) + radius + 1)
    if x1 <= x0:
        return []
    column = np.max(mask[:, x0:x1], axis=1).astype(np.uint8)

    # Join tiny vertical gaps caused by anti-aliasing/JPEG compression.
    kernel = np.ones((3, 1), np.uint8)
    column = cv2.morphologyEx(column.reshape(-1, 1), cv2.MORPH_CLOSE, kernel).ravel()
    edges = np.diff(np.r_[0, column, 0].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [float((a + b - 1) / 2) for a, b in zip(starts, ends) if b - a >= 2]


def _track_oc_shared_origin(mask, step=DX_PIXELS, curve_count=OC_EXPECTED_CURVE_COUNT):
    """Track multiple OC branches which meet at the common origin."""
    height, width = mask.shape
    x_grid = list(range(0, width, step))

    # Choose a column where the traces have separated sufficiently to seed tracks.
    seed_choices = []
    for index, x in enumerate(x_grid):
        if not 0.18 * width <= x <= 0.42 * width:
            continue
        ys = [y for y in _vertical_clusters(mask, x) if 6 < y < height - 6]
        if len(ys) >= curve_count:
            spacing = min(np.diff(sorted(ys))) if len(ys) > 1 else 0
            score = (abs(len(ys) - curve_count), abs(x - 0.28 * width), -spacing)
            seed_choices.append((score, index, x, sorted(ys)))

    if not seed_choices:
        raise RuntimeError(
            "Could not find a clean OC seed column. Check the crop, contrast, "
            "curve count, or CURVE_DARK_THRESHOLD."
        )

    _, seed_index, seed_x, seed_ys = min(seed_choices, key=lambda item: item[0])
    if len(seed_ys) > curve_count:
        pick = np.round(np.linspace(0, len(seed_ys) - 1, curve_count)).astype(int)
        seed_ys = [seed_ys[i] for i in pick]

    def walk(indices, allow_shared=False):
        tracks = [[(x_grid[seed_index], y)] for y in seed_ys]
        for grid_index in indices:
            x = x_grid[grid_index]
            candidates = [y for y in _vertical_clusters(mask, x) if 5 < y < height - 5]
            if not candidates:
                continue

            predictions, gates = [], []
            for track in tracks:
                last = track[-1]
                if len(track) >= 2:
                    previous = track[-2]
                    predicted = last[1] + (last[1] - previous[1])
                    slope = abs(last[1] - previous[1])
                else:
                    predicted, slope = last[1], 0.0
                predictions.append(predicted)
                gates.append(max(58.0, 3.5 * slope + 16.0))

            if allow_shared and len(candidates) < len(tracks):
                # Close to the common origin, two traces may occupy the same pixels.
                # Allow shared observations rather than dropping one trace.
                for track_index, predicted in enumerate(predictions):
                    nearest = min(candidates, key=lambda y: abs(y - predicted))
                    if abs(nearest - predicted) <= gates[track_index]:
                        tracks[track_index].append((x, nearest))
            else:
                cost = np.full((len(tracks), len(candidates)), 1e6, dtype=float)
                for track_index, predicted in enumerate(predictions):
                    last_y = tracks[track_index][-1][1]
                    for candidate_index, y in enumerate(candidates):
                        cost[track_index, candidate_index] = (
                            abs(y - predicted) + 0.25 * abs(y - last_y)
                        )
                rows, cols = linear_sum_assignment(cost)
                for track_index, candidate_index in zip(rows, cols):
                    if cost[track_index, candidate_index] <= gates[track_index]:
                        tracks[track_index].append((x, candidates[candidate_index]))
        return tracks

    from scipy.optimize import linear_sum_assignment
    right_tracks = walk(range(seed_index + 1, len(x_grid)), allow_shared=False)
    left_tracks = walk(range(seed_index - 1, -1, -1), allow_shared=True)

    curves = []
    for right, left in zip(right_tracks, left_tracks):
        observed = sorted(set(left + right), key=lambda point: point[0])
        if not observed:
            continue

        # All output curves share the graph's measured lower-left origin.
        if observed[0][0] > 0:
            observed.insert(0, (0.0, float(height - 1)))

        # X-step interpolation: place one sample on every common pixel-X grid column.
        xp = np.asarray([point[0] for point in observed], dtype=float)
        yp = np.asarray([point[1] for point in observed], dtype=float)
        sample_x = np.asarray(
            [x for x in x_grid if xp.min() <= x <= xp.max()], dtype=float
        )
        if len(sample_x):
            sample_y = np.interp(sample_x, xp, yp)
            curves.append(list(zip(sample_x.tolist(), sample_y.tolist())))

    return curves, seed_x


def _extract_component_curves(mask, min_width_fraction, left_zero_local=None, step=DX_PIXELS):
    """Separate non-intersecting TC/Ciss traces using connected-component geometry."""
    height, width = mask.shape
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)

    components = []
    for component_id in range(1, count):
        x, y, box_width, box_height, area = stats[component_id]
        if box_width < min_width_fraction * width or area < MIN_COMPONENT_AREA:
            continue
        components.append((component_id, int(x), int(x + box_width - 1)))

    components.sort(key=lambda item: item[1])
    global_x_grid = list(range(0, width, step))
    curves = []

    for component_id, x_min, x_max in components:
        component_mask = (labels == component_id).astype(np.uint8)
        sample_x = [x for x in global_x_grid if x_min <= x <= x_max]

        # Keep the first/last visible curve pixels when the endpoints do not
        # coincide with the regular X-step grid.
        if not sample_x or sample_x[0] > x_min + step * 0.55:
            sample_x.insert(0, x_min)
        if sample_x[-1] < x_max - step * 0.55:
            sample_x.append(x_max)

        points = []
        for x in sample_x:
            x0 = max(0, int(round(x)) - COLUMN_SEARCH_RADIUS)
            x1 = min(width, int(round(x)) + COLUMN_SEARCH_RADIUS + 1)
            rows = np.flatnonzero(component_mask[:, x0:x1].any(axis=1))
            if len(rows):
                points.append((float(x), float(np.median(rows))))

        # Restore a left-edge point when a component reaches the Y axis.
        # The mask removes the thick axis border, so the first visible pixel
        # is slightly inside the true plot boundary.
        if points and x_min <= PLOT_EDGE_MARGIN + 1 and left_zero_local is not None:
            if left_zero_local < points[0][0]:
                if len(points) >= 2 and points[1][0] != points[0][0]:
                    slope = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0])
                    y_zero = points[0][1] + slope * (left_zero_local - points[0][0])
                else:
                    y_zero = points[0][1]
                points.insert(0, (float(left_zero_local), float(y_zero)))

        if len(points) >= 5:
            curves.append(points)

    # Sort by vertical position so Ciss is top, Coss middle, and Crss bottom.
    curves.sort(key=lambda curve: float(np.median([point[1] for point in curve])))
    return curves


def _pixel_points_to_dataframe(graph_name, curve_name, points, rect, cal):
    xl, yt, _, _ = map(float, rect)
    rows = []
    for index, (local_x, local_y) in enumerate(points, start=1):
        absolute_x = xl + float(local_x)
        absolute_y = yt + float(local_y)
        x_value = wm.pixel_to_data(absolute_x, cal["x"])
        y_value = wm.pixel_to_data(absolute_y, cal["y"])
        if x_value is None or y_value is None:
            continue
        rows.append({
            "Graph": graph_name,
            "Curve": curve_name,
            "Point": index,
            "X_pixel": absolute_x,
            "Y_pixel": absolute_y,
            "X_value": float(x_value),
            "Y_value": float(y_value),
        })
    return pd.DataFrame(rows)


def digitize_graph_image(graph_name, image_path, cal):
    """Digitize one original graph JPEG and return pixel/data points plus overlay."""
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Graph image not found: {image_path}")

    rect = cal.get("rect")
    if not rect or not cal.get("x") or not cal.get("y"):
        raise RuntimeError(
            f"{graph_name}: calibration is incomplete. X and Y mappings are both required."
        )

    original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if original is None:
        raise RuntimeError(f"OpenCV could not read {image_path}")
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    _, mask = _make_plot_curve_mask(gray, rect)

    if graph_name == "OC":
        curves, seed_x = _track_oc_shared_origin(mask)
        curve_names = [f"OC_curve_{i}" for i in range(1, len(curves) + 1)]
    elif graph_name == "TC":
        curves = _extract_component_curves(mask, min_width_fraction=0.35)
        seed_x = None
        curve_names = [f"TC_curve_{i}" for i in range(1, len(curves) + 1)]
    elif graph_name == "Ciss":
        # Use the independently observed X=0 tick pixel when the Ciss traces
        # extend to the left plot boundary.
        zero_ticks = [p for p, value in cal["x"].get("points", []) if abs(float(value)) < 1e-12]
        left_zero_local = (float(zero_ticks[0]) - float(rect[0])) if zero_ticks else None
        curves = _extract_component_curves(
            mask, min_width_fraction=0.75, left_zero_local=left_zero_local
        )
        seed_x = None
        curve_names = ["Ciss", "Coss", "Crss"][:len(curves)]
        if len(curves) != 3:
            curve_names = [f"Ciss_graph_curve_{i}" for i in range(1, len(curves) + 1)]
    else:
        raise ValueError(f"Unsupported graph type: {graph_name}")

    if not curves:
        raise RuntimeError(
            f"{graph_name}: no curves were detected. Try adjusting CURVE_DARK_THRESHOLD "
            "or the component-width setting."
        )

    palette = [
        (0, 0, 255),      # red
        (0, 165, 255),    # orange
        (0, 190, 0),      # green
        (255, 0, 0),      # blue
        (180, 0, 180),    # purple
        (0, 180, 180),    # yellow/teal
    ]
    overlay = original.copy()
    frames = []
    for curve_index, (curve_name, points) in enumerate(zip(curve_names, curves)):
        frame = _pixel_points_to_dataframe(graph_name, curve_name, points, rect, cal)
        frames.append(frame)
        colour = palette[curve_index % len(palette)]
        for local_x, local_y in points:
            px = int(round(float(rect[0]) + local_x))
            py = int(round(float(rect[1]) + local_y))
            cv2.circle(overlay, (px, py), 4, colour, -1, cv2.LINE_AA)
            cv2.circle(overlay, (px, py), 5, (255, 255, 255), 1, cv2.LINE_AA)

    points_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    overlay_path = image_path.with_name(image_path.stem + "_digitized_preview.jpg")
    if not cv2.imwrite(str(overlay_path), overlay):
        raise RuntimeError(f"Could not save digitization preview: {overlay_path}")

    return points_df, overlay_path, seed_x


# Process the three already-cropped, unmarked graph JPEGs.
digitized_points = {}
digitization_summary = []
digitization_previews = {}

for graph_name in ("OC", "TC", "Ciss"):
    graph_file = Path(BASE) / PART / f"{PART}_{graph_name}_{TEMP}C.jpg"
    if not graph_file.is_file():
        print(f"{graph_name}: skipped; image not found: {graph_file}")
        continue

    if graph_name not in calibration:
        print(f"{graph_name}: skipped; calibration result is missing.")
        continue

    points_df, preview_file, seed_x = digitize_graph_image(
        graph_name, graph_file, calibration[graph_name]
    )
    digitized_points[graph_name] = points_df
    digitization_previews[graph_name] = preview_file

    for curve_name, group in points_df.groupby("Curve", sort=False):
        digitization_summary.append({
            "Graph": graph_name,
            "Curve": curve_name,
            "Points": len(group),
            "X start": round(group["X_value"].min(), 6),
            "X end": round(group["X_value"].max(), 6),
            "Horizontal step (px)": DX_PIXELS,
        })

    print(f"\n{graph_name}: detected {points_df['Curve'].nunique()} curve(s)")
    if seed_x is not None:
        print(f"OC branch tracking seed column: {seed_x:.0f} px from plot-left")
    print(f"Digitization preview: {preview_file}")
    display(ShowImage(filename=str(preview_file), width=750))

if digitization_summary:
    digitization_summary_df = pd.DataFrame(digitization_summary)
    print("\nDigitization point-count summary")
    display(digitization_summary_df)
else:
    print("No graph was digitized. Check that calibration completed and graph JPEG paths are correct.")

print(
    f"\nDigitization finished using X-step = {DX_PIXELS} pixels. "
    "Point coordinates are available in `digitized_points`; no CSV files were exported."
)
