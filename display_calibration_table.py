# ===== DISPLAY CALIBRATION MARKERS IN A TABLE =====
# Run this cell AFTER the calibration cell above.
# It does not rerun or modify calibration; it only formats the existing results.

import pandas as pd
from IPython.display import display

if "calibration" not in globals() or not isinstance(calibration, dict):
    raise RuntimeError("Run the calibration cell first. Expected a `calibration` dictionary.")
if "wm" not in globals():
    raise RuntimeError("The WPD mapping module `wm` is not loaded. Run the import cell first.")


def _table_value(value):
    if value is None:
        return "NOT ESTABLISHED"
    try:
        value = float(value)
        return f"{value:.6g}" if np.isfinite(value) else "NOT ESTABLISHED"
    except (TypeError, ValueError):
        return "NOT ESTABLISHED"


def _marker_value(rect, fit, pixel):
    if rect is None or fit is None:
        return None
    return wm.pixel_to_data(float(pixel), fit)


table_rows = []
for graph_name in ("OC", "TC", "Ciss"):
    cal = calibration.get(graph_name)
    if not isinstance(cal, dict):
        continue

    rect = cal.get("rect")
    x_fit = cal.get("x")
    y_fit = cal.get("y")

    if rect and len(rect) == 4:
        left, top, right, bottom = map(float, rect)
    else:
        left = top = right = bottom = None

    x_scale = str(x_fit.get("kind", "NOT ESTABLISHED")).upper() if x_fit else "NOT ESTABLISHED"
    y_scale = str(y_fit.get("kind", "NOT ESTABLISHED")).upper() if y_fit else "NOT ESTABLISHED"

    x1 = _marker_value(rect, x_fit, left) if left is not None else None
    x2 = _marker_value(rect, x_fit, right) if right is not None else None
    y1 = _marker_value(rect, y_fit, bottom) if bottom is not None else None
    y2 = _marker_value(rect, y_fit, top) if top is not None else None

    table_rows.append({
        "Graph": graph_name,
        "X1 value (left)": _table_value(x1),
        "X1 scale": x_scale,
        "X2 value (right)": _table_value(x2),
        "X2 scale": x_scale,
        "Y1 value (bottom)": _table_value(y1),
        "Y1 scale": y_scale,
        "Y2 value (top)": _table_value(y2),
        "Y2 scale": y_scale,
        "Calibration status": cal.get("status", "REVIEW"),
    })

if table_rows:
    calibration_table = pd.DataFrame(table_rows)
    display(
        calibration_table.style
        .set_caption("Graph calibration markers and axis scales")
        .set_properties(**{"text-align": "center", "white-space": "nowrap"})
        .hide(axis="index")
    )
else:
    print("No graph calibration results found. Check that OC, TC and Ciss calibration ran successfully.")
