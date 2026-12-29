"""Audit the non-exact-anchor judge correction against preserved outputs and raw hashes."""
import hashlib
import json
import os

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJ, "results")


def load(name):
    with open(os.path.join(RESULTS, name)) as handle:
        return json.load(handle)


def sha256(name):
    return hashlib.sha256(open(os.path.join(RESULTS, name), "rb").read()).hexdigest()


def concise(row):
    if row is None:
        return None
    return {"n": row.get("n"), "relative_rmse": row.get("relative_rmse"),
            "error": row.get("error"),
            "calibration_operator_indices": row.get("calibration_operator_indices"),
            "anchor_u_coordinate": row.get("anchor_u_coordinate"),
            "calibration_interpolated": row.get("calibration_interpolated")}


def arm(analysis, coordinate, name):
    if name == "frozen":
        return analysis["coordinates"][coordinate]["new_physical_frozen_exponent"]["per_shape"]
    return {shape: row for fold in analysis["coordinates"][coordinate][
        "leave_one_category_out_23_shapes"]["folds"].values()
            for shape, row in fold["per_shape"].items()}


def pooled(analysis, coordinate, name):
    if name == "frozen":
        return analysis["coordinates"][coordinate]["new_physical_frozen_exponent"]["pooled"]
    return analysis["coordinates"][coordinate][
        "leave_one_category_out_23_shapes"]["pooled_all_categories"]


def main():
    before = load("review5_physical_analysis_before_anchor_fix.json")
    after = load("review5_physical_analysis.json")
    old_coordinates = load("review5_coordinate_analysis_before_anchor_fix.json")
    new_coordinates = load("review5_coordinate_analysis.json")
    frozen = load("review5_protocol_frozen.json")
    if sha256("review5_coordinate_anchor_before_fix.py.txt") != frozen["files_sha256"][
            "repro/analyze_review5_coordinates.py"]:
        raise RuntimeError("The preserved pre-correction coordinate script is not the frozen judge")
    if before["source_sha256"] != after["source_sha256"]:
        raise RuntimeError("Physical raw-data hashes changed")
    if old_coordinates["source_sha256"] != new_coordinates["source_sha256"]:
        raise RuntimeError("Coordinate raw-data hashes changed")
    with open(os.path.join(RESULTS, "review5_real_scaling_analysis_before_anchor_fix.json"), "rb") as handle:
        old_real = handle.read()
    with open(os.path.join(RESULTS, "review5_real_scaling_analysis.json"), "rb") as handle:
        new_real = handle.read()
    if old_real != new_real:
        raise RuntimeError("Real-image results changed despite exact calibration anchors")
    for coordinate in ("rfft", "full"):
        for group in ("validation", "final_test"):
            for shape, old_row in old_coordinates["fits"][coordinate][group].items():
                new_row = new_coordinates["fits"][coordinate][group][shape]
                for key in ("u", "observed", "predicted"):
                    if old_row[key] != new_row[key]:
                        raise RuntimeError("Exact-anchor coordinate regression: " + shape)
        for fit_name in ("dense_fit", "reference_fit"):
            if (old_coordinates["fits"][coordinate][fit_name]["theta"]
                    != new_coordinates["fits"][coordinate][fit_name]["theta"]):
                raise RuntimeError("Coordinate fit regression: " + fit_name)
    comparison = {}
    for coordinate in ("rfft", "full"):
        comparison[coordinate] = {}
        for name in ("frozen", "category_cv"):
            old_rows, new_rows = arm(before, coordinate, name), arm(after, coordinate, name)
            if set(old_rows) != set(new_rows):
                raise RuntimeError("The correction changed shape membership")
            comparison[coordinate][name] = {"pooled_before": concise(pooled(before, coordinate, name)),
                                            "pooled_after": concise(pooled(after, coordinate, name)),
                                            "per_shape": {}}
            for shape in sorted(old_rows):
                old_row, new_row = old_rows[shape], new_rows[shape]
                interpolated = shape in {"R5DO", "R5DE"}
                if new_row.get("calibration_interpolated") != interpolated:
                    raise RuntimeError("Wrong interpolation status for " + shape)
                if len(new_row["calibration_operator_indices"]) != (2 if interpolated else 1):
                    raise RuntimeError("Wrong calibration-source count for " + shape)
                expected_count = 3 if interpolated else 4
                if new_row["n"] != expected_count:
                    raise RuntimeError("Wrong scored-point count for " + shape)
                if not interpolated:
                    for key in ("u", "observed", "predicted"):
                        if old_row[key] != new_row[key]:
                            raise RuntimeError("Exact-anchor physical regression: " + shape)
                comparison[coordinate][name]["per_shape"][shape] = {
                    "before": concise(old_row), "after": concise(new_row)}
            expected_pooled = 30 if name == "frozen" else 90
            if pooled(after, coordinate, name)["n"] != expected_pooled:
                raise RuntimeError("Wrong pooled scored-point count")
            if pooled(after, coordinate, name)["nonpositive_mean_points"] != 0:
                raise RuntimeError("Unexpected nonpositive mean in corrected judge")
    output = {
        "cfg": {"analysis": "post-measurement non-exact-anchor correction audit",
                "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                "raw_measurements_changed": False,
                "correction": "Exponentiate interpolated log full-grid coordinates; exclude both interpolation-source rows from errors.",
                "pre_correction_script": "results/review5_coordinate_anchor_before_fix.py.txt",
                "pre_correction_script_sha256": sha256("review5_coordinate_anchor_before_fix.py.txt"),
                "corrected_coordinate_script_sha256": hashlib.sha256(open(os.path.join(
                    PROJ, "repro", "analyze_review5_coordinates.py"), "rb").read()).hexdigest(),
                "pre_correction_physical_analysis_sha256": sha256(
                    "review5_physical_analysis_before_anchor_fix.json"),
                "corrected_physical_analysis_sha256": sha256("review5_physical_analysis.json"),
                "scientific_result": "The correction resolves two full-grid numerical failures but does not rescue the large direct-PSF prediction errors."},
        "checks": {"physical_raw_hashes_unchanged": True,
                   "coordinate_raw_hashes_unchanged": True,
                   "real_image_analysis_byte_identical": True,
                   "exact_anchor_coordinate_predictions_unchanged": True,
                   "exact_anchor_physical_predictions_unchanged": True,
                   "interpolated_sources_excluded": True,
                   "all_corrected_physical_shapes_finite": True},
        "before_after": comparison,
        "physical_source_sha256": after["source_sha256"]}
    for coordinate in ("rfft", "full"):
        for shape, row in arm(after, coordinate, "frozen").items():
            if "error" in row:
                raise RuntimeError("Corrected physical judge still has a failed shape: " + shape)
    destination = os.path.join(RESULTS, "review5_anchor_fix_audit.json")
    with open(destination, "w") as handle:
        json.dump(output, handle, indent=1, allow_nan=False)
    print("[saved]", destination)
    for coordinate in comparison:
        for name in comparison[coordinate]:
            print(coordinate, name, "before", comparison[coordinate][name]["pooled_before"],
                  "after", comparison[coordinate][name]["pooled_after"])


if __name__ == "__main__":
    main()
