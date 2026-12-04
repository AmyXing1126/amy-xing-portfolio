"""Compare the four scaling options from our department utilization analysis.

To run this
-----------
This file runs the scaling comparison on its own, so we don't have to run all
the notebook cells each time.

From the project folder, install the packages if you need them:
    python -m pip install -r requirements.txt

Then run:
    python src/department_scaling.py

It reads data/processed/department_period_utilization.csv, which
we saved from notebooks/02_daily_outliers_iqr_mad.ipynb. Each row is one department, with GROUP_NAME,
time_util, and capacity_util. Use percentages here: 20 means 20%, not 0.20.
If the source data change, update that CSV in the notebook first.

We compare:
    1. Original percentages
    2. StandardScaler
    3. log1p
    4. log1p, then StandardScaler

The data and kNN calculation stay the same in all four versions. Each score is
the average distance to five other departments. We flag scores above the
median plus three MADs, using a new cutoff for each version. When MAD is zero,
we use 1e-9, as in the notebook. This is different from our modified z-score rule.

Results go into outputs/scaling/. The CSVs contain scores, flags, scaled values,
and cutoffs. The figures subfolder has a PNG and PDF for each version. The axes
still show the original percentages; only the scores and flags change. Each
chart has its own color scale, so compare flags rather than colors across plots.

To run the checks:
    python -m unittest discover -s tests -v

To use a different CSV:
    python src/department_scaling.py --input departments.csv --period "My period" --output-dir my_scaling_results --k 5

Our saved data cover Nov 2025-Oct 2026. We started with k=5 and haven't tuned it
yet. Departments sharing floors can have the same values; we keep those rows.
A flag means the booking-based estimate looks unusual, not that we've confirmed
actual attendance or a problem with how the space is used.
"""

# Packages used below.
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save plots without opening a window.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Find the input next to this script, even if we run it from another folder.
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR.parent / "data/processed/department_period_utilization.csv"
FEATURES = ["time_util", "capacity_util"]
METHODS = {
    1: "No scaling (raw %)",
    2: "StandardScaler (z-score)",
    3: "log1p only",
    4: "log1p + StandardScaler",
}


# Input: The saved CSV, with one row per department and the two utilization columns.
# What it does: Reads the file and checks that the data are ready to use.
# Parameters: path is the CSV filename or a Path object.
# Output: A DataFrame with GROUP_NAME, time_util, and capacity_util, in that order.
#         Stops with an error if the file can't be read or required data are invalid.
def load_departments(path):
    """Read and check the saved department percentages."""
    data = pd.read_csv(path)
    required = ["GROUP_NAME", *FEATURES]
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    data = data[required].copy()
    if data.empty:
        raise ValueError("The input has no departments.")
    # Check that every department has a name and appears only once.
    if data["GROUP_NAME"].isna().any():
        raise ValueError("Department names cannot be missing.")
    data["GROUP_NAME"] = data["GROUP_NAME"].astype(str).str.strip()
    if data["GROUP_NAME"].eq("").any() or data["GROUP_NAME"].duplicated().any():
        raise ValueError("Department names must be nonempty and unique.")
    # Check for text, missing values, infinity, or negative utilization.
    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="raise")
    values = data[FEATURES].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Utilization must contain finite, nonnegative percentages.")
    # Keep values above 100%, just as we do in the notebook.
    return data.reset_index(drop=True)


# Input: A NumPy array with two columns: time utilization, then capacity utilization.
#        Values should be percentages, with no negatives, missing values, or infinity.
# What it does: Makes the four versions without changing the original values.
# Parameters: values is the array of department utilization values.
# Output: A dictionary with keys 1-4, each holding that version's array.
def transform_features(values):
    """Make the four sets of values we will compare."""
    # Put both columns on a comparable scale: subtract the mean, then divide
    # by the standard deviation. This does not remove the skew.
    standardized = StandardScaler().fit_transform(values)
    # Take log(1 + x) to bring large values closer together. Zeros stay zero.
    logged = np.log1p(values)
    return {
        # Keep the raw percentages for comparison.
        1: values.copy(),
        2: standardized,
        3: logged,
        # For version 4, standardize the logged values, not the original ones.
        4: StandardScaler().fit_transform(logged),
    }


# Input: The department coordinates from one of the four versions, with no missing
#        values or infinity.
# What it does: Finds the k closest other departments and averages their distances.
# Parameters: values is the array of coordinates; k is how many neighbors to use.
#             k must be a whole number between 1 and the number of departments minus 1.
# Output: One score per department, in the same order as the input.
#         Other departments at the same location still count as neighbors.
#         Stops with an error if k is invalid or the distances are too large to store.
def mean_neighbor_distance(values, k):
    """Average the distances to other departments, keeping shared locations."""
    if not isinstance(k, (int, np.integer)) or not 1 <= k < len(values):
        raise ValueError(f"k must be an integer from 1 to {len(values) - 1}.")
    # With only 36 departments, we can calculate every pair of distances.
    differences = values[:, None, :] - values[None, :, :]
    distances = np.sqrt(np.sum(differences ** 2, axis=2))
    # A department cannot be its own neighbor. Take the k closest other rows.
    np.fill_diagonal(distances, np.inf)
    nearest = np.partition(distances, k - 1, axis=1)[:, :k]
    scores = nearest.mean(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Distances overflowed; check the input values.")
    return scores


# Input: A NumPy array of scores for one version, with at least one value and no
#        missing values or infinity.
# What it does: Checks which scores are above median + multiplier * MAD.
# Parameters: scores holds the kNN scores; multiplier sets the cutoff (we use 3).
#             The multiplier must be greater than zero and cannot be infinity.
# Output: Flags (True or False), median, MAD, the MAD used, and the cutoff, in that order.
#         If MAD is zero, we use 1e-9. An invalid multiplier gives an error.
def flag_scores(scores, multiplier):
    """Flag scores above the cutoff used in the notebook."""
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("The MAD multiplier must be finite and greater than zero.")
    median = float(np.median(scores))
    mad = float(np.median(np.abs(scores - median)))
    # Use the same small fallback as the notebook when MAD is zero.
    effective_mad = mad if mad > 0 else 1e-9
    threshold = median + multiplier * effective_mad
    return scores > threshold, median, mad, effective_mad, threshold


# Input: The department table checked by load_departments().
# What it does: Runs all four versions with the same k and cutoff rule.
# Parameters: data is the table; k defaults to 5 and multiplier defaults to 3.
# Output: Three tables: scores and flags, a summary of each version, and the
#         transformed values. The original table stays unchanged.
def compare_methods(data, k=5, multiplier=3.0):
    """Compare scaling options without changing the data or scoring rule."""
    values = data[FEATURES].to_numpy(dtype=float)
    results = data.copy()
    summaries, coordinates = [], []
    for version, transformed in transform_features(values).items():
        scores = mean_neighbor_distance(transformed, k)
        flags, median, mad, effective_mad, threshold = flag_scores(scores, multiplier)
        results[f"version{version}_score"] = scores
        results[f"version{version}_flag"] = flags
        # Keep the cutoff and scaled values so we can check the results later.
        summaries.append(dict(version=version, method=METHODS[version], k=k,
                              mad_multiplier=multiplier, score_median=median,
                              score_mad=mad, effective_mad=effective_mad,
                              threshold=threshold, flagged=int(flags.sum())))
        coordinates.append(pd.DataFrame({
            "GROUP_NAME": data["GROUP_NAME"], "version": version,
            "method": METHODS[version], "transformed_time_util": transformed[:, 0],
            "transformed_capacity_util": transformed[:, 1],
        }))
    # See which departments are flagged across several versions.
    flags = [f"version{i}_flag" for i in METHODS]
    results["versions_flagged"] = results[flags].sum(axis=1)
    return results, pd.DataFrame(summaries), pd.concat(coordinates, ignore_index=True)


# Input: The scores and flags, plus the summary for one version.
# What it does: Draws the departments, colors them by score, and labels those flagged.
# Parameters: results is the scores table; summary is one row from summary.itertuples();
#             figures is the output folder as a Path (it must already exist);
#             period is the label to use in the title.
# Output: One PNG and one PDF saved in figures. Existing files with the same names
#         are replaced. The figure is closed afterward; nothing is returned.
def save_chart(results, summary, figures, period):
    """Keep the dots in the same positions so the charts are easy to compare."""
    version = int(summary.version)
    scores = results[f"version{version}_score"]
    flags = results[f"version{version}_flag"]
    fig, ax = plt.subplots(figsize=(12, 7))
    try:
        # Keep the original percentages on the axes and use scores for the colors.
        dots = ax.scatter(results.time_util, results.capacity_util, c=scores,
                          cmap="YlOrRd", s=65, alpha=.85,
                          edgecolors="#5a6b75", linewidth=.6)
        fig.colorbar(dots, ax=ax, pad=.02).set_label(
            f"kNN score (mean distance to {int(summary.k)} nearest departments)")
        # Move labels a little so nearby names are easier to read.
        flagged = results.loc[flags].sort_values(f"version{version}_score", ascending=False)
        offsets = [(-12, -28), (10, 12), (-12, 18), (12, -22),
                   (12, 12), (-12, 28), (-12, -12), (12, 28)]
        short = {"Ralph S. O'Connor Building for Engineering and Science":
                 "O'Connor Engineering and Science"}
        for index, row in enumerate(flagged.itertuples()):
            offset = offsets[index % len(offsets)]
            if row.GROUP_NAME in short:
                offset = (-12, 18)  # Move this label left, away from the colorbar.
            elif row.GROUP_NAME == "Psychological Sciences":
                offset = (12, 20)
            ax.annotate(short.get(row.GROUP_NAME, row.GROUP_NAME),
                        (row.time_util, row.capacity_util), xytext=offset,
                        textcoords="offset points", fontsize=9,
                        ha="right" if offset[0] < 0 else "left",
                        arrowprops={"arrowstyle": "-", "color": "#82909c", "lw": .7})
        # Keep the axis limits the same for all four charts.
        ax.set(xlim=(0, max(float(results.time_util.max()) * 1.08, 1)),
               ylim=(0, max(float(results.capacity_util.max()) * 1.12, 1)),
               xlabel="Time-based utilization (%)", ylabel="Capacity-based utilization (%)",
               title=f"Version {version}: {summary.method} | {period}\n"
                     f"Each dot is one department; color = kNN score (k = {int(summary.k)})")
        ax.grid(alpha=.2)
        ax.set_axisbelow(True)
        fig.text(.02, .01,
                 f"{len(results)} departments; score > median + {summary.mad_multiplier:g} MAD "
                 f"({int(summary.flagged)} flagged). Shared floor allocations can overlap.",
                 fontsize=9, color="#52616b")
        fig.tight_layout(rect=[0, .04, 1, 1])
        # Save a PNG for slides and a PDF for the report.
        for extension in ("png", "pdf"):
            fig.savefig(figures / f"department_time_vs_capacity_knn_version{version}.{extension}",
                        dpi=180, bbox_inches="tight")
    finally:
        plt.close(fig)


# Input: The command-line settings and the CSV to read.
# What it does: Runs the steps above, from loading the data to saving the results.
# Parameters: argv can be a list of command-line arguments. Leave it as None to
#             use what was typed in the terminal. Options are --input, --output-dir,
#             --period, --k, and --mad-multiplier. The period is just a label.
# Output: Four CSVs, four PNGs, and four PDFs, plus a short summary in the terminal.
#         Nothing is returned. Invalid data or settings stop the run with an error.
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=BASE_DIR.parent / "outputs/scaling")
    parser.add_argument("--period", default=None, help="Display label; does not filter rows.")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--mad-multiplier", type=float, default=3.0)
    args = parser.parse_args(argv)
    # Check the input and calculate the results before saving anything.
    try:
        data = load_departments(args.input)
        results, summary, transformed = compare_methods(data, args.k, args.mad_multiplier)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    # Dates were already filtered in the notebook; this only sets the plot title.
    period = args.period or ("Nov 2025 - Oct 2026" if args.input.resolve() == DEFAULT_INPUT.resolve()
                             else "Provided dataset")
    summary["period"] = period
    summary["input_file"] = str(args.input)
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    # Save every score, then make a shorter table of departments flagged at least once.
    results.to_csv(args.output_dir / "department_knn_scores_all_versions.csv", index=False)
    flag_cols = [f"version{i}_flag" for i in METHODS]
    comparison = results.loc[results.versions_flagged > 0,
                             ["GROUP_NAME", *flag_cols, "versions_flagged"]]
    comparison = comparison.sort_values("versions_flagged", ascending=False)
    comparison.rename(columns={f"version{i}_flag": f"V{i}" for i in METHODS}).to_csv(
        args.output_dir / "department_knn_flag_comparison.csv", index=False)
    # Save the cutoffs and scaled values too, so others can check the calculations.
    summary.to_csv(args.output_dir / "scaling_summary.csv", index=False)
    transformed.to_csv(args.output_dir / "transformed_features.csv", index=False)
    # Save each chart and print how many departments were flagged.
    for row in summary.itertuples():
        save_chart(results, row, figures, period)
        print(f"Version {row.version}: {row.method} — {row.flagged} flagged")
    print(f"Results saved to {args.output_dir.resolve()}")


# Start the full run when we execute this file. Importing it for tests skips this.
if __name__ == "__main__":
    main()
