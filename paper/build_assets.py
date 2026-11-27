"""Rebuild the two manuscript figures and the LaTeX result tables from the study outputs."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAPER = Path(__file__).resolve().parent
RESULTS = PAPER.parent / "results"
COLORS = {"intact": "#717B86", "nominal": "#0072B2", "robust": "#CC4E0A", "uniform": "#646464",
          "zzb": "#413684", "mean_mask_zzb": "#AA4B80", "max_mask_zzb": "#008569"}
STYLES = {
    "nominal": ("Intact PSL", (0, (4, 2)), "s"),
    "zzb": ("Intact ZZB", (0, (4, 1.3, 1, 1.3)), "^"),
    "uniform": ("Uniform", (0, (1, 1.5)), "x"),
    "mean_mask_zzb": ("Mean-erasure ZZB", (0, (2, 1.3, 1, 1.3)), "v"),
    "max_mask_zzb": ("Max-erasure ZZB", (0, (3, 1.6)), "o"),
    "robust": ("Proposed", "-", "D"),
}


def load(filename):
    return json.loads((RESULTS / filename).read_text())


def export(figure, name):
    figure.savefig(PAPER / "figures" / f"{name}.pdf")
    figure.savefig(PAPER / "figures" / f"{name}.png", dpi=300)
    plt.close(figure)


def ambiguity_figure(study):
    methods = study["design"]["methods"]
    intact = methods["nominal"]
    pilots = np.array(intact["pilots"])
    witness = intact["ambiguity_erased"]
    separation = witness["peak_delay"]
    n_tones = study["settings"]["n_tones"]
    keep = np.isin(pilots, witness["peak_survivors"])
    phasors = np.exp(2j * np.pi * separation * pilots)
    centroid = phasors[keep].mean()

    figure = plt.figure(figsize=(3.095, 2.62))
    profile = figure.add_axes((0.13, 0.53, 0.845, 0.34))
    circle = figure.add_axes((0.05, 0.055, 0.30, 0.30))
    layouts = figure.add_axes((0.49, 0.095, 0.46, 0.23))
    with np.load(RESULTS / "erasures_4" / "ambiguity.npz") as curves:
        delta = curves["delay_samples"]
        intact_profile = np.abs(np.exp(2j * np.pi * delta[:, None] * pilots / n_tones).mean(axis=1))
        profile.plot(delta, intact_profile, color=COLORS["intact"], ls=":", label="Intact PSL, no loss")
        profile.plot(delta, curves["nominal"], color=COLORS["nominal"], ls="--", label="Intact PSL, erased")
        profile.plot(delta, curves["robust"], color=COLORS["robust"], label="Proposed, erased")
    profile.set(xlim=(1, 12), ylim=(0, 1.02), xticks=(1, 4, 7, 10, 12), yticks=(0, 0.5, 1),
                xlabel="Delay separation (samples)", ylabel="Correlation")
    peak_samples = separation * n_tones
    profile.axvline(peak_samples, color="#B3BEC8", lw=0.7, ls=":", zorder=0)
    profile.plot(peak_samples, witness["lower"], "o", ms=3, color=COLORS["nominal"])
    profile.grid(axis="y", alpha=0.19, lw=0.55)
    handles, labels = profile.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.13, 1.005), ncol=2,
                  fontsize=6.1, columnspacing=0.75, handlelength=1.45, handletextpad=0.35,
                  borderaxespad=0)

    angles = np.linspace(0, 2 * np.pi, 256)
    circle.plot(np.cos(angles), np.sin(angles), lw=0.65, color="#ADB8C3")
    circle.axhline(0, color="#DFE5EA", lw=0.45)
    circle.axvline(0, color="#DFE5EA", lw=0.45)
    circle.scatter(phasors.real[~keep], phasors.imag[~keep], marker="x", color="#656F79",
                   s=13, linewidth=0.8, zorder=3)
    circle.scatter(phasors.real[keep], phasors.imag[keep], color=COLORS["nominal"], s=8,
                   linewidth=0, zorder=4)
    circle.annotate("", (centroid.real, centroid.imag), (0, 0),
                    arrowprops={"arrowstyle": "-|>", "color": COLORS["nominal"], "lw": 0.85,
                                "shrinkA": 0, "shrinkB": 0})
    circle.set(xlim=(-1.13, 1.13), ylim=(-1.13, 1.13), aspect="equal")
    circle.axis("off")

    robust_pilots = np.array(methods["robust"]["pilots"])
    layouts.hlines((0, 1), 0, n_tones - 1, color="#C0C8CD", linewidth=0.55)
    layouts.scatter(pilots[keep], np.ones(keep.sum()), s=10, color=COLORS["nominal"], zorder=3)
    layouts.scatter(pilots[~keep], np.ones((~keep).sum()), marker="x", s=15,
                    color="#646464", linewidth=0.8, zorder=3)
    layouts.scatter(robust_pilots, np.zeros(len(robust_pilots)), marker="D", s=9,
                    color=COLORS["robust"], zorder=3)
    layouts.set(xlim=(-5, n_tones + 4), ylim=(-0.48, 1.48), xticks=[0, 32, 64, 96, 127],
                yticks=[0, 1], yticklabels=["Proposed", "Intact PSL"], xlabel="Pilot index")
    layouts.tick_params(axis="both", length=0, pad=1.8, labelsize=6.3)
    layouts.spines[["left", "bottom"]].set_visible(False)
    layouts.xaxis.label.set_size(7)
    figure.text(0.010, 0.864, "(a)", ha="left", va="top", fontsize=7)
    figure.text(0.045, 0.360, "(b)", ha="left", va="top", fontsize=7)
    figure.text(0.40, 0.360, "(c)", ha="left", va="top", fontsize=7)
    export(figure, "ambiguity_geometry")


def receiver_figure(snr, physical):
    figure, axes = plt.subplots(1, 2, figsize=(6.40, 2.43), gridspec_kw={"width_ratios": [1.36, 1.0]})
    left, right = axes
    snrs = (0.0, 2.0, 4.0, 6.0)
    for method, (label, linestyle, marker) in STYLES.items():
        rows = [snr["methods"][method]["rates"][str(db)] for db in snrs]
        rates = np.array([r["outlier_rate"] for r in rows])
        confidence = np.array([r["outlier_ci95"] for r in rows])
        left.errorbar(snrs, rates, yerr=[rates - confidence[:, 0], confidence[:, 1] - rates],
                      color=COLORS[method], ls=linestyle, marker=marker, label=label,
                      capsize=1.5, elinewidth=0.65, markersize=3.15,
                      lw=1.35 if method == "robust" else 1.00, zorder=4 if method == "robust" else 3)
    left.set(xlabel="Per-pilot signal-to-noise ratio (dB)", ylabel="Large-error probability",
             yscale="log", xticks=snrs, ylim=(0.0019, 0.86), title="(a) Difficult masks")
    left.grid(axis="y", alpha=0.18, lw=0.65)
    for idx, kind in enumerate(physical):
        rows = {p["pattern"]: p for p in kind["methods"] if p["snr_db"] == 4.0}
        for method, offset in (("nominal", -0.16), ("robust", 0.16)):
            row = rows[method]
            percent = 100 * row["outlier_rate"]
            lo, hi = 100 * np.array(row["outlier_ci95"])
            right.bar(idx + offset, percent, width=0.29, color=COLORS[method],
                      hatch=None if method == "nominal" else "///", edgecolor=COLORS[method],
                      alpha=0.92 if method == "nominal" else 0.82,
                      label=STYLES[method][0] if idx == 0 else None,
                      yerr=[[percent - lo], [hi - percent]],
                      error_kw={"ecolor": "black", "lw": 0.78, "capsize": 2, "capthick": 0.78})
            right.text(idx + offset, hi + 0.027, f"{percent:.3f}", ha="center", va="bottom", fontsize=6.4)
    right.set(xticks=(0, 1), xticklabels=("One band", "Two bands"), ylim=(0, 0.74),
              yticks=(0.0, 0.2, 0.4, 0.6), ylabel="Large-error rate at 4 dB (%)",
              title="(b) Matched blanked bandwidth")
    right.grid(axis="y", alpha=0.18, lw=0.65)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3,
                  columnspacing=1.6, handlelength=2.6, handletextpad=0.55, fontsize=7.2)
    figure.subplots_adjust(left=0.102, right=0.985, bottom=0.192, top=0.75, wspace=0.30)
    export(figure, "receiver_results")


def thresholds_figure(data):
    fig, ax = plt.subplots(figsize=(3.095, 1.46))
    for method in ("nominal", "mean_mask_zzb", "max_mask_zzb", "robust"):
        label, linestyle, marker = STYLES[method]
        records = data["methods"][method]
        ax.plot([r["threshold_samples"] for r in records],
                [r["events"] / data["trials"] for r in records], color=COLORS[method],
                linestyle=linestyle, marker=marker, ms=3, label=label)
    ax.set(xlabel="Large-error threshold (samples)", ylabel="Tail probability",
           yscale="log", xticks=(0.5, 1, 2, 4, 6), xticklabels=("0.5", "1", "2", "4", "6"))
    ax.grid(axis="y", alpha=0.22, lw=0.6)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.56, 1.02), ncol=2,
               columnspacing=1.0, handlelength=1.5, fontsize=6.5)
    fig.subplots_adjust(left=0.19, right=0.98, bottom=0.26, top=0.73)
    export(fig, "threshold_tail")


def latex_results(baselines, density, study, physical, snr, benchmark, all_masks, detector):
    labels = {"uniform": "Uniform", "nominal": "Intact PSL", "zzb": "Intact ZZB",
              "mean_mask_zzb": "Mean-erasure ZZB", "max_mask_zzb": "Max-erasure ZZB",
              "robust": r"\textbf{Proposed}"}
    methods = baselines["4"]["methods"]
    rows = []
    for key, label in labels.items():
        item = methods[key]
        upper = item["ambiguity_erased"]["upper"]
        pair = 100 * item["max_binary_pep_bounds"][1]
        hard = 100 * item["screened_mask_confirmation"]["outlier_rate"]
        mean = 100 * item["uniform_mask_confirmation"]["outlier_rate"]
        upper = np.ceil(upper * 10_000) / 10_000
        pair = np.ceil(pair * 1000) / 1000
        rows.append(f"{label} & {upper:.4f} & {pair:.3f} & {hard:.3f} & {mean:.3f}" + r" \\")
    (PAPER / "table_primary.tex").write_text("\n".join([*rows, r"\bottomrule"]) + "\n")

    rows = []
    three = baselines["3"]["methods"]
    for n, m, r, baseline, robust, get_rate in (
        (128, 8, 2, density[0]["design"]["methods"]["nominal"], density[0]["design"]["methods"]["robust"],
         lambda method: density[0]["awgn"][method]["erased"]["4.0"]["outlier_rate"]),
        (128, 12, 3, three["nominal"], three["robust"],
         lambda method: three[method]["screened_mask_confirmation"]["outlier_rate"]),
        (128, 12, 4, methods["nominal"], methods["robust"],
         lambda method: methods[method]["screened_mask_confirmation"]["outlier_rate"]),
        (256, 16, 4, density[1]["design"]["methods"]["nominal"], density[1]["design"]["methods"]["robust"],
         lambda method: density[1]["awgn"][method]["erased"]["4.0"]["outlier_rate"]),
    ):
        u = np.ceil(10_000 * np.array([item["ambiguity_erased"]["upper"] for item in (baseline, robust)])) / 10_000
        rates = [100 * get_rate(key) for key in ("nominal", "robust")]
        rows.append(f"{n} & {m} & {r} & {u[0]:.4f} / {u[1]:.4f} & "
                    f"{rates[0]:.3f} / {rates[1]:.3f}" + r" \\")
    (PAPER / "table_density.tex").write_text("\n".join([*rows, r"\bottomrule"]) + "\n")

    rows = []
    for key, label in labels.items():
        item = all_masks["methods"][key]
        quantiles = item["screen_empirical_quantiles"]
        confirmed = item["top10_confirmation"]["rate"]
        rows.append(f"{label} & {quantiles['p95'] * 100:.3f} & {quantiles['p99'] * 100:.3f} & "
                    f"{confirmed * 100:.3f}" + r" \\")
    (PAPER / "table_masks.tex").write_text("\n".join([*rows, r"\bottomrule"]) + "\n")

    rows = []
    for case in detector["cases"]:
        for echo, modes in case["by_echo_power_db"].items():
            for target, mode in (("0.5", "energy_0p5pct"), ("5", "energy_5pct")):
                nominal = modes[mode]["nominal"]
                proposed = modes[mode]["robust"]
                interval = nominal["proposed_vs_this_method"]["paired_difference_ci95_wald"]
                low, high = (100 * bound for bound in interval)
                rows.append(f"{case['interferer_count']} & ${echo}$ & {target} & "
                            f"{100 * nominal['outlier_rate']:.3f} & {100 * proposed['outlier_rate']:.3f} & "
                            f"$[{low:.3f},{high:.3f}]$" + r" \\")
    (PAPER / "table_detector.tex").write_text("\n".join([*rows, r"\bottomrule"]) + "\n")

    nominal_upper = methods["nominal"]["ambiguity_erased"]["upper"]
    robust_upper = methods["robust"]["ambiguity_erased"]["upper"]
    rate_nominal = methods["nominal"]["screened_mask_confirmation"]["outlier_rate"]
    rate_robust = methods["robust"]["screened_mask_confirmation"]["outlier_rate"]
    two = {p["pattern"]: p["outlier_rate"] for p in physical[1]["methods"] if p["snr_db"] == 4.0}
    one = {p["pattern"]: p["outlier_rate"] for p in physical[0]["methods"] if p["snr_db"] == 4.0}
    macros = {
        "NominalU": f"{nominal_upper:.4f}", "RobustU": f"{robust_upper:.4f}",
        "RadiusDb": f"{10 * np.log10((1 - robust_upper) / (1 - nominal_upper)):.2f}",
        "NominalHard": f"{100 * rate_nominal:.2f}", "RobustHard": f"{100 * rate_robust:.2f}",
        "HardReduction": f"{100 * (1 - rate_robust / rate_nominal):.1f}",
        "OneNominal": f"{100 * one['nominal']:.3f}", "OneRobust": f"{100 * one['robust']:.3f}",
        "TwoNominal": f"{100 * two['nominal']:.3f}", "TwoRobust": f"{100 * two['robust']:.3f}",
        "NominalIntact": f"{study['design']['methods']['nominal']['ambiguity_nominal']['upper']:.4f}",
        "RobustIntact": f"{study['design']['methods']['robust']['ambiguity_nominal']['upper']:.4f}",
        "MarginPercent": f"{100 * ((1 - robust_upper) / (1 - nominal_upper) - 1):.0f}",
        "SpeedSmall": f"{benchmark['benchmarks'][0]['median_speedup']:.1f}",
        "SpeedLarge": f"{benchmark['benchmarks'][1]['median_speedup']:.1f}",
        "NominalSix": f"{100 * snr['methods']['nominal']['rates']['6.0']['outlier_rate']:.3f}",
        "RobustSix": f"{100 * snr['methods']['robust']['rates']['6.0']['outlier_rate']:.3f}",
        "SixReduction": f"{100 * (1 - snr['methods']['robust']['rates']['6.0']['events'] / snr['methods']['nominal']['rates']['6.0']['events']):.1f}",
        "NominalPeakLag": f"{benchmark['primary_layout_stats']['nominal']['strongest_erased_lag_samples']:.2f}",
        "RobustAtNominalPeak": f"{benchmark['primary_layout_stats']['robust']['worst_mask_at_nominal_peak_lag']:.3f}",
        "NominalTop": f"{100 * all_masks['methods']['nominal']['top10_confirmation']['rate']:.3f}",
        "RobustTop": f"{100 * all_masks['methods']['robust']['top10_confirmation']['rate']:.3f}",
        "TopReduction": f"{100 * (1 - all_masks['methods']['robust']['top10_confirmation']['rate'] / all_masks['methods']['nominal']['top10_confirmation']['rate']):.1f}",
    }
    (PAPER / "numbers.tex").write_text(
        "\n".join(r"\newcommand{\%s}{%s}" % (key, value) for key, value in macros.items()) + "\n"
    )
    layout_commands = {}
    for label, method in (("Nominal", "nominal"), ("Robust", "robust")):
        item = methods[method]
        certificate = item["ambiguity_erased"]
        for name, indices in (("Pilots", item["pilots"]), ("Witness", certificate["peak_survivors"]),
                              ("HardMask", item["screening"]["selected_survivors"])):
            layout_commands[f"{label}{name}"] = ", ".join(str(k) for k in indices)
        layout_commands[f"{label}Envelope"] = (
            f"({np.floor(certificate['lower'] * 1e7) / 1e7:.7f}, "
            f"{np.ceil(certificate['upper'] * 1e7) / 1e7:.7f}, {item['spread_worst']:.3f})"
        )
    (PAPER / "supplement_layouts.tex").write_text(
        "\n".join(r"\newcommand{\%s}{%s}" % (key, value) for key, value in layout_commands.items()) + "\n"
    )


def main():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.10, "pdf.fonttype": 42,
    })
    (PAPER / "figures").mkdir(exist_ok=True)
    study = load("erasures_4/results.json")
    baselines = load("erasure_baselines.json")
    density = load("density_study.json")
    physical = load("multinotch.json")
    snr = load("snr_completion.json")
    benchmark = load("window_benchmark.json")
    ambiguity_figure(study)
    receiver_figure(snr, physical)
    thresholds_figure(load("threshold_sensitivity.json"))
    latex_results(baselines, density, study, physical, snr, benchmark, load("all_masks.json"),
                  load("detector_study.json"))


if __name__ == "__main__":
    main()
