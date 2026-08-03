"""Generate image-quality figures for the JMI draft."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy.ndimage import gaussian_filter


OUT = Path(__file__).resolve().parent
RNG = np.random.default_rng(20260516)
METRICS = {}


def disk(n, radius, center=None):
    if center is None:
        center = ((n - 1) / 2, (n - 1) / 2)
    y, x = np.ogrid[:n, :n]
    return ((x - center[1]) ** 2 + (y - center[0]) ** 2) <= radius**2


def gaussian_blob(n, sigma, center=None):
    if center is None:
        center = ((n - 1) / 2, (n - 1) / 2)
    y, x = np.ogrid[:n, :n]
    blob = np.exp(-((x - center[1]) ** 2 + (y - center[0]) ** 2) / (2 * sigma**2))
    return blob / blob.max()


def normalize01(im):
    lo, hi = np.percentile(im, [1, 99])
    return np.clip((im - lo) / (hi - lo), 0, 1)


def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)


def covariance_background(n, corr_length, clutter_fraction, clutter_sigma, sigma_total, rng):
    noise = rng.normal(0, 1, (n, n))
    if corr_length > 0:
        noise = gaussian_filter(noise, corr_length)
    noise = (noise - noise.mean()) / noise.std()

    clutter = gaussian_filter(rng.normal(0, 1, (n, n)), clutter_sigma)
    clutter = (clutter - clutter.mean()) / clutter.std()

    independent_weight = np.sqrt(max(0.0, 1.0 - clutter_fraction**2))
    background = independent_weight * noise + clutter_fraction * clutter
    return sigma_total * (background - background.mean()) / background.std()


def npw_matched_filter_dprime(signal, background_sampler, nsamples=800):
    responses = np.empty(nsamples, dtype=float)
    for _ in range(nsamples):
        responses[_] = np.sum(signal * background_sampler())
    return float(np.sum(signal * signal) / responses.std(ddof=1))


def metric_ladder():
    steps = [
        ("CNR", "local contrast relative to noise"),
        ("Rose model", "CNR plus signal area\nexplicit assumptions"),
        ("Linear observers", "signal, covariance,\nand observer template"),
        ("OAIQ", "task, ensemble, observer,\nand figure of merit"),
    ]
    fig, ax = plt.subplots(figsize=(6.6, 7.0))
    ax.set_axis_off()

    ys = np.linspace(0.84, 0.22, len(steps))
    colors = ["#e9eef6", "#e7f2ee", "#f5eedf", "#efe8f3"]
    for i, ((title, subtitle), y, color) in enumerate(zip(steps, ys, colors)):
        ax.add_patch(
            FancyBboxPatch(
                (0.20, y - 0.067),
                0.60,
                0.134,
                boxstyle="round,pad=0.018",
                facecolor=color,
                edgecolor="#333333",
                linewidth=1.2,
                transform=ax.transAxes,
            )
        )
        ax.text(0.5, y + 0.025, title, ha="center", va="center", fontsize=14, fontweight="bold")
        ax.text(
            0.5,
            y - 0.026,
            subtitle,
            ha="center",
            va="center",
            fontsize=11.5,
            linespacing=1.25,
        )
        if i < len(steps) - 1:
            ax.annotate(
                "",
                xy=(0.5, ys[i + 1] + 0.085),
                xytext=(0.5, y - 0.085),
                arrowprops={"arrowstyle": "->", "linewidth": 1.6, "color": "#333333"},
            )

    save(fig, "metric_ladder.png")


def contrast_noise_grid():
    n = 96
    contrasts = [0.36, 0.24, 0.14]
    sigmas = [0.06, 0.11, 0.17]
    mask = disk(n, 8)
    fig, axes = plt.subplots(3, 3, figsize=(7.3, 6.9))
    for i, c in enumerate(contrasts):
        for j, sigma in enumerate(sigmas):
            im = 0.45 + RNG.normal(0, sigma, (n, n))
            im[mask] += c
            axes[i, j].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            for spine in axes[i, j].spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_color("#555555")
            axes[i, j].text(
                0.05,
                0.08,
                rf"$\mathrm{{CNR}}={c / sigma:.1f}$",
                transform=axes[i, j].transAxes,
                color="white",
                fontsize=8.5,
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "black", "alpha": 0.58, "edgecolor": "none"},
            )
            if i == 0:
                axes[i, j].set_title(rf"$\sigma={sigma:.2f}$", fontsize=11, pad=8)
            if j == 0:
                axes[i, j].set_ylabel(rf"$\Delta={c:.2f}$", fontsize=11, rotation=0, labelpad=28, va="center")
    fig.text(0.52, 0.985, "Increasing noise standard deviation", ha="center", va="top", fontsize=12)
    fig.text(0.015, 0.50, "Decreasing signal amplitude", ha="left", va="center", rotation=90, fontsize=12)
    plt.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.04, wspace=0.11, hspace=0.18)
    save(fig, "contrast_noise_grid.png")


def equal_cnr_area():
    n = 112
    radii = [1.5, 5.0, 21.0]
    sigma = 0.14
    contrast = 0.22
    fig = plt.figure(figsize=(9.2, 4.9))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.10], wspace=0.34, hspace=0.18)
    image_axes = [fig.add_subplot(gs[0, j]) for j in range(3)]
    support_axes = [fig.add_subplot(gs[1, j]) for j in range(3)]
    plot_ax = fig.add_subplot(gs[:, 3])

    cases = []
    for j, r in enumerate(radii):
        m = disk(n, r)
        im = 0.45 + RNG.normal(0, sigma, (n, n))
        im[m] += contrast
        area = int(m.sum())
        dprime = contrast / sigma * np.sqrt(area)
        cases.append((["small", "medium", "large"][j], area, dprime))

        image_axes[j].imshow(im, cmap="gray", vmin=0, vmax=1)
        image_axes[j].set_title(["small support", "medium support", "large support"][j], fontsize=10, pad=7)
        image_axes[j].text(
            0.05,
            0.08,
            rf"$\mathrm{{CNR}}={contrast / sigma:.2f}$",
            transform=image_axes[j].transAxes,
            color="white",
            fontsize=8.5,
            ha="left",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "black", "alpha": 0.58, "edgecolor": "none"},
        )

        support_axes[j].imshow(m, cmap="gray", vmin=0, vmax=1)
        support_axes[j].text(
            0.5,
            -0.10,
            rf"$A={area}$ px,  $d'_{{\rm white}}\approx{dprime:.1f}$",
            transform=support_axes[j].transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
        )

        for ax in (image_axes[j], support_axes[j]):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.8)
                spine.set_color("#555555")

        METRICS.setdefault("equal_cnr_area", []).append(
            {
                "case": ["small disk", "medium disk", "large disk"][j],
                "cnr": contrast / sigma,
                "area": area,
                "dprime": dprime,
            }
        )

    support_axes[0].set_ylabel("known\nsupport", fontsize=10, rotation=0, labelpad=30, va="center")
    image_axes[0].set_ylabel("image", fontsize=10, rotation=0, labelpad=30, va="center")

    labels = [case[0] for case in cases]
    relative_dprime = [case[2] / cases[0][2] for case in cases]
    bars = plot_ax.bar(
        labels,
        relative_dprime,
        color=["#9fb7d7", "#8bbfa8", "#d9b875"],
        edgecolor="#333333",
        linewidth=0.8,
    )
    for bar, hatch in zip(bars, ["", "//", "\\\\"]):
        bar.set_hatch(hatch)
    for x, val in enumerate(relative_dprime):
        plot_ax.text(x, val + 0.45, f"{val:.1f}x", ha="center", va="bottom", fontsize=9)
    plot_ax.set_title("white-noise\nrelative $d'$", fontsize=10, pad=8)
    plot_ax.set_ylim(0, max(relative_dprime) * 1.25)
    plot_ax.spines["top"].set_visible(False)
    plot_ax.spines["right"].set_visible(False)
    plot_ax.tick_params(axis="x", labelsize=9)

    fig.text(0.39, 0.985, rf"Equal local CNR = {contrast / sigma:.2f}; unequal integrated evidence", ha="center", va="top", fontsize=12)
    plt.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.12)
    save(fig, "equal_cnr_area.png")


def fixed_cnr_covariance():
    n = 72
    radii = [4, 7, 11, 14, 18]
    corr = [0.0, 0.8, 1.8, 3.2, 5.2]
    fig, axes = plt.subplots(4, 5, figsize=(9.2, 7.2), facecolor="black")
    for i in range(4):
        for j, r in enumerate(radii):
            noise = RNG.normal(0, 1, (n, n))
            if corr[j] > 0:
                noise = gaussian_filter(noise, corr[j])
            noise = (noise - noise.mean()) / noise.std()
            texture = gaussian_filter(RNG.normal(0, 1, (n, n)), 4 + i)
            texture = (texture - texture.mean()) / texture.std()
            total = 0.12 * noise + 0.05 * i * texture
            im = 0.45 + total
            im[disk(n, r)] += 0.18
            axes[i, j].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_axis_off()
    plt.subplots_adjust(wspace=0.14, hspace=0.14)
    save(fig, "fixed_cnr_covariance.png")


def fixed_signal_covariance():
    n = 86
    signal_sigma = 4.8
    sigma_total = 0.10
    contrast = 0.168
    corr_lengths = [0.0, 1.7, 3.8, 6.8]
    clutter_fractions = [0.0, 0.55, 0.85]
    rng = np.random.default_rng(20260517)
    signal = contrast * gaussian_blob(n, signal_sigma)

    fig, axes = plt.subplots(
        len(clutter_fractions),
        len(corr_lengths),
        figsize=(8.2, 6.25),
        facecolor="white",
    )
    for i, clutter_fraction in enumerate(clutter_fractions):
        for j, corr_length in enumerate(corr_lengths):
            background = covariance_background(
                n,
                corr_length,
                clutter_fraction,
                signal_sigma,
                sigma_total,
                rng,
            )
            dprime_rng = np.random.default_rng(30000 + 100 * i + j)
            dprime = npw_matched_filter_dprime(
                signal,
                lambda: covariance_background(
                    n,
                    corr_length,
                    clutter_fraction,
                    signal_sigma,
                    sigma_total,
                    dprime_rng,
                ),
            )
            METRICS.setdefault("covariance_grid", []).append(
                {
                    "corr_length": corr_length,
                    "clutter_fraction": clutter_fraction,
                    "cnr": contrast / sigma_total,
                    "dprime_npw": dprime,
                }
            )

            im = 0.45 + background + signal
            axes[i, j].imshow(im, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_axis_off()
            axes[i, j].text(
                0.04,
                0.08,
                rf"$d'_{{NPW}}\approx{dprime:.1f}$",
                transform=axes[i, j].transAxes,
                color="white",
                fontsize=8,
                ha="left",
                va="bottom",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "black", "alpha": 0.55, "edgecolor": "none"},
            )
            if i == 0:
                label = "white" if corr_length == 0 else rf"$\ell={corr_length:g}$ px"
                axes[i, j].set_title(label, fontsize=10, pad=6)
            if j == 0:
                axes[i, j].text(
                    -0.08,
                    0.5,
                    rf"$a={clutter_fraction:g}$",
                    transform=axes[i, j].transAxes,
                    rotation=90,
                    va="center",
                    ha="right",
                    fontsize=10,
                )

    fig.text(0.5, 0.985, "Increasing noise correlation length", ha="center", va="top", fontsize=13)
    fig.text(
        0.015,
        0.5,
        "Increasing signal-scale clutter contribution",
        ha="left",
        va="center",
        rotation=90,
        fontsize=13,
    )
    fig.text(0.5, 0.025, "Fixed smooth signal and fixed nominal peak CNR in every panel", ha="center", fontsize=11)
    plt.subplots_adjust(left=0.11, right=0.985, top=0.90, bottom=0.10, wspace=0.12, hspace=0.16)
    save(fig, "fixed_signal_covariance.png")


def covariance_dprime_plot():
    rows = METRICS["covariance_grid"]
    corr_lengths = sorted({row["corr_length"] for row in rows})
    clutter_fractions = sorted({row["clutter_fraction"] for row in rows})
    cnr = rows[0]["cnr"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    styles = [
        {"marker": "o", "linestyle": "-", "color": "#1f77b4"},
        {"marker": "s", "linestyle": "--", "color": "#d62728"},
        {"marker": "^", "linestyle": "-.", "color": "#2ca02c"},
    ]
    for idx, clutter_fraction in enumerate(clutter_fractions):
        vals = [
            next(
                row["dprime_npw"]
                for row in rows
                if row["corr_length"] == corr_length and row["clutter_fraction"] == clutter_fraction
            )
            for corr_length in corr_lengths
        ]
        ax.plot(
            corr_lengths,
            vals,
            linewidth=2,
            markersize=5.5,
            label=rf"$a={clutter_fraction:g}$",
            **styles[idx % len(styles)],
        )

    ax.axhline(cnr, color="#555555", linestyle="--", linewidth=1.4, label=rf"nominal peak CNR = {cnr:.2f}")
    ax.set_xlabel("Noise correlation length (pixels)")
    ax.set_ylabel(r"$d'_{\mathrm{NPW}}$")
    ax.set_title("Fixed nominal CNR, changing matched-filter detectability")
    ax.legend(frameon=False, fontsize=9)
    ax.set_ylim(bottom=0)
    save(fig, "fixed_cnr_dprime_plot.png")


def structured_backgrounds():
    n = 116
    signal = disk(n, 5, center=(52, 59)).astype(float) * 0.16
    base = gaussian_filter(RNG.normal(0, 1, (n, n)), 9)
    base += 0.6 * gaussian_filter(RNG.normal(0, 1, (n, n)), 4)
    base = 0.45 + 0.22 * (base - base.mean()) / base.std()
    panels = []
    panels.append(base + signal)
    panels.append(base + signal + RNG.normal(0, 0.09, (n, n)))
    panels.append(gaussian_filter(base + signal, 1.7))
    panels.append(0.45 + 0.28 * normalize01(gaussian_filter(RNG.normal(0, 1, (n, n)), 5)) + signal)
    panels.append(np.digitize(normalize01(base + signal), bins=[0.22, 0.40, 0.58, 0.76]) / 4)
    panels.append(gaussian_filter(base, 2.0) + signal)
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 5.9))
    labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)"]
    for ax, im, lab in zip(axes.ravel(), panels, labels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_axis_off()
        ax.text(0.5, -0.07, lab, transform=ax.transAxes, ha="center", va="top", fontsize=11)
    save(fig, "structured_backgrounds.png")


def equal_mse_reconstructions():
    n = 128
    rng = np.random.default_rng(20260518)
    signal = disk(n, 4.3, center=(54, 65)).astype(float) * 0.12
    signal_region = disk(n, 4.3, center=(54, 65))
    background_ring = disk(n, 12, center=(54, 65)) & ~disk(n, 6, center=(54, 65))

    def structured_background(local_rng):
        background = gaussian_filter(local_rng.normal(0, 1, (n, n)), 9)
        background += 0.55 * gaussian_filter(local_rng.normal(0, 1, (n, n)), 3)
        return 0.48 + 0.17 * (background - background.mean()) / background.std()

    background = structured_background(rng)
    truth = np.clip(background + signal, 0.08, 0.92)
    target_rmse = 0.070

    def match_to_rmse(reference, candidate):
        err = candidate - reference
        err = err - err.mean()
        rms = np.sqrt(np.mean(err**2))
        if rms == 0:
            return reference.copy()
        return reference + err * (target_rmse / rms)

    def white_noise_distortion(im, local_rng):
        return match_to_rmse(im, im + local_rng.normal(0, 1, im.shape))

    def blur_distortion(im, local_rng):
        return match_to_rmse(im, gaussian_filter(im, 2.0))

    def textured_noise_distortion(im, local_rng):
        texture = gaussian_filter(local_rng.normal(0, 1, im.shape), 4.5)
        return match_to_rmse(im, im + texture)

    def quantization_distortion(im, local_rng):
        return match_to_rmse(im, np.round(im * 5) / 5)

    def gray_shift_distortion(im, local_rng):
        return im + target_rmse

    distortions = [
        ("white noise", white_noise_distortion),
        ("blur", blur_distortion),
        ("textured noise", textured_noise_distortion),
        ("quantization", quantization_distortion),
        ("gray-level shift", gray_shift_distortion),
    ]

    def estimate_npw_dprime(distortion, seed, nsamples=800):
        local_rng = np.random.default_rng(seed)
        absent = np.empty((nsamples, n, n), dtype=np.float32)
        present = np.empty((nsamples, n, n), dtype=np.float32)
        for idx in range(nsamples):
            bg = structured_background(local_rng)
            im0 = np.clip(bg, 0.08, 0.92)
            im1 = np.clip(bg + signal, 0.08, 0.92)
            absent[idx] = distortion(im0, local_rng)
            present[idx] = distortion(im1, local_rng)
        template = present.mean(axis=0) - absent.mean(axis=0)
        response0 = np.einsum("ijk,jk->i", absent, template)
        response1 = np.einsum("ijk,jk->i", present, template)
        pooled_var = 0.5 * (response0.var(ddof=1) + response1.var(ddof=1))
        return float((response1.mean() - response0.mean()) / np.sqrt(pooled_var))

    white = white_noise_distortion(truth, rng)
    blurred = blur_distortion(truth, rng)
    texture = textured_noise_distortion(truth, rng)
    quantized = quantization_distortion(truth, rng)
    shifted = gray_shift_distortion(truth, rng)

    panels = [
        ("(a) original + signal", truth, None),
        ("(b) white noise", white, truth),
        ("(c) blur", blurred, truth),
        ("(d) textured noise", texture, truth),
        ("(e) quantization", quantized, truth),
        ("(f) gray-level shift", shifted, truth),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(8.6, 6.1))
    for ax, (label, im, ref) in zip(axes.ravel(), panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_axis_off()
        if ref is None:
            subtitle = label
        else:
            mse = np.mean((im - ref) ** 2)
            local_contrast = im[signal_region].mean() - im[background_ring].mean()
            ref_contrast = truth[signal_region].mean() - truth[background_ring].mean()
            case_name = label.replace("(", "").split(")", 1)[1].strip()
            distortion = next(item[1] for item in distortions if item[0] == case_name)
            dprime_npw = estimate_npw_dprime(distortion, 50000 + len(METRICS.get("equal_mse", [])))
            METRICS.setdefault("equal_mse", []).append(
                {
                    "case": case_name,
                    "mse": mse,
                    "contrast_ratio": local_contrast / ref_contrast,
                    "dprime_npw": dprime_npw,
                }
            )
            subtitle = f"{label}\nMSE={mse:.4f}"
        ax.text(0.5, -0.08, subtitle, transform=ax.transAxes, ha="center", va="top", fontsize=9)
    axes[0, 0].annotate(
        "",
        xy=(66, 55),
        xytext=(86, 72),
        arrowprops={"arrowstyle": "->", "color": "white", "linewidth": 2.0},
    )
    save(fig, "equal_mse_reconstructions.png")


def write_metric_summary():
    cnr_rows = METRICS["equal_cnr_area"]
    mse_rows = METRICS["equal_mse"]
    lines = [
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{\label{tab:metric-summary}Numerical summaries for the generated examples. CNR and MSE are held nearly constant within each block, while task-relevant quantities change. For the equal-MSE cases, SCR is the signal contrast ratio measured in the displayed image, and $d'_{\mathrm{NPW}}$ is estimated from simulated signal-present and signal-absent ensembles.}",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Example & Scalar metric & Value & Task-relevant quantity \\",
        r"\midrule",
    ]
    for row in cnr_rows:
        lines.append(
            f"{row['case']} & CNR & {row['cnr']:.2f} & "
            + r"$d'_{\mathrm{white}}="
            + f"{row['dprime']:.1f}"
            + r"$ \\"
        )
    lines.append(r"\midrule")
    for row in mse_rows:
        lines.append(
            f"{row['case']} & MSE & {row['mse']:.4f} & "
            + "SCR="
            + f"{row['contrast_ratio']:.2f}"
            + r", $d'_{\mathrm{NPW}}="
            + f"{row['dprime_npw']:.1f}"
            + r"$"
            + r" \\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    (OUT / "metric_summary.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    metric_ladder()
    contrast_noise_grid()
    equal_cnr_area()
    fixed_cnr_covariance()
    fixed_signal_covariance()
    covariance_dprime_plot()
    structured_backgrounds()
    equal_mse_reconstructions()
    write_metric_summary()
