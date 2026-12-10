"""Entry point. Toy illustration on synthetic data.

Sweeps arrival rate for three synthetic workload mixes on the toy server in
toy_server.py, and asks one question: at the same KV cache utilization, how
different are mean TTFT and mean ITL across mixes?

Inspired by Ramani et al., "An Approximate Queueing Model of LLM Inference
Serving for SLO-Driven Autoscaling" (arXiv:2609.20957). This script does not
reproduce or test that paper. All numbers come from the toy simulator.

The simulation uses only the Python standard library. The figure is drawn
with matplotlib if it is installed, otherwise with the built-in PNG writer
in plot_fallback.py. results.json does not depend on which is used.

Run from the repo root:  python3 src/run_demo.py
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toy_server as ts  # noqa: E402
import plot_fallback  # noqa: E402

# Toy workload mixes: (name, mean input tokens, mean output tokens).
MIXES = [("short_in", 128, 256), ("balanced", 512, 128), ("long_in", 2048, 64)]
LABELS = {"short_in": "short prompt, long output (128/256)",
          "balanced": "balanced (512/128)",
          "long_in": "long prompt, short output (2048/64)"}
STYLES = {"short_in": ("o", "-"), "balanced": ("s", "--"), "long_in": ("^", ":")}
TITLE = ("Toy simulator, synthetic data: same KV utilization, "
         "different latency by workload mix")

# Arrival rate as a fraction of the rough capacity estimate (toy sweep).
LOAD_FRACTIONS = [0.15, 0.3, 0.45, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1]
WARM_S, END_S = 10.0, 60.0          # measurement window in seconds
TTFT_SLO_MS, ITL_SLO_MS = 500.0, 25.0  # toy latency targets
THRESH_FRACTION = 0.6  # shared utilization = 0.6 x smallest per-mix max

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "results")


def interp(x, xs, ys):
    """Piecewise-linear interpolation on sorted xs, clamped at the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for k in range(1, len(xs)):
        if x <= xs[k]:
            x0, x1 = xs[k - 1], xs[k]
            if x1 == x0:
                return ys[k]
            return ys[k - 1] + (ys[k] - ys[k - 1]) * (x - x0) / (x1 - x0)
    return ys[-1]


def run_sweep():
    """Simulate every (mix, load) pair with its own fixed seed."""
    rows = []
    for i, (name, n_in, n_out) in enumerate(MIXES):
        cap = ts.capacity_estimate(n_in, n_out)
        for k, frac in enumerate(LOAD_FRACTIONS):
            arr, ni, no = ts.sample_requests(1000 * i + k, frac * cap, END_S,
                                             n_in, n_out)
            st = ts.simulate(arr, ni, no, WARM_S * 1000.0, END_S * 1000.0)
            st.update(mix=name, load=frac, rate=frac * cap)
            rows.append(st)
    return rows


def summarize(rows):
    """Latency per mix at one shared KV utilization, plus SLO edges."""
    by_mix = {}
    for name, _, _ in MIXES:
        rs = [r for r in rows if r["mix"] == name
              and math.isfinite(r["ttft_ms"]) and math.isfinite(r["itl_ms"])]
        if rs:
            by_mix[name] = sorted(rs, key=lambda r: r["kv_util"])

    u_star = THRESH_FRACTION * min(rs[-1]["kv_util"] for rs in by_mix.values())
    out = {"kv_threshold_pct": round(100.0 * u_star, 2)}
    for name, rs in by_mix.items():
        u = [r["kv_util"] for r in rs]
        itl = interp(u_star, u, [r["itl_ms"] for r in rs])
        ttft = interp(u_star, u, [r["ttft_ms"] for r in rs])
        out["itl_ms_" + name] = round(itl, 2)
        out["ttft_ms_" + name] = round(ttft, 1)
    for name, rs in by_mix.items():
        # Highest utilization among sweep points meeting both toy targets.
        ok = [r["kv_util"] for r in rs
              if r["ttft_ms"] <= TTFT_SLO_MS and r["itl_ms"] <= ITL_SLO_MS]
        out["edge_kv_pct_" + name] = round(100.0 * max(ok), 2) if ok else 0.0
    out["max_unfinished_frac"] = round(max(r["unfinished"] for r in rows), 4)
    return out, by_mix, u_star


def plot_matplotlib(plt, by_mix, u_star, path):
    """Two panels: ITL and TTFT against KV utilization, one curve per mix."""
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.75), dpi=120)
    for name, rs in by_mix.items():
        marker, ls = STYLES[name]
        u = [100.0 * r["kv_util"] for r in rs]
        axes[0].plot(u, [r["itl_ms"] for r in rs], color="black", marker=marker,
                     linestyle=ls, markersize=4, label=LABELS[name])
        axes[1].plot(u, [r["ttft_ms"] for r in rs], color="black", marker=marker,
                     linestyle=ls, markersize=4, label=LABELS[name])
    for ax, slo, lab in ((axes[0], ITL_SLO_MS, "mean ITL (ms)"),
                         (axes[1], TTFT_SLO_MS, "mean TTFT (ms)")):
        ax.axhline(slo, color="gray", linestyle="-.", linewidth=1)
        ax.axvline(100.0 * u_star, color="gray", linestyle=":", linewidth=1)
        ax.set_xscale("log")
        ax.set_xlabel("time-averaged KV utilization (%)", fontsize=8)
        ax.set_ylabel(lab, fontsize=8)
        ax.tick_params(labelsize=7)
    axes[1].set_yscale("log")
    axes[0].legend(fontsize=6, loc="upper left")
    fig.suptitle(TITLE, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_builtin(by_mix, u_star, path):
    """Same figure drawn with the standard-library PNG writer."""
    panels = []
    for key, slo, lab, ylog in (("itl_ms", ITL_SLO_MS, "mean ITL (ms)", False),
                                ("ttft_ms", TTFT_SLO_MS, "mean TTFT (ms), log", True)):
        series = [([100.0 * r["kv_util"] for r in rs], [r[key] for r in rs],
                   STYLES[name][0], STYLES[name][1])
                  for name, rs in by_mix.items()]
        panels.append({"xlabel": "time-averaged KV utilization (%), log",
                       "ylabel": lab, "xlog": True, "ylog": ylog,
                       "hline": slo, "vline": 100.0 * u_star,
                       "series": series})
    legend = [(STYLES[n][0], STYLES[n][1], "black", LABELS[n]) for n in by_mix]
    legend += [(None, "-.", "gray", "toy SLO target"),
               (None, ":", "gray", "shared KV utilization")]
    plot_fallback.two_panel(path, TITLE, panels, legend)


def plot(by_mix, u_star, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plot_builtin(by_mix, u_star, path)
        return "built-in PNG writer (matplotlib not installed)"
    plot_matplotlib(plt, by_mix, u_star, path)
    return "matplotlib"


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = run_sweep()
    out, by_mix, u_star = summarize(rows)

    print("Toy illustration on synthetic data (not a reproduction of any paper).")
    print(f"{'mix':<9} {'load':>5} {'req/s':>7} {'KV%':>7} {'TTFT ms':>9} {'ITL ms':>7}")
    for r in rows:
        print(f"{r['mix']:<9} {r['load']:>5.2f} {r['rate']:>7.2f} "
              f"{100 * r['kv_util']:>7.2f} {r['ttft_ms']:>9.1f} {r['itl_ms']:>7.2f}")
    print(f"\nAt a shared KV utilization of {out['kv_threshold_pct']:.2f}%:")
    for name in by_mix:
        print(f"  {name:<9} ITL {out['itl_ms_' + name]:>7.2f} ms   "
              f"TTFT {out['ttft_ms_' + name]:>8.1f} ms   "
              f"highest KV% meeting toy SLOs {out['edge_kv_pct_' + name]:.2f}")
    print(f"Max unfinished fraction in window: {out['max_unfinished_frac']}")

    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(out, f, indent=2)
    how = plot(by_mix, u_star, os.path.join(OUT_DIR, "figure.png"))
    print(f"Figure drawn with {how}.")
    print(f"Wrote results/results.json and results/figure.png "
          f"in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
