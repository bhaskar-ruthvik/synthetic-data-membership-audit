# Forest plots for the paper, drawn at single-column width (88 mm). Values: AUROC (or TPR) with 95%
# bootstrap intervals, copied from each condition's metrics.json (metrics_dump.json here).
R = {"c": "blueD", "f": True}
S = {"c": "greenD!80!black", "f": False}
M = {"c": "purpleD", "f": True}
G = {"c": "grayD", "f": True}
SF = {"c": "greenD!80!black", "f": True}
Q = {"c": "black!80", "f": True, "m": "square"}


def mark(sty, x, y):
    shape = (rf"+(-0.75,-0.75) rectangle +(0.75,0.75)" if sty.get("m") == "square" else "circle (0.75)")
    pos = f"({x:.2f},{y:.2f})"
    if sty.get("m") == "square":
        pos = f"({x:.2f},{y:.2f}) "
    if sty["f"]:
        return rf"\fill[{sty['c']}] {pos} {shape};"
    return rf"\draw[{sty['c']},fill=white,line width=0.6pt] {pos} {shape};"


def fig(name, groups, x0, x1, ticks, xlabel, legend=None, ref=0.5, ref_label="chance", lw=36, pw=48,
        fmt="{:.2f}", row=4.4):
    def x(v):
        return (v - x0) / (x1 - x0) * pw
    L = [r"\documentclass{article}\input{style}\begin{document}\savebox\fig{\begin{tikzpicture}[x=1mm,y=1mm]"]
    y = 0
    for title, items in groups:
        L.append(rf"\node[anchor=west,font=\footnotesize\bfseries] at (-{lw},{y}) {{{title}}};")
        y -= row
        for lab, pts in items:
            L.append(rf"\node[anchor=west,font=\footnotesize] at (-{lw - 2},{y}) {{{lab}}};")
            k = len(pts)
            off = [0] if k == 1 else ([0.8, -0.8] if k == 2 else [1.2, 0, -1.2])
            for (v, lo, hi, sty), o in zip(pts, off):
                L.append(rf"\draw[{sty['c']},line width=0.7pt] ({x(lo):.2f},{y + o}) -- ({x(hi):.2f},{y + o});")
                L.append(mark(sty, x(v), y + o))
            y -= row
    yb = y + row / 2
    L.append(rf"\draw[black!50,dashed] ({x(ref):.2f},2) -- ({x(ref):.2f},{yb});")
    L.append(rf"\node[lbl,above] at ({x(ref):.2f},1.5) {{{ref_label}}};")
    L.append(rf"\draw[black!60] (0,{yb}) -- ({pw},{yb});")
    for t in ticks:
        L.append(rf"\draw[black!60] ({x(t):.2f},{yb}) -- ++(0,-0.9) node[below,font=\scriptsize] {{{fmt.format(t)}}};")
    L.append(rf"\node[font=\footnotesize] at ({pw / 2},{yb - 7}) {{{xlabel}}};")
    if legend:
        n = len(legend)
        span = pw + lw
        for i, (lab, sty) in enumerate(legend):
            px = -lw + 2 + i * span / n
            L.append(mark(sty, px, yb - 12))
            L.append(rf"\node[anchor=west,font=\scriptsize] at ({px + 1.5},{yb - 12}) {{{lab}}};")
    L.append(r"\end{tikzpicture}}\figpage\end{document}")
    open(name + ".tex", "w").write("\n".join(L))


# Main text: attacks at n = 16 (50 games).
fig("attacks", [
    ("Synthetic release", [
        ("Copy", [(0.513, 0.500, 0.526, G)]),
        ("Likelihood", [(0.547, 0.532, 0.563, R)]),
        ("Likelihood + LiRA", [(0.560, 0.544, 0.576, R)])]),
    ("Student model", [
        ("Likelihood", [(0.516, 0.507, 0.526, M)]),
        ("Likelihood + LiRA", [(0.513, 0.503, 0.522, M)])]),
    ("Student text", [
        ("Copy", [(0.509, 0.498, 0.519, G)]),
        ("Likelihood", [(0.531, 0.521, 0.540, S)]),
        ("Likelihood + LiRA", [(0.541, 0.532, 0.552, S)])]),
], 0.48, 0.60, [0.48, 0.52, 0.56, 0.60], r"AUROC, 95\% interval (\textit{n} = 16, 50 games)")

# Main text: defenses, n = 16, 5 games each.
fig("defenses", [
    ("Filters (\\textit{n} = 16, 5 games)", [
        ("No defense", [(0.567, 0.533, 0.600, R), (0.545, 0.526, 0.563, S)]),
        ("Copy filter", [(0.562, 0.524, 0.600, R), (0.534, 0.516, 0.551, S)]),
        ("Matched filter, 64 to 16", [(0.571, 0.534, 0.607, R), (0.542, 0.534, 0.547, S)]),
        ("Random drop, 64 to 16", [(0.566, 0.528, 0.602, R), (0.539, 0.525, 0.552, S)])]),
    ("Generation side (\\textit{n} = 16, 5 games)", [
        ("Paraphrased demos", [(0.563, 0.527, 0.596, R), (0.533, 0.522, 0.543, S)]),
        ("Task description only", [(0.512, 0.478, 0.544, R), (0.498, 0.478, 0.518, S)])]),
    ("192-record pool per topic (5 games)", [
        ("Plain generation", [(0.510, 0.449, 0.568, R), (0.509, 0.499, 0.524, S)]),
        ("DP, ε ≈ 12.7", [(0.502, 0.456, 0.547, R), (0.497, 0.492, 0.502, S)]),
        ("DP, ε ≈ 7.7", [(0.506, 0.457, 0.550, R), (0.493, 0.484, 0.501, S)]),
        ("DP, ε ≈ 5.4", [(0.506, 0.466, 0.545, R), (0.503, 0.490, 0.517, S)])]),
], 0.44, 0.62, [0.44, 0.48, 0.52, 0.56, 0.60], r"LiRA AUROC, 95\% interval",
    legend=[("Release", R), ("Student text", S)])

# Main text (discussion): query access to the prompted teacher against release-only access.
fig("query", [
    ("Demonstrations per prompt", [
        ("\\textit{n} = 4 (50 games)", [(0.940, 0.935, 0.945, Q), (0.598, 0.585, 0.612, R), (0.580, 0.569, 0.591, S)]),
        ("\\textit{n} = 16 (50 games)", [(0.960, 0.956, 0.963, Q), (0.560, 0.544, 0.576, R), (0.541, 0.532, 0.552, S)]),
        ("\\textit{n} = 64 (13 games)", [(0.977, 0.973, 0.981, Q), (0.535, 0.496, 0.570, R), (0.510, 0.500, 0.521, S)])]),
    ("Defenses (\\textit{n} = 16, 5 games)", [
        ("No defense", [(0.957, 0.948, 0.966, Q), (0.567, 0.533, 0.600, R), (0.545, 0.526, 0.563, S)]),
        ("Paraphrased demos", [(0.708, 0.681, 0.733, Q), (0.563, 0.527, 0.596, R), (0.533, 0.522, 0.543, S)])]),
], 0.45, 1.0, [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], r"LiRA AUROC, 95\% interval",
    legend=[("Query access", Q), ("Release", R), ("Student text", S)], row=5.2)

# Appendix: TPR at 1% FPR (calibrated on half of each game's non-members), same conditions.
fig("tpr", [
    ("Attacks (\\textit{n} = 16, 50 games)", [
        ("Release, copy", [(0.8, 0.6, 1.0, G)]),
        ("Release, LiRA", [(2.2, 1.7, 4.1, R)]),
        ("Student model, LiRA", [(1.6, 0.9, 2.5, M)]),
        ("Student text, LiRA", [(1.9, 1.1, 2.9, S)])]),
    ("Defenses (\\textit{n} = 16, 5 games)", [
        ("No defense", [(3.9, 2.0, 6.5, R), (2.8, 0.9, 5.1, S)]),
        ("Copy filter", [(4.6, 2.3, 7.1, R), (3.8, 2.8, 4.6, S)]),
        ("Matched filter, 64 to 16", [(2.2, 1.2, 4.8, R), (2.6, 1.6, 4.1, S)]),
        ("Random drop, 64 to 16", [(6.4, 4.0, 9.0, R), (2.1, 0.4, 4.9, S)]),
        ("Paraphrased demos", [(4.1, 2.2, 6.4, R), (2.6, 1.6, 3.8, S)]),
        ("Task description only", [(0.8, 0.0, 1.5, R), (1.4, 0.5, 2.6, S)])]),
    ("192-record pool per topic (5 games)", [
        ("Plain generation", [(2.0, 1.0, 5.0, R), (1.6, 0.7, 5.0, S)]),
        ("DP, ε ≈ 12.7", [(1.4, 0.5, 3.3, R), (0.1, 0.0, 2.4, S)]),
        ("DP, ε ≈ 7.7", [(0.8, 0.1, 2.1, R), (1.2, 0.8, 1.6, S)]),
        ("DP, ε ≈ 5.4", [(1.2, 0.5, 2.5, R), (0.5, 0.1, 1.7, S)])]),
], 0, 10, [0, 2, 4, 6, 8, 10], r"TPR at 1\% FPR (\%), 95\% interval", ref=1, ref_label=r"chance (1\%)",
    legend=[("Release", R), ("Student text", S)], fmt="{:.0f}")
