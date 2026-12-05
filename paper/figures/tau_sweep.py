# Appendix: attack-matched filter against random drop on the plain_n16 releases, by threshold tau.
# Release LiRA, 5 games; kept = share of the 1,600 samples left after filtering.
TAU = [4, 32, 64, 128, 256]
KEPT = [2.6, 36.5, 59.1, 83.4, 97.4]
AUC = {"m": [(0.507, 0.464, 0.547), (0.552, 0.513, 0.591), (0.556, 0.515, 0.597), (0.565, 0.528, 0.602), (0.565, 0.530, 0.599)],
       "r": [(0.509, 0.464, 0.551), (0.555, 0.513, 0.596), (0.556, 0.515, 0.598), (0.566, 0.531, 0.602), (0.566, 0.531, 0.600)]}
TPR = {"m": [(2.5, 0.6, 4.9), (3.9, 1.5, 7.2), (4.6, 2.1, 6.2), (5.1, 2.1, 7.2), (4.6, 2.4, 6.9)],
       "r": [(3.4, 1.2, 6.4), (6.2, 3.3, 8.5), (5.5, 2.4, 8.3), (4.9, 2.4, 7.5), (4.6, 2.3, 7.0)]}
W, H, DX = 62, 30, 12.4
STY = {"m": ("blueD", True), "r": ("grayD", False)}


def panel(L, y0, data, lo, hi, ticks, fmt, ylab, refs):
    def y(v):
        return y0 + (v - lo) / (hi - lo) * H
    L.append(rf"\draw[black!60] (0,{y0}) -- (0,{y0 + H}); \draw[black!60] (0,{y0}) -- ({W},{y0});")
    for t in ticks:
        L.append(rf"\draw[black!60] (0,{y(t):.2f}) -- ++(-0.9,0) node[left,font=\scriptsize] {{{fmt.format(t)}}};")
    L.append(rf"\node[font=\footnotesize,rotate=90] at (-11,{y0 + H / 2}) {{{ylab}}};")
    for v, lab in refs:
        L.append(rf"\draw[black!45,dashed] (0,{y(v):.2f}) -- ({W},{y(v):.2f}) node[lbl,anchor=west,align=left] {{{lab}}};")
    for key, o in (("m", -1.3), ("r", 1.3)):
        c, filled = STY[key]
        for i, (v, a, b) in enumerate(data[key]):
            x = DX / 2 + i * DX + o
            L.append(rf"\draw[{c},line width=0.7pt] ({x:.2f},{y(a):.2f}) -- ({x:.2f},{y(b):.2f});")
            L.append(rf"\fill[{c}] ({x:.2f},{y(v):.2f}) circle (0.75);" if filled else
                     rf"\draw[{c},fill=white,line width=0.6pt] ({x:.2f},{y(v):.2f}) circle (0.75);")


L = [r"\documentclass{article}\input{style}\begin{document}\savebox\fig{\begin{tikzpicture}[x=1mm,y=1mm]"]
panel(L, H + 8, AUC, 0.45, 0.62, [0.46, 0.50, 0.54, 0.58, 0.62], "{:.2f}", "LiRA AUROC",
      [(0.567, "no filter"), (0.5, "chance")])
panel(L, 0, TPR, 0, 10, [0, 2, 4, 6, 8, 10], "{:.0f}", r"TPR at 1\% FPR (\%)",
      [(3.9, "no filter"), (1, "chance")])
for i, (t, k) in enumerate(zip(TAU, KEPT)):
    x = DX / 2 + i * DX
    L.append(rf"\node[font=\scriptsize,align=center,anchor=north] at ({x},-0.8) {{\textit{{τ}} = {t}\\[-2pt]{(f'{k:.1f}' if k < 10 else f'{k:.0f}')}\% kept}};")
L.append(rf"\fill[blueD] (-8,-11) circle (0.75); \node[anchor=west,font=\scriptsize] at (-6.5,-11) {{Attack-matched filter}};")
L.append(rf"\draw[grayD,fill=white,line width=0.6pt] (26,-11) circle (0.75); \node[anchor=west,font=\scriptsize] at (27.5,-11) {{Random drop, same number kept}};")
L.append(r"\end{tikzpicture}}\figpage\end{document}")
open("tau_sweep.tex", "w").write("\n".join(L))
