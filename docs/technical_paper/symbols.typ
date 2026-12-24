#import "common.typ": *
#show: setup.with(title: "Joint estimation of camera and page shape", subtitle: "Symbol sheet")
#set page(margin: (x: 1.6cm, y: 1.8cm))
#set text(9pt)
#set par(justify: false)
#let transp = $sans(upright(T))$
#let th = $bold(theta)$

#align(center)[
  #text(15pt, weight: "bold", fill: accent)[Symbol sheet]
  #v(0.1em)
  #text(10pt)[Notation of "Joint estimation of camera and page shape for the rectification of photographed book pages"]
]

*Typography.* Plain letter: a number. Bold italic letter: a vector. Bold upright capital: a matrix. A hat on $w$ or $h$ means "predicted by the model". A tilde means "damped". A hat on $a_i, g_i, bold(s)_i$ means "after the elimination of the abscissas".

*Kinds.* A _constant_ is fixed by the program. A _known_ is computed for the page before the fit. A _measurement_ is read in the image. An _unknown_ is found by the fit. A _function_ is a fixed rule from a domain to an image set. Nothing is random in this course.

*Indices.* $i = 1..S$: text line. $j = 1..n_i$: keypoint on line $i$. $m = 1..M$: margin. $k = 1..K$: cell of letters. $l$: component of a vector.

#let grp(name) = table.cell(colspan: 5, fill: c-plane, text(fill: accent, weight: "bold", name))
#table(
  columns: (auto, 1.8fr, auto, auto, auto),
  stroke: (x, y) => (bottom: 0.3pt + luma(200)),
  inset: (x: 4pt, y: 3.2pt),
  align: (left, left, left, left, right),
  table.header([*Symbol*], [*Meaning*], [*Kind*], [*Set, or domain → image*], [*§*]),
  grp[Modelling the camera],
  [$w, h$], [width and height of the analysis image, in pixels (in §4–5, $w_k$ and $h_k$ are letter sizes)], [known], [integers], [2],
  [$bold(u) = (u_1, u_2)$], [image point, centred, divided by half of the longer side; $u_2$ points down], [vector], [$[-1, 1]^2$], [2],
  [$bold(p) = (p_1, p_2, p_3)$], [point of space seen from the camera; $p_3$ is the depth], [vector], [$RR^2 times (0, oo)$], [2],
  [$pi$], [pinhole projection $bold(p) |-> (f p_1 \/ p_3 + c_1, f p_2 \/ p_3 + c_2)$], [function], [$RR^2 times (0, oo) -> RR^2$], [2],
  [$f$, $ell$], [focal length, and its logarithm $ell = ln f$], [unknown], [$(0, oo)$, $RR$], [2],
  [$f_0$, $D$, $rho_d$], [focal prior; supposed distance (300 mm); resolution of the crop in pixels per inch], [known; constant; known], [$(0, oo)$], [2],
  [$bold(c)$], [principal point: image of the optical axis], [known], [$RR^2$], [2],
  [$bold(r)$, $psi$, $bold(k)$], [rotation vector, its length (the angle) and its unit axis], [unknown], [$RR^3$], [2],
  [$upright(bold(R))$], [rotation matrix of $bold(r)$ (Rodrigues)], [function of $bold(r)$], [$RR^3 -> RR^(3 times 3)$], [2],
  [$bold(t)$], [position of the page origin seen from the camera], [unknown], [$RR^3$], [2],
  [$[bold(v)]_times$], [matrix of the cross product: $[bold(v)]_times bold(a) = bold(v) times bold(a)$], [function], [$RR^3 -> RR^(3 times 3)$], [2],
  grp[Modelling the page surface],
  [$x, y$], [abscissa along the lines, and height down the page, in page units], [variables], [$RR$], [2],
  [$z(x)$], [height profile of the sheet, positive away from the camera], [function], [$RR -> RR$], [3],
  [$phi_0, phi_1$], [cubic shapes $x(1-x)^2$ and $x^2(x-1)$], [functions], [$RR -> RR$], [3],
  [$a, b$], [slopes of the cubic at $x = 0$ and $x = 1$ (in §6.2: scale and perspective of the ruler)], [functions of $alpha, beta$], [$(-1/2, 1/2)$], [3],
  [$alpha, beta$], [free numbers behind the slopes: $a = 1/2 tanh 2 alpha$, $b = 1/2 tanh 2 beta$], [unknowns], [$RR$], [3],
  [$gamma$, $d$, $x_0$], [height, decay length and place of the bend at the binding], [unknown; unknown; known], [$RR$; $(0, oo)$; $RR$], [3],
  [$bold(u)(x, y; th)$], [image of the page point $(x, y)$], [function], [$RR^2 -> RR^2$], [3],
  grp[Extracting measurements],
  [$S, n_i, N$], [number of lines; keypoints on line $i$; all keypoints], [measurements], [integers], [4],
  [$bold(u)_(i j)$], [observed keypoint], [measurement], [$RR^2$], [4],
  [$x_(i j)$, $y_i$], [page abscissa of a keypoint; page height of a line], [unknowns], [$RR$], [4],
  [$bold(e)_(i j)$, $bold(e)^text("mar")_(i m)$], [error of a keypoint; of a line end on a margin], [functions of $th$], [$-> RR^2$], [4],
  [$M$, $mu_m$, $bold(v)_(i m)$], [number of margins; abscissa of a margin; observed line end], [meas.; unknown; meas.], [integer; $RR$; $RR^2$], [4],
  [$w_k, h_k$; $hat(w)_k, hat(h)_k$], [log-width and log-height of the letters in a cell: measured; predicted], [meas.; functions of $th$], [$RR$], [4],
  grp[Formulating the cost function],
  [$nu$], [cost of one ordinary error: (half a pixel)#super[2]], [known], [$(0, oo)$], [5],
  [$rho$, $delta$], [robust loss, and the error where it changes (0.005)], [function; constant], [$[0, oo) -> [0, oo)$], [5],
  [$rho^prime$], [derivative of $rho$: the weight of an error], [function], [$[0, oo) -> (0, 1]$], [5],
  [$omega_(i j)$], [weight of a keypoint: 4 at the binding, 1 elsewhere], [known], [$[1, 4]$], [5],
  [$upright(bold(B))_w, upright(bold(B))_h$], [precision of the letter sizes], [measurements], [$RR^(K times K)$], [5],
  [$sigma$], [width of the focal prior, in $ln f$ (0.3; 0.05 with a calibration)], [constant], [$(0, oo)$], [5],
  [$E$], [total cost], [function], [$RR^P -> [0, oo)$], [5],
  [$th = (bold(q), bold(y), bold(x))$], [all the unknowns: global block, line heights, abscissas], [unknown], [$RR^(G + S + N)$], [5],
  [$G$, $P$], [size of the global block; number of all unknowns, $P = G + S + N$], [known], [integers], [5, 6],
  grp[Minimising the cost],
  [$bold(e)$, $upright(bold(J))$], [vector of all errors; its Jacobian $partial e_k \/ partial theta_l$], [functions of $th$], [$RR^n$; $RR^(n times P)$], [6],
  [$upright(bold(H))$, $bold(g)$], [$upright(bold(J))^transp upright(bold(J))$; $upright(bold(J))^transp bold(e)$, half of the gradient], [functions of $th$], [$RR^(P times P)$; $RR^P$], [6],
  [$bold(Delta)$], [step; its parts are $bold(Delta)_q$, $Delta y_i$, $Delta x_(i j)$], [solution], [$RR^P$], [6, 7],
  [$lambda$], [damping: starts at $10^(-3)$, $\/3$ after success, $times 2.5$ after refusal], [updated], [$(0, oo)$], [6],
  [$bold(j)^x_(i j), bold(j)^y_(i j), upright(bold(J))^q_(i j)$], [derivatives of a weighted error in $x_(i j)$, $y_i$ and $bold(q)$], [functions of $th$], [$RR^2$; $RR^2$; $RR^(2 times G)$], [7],
  [$c_(i j), b_(i j), a_i$], [entries of $upright(bold(H))$: abscissa; line with abscissa; line], [functions of $th$], [$RR$], [7],
  [$bold(p)_(i j), bold(s)_i, upright(bold(U))$], [entries of $upright(bold(H))$: globals with abscissa; with line; with themselves], [functions of $th$], [$RR^G$; $RR^G$; $RR^(G times G)$], [7],
  [$hat(a)_i, hat(g)_i, hat(bold(s))_i$], [the same after the elimination of the abscissas], [functions of $th, lambda$], [$RR$; $RR$; $RR^G$], [7],
  [$upright(bold(S))$], [Schur complement: matrix of the reduced system], [function of $th, lambda$], [$RR^(G times G)$], [7],
  grp[Constructing the output image],
  [$s(x)$], [arc length: position on the paper], [function], [$[0, X_p] -> [0, oo)$], [9],
  [$X_p, Y_p$], [size of the page, in page units], [computed], [$(0, oo)$], [9],
  [$eta(x, y)$], [small vertical correction after the fit], [function], [$RR^2 -> RR$], [9],
)
