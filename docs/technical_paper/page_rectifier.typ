#import "common.typ": *
#show: setup.with(title: "Joint estimation of camera and page shape", subtitle: "Aglaïa, December 2026")
#show figure.caption: set text(9pt)
#show figure.caption: set align(left)
#set figure(gap: 0.8em)
#let th = $bold(theta)$
#let transp = $sans(upright(T))$

#align(center)[
  #v(1em)
  #text(17pt, weight: "bold")[Joint estimation of camera and page shape\ for the rectification of photographed book pages]
  #v(0.5em)
  #text(10pt)[Technical description of the page rectifier of Aglaïa]\
  #text(10pt)[December 2026]
  #v(0.8em)
]

#block(inset: (x: 1.2cm))[
  #set text(9.5pt)
  *Abstract.* A photograph of an open book shows its pages in perspective and curved towards the binding. This paper describes the method used by the Aglaïa scanner to recover the flat page from a single photograph. The camera is modelled as a pinhole with unknown pose and focal length, and the page as a cylindrical surface with a cubic profile. All parameters are estimated together by minimising a robust least-squares cost built on three properties of printed text, namely that baselines are straight and parallel, that the ends of justified lines are aligned, and that repeated letters have the same size. The problem has about a thousand unknowns, most of which belong to a single text line or a single point. A Levenberg–Marquardt solver that eliminates these unknowns analytically reduces each iteration to a linear system of order 13 and takes 0.37 ms per iteration on the example studied here. On thirteen synthetic pages with known geometry, the root-mean-square error of the text position lies between 0.02 and 0.06 mm for eleven pages and reaches 0.38 mm for the most strongly curved one. The least-squares background is presented from first principles, so that the text can be read with a knowledge of linear algebra and differential calculus only.
]

#v(0.4em)

#figure(image("fig/photo_terms.jpg", width: 88%), caption: [Photograph of an open book, with the terms used in this paper. The paper falls towards the binding, and this curl bends the text lines of both pages. The left and right ends of the lines are aligned in justified margins. The notes at the foot of the right-hand page are set in smaller type.]) <fig-terms>

= Introduction

A camera placed above an open book records two distortions at once. Because the image is a central projection, parts of the page that lie farther from the camera appear smaller, and the parallel edges of a tilted page converge. In addition, the paper rises from the binding at an angle and bends, so that text lines appear curved and letters are compressed where the sheet is steep. Both effects are visible in @fig-terms, which also introduces the vocabulary of the paper. The derivations below are illustrated on a synthetic page of known geometry, shown in @fig-pages with the result of the method, and the photograph is taken up again in @sec-sheet and @sec-results.

#figure(image("fig/pages.png", width: 76%), caption: [Input crop (left) and rectified page (right). The page is synthetic, with a sheet that rises 18 mm from the binding on the left, a camera distance of 420 mm, a pitch of 4° and a yaw of 2°. Since its geometry is known exactly, it serves as the running example throughout the paper. The output is bitonal because the input was binarised beforehand.]) <fig-pages>

The two distortions can be corrected in sequence, by first removing the perspective of an assumed flat page and then removing the curvature. Aglaïa used this approach until recently and retains it as a fallback, but it has a structural weakness. The first correction cannot distinguish curvature from perspective and absorbs part of it, and its output is no longer the image of a pinhole camera, which is precisely what the second correction assumes. The method presented here avoids the difficulty by estimating the camera and the shape of the page simultaneously, on an image to which no perspective correction has been applied.

The representation of the page as a sheet with a cubic profile, observed through sampled text lines, follows the program `page_dewarp` of Zucker @zucker2016. Cylindrical models of bound documents were used earlier by Cao et al. @cao2003. Compared with `page_dewarp`, the present method treats the focal length as an unknown, uses justified margins and letter sizes as additional observations, and relies on a dedicated solver. This solver applies to the page problem the elimination technique that is standard in bundle adjustment @triggs2000.

The paper is organised as follows. @sec-camera and @sec-sheet define the camera and the surface. @sec-evidence describes the measurements extracted from the image, and @sec-cost combines them in a cost function. @sec-lm recalls the Levenberg–Marquardt method, and @sec-solver derives the version adapted to the structure of the problem. @sec-stages explains how the complete estimation is organised and how its result is verified. @sec-map covers the construction of the output image, and @sec-results reports the accuracy obtained. The notation is collected in a separate symbol sheet (`symbols.pdf`).

= Modelling the camera <sec-camera>

== Projecting a point onto the image

Let the origin of space be the optical centre of the camera and let the third coordinate axis coincide with the optical axis, that is, with the viewing direction. A point $bold(p) = (p_1, p_2, p_3)$ with $p_3 > 0$ is said to have depth $p_3$. Its image is the intersection of the line joining $bold(p)$ to the origin with a plane placed at distance $f$ from the origin. By similar triangles, a length $p_1$ at depth $p_3$ corresponds to the length $f p_1 \/ p_3$ in this plane, so that the projection is
$ pi(bold(p)) = vec(f p_1 \/ p_3 + c_1, f p_2 \/ p_3 + c_2) in RR^2. $ <eq-pinhole>
The number $f > 0$ is the focal length and $bold(c) = (c_1, c_2)$, the principal point, is the image of the optical axis @hartley2004. The division by $p_3$ produces the perspective effect and makes the estimation problem non-linear.

Image positions are expressed in normalised coordinates rather than in pixels. For an analysis image of $w times h$ pixels,
$ u_1 = frac(2, max(w, h)) (text("column") - w/2), quad u_2 = frac(2, max(w, h)) (text("row") - h/2), $ <eq-norm>
where the second axis points downwards. Both coordinates then lie in $[-1, 1]$. In the running example $max(w, h) = 1415$, and one unit corresponds to 707.5 pixels.

== Positioning the page in front of the camera

The page carries its own coordinate system, in which $x$ runs along the text lines, $y$ runs down the page, and $z$ is perpendicular to the page plane and directed away from the camera. A page point $bold(X) = (x, y, z)^transp$ has camera coordinates
$ bold(p) = upright(bold(R)) bold(X) + bold(t), $ <eq-pose>
where $upright(bold(R))$ is a $3 times 3$ rotation matrix and $bold(t) in RR^3$ is the position of the page origin in the camera frame. The pair $(upright(bold(R)), bold(t))$ is called the pose of the page.

A rotation matrix has nine entries but only three degrees of freedom. It is parametrised by a vector $bold(r) in RR^3$ whose direction gives the rotation axis and whose length $psi = norm(bold(r))$ gives the angle in radians. If $bold(k) = bold(r) \/ psi$ denotes the unit axis and
$ [bold(k)]_times = mat(delim: "(", 0, -k_3, k_2; k_3, 0, -k_1; -k_2, k_1, 0) $
the matrix such that $[bold(k)]_times bold(v) = bold(k) times bold(v)$ for every $bold(v)$, Rodrigues' formula gives
$ upright(bold(R)) = cos psi thin upright(bold(I)) + (1 - cos psi) thin bold(k) bold(k)^transp + sin psi thin [bold(k)]_times. $ <eq-rodrigues>
The component of a vector along $bold(k)$ is left unchanged by this expression, while the component perpendicular to $bold(k)$ is rotated by $psi$ in its plane. For small angles, the three components of $bold(r)$ can be interpreted as the pitch, the yaw and the roll of the page.

== Deriving approximate camera parameters from the photograph <sec-prior>

The image processed by the rectifier is obtained from the original photograph by scaling, in-plane rotation and cropping. These operations change the values of $f$ and $bold(c)$ but preserve the form of @eq-pinhole, and the crop can therefore be treated as the image of a pinhole camera. This would no longer be true after a perspective correction, which is why the rectifier precedes any such step.

The principal point is taken to be the centre of the original photograph, whose position is tracked through the crop. It is not estimated. For one page of a double-page photograph it often lies close to the binding.

An approximate value of the focal length follows from the resolution of the crop. If the page is imaged at $rho_d$ pixels per inch from a distance of $D$ millimetres, one inch on the page spans $25.4 f_text("px") \/ D$ pixels, and hence
$ f_text("px") = frac(D rho_d, 25.4), quad f_0 = frac(2, max(w, h)) f_text("px"). $ <eq-f0>
In the absence of a calibration, $D$ is set to 300 mm. The true distance in the running example is 420 mm, so that the estimation starts from $f_0 = 2.503$ whereas the correct value is $3.506$. Since the focal length is positive and errors in it are naturally expressed as ratios, the parameter actually estimated is $ell = ln f$.

= Modelling the page surface <sec-sheet>

== Representing the page as a cylinder

Paper bends easily but hardly stretches. Near a binding it bends essentially in one direction, and lines parallel to the binding remain straight. The page is accordingly modelled as a generalised cylinder,
$ bold(X)(x, y) = (x, y, z(x))^transp, $ <eq-surface>
in which the height profile $z : RR -> RR$ depends on the abscissa alone. Situations in which this assumption is violated are discussed in @sec-limits.

== Parametrising the height profile

The profile is the sum of a cubic polynomial and an optional exponential term,
$ z(x) = a thin phi_0 (x) + b thin phi_1 (x) + gamma thin e^(-abs(x - x_0) \/ d), quad phi_0 (x) = x (1 - x)^2, quad phi_1 (x) = x^2 (x - 1). $ <eq-profile>
Both cubic functions vanish at $x = 0$ and at $x = 1$ (@fig-sheet, left). Their derivatives, $phi_0^prime (x) = 3 x^2 - 4 x + 1$ and $phi_1^prime (x) = 3 x^2 - 2 x$, satisfy $phi_0^prime (0) = phi_1^prime (1) = 1$ and $phi_0^prime (1) = phi_1^prime (0) = 0$. When $gamma = 0$, the coefficients $a$ and $b$ are thus the slopes of the sheet at $x = 0$ and $x = 1$. Every cubic polynomial that vanishes at these two points can be written in this form.

#figure(image("fig/sheet.svg", width: 90%), caption: [Components of the height profile @eq-profile. Left: the two cubic functions. Right: the exponential binding term for three values of the decay length $d$.]) <fig-sheet>

A cubic polynomial is too smooth to reproduce the sharp bend that some books show close to the binding. The exponential term accounts for this bend. It is centred on the edge $x_0$ of the page that adjoins the binding, which is known from the position of the page in the spread, and it is characterised by its amplitude $gamma$ and decay length $d > 0$ (@fig-sheet, right). With the chosen orientation of $z$, a positive $gamma$ describes paper that recedes from the camera at the binding, as is usually the case.

To prevent extreme shapes during the iterations, the slopes are bounded by the substitution $a = 1/2 tanh(2 alpha)$ and $b = 1/2 tanh(2 beta)$, where $alpha, beta in RR$ are the parameters that are estimated. This leaves small slopes practically unchanged, since $a approx alpha$ near zero, and restricts $abs(a)$ and $abs(b)$ to values below $1\/2$. The derivative $dif a \/ dif alpha = 1 - tanh^2 (2 alpha)$ does not vanish.

== Mapping page points to image points

Combining @eq-pinhole, @eq-pose and @eq-surface, the image of the page point $(x, y)$ is
$ bold(u)(x, y; th) = pi (upright(bold(R)) thin (x, y, z(x))^transp + bold(t)), $ <eq-map>
where $th$ denotes the set of all unknown parameters. This function is used both in the estimation, where it is compared with the measurements, and in the construction of the output image. @fig-camera illustrates it for the running example. Points that are equally spaced in $x$ are projected at unequal intervals, and this is the distortion that the rectification has to invert.

#figure(image("fig/camera.svg", width: 84%), caption: [Estimated camera and sheet for the running example, in a section at constant page height. The image plane is drawn closer to the camera centre than its true distance $f$.]) <fig-camera>

@fig-fit shows the surfaces estimated for the two pages of the photograph of @fig-terms. The lines of constant $x$ are the rulings of the cylinder. They run parallel to the binding, are nearly straight in the image, and appear closer together where the sheet is steep. The lines of constant $y$ follow the printed lines. The two sections, which were estimated independently, both descend steeply to the binding.

#figure(image("fig/photo_fit.jpg", width: 88%), caption: [Estimated surfaces for the photograph of @fig-terms. Top: lines of constant $x$, equally spaced in arc length (red), and lines of constant $y$ (blue), projected into the photograph. Bottom: section of the two sheets at mid-height, aligned with the photograph, with equal horizontal and vertical scales. The two sections are joined at the binding.]) <fig-fit>

= Extracting measurements from the printed text <sec-evidence>

The content of the page is unknown, but printed text obeys typographic regularities that can be tested in the image. Three of them are used.

== Sampling the text lines <sec-lines>

Text lines are detected on an image reduced to 150 pixels per inch. Neighbouring characters are merged into words and words into lines, and the lowest ink pixel of each image column is recorded along each of the $S$ lines. Most of these pixels lie on the baseline, on which the letters rest, but descenders such as those of _p_ and _g_ extend below it. A cubic curve is therefore fitted with Tukey's biweight, a robust weighting that ignores distant points, and is then sampled every 20 pixels. The samples $bold(u)_(i j) in RR^2$, with $i = 1, ..., S$ and $j = 1, ..., n_i$, are called keypoints, and their total number is $N = sum_i n_i$.

On the flat page, all keypoints of line $i$ share the same ordinate $y_i$. Neither this ordinate nor the abscissa $x_(i j)$ of each keypoint is known, and both are included among the unknowns. The residual of a keypoint is
$ bold(e)_(i j) = bold(u)(x_(i j), y_i; th) - bold(u)_(i j) in RR^2. $ <eq-line>
Each keypoint contributes two equations and introduces one unknown of its own. Because $x_(i j)$ is free, the predicted point can move along the projected text line until it is as close as possible to the observation, and only the distance across the line remains. The residuals consequently express that text lines are straight and parallel on the page, and carry no information on positions along the lines. An additional keypoint, with index 0, requires the page origin $(0, 0)$ to project onto the upper left corner of the text area and thereby removes the freedom to translate the page in its own plane.

== Detecting justified margins

In justified text the line ends are aligned on the page. The left and right line ends are examined separately and grouped by position. A group is accepted as a margin if its members lie within 0.6 character heights of a straight line, if it includes at least eight lines and 30 % of all lines, and if it extends over at least one quarter of the text height. Accidental alignments are rejected by requiring that at least five of its lines also end on a margin of the opposite side. Centred and ragged text yields no margin under these criteria.

Let $mu_m$ be the unknown abscissa of margin $m$, for $m = 1, ..., M$, and let $bold(v)_(i m) in RR^2$ be the observed end of line $i$ on this margin. The corresponding residual is
$ bold(e)^text("mar")_(i m) = bold(u)(mu_m, y_i; th) - bold(v)_(i m). $ <eq-margin>
A single unknown is shared by all the lines of a margin, so that margins constrain the relative position of the lines. They are sensitive to the inclination of the page and to the convergence of its vertical edges.

== Comparing letter sizes

Pages without justified margins can still be constrained by the letters themselves, since two occurrences of a letter in the same font have the same size on paper. A difference between their sizes in the image reveals a difference in depth or in local inclination.

Each character is isolated and reduced to a $16 times 16$ image, and characters with nearly identical reduced images are paired. For each pair, the logarithms of the ratios of widths and of heights are recorded, the size of a character being measured by the standard deviation of its ink along each axis. The text area is divided into $8 times 6$ cells, and a robust least-squares adjustment converts the pairwise ratios into a log-width $w_k$ and a log-height $h_k$ for each cell $k = 1, ..., K$. Ratios determine these quantities only up to an additive constant. Moreover, footnotes and headings are set in different sizes for reasons unrelated to perspective. The page is therefore divided into blocks wherever the letter size changes by more than 3.5 % between consecutive lines, pairs are formed within blocks only, and each block has its own undetermined constant.

The model predicts these quantities as follows. A displacement $dif x$ on the page corresponds to a length $sqrt(1 + z^prime (x)^2) dif x$ measured along the paper and to a displacement $(partial u_1 \/ partial x) dif x$ in the image. Along $y$ the sheet is straight, and the length on paper is $dif y$ itself. Up to constants, the predicted log-sizes are
$ hat(w) = ln (frac(1, sqrt(1 + z^prime (x)^2)) frac(partial u_1, partial x)), quad hat(h) = ln frac(partial u_2, partial y), $ <eq-letters>
evaluated at the page point seen at the centre of the cell. This point is the intersection of the viewing ray of the cell with the sheet, and it depends on $th$.

#figure(image("fig/evidence.png", width: 92%), caption: [Measurements in the running example. Left: 1,072 keypoints on 34 text lines and 61 line ends on two margins. Right: letter widths in the 48 cells, relative to the largest. Letters are up to 8 % narrower near the binding, where the sheet is steep.]) <fig-evidence>

@fig-evidence shows the three types of measurement on the running example, and @fig-letters compares measured and predicted letter widths before and after the estimation. A flat page predicts nearly constant widths, whereas the estimated sheet reproduces the reduction observed near the binding.

#figure(image("fig/letters.svg", width: 90%), caption: [Log-width of the letters in the 48 cells as a function of page abscissa, for the initial flat page (left) and after the first stage of the estimation (right).]) <fig-letters>

== Assessing how each measurement constrains the focal length <sec-why>

The contribution of each type of measurement can be assessed by fixing the focal length at a series of values and minimising the cost over the remaining parameters. The result is given in @fig-focal for the running example and for a centred page without margins.

#figure(image("fig/focal.svg", width: 92%), caption: [Minimum cost as a function of the fixed focal length, for a justified page (left) and a centred page (right). Each curve is shown relative to its own minimum, in units of the cost $nu$ of a typical measurement error, defined in @eq-nu. A constant of 0.1 is added for display on the logarithmic scale. Lower is better.]) <fig-focal>

Text lines alone provide little information. On the centred page their cost varies by less than one unit over the whole range, and on the justified page its minimum lies 40 % above the true value. Adding the margins produces a pronounced minimum at the correct focal length. Letter sizes yield a well-defined minimum on both pages, displaced by 5 to 10 % from the true value. They are less accurate than margins but are available on nearly all printed pages. A page that offers neither margins nor a sufficient number of letters is not submitted to the joint estimation.

= Formulating the cost function <sec-cost>

== Choosing a unit for the errors

Owing to measurement noise, the residuals cannot all vanish, and the parameters are chosen to make them small in the least-squares sense. Combining residuals of different kinds requires a common unit. The typical error of a keypoint is taken to be half a pixel of the analysis image, and its square in normalised coordinates,
$ nu = (frac(1, 2) dot frac(2, max(w, h)))^2 = frac(1, max(w, h)^2), $ <eq-nu>
is used as the unit of cost. Its value is $5.0 dot 10^(-7)$ in the running example.

== Limiting the influence of outliers <sec-robust>

In ordinary least squares, a residual of ten pixels has the same weight as one hundred residuals of one pixel, and a single misdetected line can deform the whole solution. The squared residual $q = norm(bold(e))^2$ is therefore replaced by
$ rho(q) = 2 delta^2 (sqrt(1 + q \/ delta^2) - 1), quad delta = 0.005, $ <eq-rho>
a smooth loss introduced in image processing by Charbonnier et al. @charbonnier1997. For $q << delta^2$ the expansion $sqrt(1 + epsilon) approx 1 + epsilon \/ 2$ gives $rho(q) approx q$, and for $q >> delta^2$ one obtains $rho(q) approx 2 delta norm(bold(e))$. The loss is thus quadratic for small residuals and linear for large ones, the transition taking place around $delta$, or 3.5 pixels in the running example (@fig-loss).

#figure(image("fig/loss.svg", width: 82%), caption: [Robust loss @eq-rho compared with the squared residual (left) and the associated weight @eq-weight (right).]) <fig-loss>

The derivative of the loss,
$ rho^prime (q) = frac(1, sqrt(1 + q \/ delta^2)) in (0, 1], $ <eq-weight>
plays the role of a weight. By the chain rule, the gradient of $rho(norm(bold(e))^2)$ equals $rho^prime$ times the gradient of $norm(bold(e))^2$, so that the robust problem can be treated at each iteration as a weighted least-squares problem whose weights are computed from the current residuals. This procedure is known as iteratively reweighted least squares @holland1977.

== Combining the measurements

The function to be minimised is
$ E(th) = & underbrace(sum_(i, j) rho(omega_(i j) norm(bold(e)_(i j))^2), "text lines")
 + underbrace(sum_((i, m)) rho(64 norm(bold(e)^text("mar")_(i m))^2), "margins") \
 & + underbrace(nu (norm(upright(bold(B))_w (hat(bold(w)) - bold(w)))^2 + norm(upright(bold(B))_h (hat(bold(h)) - bold(h)))^2), "letter sizes")
 + underbrace(frac(nu, sigma^2) (ell - ln f_0)^2, "focal prior"). $ <eq-cost>

In the first term, the weight $omega_(i j)$ decreases linearly from 4 at the binding to 1 at one quarter of the page width. The steep region near the binding contains few keypoints, which would otherwise have little influence on the solution. The sum includes the reference keypoint of index 0 with unit weight. The factor 64 in the second term compensates for the small number of line ends, a line having about thirty keypoints but two ends at most.

In the third term, the vectors $bold(w), hat(bold(w)) in RR^K$ contain the measured and predicted log-widths of the cells, and $bold(h), hat(bold(h))$ the log-heights. The $K times K$ matrices $upright(bold(B))_w$ and $upright(bold(B))_h$ represent the precision of the measurements. They map any vector that is constant on each block to zero, which eliminates the undetermined constants.

The last term expresses a weak preference for the approximate focal length $f_0$. With $sigma = 0.3$, a deviation of about 35 % costs one unit $nu$. When the camera has been calibrated, $f_0$ is taken from the calibration and $sigma$ is reduced to 0.05. In the running example the estimate moves from $f_0 = 2.503$ to $f = 3.434$, at a cost of $1.1 nu$ for this term, whereas the margins and letter sizes would incur a cost of several thousand units if the focal length were held at $f_0$. The prior becomes decisive only when the image contains no information on the focal length. This occurs for a flat page parallel to the image plane, and the estimate then remains at $f_0$ without any effect on the output.

== Counting the unknowns

The unknowns are listed in @tab-unknowns. They are divided into a global block $bold(q) in RR^G$, which concerns the whole page, and two local blocks $bold(y) in RR^S$ and $bold(x) in RR^N$, which contain the ordinates of the lines and the abscissas of the keypoints. The principal point is included in $bold(q)$ for generality but is held fixed. When the binding term of @eq-profile is estimated, $gamma$ and $ln d$ are added to the global block.

#figure(table(columns: 3, align: (left, left, right), stroke: none, inset: 5pt,
  table.hline(),
  [Unknowns], [Meaning], [Number],
  table.hline(stroke: 0.4pt),
  [$bold(r), bold(t)$], [pose of the page], [6],
  [$alpha, beta$], [slope parameters of the sheet], [2],
  [$c_1, c_2$], [principal point (held fixed)], [2],
  [$mu_1, ..., mu_M$], [abscissas of the margins], [2],
  [$ell$], [logarithm of the focal length], [1],
  table.hline(stroke: 0.4pt),
  [$bold(q)$], [global block], [$G = 13$],
  [$y_1, ..., y_S$], [ordinates of the text lines], [$S = 34$],
  [$x_(1 1), ..., x_(S n_S)$], [abscissas of the keypoints], [$N = 1072$],
  table.hline(),
), caption: [Components of the unknown vector $th = (bold(q), bold(y), bold(x))$ and their number in the running example, 1,119 in total.]) <tab-unknowns>

= Minimising a sum of squares with the Levenberg–Marquardt method <sec-lm>

This section recalls the general method, independently of the page problem. Let $bold(e)(th) in RR^n$ be a vector of residuals depending on $P$ unknowns, and let
$ E(th) = norm(bold(e)(th))^2 = sum_(k=1)^n e_k (th)^2 $
be the cost. If the residuals were linear functions of $th$, the minimum could be obtained by solving one linear system. In the non-linear case, a sequence of such systems is solved.

== Linearising the residuals

In the neighbourhood of the current point, the residuals are approximated by their first-order expansion
$ bold(e)(th + bold(Delta)) approx bold(e) + upright(bold(J)) bold(Delta), quad J_(k l) = frac(partial e_k, partial theta_l), $ <eq-tangent>
where the $n times P$ matrix $upright(bold(J))$ is the Jacobian and $bold(Delta) in RR^P$ is the step to be determined. The cost of the linearised problem is
$ norm(bold(e) + upright(bold(J)) bold(Delta))^2 = norm(bold(e))^2 + 2 bold(Delta)^transp upright(bold(J))^transp bold(e) + bold(Delta)^transp upright(bold(J))^transp upright(bold(J)) bold(Delta). $
Setting its gradient with respect to $bold(Delta)$ to zero yields the normal equations
$ upright(bold(H)) bold(Delta) = -bold(g), quad upright(bold(H)) = upright(bold(J))^transp upright(bold(J)), quad bold(g) = upright(bold(J))^transp bold(e), $ <eq-normal>
in which $upright(bold(H))$ is a symmetric $P times P$ matrix and $bold(g)$ is half the gradient of $E$. The Gauss–Newton method applies the step $bold(Delta)$, linearises the residuals at the new point and repeats the procedure. When the residuals at the solution are small, convergence in its vicinity is fast, the number of correct digits roughly doubling at each iteration.

== Solving a two-parameter example by hand <sec-toy>

The behaviour of the method can be followed by hand on a one-dimensional analogue of the page problem. A ruler that recedes from the camera is observed at the marks $x = 1, 2, 4$. According to @eq-pinhole, the mark $x$ is seen at
$ u(x) = frac(a x, 1 + b x), $
where, in this example only, $a$ denotes a scale and $b$ a perspective parameter. The observed positions are $2\/3$, $1$ and $4\/3$, which correspond exactly to $a = 1$ and $b = 1\/2$. The derivatives needed for the Jacobian are $partial u \/ partial a = x \/ (1 + b x)$ and $partial u \/ partial b = -a x^2 \/ (1 + b x)^2$.

Starting from $(a, b) = (1, 0)$, the predicted positions are $1$, $2$ and $4$, and
$ bold(e) = vec(1/3, 1, 8/3), quad upright(bold(J)) = mat(delim: "(", 1, -1; 2, -4; 4, -16), quad
  upright(bold(H)) = mat(delim: "(", 21, -73; -73, 273), quad bold(g) = vec(13, -47). $
The cost is $E = 1\/9 + 1 + 64\/9 = 8.222$ and the determinant of $upright(bold(H))$ is $21 dot 273 - 73^2 = 404$. The first step is
$ bold(Delta) = -frac(1, 404) mat(delim: "(", 273, 73; 73, 21) vec(13, -47) = frac(1, 404) vec(-118, 38) = vec(-0.292, 0.094), $
which leads to the point $(0.708, 0.094)$ and reduces the cost to 0.562. The costs of the following iterates are $0.062$, $3.4 dot 10^(-3)$, $2.5 dot 10^(-5)$ and $1.8 dot 10^(-9)$.

The outcome is different when the iteration starts from $(3, 3)$. The first step is $(-7.6, -9.6)$ and increases the cost from 0.196 to 0.456. After four steps both parameters are of the order of $-10^7$ and the cost stagnates at 0.344. As the contours in @fig-toy show, the minimum lies in a long and narrow valley, because an increase in scale is nearly compensated by an increase in perspective. Along this valley $upright(bold(H))$ is close to singular, and the solution of @eq-normal is a step that extends far beyond the region in which the approximation @eq-tangent is valid.

#figure(image("fig/toy.svg", width: 92%), caption: [Two-parameter example. Left: contours of the cost and iterates of the two methods; the star marks the minimum. Right: cost at each iteration (lower is better). The cost of the Levenberg–Marquardt method remains constant during iterations in which the step is rejected.]) <fig-toy>

== Damping the steps

Levenberg @levenberg1944 proposed to penalise long steps, and Marquardt @marquardt1963 to scale the penalty of each unknown by the corresponding diagonal entry of $upright(bold(H))$, which makes the result independent of the units chosen for the unknowns. The function minimised at each iteration becomes
$ norm(bold(e) + upright(bold(J)) bold(Delta))^2 + lambda sum_(l=1)^P H_(l l) Delta_l^2, quad lambda > 0, $
and the same calculation as before gives
$ (upright(bold(H)) + lambda thin upright("diag") upright(bold(H))) bold(Delta) = -bold(g). $ <eq-lm>
For $lambda -> 0$ the Gauss–Newton step is recovered. For large $lambda$ the solution approaches $Delta_l = -g_l \/ (lambda H_(l l))$, a short step in a direction of descent. Since a sufficiently short step of this kind decreases the cost at any point that is not stationary, a suitable value of $lambda$ always exists.

This value is found by trial. If the step decreases the cost, it is accepted and $lambda$ is reduced. Otherwise the step is rejected and the calculation is repeated from the same point with a larger $lambda$. Applied to the ruler from $(3, 3)$ with an initial $lambda = 10^(-3)$, the method rejects three steps before accepting the step $(-1.03, -1.94)$ at $lambda = 0.0156$, which reduces the cost to 0.183. The subsequent costs are $0.026$, $7.1 dot 10^(-4)$, $3.6 dot 10^(-7)$ and $8 dot 10^(-12)$, and the convergence near the solution is that of the Gauss–Newton method. Implementation and convergence properties are discussed in detail by Moré @more1978.

== Estimating the computational cost

The main expense of an iteration is the solution of a symmetric system of order $P$, which requires on the order of $P^3 \/ 3$ multiplications by general elimination. With $P = 1119$, as in the running example, this amounts to about $4.7 dot 10^8$ multiplications per iteration. The next section shows that most of them can be avoided.

= Adapting the solver to the page problem <sec-solver>

The solver computes the step defined by @eq-lm without approximation. Its efficiency results from the sparsity of $upright(bold(H))$, which allows most unknowns to be eliminated analytically.

== Identifying the structure of the normal matrix

The entry $H_(k l) = sum_m J_(m k) J_(m l)$ is non-zero only if some residual depends on both unknowns $k$ and $l$. A keypoint residual @eq-line depends on the global block, on one ordinate $y_i$ and on one abscissa $x_(i j)$. A margin residual @eq-margin depends on the global block and on one ordinate, while the letter sizes and the prior involve the global block only. No residual involves two different ordinates or two different keypoint abscissas. The matrix and the gradient therefore have the form
$ upright(bold(H)) = mat(delim: "(",
  upright(bold(U)), upright(bold(W))_y, upright(bold(W))_x;
  upright(bold(W))_y^transp, "diag"(a_i), upright(bold(L));
  upright(bold(W))_x^transp, upright(bold(L))^transp, "diag"(c_(i j))), quad
  bold(g) = vec(bold(g)_q, bold(g)_y, bold(g)_x), $ <eq-blocks>
where row $i$ of $upright(bold(L))$ contains the coefficients $b_(i j)$ of the keypoints of line $i$ and is zero elsewhere. If the local unknowns are sorted by line, the lower right part becomes block diagonal, with one block per text line (@fig-pattern). Each block is non-zero only in its first row, its first column and its diagonal, a pattern known as an arrowhead matrix.

#figure(image("fig/pattern.svg", width: 74%), caption: [Non-zero entries of $upright(bold(H))$ for a reduced problem with 5 global unknowns, 4 lines and 5 keypoints per line, in the order used by the program (left) and with the local unknowns sorted by line (right).]) <fig-pattern>

Let $bold(j)^x_(i j)$ and $bold(j)^y_(i j)$ in $RR^2$ be the derivatives of the residual of keypoint $(i, j)$ with respect to $x_(i j)$ and $y_i$, and let $upright(bold(J))^q_(i j)$, of size $2 times G$, be its derivative with respect to the global block, all multiplied by $sqrt(omega_(i j) rho^prime)$ in accordance with @sec-robust. The keypoints contribute to the blocks as listed in @tab-blocks. Margin residuals add similar terms to $a_i$, $bold(s)_i$ and $upright(bold(U))$, and the letter sizes and the prior add terms to $upright(bold(U))$. The components $g^x_(i j)$, $g^y_i$ and $bold(g)_q$ of the gradient are obtained from the same expressions by replacing the second factor with the weighted residual.

#figure(table(columns: 3, align: (left, left, left), stroke: none, inset: 5pt,
  table.hline(),
  [Coefficient], [Expression], [Unknowns coupled],
  table.hline(stroke: 0.4pt),
  [$c_(i j)$], [$norm(bold(j)^x_(i j))^2$], [abscissa $x_(i j)$ with itself],
  [$b_(i j)$], [$bold(j)^y_(i j) dot bold(j)^x_(i j)$], [ordinate $y_i$ with abscissa $x_(i j)$],
  [$a_i$], [$sum_j norm(bold(j)^y_(i j))^2$], [ordinate $y_i$ with itself],
  [$bold(p)_(i j) in RR^G$], [$upright(bold(J))^(q thin transp)_(i j) bold(j)^x_(i j)$], [global block with $x_(i j)$ (column of $upright(bold(W))_x$)],
  [$bold(s)_i in RR^G$], [$sum_j upright(bold(J))^(q thin transp)_(i j) bold(j)^y_(i j)$], [global block with $y_i$ (column of $upright(bold(W))_y$)],
  [$upright(bold(U)) in RR^(G times G)$], [$sum_(i, j) upright(bold(J))^(q thin transp)_(i j) upright(bold(J))^q_(i j)$], [global block with itself],
  table.hline(),
), caption: [Contribution of the keypoints to the blocks of @eq-blocks.]) <tab-blocks>

== Eliminating the local unknowns <sec-elim>

Damped quantities are marked by a tilde, so that $tilde(c)_(i j) = (1 + lambda) c_(i j)$ and $tilde(a)_i = (1 + lambda) a_i$, and $tilde(upright(bold(U)))$ is the matrix $upright(bold(U))$ with its diagonal multiplied by $1 + lambda$. With the step divided into $bold(Delta)_q$, $Delta y_i$ and $Delta x_(i j)$, the system @eq-lm reads
$ bold(p)_(i j)^transp bold(Delta)_q + b_(i j) Delta y_i + tilde(c)_(i j) Delta x_(i j) &= -g^x_(i j), $ <eq-rowx>
$ bold(s)_i^transp bold(Delta)_q + tilde(a)_i Delta y_i + sum_j b_(i j) Delta x_(i j) &= -g^y_i, $ <eq-rowy>
$ tilde(upright(bold(U))) bold(Delta)_q + sum_i bold(s)_i Delta y_i + sum_(i, j) bold(p)_(i j) Delta x_(i j) &= -bold(g)_q. $ <eq-rowq>

Each equation @eq-rowx contains a single abscissa, which can be expressed in terms of the other unknowns:
$ Delta x_(i j) = -frac(1, tilde(c)_(i j)) (g^x_(i j) + b_(i j) Delta y_i + bold(p)_(i j)^transp bold(Delta)_q). $ <eq-dx>
Substitution in @eq-rowy gives an equation of the same form without abscissas, $hat(bold(s))_i^transp bold(Delta)_q + hat(a)_i Delta y_i = -hat(g)_i$, with the modified coefficients
$ hat(a)_i = tilde(a)_i - sum_j frac(b_(i j)^2, tilde(c)_(i j)), quad
  hat(g)_i = g^y_i - sum_j frac(b_(i j) thin g^x_(i j), tilde(c)_(i j)), quad
  hat(bold(s))_i = bold(s)_i - sum_j frac(b_(i j), tilde(c)_(i j)) bold(p)_(i j). $ <eq-hats>
Each of these equations now contains a single ordinate, and
$ Delta y_i = -frac(1, hat(a)_i) (hat(g)_i + hat(bold(s))_i^transp bold(Delta)_q). $ <eq-dy>
Inserting @eq-dx and @eq-dy in @eq-rowq leaves a system for the global unknowns alone,
$ upright(bold(S)) bold(Delta)_q = -bold(g)_q + sum_(i, j) frac(g^x_(i j), tilde(c)_(i j)) bold(p)_(i j) + sum_i frac(hat(g)_i, hat(a)_i) hat(bold(s))_i, $ <eq-reduced>
$ upright(bold(S)) = tilde(upright(bold(U))) - sum_(i, j) frac(1, tilde(c)_(i j)) bold(p)_(i j) bold(p)_(i j)^transp - sum_i frac(1, hat(a)_i) hat(bold(s))_i hat(bold(s))_i^transp. $ <eq-schur>
The $G times G$ matrix $upright(bold(S))$ is the Schur complement of the local block. The reduced system is solved by a general method, after which the ordinates follow from @eq-dy and the abscissas from @eq-dx.

The coefficient $hat(a)_i$ has a simple geometrical interpretation. Without damping, a keypoint contributes to it the quantity
$ norm(bold(j)^y)^2 - frac((bold(j)^y dot bold(j)^x)^2, norm(bold(j)^x)^2), $
which is the squared length of the component of $bold(j)^y$ perpendicular to $bold(j)^x$. As $bold(j)^x$ is directed along the text line in the image, the elimination retains only the displacement across the line, in agreement with the discussion of @eq-line.

The sums in @eq-schur require on the order of $N G^2$ operations and the reduced system on the order of $G^3 \/ 3$, so that the work grows linearly with the number of keypoints. In the running example, a complete iteration, including the linearisation and the evaluation of the cost, takes 0.37 ms on one processor core. The solution of the full system of order 1,119 by a general method takes 20 ms, without the assembly of the matrix. The steps obtained in the two ways agree to a relative difference of $3 dot 10^(-8)$. The approach is closely related to variable projection, in which the variables of a separable least-squares problem are eliminated in a similar manner @golub1973.

== Computing the derivatives

The Jacobian is evaluated analytically. Differentiating the quotients in @eq-pinhole shows that a displacement $dif bold(p)$ of a point in the camera frame displaces its image by
$ dif bold(u) = frac(f, p_3) vec(dif p_1 - (p_1 \/ p_3) dif p_3, dif p_2 - (p_2 \/ p_3) dif p_3). $ <eq-du>
It is then sufficient to know the derivative of $bold(p) = upright(bold(R)) bold(X) + bold(t)$ with respect to each unknown. These derivatives are given in @tab-jac. The focal length does not affect $bold(p)$, and its contribution follows directly from @eq-pinhole as $partial bold(u) \/ partial ell = bold(u) - bold(c)$, since $dif f \/ dif ell = f$.

#figure(table(columns: 2, align: (left, left), stroke: none, inset: 5pt,
  table.hline(),
  [Unknown], [Derivative of $bold(p)$],
  table.hline(stroke: 0.4pt),
  [$t_1, t_2, t_3$], [$(1,0,0)^transp$, $(0,1,0)^transp$, $(0,0,1)^transp$],
  [$r_l$], [$(partial upright(bold(R)) \/ partial r_l) bold(X)$],
  [$y_i$], [$upright(bold(R)) (0, 1, 0)^transp$],
  [$x_(i j)$ or $mu_m$], [$upright(bold(R)) (1, 0, z^prime (x))^transp$],
  [$alpha$], [$(1 - tanh^2 (2 alpha)) thin phi_0 (x) thin upright(bold(R)) (0, 0, 1)^transp$],
  [$beta$], [$(1 - tanh^2 (2 beta)) thin phi_1 (x) thin upright(bold(R)) (0, 0, 1)^transp$],
  [$gamma$], [$e^(-abs(x - x_0) \/ d) thin upright(bold(R)) (0, 0, 1)^transp$],
  [$ln d$], [$gamma e^(-abs(x - x_0) \/ d) (abs(x - x_0) \/ d) thin upright(bold(R)) (0, 0, 1)^transp$],
  table.hline(),
), caption: [Derivatives of a point in the camera frame, to be inserted in @eq-du.]) <tab-jac>

For the rotation, the compact expression of Gallego and Yezzi @gallego2015 is used,
$ frac(partial upright(bold(R)), partial r_l) = frac(1, norm(bold(r))^2) (r_l [bold(r)]_times + [bold(r) times (upright(bold(I)) - upright(bold(R))) bold(epsilon)_l]_times) upright(bold(R)), $
where $bold(epsilon)_l$ is the $l$-th unit vector. At $bold(r) = bold(0)$ the derivative is $[bold(epsilon)_l]_times$.

The predicted letter sizes require additional care, because a cell is fixed in the image and the page point $(x, y)$ observed in it moves when the global parameters change. This point satisfies two equations $F(x, y; bold(q)) = 0$ which state that it lies on the viewing ray of the cell. By the implicit function theorem, its derivative with respect to $bold(q)$ is obtained from
$ frac(partial F, partial (x, y)) thin dif (x, y) + frac(partial F, partial bold(q)) thin dif bold(q) = 0, $
which is a $2 times 2$ linear system, and the derivatives of @eq-letters follow by the chain rule. The complete gradient was compared with finite differences on the running example, with agreement to seven significant digits.

== Controlling the iterations <sec-loop>

@alg-lm summarises the iteration. The damping parameter starts at $10^(-3)$, is divided by 3 after an accepted step and multiplied by 2.5 after a rejected one. The decision to accept a step is based on the robust cost @eq-cost and not on its weighted quadratic approximation, so that the sequence of accepted costs is decreasing. Because the blocks of @tab-blocks depend only on the current point, they are reused after a rejection, and only the elimination has to be repeated.

#figure(kind: "algorithm", supplement: [Algorithm],
  block(width: 100%, stroke: (top: 0.8pt, bottom: 0.8pt), inset: (x: 4pt, y: 7pt))[
  #set text(9.5pt)
  #set align(left)
  #set enum(numbering: "1.a.")
  + Set $lambda = 10^(-3)$ and evaluate $E(th)$.
  + Repeat at most 60 times:
    + If $th$ has changed, compute the weights @eq-weight, the derivatives and the blocks of @tab-blocks.
    + Form and solve @eq-reduced, then compute $bold(Delta)$ from @eq-dy and @eq-dx.
    + If $E(th + bold(Delta)) < E(th)$, replace $th$ by $th + bold(Delta)$ and $lambda$ by $lambda \/ 3$. Terminate if two successive accepted steps have each reduced the cost by a fraction below $10^(-6)$.
    + Otherwise replace $lambda$ by $2.5 lambda$. Terminate after six successive rejections.
], caption: [Levenberg–Marquardt iteration with elimination of the local unknowns.]) <alg-lm>

Unknowns that are held fixed, such as the principal point, remain in the global block with zero derivatives. The corresponding rows and columns of $upright(bold(S))$ are replaced by those of the identity matrix and the right-hand side by zero, which gives a zero step for these unknowns. Very small constants are added to the diagonal coefficients to avoid divisions by zero. If the reduced system is nevertheless singular, $lambda$ is multiplied by 4 and the elimination is repeated.

== Examining convergence on the running example <sec-valley>

@fig-solve shows the first stage of the estimation, started from a flat page. The cost decreases by a factor of about 15 in the first iterations, more slowly thereafter, and shows a further decrease near iteration 20. After iteration 25 it is practically constant, but the depth $t_3$ of the page origin continues to increase, from 3.2 to 4.1, until the limit of 60 iterations is reached. Of these 60 steps, 27 are rejected.

#figure(image("fig/solve.svg", width: 100%), caption: [First stage of the estimation for the running example, started from a flat page: cost (left, lower is better), damping parameter (centre) and depth $t_3$ of the page origin in page units (right).]) <fig-solve>

This drift is a consequence of the projection itself. If the page and its distance are both multiplied by a factor $kappa$, the point $bold(p)$ becomes $kappa bold(p)$ and its image @eq-pinhole is unchanged. The absolute size of the page is therefore not observable. For a flat page the indeterminacy is exact. For a curved page it is approximate, because the cubic functions in @eq-profile are tied to the abscissas 0 and 1, but small changes in $alpha$, $beta$ and the yaw almost compensate for a change of scale. At the end of the first stage, the smallest eigenvalue of the undamped matrix $upright(bold(S))$ is $3 dot 10^(-8)$, compared with $8 dot 10^(-3)$ for the next one. In the associated eigenvector, the components along $t_2$, $t_3$ and the margin abscissas are nearly proportional to the current values of these parameters, as expected for a change of scale. The indeterminacy has little influence on the result, since the dimensions of the output are derived from the image (@sec-size), but it makes damping indispensable.

Other poorly determined combinations of parameters are not harmless. On some real pages, focal length and pitch can vary together with almost no change in cost. When the solver was run to convergence on 177 real pages, without the limit of 60 iterations, the final costs were lower but the joint estimate was rejected on 48 pages instead of 13, and the 95th percentile of the horizontal error increased from 0.24 to 0.54 mm. The iteration limit thus acts as an implicit regularisation that keeps the solution in the vicinity of a plausible starting point. It follows that the time per iteration can be reduced without consequence, whereas a method that progresses farther in each iteration would alter the results.

= Estimating the camera and the page in two stages <sec-stages>

== Choosing the initial values

Since the Levenberg–Marquardt method converges to a local minimum, it has to be started near the solution. The mean direction of the text lines defines the $x$ axis of the page, and the corners of the text area, expressed along this axis and its perpendicular, define a rectangle. Under the assumption of a flat page with focal length $f_0$, the pose that projects this rectangle onto the observed corners is computed with the OpenCV function `solvePnP`. This function is applied with the principal point at the image centre, and $t_1$ and $t_2$ are subsequently adjusted for the actual $bold(c)$. The ordinates $y_i$ and abscissas $x_(i j)$ are read from the image along the page axes, and each $mu_m$ is initialised with the median abscissa of its line ends.

Two initial shapes are used, a flat sheet with $(alpha, beta) = (0, 0)$ and a sheet with a typical curvature towards the binding, for which $(alpha, beta)$ is $(-0.25, 0.08)$ when the binding is on the left and $(0.04, 0.16)$ when it is on the right.

== Estimating the focal length and the cubic profile

In the first stage, all the unknowns of @tab-unknowns except the principal point are estimated, without the binding term. The solver is run from both initial shapes and the solution of lower cost is retained. In the running example the two runs reach the same cost, $2.77 dot 10^(-3)$, and a focal length of 3.434, which is 2 % below the true value. The root-mean-square residual of the keypoints decreases from 2.46 to 0.19 pixels (@fig-residuals).

#figure(image("fig/residuals.svg", width: 92%), caption: [Vertical residuals of the 1,072 keypoints as a function of their position across the page, at the initial values (left) and after the first stage (right). The vertical scales differ. The initial residuals show the convergence due to perspective and the deviation due to curvature near the binding, on the left.]) <fig-residuals>

== Refining the profile near the binding

In the second stage the focal length is held at the value found in the first. The solver is run again from the solution of the first stage and from the same pose with the curved initial shape. The binding term is then added, with $gamma$ and $ln d$ as additional global unknowns. This requires two successive runs, the first with $d$ held close to 15 % of the page width and the second with $d$ free. Weak priors favour values of $d$ close to this initial value and penalise negative values of $gamma$.

An additional parameter always decreases the minimum cost, even if it only adapts to noise. The binding term is therefore subjected to the Bayesian information criterion @schwarz1978, according to which each additional parameter must reduce $n ln E$ by at least $ln n$, where $n$ is the number of measurements. With $n = 2 N$ and two parameters, the term is retained only if
$ n ln frac(E_text("without"), E_text("with")) > 2 ln n. $ <eq-bic>
In the running example $n = 2144$, and the cost would have to decrease by more than 0.7 %. The observed decrease, from $2.767 dot 10^(-3)$ to $2.753 dot 10^(-3)$, amounts to 0.5 %, and the cubic profile is retained. The binding term is also discarded if $abs(gamma) > 0.1$ or if $d$ is less than 4 % or more than twice the page width.

== Validating the estimate <sec-checks>

A numerical solution is obtained for any input, including pages for which the model is inappropriate. The result is therefore submitted to the tests listed in @tab-checks, and the page is processed by the sequential method if one of them fails. Pages that lack the required measurements are directed to the sequential method without further notice, whereas pages whose estimate is judged implausible are also marked for review by the user.

#figure(table(columns: 3, align: (left, left, left), stroke: none, inset: 5pt,
  table.hline(),
  [Criterion], [Condition for the sequential method], [Review],
  table.hline(stroke: 0.4pt),
  [Text lines], [fewer than 10 lines, or a mean line length below 45 % of the text width], [no],
  [Measurements], [no margin and an insufficient number of letters], [no],
  [User corrections], [corrections already made in the sequential method], [no],
  [Focal length], [$f \/ f_0$ outside $[1\/1.6, 1.6]$ after the first stage], [yes],
  [Margins], [RMS deviation of the line ends from their margin, on the page, above 0.5 character heights], [yes],
  [Inclination], [mean plane of the text inclined by more than 25°], [yes],
  [Output], [mapping that leaves the image by more than 400 pixels, even with a flat sheet, or that stretches the text very unevenly], [yes],
  table.hline(),
), caption: [Conditions under which the joint estimate is replaced by the sequential method.]) <tab-checks>

The inclination is evaluated for the mean plane of the sheet rather than for the plane $z = 0$. A rotation of the camera can be compensated to a large extent by a constant slope of the sheet, so that the orientation of the plane $z = 0$ has no physical meaning by itself, while that of the paper does.

= Constructing the output image <sec-map>

The output image is computed by inverse mapping. For each output pixel, the corresponding page point is determined and projected into the input image with @eq-map, and the value is interpolated there. Every output pixel is thus assigned a value.

== Unrolling the sheet

The abscissa $x$ measures a distance in the plane beneath the sheet. Since paper does not stretch, the position on the flattened page is given by the arc length
$ s(x) = integral_0^x sqrt(1 + z^prime (xi)^2) dif xi. $ <eq-arc>
The columns of the output are equally spaced in $s$, and the corresponding values of $x$ are obtained by numerical inversion of this increasing function. More columns are thus allocated to the regions where the sheet is steep. The rows are equally spaced in $y$, as the sheet is straight in this direction. The resulting mapping is shown in @fig-map.

#figure(image("fig/map.png", width: 86%), caption: [Inverse mapping for the running example. Left: positions in the padded input image of a square grid of the output. Right: difference between arc length and abscissa. Its slope is constant beyond the text, where the sheet is extrapolated linearly.]) <fig-map>

The profile is determined only over the interval covered by text, and a cubic polynomial diverges rapidly outside it. Beyond the smallest and largest keypoint abscissas, the sheet is therefore extended along its tangent, which preserves the continuity of height and slope.

== Determining the output dimensions <sec-size>

The page dimensions $(X_p, Y_p)$ are defined as the coordinates of the page point that projects onto the lower right corner of the text area, and are found by a two-dimensional minimisation. As explained in @sec-valley, their absolute values are arbitrary. The height of the output is therefore computed from the approximate height $Y_text("rough")$ measured directly in the image, and the width from the proportions of the estimated page:
$ text("height") = 1/2 thin Y_text("rough") thin max(w_text("in"), h_text("in")), quad text("width") = text("height") dot frac(s(X_p), Y_p), $
where $w_text("in") times h_text("in")$ are the dimensions of the full-resolution input. The ratio $Y_text("rough") \/ Y_p$ is limited to the interval $[1/2, 2]$ unless the proportions of the estimated page agree with those measured in the image to within a factor of 1.25. In that case only the unit of length has drifted, and the correction is applied in full.

== Correcting residual deviations and resampling

Deformations that are not cylindrical, such as a raised corner, leave small vertical deviations. They can be estimated by projecting the keypoints back onto the page and comparing their ordinates with those of their lines. A smooth function $eta(x, y)$ is fitted to the deviations, and the output row $y$ is then read at $y + eta(x, y)$. Because this function is flexible, it is validated on lines that were not used to fit it. It is fitted to every second line, evaluated on the others, and conversely, and it is applied only if the deviations of the validation lines decrease by at least 25 % and by at least 0.02 mm. The correction was not retained for any of the synthetic pages of @sec-results.

The mapping is smooth and is computed for one pixel in four in each direction, then interpolated. Its parameters are stored with the page. Once all processing steps have been completed, the final image is generated from the original photograph by composing the successive geometric transformations, so that the photograph is interpolated only once.

= Evaluating the accuracy <sec-results>

#let res = (
  ("Flat, parallel to the image plane", "0.71", "0.021", "0.04", "0.051", "0.15"),
  ("Flat, pitch 8°, yaw 3°", "1.00", "0.026", "0.05", "0.434", "0.77"),
  ("Curl 6 mm", "0.97", "0.031", "0.10", "0.266", "0.57"),
  ("Curl 18 mm (running example)", "0.98", "0.035", "0.19", "0.398", "0.74"),
  ("Curl 15 mm, left-hand page", "1.00", "0.037", "0.15", "0.361", "0.75"),
  ("Curl 12 mm, pitch 12°", "0.98", "0.034", "0.14", "1.706", "4.93"),
  ("Curl 12 mm, yaw 5°, roll 1°", "0.96", "0.030", "0.14", "0.402", "0.73"),
  ("Arched page", "1.00", "0.023", "0.05", "0.249", "0.58"),
  ("Centred text", "0.87", "0.060", "0.28", "0.652", "1.83"),
  ("Ragged text", "1.03", "0.042", "0.13", "0.586", "1.66"),
  ("Pressed outer edge#", "1.02", "0.054", "0.34", "0.357", "0.71"),
  ("Raised corner#", "0.81", "0.141", "0.39", "0.401", "0.83"),
  ("Curl 30 mm", "0.77", "0.381", "2.32", "0.581", "1.55"),
)
#figure(table(columns: 6, align: (left, right, right, right, right, right), stroke: none, inset: 4.5pt,
  table.hline(),
  [], [], table.cell(colspan: 2, align: center)[Joint], table.cell(colspan: 2, align: center)[Sequential],
  [Synthetic page], [$f \/ f_text("true")$], [RMS], [max.], [RMS], [max.],
  table.hline(stroke: 0.4pt),
  ..res.flatten().map(c => if c.ends-with("#") [#c.slice(0, -1)#super[†]] else [#c]),
  table.hline(),
), caption: [Position error of the text in the output, in millimetres, after the best similarity transformation (lower is better), and ratio of estimated to true focal length. Surfaces marked † are not cylindrical.]) <tab-results>

The method was evaluated on thirteen synthetic pages for which the position of every point of the text is known. @tab-results compares it with the sequential method. The joint estimate was accepted on all pages, and its RMS error is lower than that of the sequential method in every case. It does not exceed 0.06 mm on eleven pages. The largest errors occur for the raised corner, which violates the cylindrical assumption, and for a curl of 30 mm, whose profile is not well represented by @eq-profile. In the latter case the maximum error is larger than with the sequential method, 2.32 mm against 1.55 mm. The focal length is recovered to within 5 % on nine pages. For the flat page parallel to the image plane it remains at its prior value, the ratio 0.71 being that of the assumed distance of 300 mm to the true distance of 420 mm.

#figure(image("fig/photo_result.jpg", width: 100%), caption: [The two pages of the photograph of @fig-terms before and after rectification. Top: colours of the photograph, without correction of the illumination. Bottom: the same images binarized by the method of Wolf and Jolion @wolf2004. All images are drawn at the same scale.]) <fig-result>

@fig-result compares the two pages of the photograph before and after rectification. The joint estimate was accepted on both, with 41 text lines on each page. In the rectified pages the lines are straight up to the binding and the margins are vertical, which is most easily seen in the binarized images. The residual correction was applied to both pages and reduced the deviations of the validation lines from 0.071 to 0.032 mm on the left-hand page and from 0.097 to 0.050 mm on the right-hand page, distances being computed from the nominal resolution of 110 pixels per inch. The focal lengths estimated from the two pages differ by about 15 %, although both pages were photographed at once, which gives an indication of the uncertainty of this parameter.

No ground truth is available for real photographs. In a test on 175 real pages, the joint estimate was accepted on 156, and the median horizontal error inferred from letter sizes was 0.085 mm, compared with 0.297 mm for the sequential method. This figure should be interpreted with caution, because letter sizes are also used in the estimation. The mean processing time on 20 real pages was 186 ms per page on one core of a desktop processor, of which 92 ms were spent in the solver.

= Discussion <sec-limits>

The principal limitation of the method is the surface model. A cylinder cannot represent a raised corner or a page held down by a finger, and the residual correction compensates for such deformations only in part. The profile is restricted to two slopes and one binding term, which is insufficient for very deep and narrow curls.

The method also depends on the presence of printed text. Pages dominated by illustrations, or handwritten pages with connected letters and no margin, do not provide the required measurements and are processed sequentially. The principal point is assumed to be the centre of the original photograph. If the photograph was cropped before it was imported, this assumption is incorrect and the joint estimate is often rejected. Lens distortion is not modelled and has to be corrected beforehand.

Finally, the use of two initial shapes reduces the risk of convergence to an unsuitable local minimum but does not exclude it, and the dependence of the result on the iteration limit, described in @sec-valley, indicates that the cost function does not express all the prior knowledge required on difficult pages. An explicit prior on the pose would be a more satisfactory formulation.

= Conclusion

The perspective and the curvature of a photographed page can be estimated jointly from its text, provided that the straightness of the lines is supplemented by the alignment of margins or the constancy of letter sizes, without which the focal length is poorly determined. The resulting least-squares problem has a structure in which all but about a dozen unknowns can be eliminated analytically, and it is solved in approximately 0.1 s per page. On synthetic pages the residual error is generally of the order of a few hundredths of a millimetre, the exceptions being surfaces that depart from the assumed cylindrical or cubic shape.

#set text(9pt)
#bibliography("refs.bib", title: "References", style: "ieee")
