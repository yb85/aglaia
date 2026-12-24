// Shared layout of the paper and the symbol sheet.

#let accent = rgb("#0b4f8a")
#let c-gold = rgb("#b07800")
#let c-red = rgb("#c92a2a")
#let c-green = rgb("#2b7a4b")
#let c-plane = rgb("#eef4fb")

#let setup(title: "", subtitle: "", body) = {
  set document(title: title)
  set page(paper: "a4", margin: (x: 2.3cm, y: 2.4cm), numbering: "1",
    header: context if counter(page).get().first() > 1 [
      #set text(8pt, fill: luma(110))
      #title #h(1fr) #subtitle
    ])
  set text(font: "New Computer Modern", size: 10.5pt, lang: "en")
  set par(justify: true, leading: 0.62em, spacing: 1.05em)
  set heading(numbering: "1.1")
  show heading.where(level: 1): it => {
    v(1.2em)
    block(text(12.5pt, it))
    v(0.4em)
  }
  show heading.where(level: 2): it => { v(0.6em); block(text(11pt, it)); v(0.2em) }
  set math.equation(numbering: "(1)")
  show math.equation.where(block: true): set block(spacing: 0.9em)
  show link: set text(fill: accent)
  // An equation is cited by its number alone: (12).
  show ref: it => if it.element != none and it.element.func() == math.equation {
    link(it.target, numbering("(1)", ..counter(math.equation).at(it.target)))
  } else { it }
  body
}
