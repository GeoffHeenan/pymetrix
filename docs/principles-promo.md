# PyMetrix's principles: lines for promotional material

For slides, flyers, talks and the website's banners. Not a page of the documentation site (it is in `EXCLUDED` in
`scripts/build_docs_site.py`). The full statement is [Design principles](principles.md). Its one-line list and the
README's "Why pymetrix" are the same as the one-liners below, so change all three together. Keep every line within
what that page and the internal documents support.

## One-liners

1. **One workflow, from data to report.** Load data, estimate, solve models, forecast and write the report in one
   place, with no hand-offs between tools.
2. **Every click is code.** Work in menus, notebooks, scripts or with an AI assistant; every step is recorded as
   Python you can read and rerun.
3. **Every number can be traced.** Results record the data, sample, method and version that produced them, so anyone
   with the project can check them and produce them again.
4. **One consistent grammar.** Learn it once and it works the same everywhere: the same verbs, the same names and the
   same kind of result, from a single equation to a full model.
5. **Checked against independent references.** Methods are tested against other libraries, other packages' output and
   published results on every change.
6. **Open and standalone.** Free and open source under BSD-3, tied to no institution, and built to work alongside the
   tools economists already use.

## Slogans

For a slide title or a flyer panel, one per principle:

1. Data to report, in one place.
2. Every click is code.
3. Every number traces back.
4. Learn it once, use it everywhere.
5. Checked, not just computed.
6. Free, open, and yours.

## Using them

- **The AI assistant (line 2).** PyMetrix's MCP server is experimental. In formal material, write "or, experimentally,
  with an AI assistant".
- **Traceability (line 3).** Not quite every kind of result records its provenance yet: impulse responses and
  variance decompositions without bands do not ([known gaps](known-gaps.md)). Don't round "results record" up to
  "every result records".
- **Validation (line 5, and "Checked, not just computed").** This is about the methods PyMetrix implements itself, and
  a few estimators have no outside check yet; the [validation register](reference/validation-register.md) names them.
  When the slogan stands alone, link to [Validation](validation.md).
- **"Free, open, and yours".** Refers to the BSD-3 rights to use, change and pass on the code. Where that reads too
  casually, use "Free, open and standalone."
- **Other tools.** Don't rank PyMetrix against EViews, MATLAB, IRIS, Dynare or any other package. Say what PyMetrix
  does, and let readers who know those tools draw the comparison ([pitch](pitch.md), "What it is not";
  [governance](../GOVERNANCE.md), "Related Tools And Conflicts").
