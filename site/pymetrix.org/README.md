# pymetrix.org

The project's landing page, https://pymetrix.org: one self-contained file, `index.html` (the logo is embedded), in
the documentation site's colours and type (docs/assets/extra.css), linking into https://docs.pymetrix.org.

It is not built: the folder is deployed as it is, to the Cloudflare Pages project on the pymetrix.org domain. The
`docs` workflow does it with the documentation site (each published release, or Actions → docs → Run workflow) once
the repository variable `LANDING_PAGES_PROJECT` names that project (docs/releasing.md, "The documentation site",
step 6). By hand: upload this folder in the dashboard (Workers & Pages → the project → Create deployment), or from a
clone

```bash
npx wrangler pages deploy site/pymetrix.org --project-name=<the pymetrix.org project>
```

Deploy the documentation site first, so the page's links lead somewhere. tests/test_docs_site.py checks that every
link to docs.pymetrix.org names a page the documentation site has, so a renamed page fails the tests here, not on
the live site.
