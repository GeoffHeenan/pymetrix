# pymetrix.org

The project's landing page, https://pymetrix.org: one self-contained file, `index.html` (the logo is embedded), in
the documentation site's colours and type (docs/assets/extra.css), linking into https://docs.pymetrix.org.

It is not built: deploy the folder as it is. The site is a Cloudflare Pages project on the pymetrix.org domain:
upload this folder in the dashboard (Workers & Pages → the project → Create deployment), or from a clone

```bash
npx wrangler pages deploy site/pymetrix.org --project-name=<the pymetrix.org project>
```

Deploy the documentation site first, so the page's links lead somewhere. tests/test_docs_site.py checks that every
link to docs.pymetrix.org names a page the documentation site has, so a renamed page fails the tests here, not on
the live site.
