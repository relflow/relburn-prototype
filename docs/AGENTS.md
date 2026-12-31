# relflow documentation guide

The website lives in `starlight/`. Follow its
[authoring guide](starlight/AGENTS.md). The repository also owns
shared branding/font sources and an isolated Python publisher. Canonical learning
experiments, their protocol, and recorded results live in
[`evidence/`](../evidence/README.md).

- Write the project name as `relflow`. Center enterprise data scientists while
  keeping the product explanation accessible to business and engineering readers.
  Explain the supplied observations, learned model, and prediction outputs before
  architecture details. Describe current open-source capabilities; keep Studio
  plans and proprietary promises out of the documentation.
- Prefer class-based `rf.Model` and `rf.Branch` schemas. The schemas in `use-cases.json` need short record
  docstrings; other examples leave them out. Keep declaration, model construction, and fitting distinct. Explain
  how typed fields and nested records shape model components; substantiate
  performance claims with their precise recorded task, baseline, and revision.
- Pages live in `starlight/src/content/docs/`; components, logic, data, and
  styles live beside them in `src/components/`, `src/lib/`, `src/data/`, and
  `src/styles/`. The Starlight guide owns the six-case
  selector, dataset explorer, prediction tree, contextual code notes, consistent
  leaf type sections, Pine Needle palette, spacing, and accessible interactions.
- Use Node 24 (minimum 22.23.4) for the locked Astro/Starlight environment.
  [README.md](README.md#work-locally) lists the commands that install, check, and build
  the site. The development server previews it on port 4300.
- Builds remain static. Never install or import relflow, execute tutorial models, or run
  learning experiments while building or checking documentation. Python publisher tests live
  in `docs/tests/`; site tests live in `starlight/tests/`.
- `pyproject.toml` and `uv.lock` isolate the Python publisher and the API extractor from the
  SDK environment.
- The site shows the record in `evidence/results.json`. Without it, measurements are
  pending. Missing results remain missing; authored prose never supplies measurements.
  Preserve exact scripts, checks, metrics, seeds, budgets, and provenance. Builds
  must not modify experiment sources or records.
- Read the Docs uses `.readthedocs.yaml` and `python -m docs.publish` to build Starlight for
  its exact hosted version URL. Preserve checkout-revision checks and static
  validation before copying to `READTHEDOCS_OUTPUT/html`. Keep links, assets,
  canonical URLs, search, and browser navigation within the hosted version.
  Local changes do not publish the production site.
- The website uses its selected prepared SVGs under
  `starlight/src/assets/branding/`; their authoring lives in `assets/branding/`,
  and the font and its OFL remain in `assets/fonts/`. Optional branding
  regeneration is separate from normal builds.
- Update public README links when routes change. Do not add old-route aliases.
  Verify the production build, search, exact copying, keyboard/touch use, both
  themes, narrow layouts, and no-JavaScript reading when changing components.
  Technical checks do not establish reader comprehension: use unfamiliar
  enterprise DS readers to validate whether they can explain the product and
  complete the onboarding tasks without coaching.
