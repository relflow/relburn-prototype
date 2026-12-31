# relflow documentation

The website is built with Astro and Starlight in [`starlight/`](starlight/README.md).
Pages, examples, components, search, and browser tests live there. Branding sources
and the licensed wordmark font remain in [`assets/`](assets/branding/README.md).
Canonical learning experiments and recorded results live in
[`evidence/`](../evidence/README.md).

## Work locally

Use Node 24, Python 3.12 or newer, and [uv](https://docs.astral.sh/uv/). From the
repository root:

```sh
uv sync --project docs --locked        # reads the API reference from the package's source
npm --prefix docs/starlight ci
npm --prefix docs/starlight run dev    # http://127.0.0.1:4300/, with live reload
```

Before a change goes in:

```sh
npm --prefix docs/starlight run format:check
npm --prefix docs/starlight run check
npm --prefix docs/starlight test
npm --prefix docs/starlight run build
npm --prefix docs/starlight run check:performance
uv run --project docs python -m docs.publish --check    # links, fragments and canonical URLs
uv run --project docs pytest -c docs/pyproject.toml docs/tests
```

`npm run build` writes static HTML and Pagefind search to `docs/starlight/dist/`, and
`npm run preview` serves it. `npx playwright install chromium` and then
`npm run test:browser` check the built site in a browser.

The site uses its committed npm lockfile. The separate `docs/pyproject.toml`
and `uv.lock` isolate the publisher and the API extractor; they do
not install the SDK. Builds never import relflow or execute example models.

Follow [`AGENTS.md`](AGENTS.md) and the
[Starlight authoring guide](starlight/AGENTS.md) for conventions. The
[Starlight README](starlight/README.md) describes the reader path, six use cases,
dataset explorer, prediction trees, code notes, API map, and Evidence rendering.

## Publication

Read the Docs builds hosted versions and pull request previews using its
[custom build support](https://about.readthedocs.com/tools/custom/) and the root
[`.readthedocs.yaml`](../.readthedocs.yaml). It installs the locked static tools
and runs:

```sh
uv run --project docs python -m docs.publish
```

The publisher builds Starlight, validates the hosted site, and copies it into
`READTHEDOCS_OUTPUT/html`.
`READTHEDOCS_CANONICAL_URL` supplies the complete version URL;
`READTHEDOCS_GIT_COMMIT_HASH`, when supplied, must match the checkout.
Source links lead to the repository in `READTHEDOCS_GIT_CLONE_URL`.
Site pages, assets, search, and navigation stay inside that version path.

The canonical public host is `www.relflow.ai`. The `latest` version follows
`main`; release versions and pull request previews are separate host builds.
Use full version URLs when linking publicly, such as
`https://www.relflow.ai/latest/concepts/models/`. No old-route aliases are
provided.

The searchable version dialog reads active versions and their URLs from the
[Read the Docs Addons event](https://docs.readthedocs.com/platform/latest/flyout-menu.html#custom-event-integration).
There is no release list to maintain in the site. The native flyout stays available
until the custom dialog receives usable host data. The local development server
uses clearly labeled illustrative versions; the hosted dialog waits for Read the Docs data.

Manage the repository connection, active versions, pull request builds, and Addons in the
[Read the Docs project settings](https://app.readthedocs.org/dashboard/relflow/edit/).
Release activation and the default version are hosting settings, separate from
the repository configuration. Gold ad-free assignment is managed through the
account's [project list](https://app.readthedocs.org/accounts/gold/projects/).
Verify any hosted setting changes anonymously after rebuilding the affected
version; local validation does not establish deployed behavior.

The `www` CNAME points to Read the Docs. Preserve the apex HTTPS redirect and
email DNS records when changing hosting. Direct `www` URLs preserve the full
version path, query string, and fragment. Domain and account changes are
separate from local documentation maintenance.

## Evidence

The site shows what `evidence/results.json` holds, which a run of the experiments writes:

```sh
python evidence/run.py --seeds 10 --jobs 8 --json evidence/results.json --readme
```

Without that file every experiment is shown as pending. `RELFLOW_EVIDENCE_PUBLICATION`
names another record for one local build. `/evidence/selected.json` serves the record as it
is, and each experiment's own result and script can be downloaded beside its page. Rendering the
documentation does not run experiments or rewrite measurements.

relflow-authored material uses [Apache-2.0](../LICENSE) and retains
[NOTICE](../NOTICE). The shared font retains its
[SIL Open Font License](assets/fonts/OFL.txt).
