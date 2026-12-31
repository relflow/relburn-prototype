# relflow documentation

A fresh reader path built with Astro and Starlight. The site introduces the
modeling job, gets a reader through a first training workflow, and helps them
formulate predictions on their own data. It preserves the scientific Evidence
and benchmark records while replacing the previous presentation.

## Run

The [operations guide](../README.md#work-locally) owns full setup and hosting. For site-only authoring, use Node.js
22.23.4 or newer and npm; Node 24 is recommended.

```sh
cd docs/starlight
npm ci
npm run check
npm test
npm run format:check
npm run build
npm run check:performance
npx playwright install chromium
npm run test:browser
npm run preview
```

Open `http://127.0.0.1:4300`. Use `npm run dev` for live authoring.
Keep page-by-page content review on this local server with live reload;
Read the Docs preview builds are separate publication work.
Set `ASTRO_TELEMETRY_DISABLED=1` in restricted build environments.
`package-lock.json` pins the dependencies.

`npm run test:browser` starts its own production preview on port 4310 and checks
desktop and touch layouts in both themes. Build first. CI installs Chromium with
its system dependencies and runs these same checks in the documentation workflow;
Read the Docs publishing uses the same site. Browser failures retain
screenshots, traces, and an HTML report. An existing Chromium installation can be
selected locally with `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH`.

`npm run check:performance` checks the built homepage, tutorials, six-case pages,
and large Evidence pages against `performance.json`. Limits cover raw/compressed
HTML, parsed element counts, initial JavaScript, stylesheets, and individual
JavaScript chunks. Build-only parsers follow actual static imports, deduplicate
assets, and count inert template contents. The report is saved to
`performance-report/budgets.json` and uploaded by CI. Gzip sizes are reproducible
build estimates, not measurements of hosting compression. Revise a budget
deliberately when justified by content changes and browser measurements.

The shared Data / Model / Schema viewer renders both diagrams and complete
class schemas as static HTML, preserving all six cases and native switching
without JavaScript. The expanded page budgets allow about 20% headroom over
these measured sizes: homepage 375 KiB HTML / 41 KiB gzip / 3,872 elements;
Data Flow 805 / 84 / 11,175; Runtime 460 / 55 / 5,253; Embeddings 457 / 53 /
5,056. Existing JavaScript and stylesheet limits stay unchanged. Diagrams still
initialize only near the visible viewport; hidden views do not add resize work.

The Model trees page reuses the six-case Data / Model / Schema comparison from
Featureless Modeling. Diagrams and the class schema are rendered as static HTML, with
column descriptions, code notes, and native radio controls that work without JavaScript.
Shared JavaScript and stylesheet budgets still apply.

Data Flow renders the six cases and both paths as static content, with one
stage expanded after enhancement. Its source-data stage uses the same shared
viewer; the controller imports only the small stage-path definitions. Schemas,
datasets, and prediction fixtures stay out of the browser bundle.

Browser regressions delay enhancement modules until after first paint to check
picker geometry and layout stability. They also verify delegated interaction
handlers, visible-only diagram setup, and complete JSON copying/no-JavaScript
reading for Evidence inspectors. These checks complement the build budgets;
they do not establish real-device or deployed performance guarantees.

Use `npm run format` for implementation and test formatting. Immutable public
records, archived evidence sources, and authored content are excluded. The type
check includes implementation JavaScript as well as TypeScript and Astro.

The production build includes Pagefind search. Starlight provides the
navigation, light/dark selection, and copyable code examples. The page table of
contents is disabled globally, including its mobile control.
Building the site executes no model code and requires no diagram compiler. Python only
reads the package's source, for the API reference; see [the publication guide](../README.md).

The selected theme is **Pine Needle**, with neutral surfaces, green links and
code keywords, and the existing green/amber syntax colors. Light and dark
accents are `#185a3c` and `#68b78a`, matching the palette lab's resolved colors.

The local [palette lab](http://127.0.0.1:4300/palettes/) compares accent variations
of the current theme on identical samples and a full documentation preview.
Every option uses the same neutral surfaces, typography, body text, and semantic
syntax colors. Only accent and keyword colors vary, with a light/dark pair for
each option. Its source
is `src/pages/palettes.astro`, `src/lib/palettes/`, `src/styles/gallery.css`, and
`src/data/palettes.ts`.
Palette exploration is separate from the selected documentation theme.

The header and favicon use the checked-in soft-canopy mark assets,
with matching light/dark SVGs and the serif wordmark. See `../assets/branding/README.md`
for source provenance and regeneration. Normal builds use the prepared vectors.

Prose mentions of `relflow` also use a small serif wordmark in the theme’s accent
color. The server-only `src/lib/site/brand.mjs` transform applies it automatically
through `src/middleware.ts`, in local preview and static builds. Authored text
stays plain; code, commands, links’ URLs, and exact data remain untouched.
Use `data-no-brand` to opt out a subtree. The treatment lives in
`src/styles/site.css` and uses a prepared six-letter subset of the existing
wordmark font, without additional browser JavaScript.

The sidebar shows every page's frontmatter `description` when its link is hovered
or focused with the keyboard. Links retain their native navigation behavior,
without extra icons or controls. `Sidebar.astro` wraps the native Starlight
sidebar; `src/lib/sidebar/` and `src/styles/summaries.css` own the interaction and
layout, using the shared tooltip styles. Descriptions also provide native title hints without JavaScript.

## Reader path

| Route | Reader's question |
| --- | --- |
| `/` | What does relflow do, and where does it fit? |
| `/featureless/` | How does relflow learn from records without a separate feature engineering pipeline? |
| `/modular/` | How do leaf types, data sources, and model components fit together? |
| `/installation/` | How do I install relflow, and where does it run? |
| `/concepts/models/` | How do I make my first model? |
| `/concepts/data-types/` | Which leaf type suits my column? |
| `/concepts/branches/` | How do I use lists of records, such as past orders? |
| `/concepts/targets/` | How do I say what to predict? |
| `/concepts/runtime/` | How do I train a model, check it, save it, and use it? |
| `/advanced/` | How do I do more with data, training, and production? |
| `/concepts/data-flow/` | What happens inside, step by step? |
| `/api-map/` | Which class, method, or leaf type contract handles this job? |
| `/benchmarks/` | How does it compare on published tasks? |
| `/benchmarks/inference/` | How fast does it predict, served and in batches? |
| `/evidence/` | What capabilities have controlled experiments tested? |

## Author

Pages live in `src/content/docs/` as Markdown or MDX. Reusable presentation
belongs in `src/components/`. `src/styles/site.css` contains the small site
customizations; code colors live in `src/styles/code-themes.mjs`.
Component stylesheets also live in `src/styles/`. TypeScript and JavaScript
logic lives in `src/lib/<area>/`, and authored example, catalog, and reference
data lives in `src/data/`. `src/evidence/` keeps its path because the Evidence
protocol and repository tests name it.

### Component library

Keep explanations in ordinary Markdown. Use these domain components to render
the repeated teaching patterns; their typed inputs own the relevant contracts.

| Reader task | Component | Authored input |
| --- | --- | --- |
| Learn one leaf type | `DataTypePage` | The leaf name and six Number-style reference sections as Markdown. |
| Inspect a leaf's learning checks | `LeafEvidence` | The leaf name; shared primary-type tags select proofs, and statuses come from the selected publication. |
| Recognize a field state | `StateToken` | One of `valued`, `null`, `padded`, `masked`, or `other`. |
| Follow records through the pipeline | `DataFlow` | One workspace and a connected vertical stage rail; six canonical cases and prediction/training paths. Views live in `src/data/concepts/data-flow.ts`; stage order and representation handoffs live in `src/lib/data-flow/types.ts`. |
| Understand data and its model | `DataViews` | A page-unique ID, an authored `Dataset`, and its matching class schema. |
| Compare source records with model structure | `FeaturelessExamples` | The six canonical source datasets and shared class schemas; an optional page-specific ID prefix. |
| Switch among data, model structure, and schema | `ErdToggle` | A page-unique ID, `data` / `model` slots, and a `schema` slot. |
| Compare model and data structure | `ModelDiagram` | A page-unique ID and canonical class schema, rendered as an ERD through `DataExplorer`. |
| Explain a hierarchy | `Tree` | An accessible label and nodes with `label`, optional `detail`, and nested `children`. |
| Read nested predictions | `ValueTree` | A result row and the `predictions` flag; optional input context, heading, and display-only JSON Pointer notes. |
| Show source code with contextual help | Markdown fences or Starlight `Code` | Unmodified source, language, and an optional contract annotation. |

`DataTypePage` validates the six-section Markdown contract of every leaf type page:
**Input values**, **Standardization and processor pipelines**, **How is this leaf
trained?**, **Leaf-specific parameters**, **Errors raised**, and **Relevant
evidence**, once each in that order. Predictions, request methods, footguns, and
related types remain level-three subsections. The build validates the rendered
section contract; authors keep Markdown headings and code fences. Leaf type
meaning and documented limitations remain authored. The Predictions subsection
retains its output explanation and adds a standalone `ValueTree`, using the scenario-independent output
shapes in `src/data/data-types/predictions.ts`. Tree notes explain returned fields
without adding them to copied JSON. Values are labeled illustrative. Hash, Group, Period,
and Text predict nothing, so their pages say so and show no output.

`UseCases`, `DataFlow`, and `FeaturelessExamples` share `CasePicker` and one
choice shape: `{ id, panel, label, summary }`. `ExampleSelection` serializes only
the IDs and panel bindings needed before first paint. These primitives retain
the six-case URL/storage controller. Compose the domain components above
when authoring a page instead of recreating their picker or layout.

The sections below describe the data contracts and examples for each component.

Reader content shares one 48rem column and a fixed 1rem page gutter. Common panel
padding, picker padding/gaps, and section spacing use the `--rf-panel-padding`,
`--rf-picker-padding`, `--rf-picker-gap`, and `--rf-section-gap` tokens in
`site.css`. Responsive layouts can stack or wrap, but keep those spacing values
fixed. Avoid wide component breakouts and viewport-specific padding changes.
Markdown heading gaps use rem independently of responsive heading sizes.

The homepage's six use cases render through `UseCases.astro` as entity relationship
diagrams from `src/data/datasets.ts`. Labels and task descriptions come from
`src/data/use-cases.json`; its class schemas supply the Schema view and model diagram.
Use `DataViews` for Data, Model, and Schema in every homepage example.
Keep prediction output trees separate from these views. All six choices remain visible; the selected diagram uses
its natural height, without reserving space for longer examples. Column
descriptions retain hover, keyboard, touch, and no-JavaScript access.
Examples show the range of data structures and prediction targets. Benchmark
records provide the measured predictive comparisons.

### The first steps

Get started and Core concepts are what a new reader goes through: a first model, leaf types, lists of
records, targets, and training. They share one example, a customer and their orders, which grows by one
idea a page. The first model lives in `src/data/first_model.py`. Home, Installation, and
Your first model import it, so it is written once, and it runs as it is: it makes its own data.

The six use cases stay on Home, on `/featureless/`, and in Data flow, which is linked as background reading.
`src/data/concepts/scenarios.ts` owns their records and reuses the schemas in `src/data/use-cases.json`.
`src/data/concepts/predictions.ts` holds an illustrative prediction for each.

`ExampleSelection.astro` prepares the initial case inline before panels parse,
using the same hash/query/saved-choice precedence as the interactive selector.
The picker reserves its natural grid space while its controls wait for handlers,
so initialization does not insert a new row. Without JavaScript, all cases
remain readable. `src/lib/concepts/selection.ts` owns keyboard behavior, URL selection, and
the saved preference.

### Advanced usage

A page answers one question, opens with the shortest code that answers it, and keeps options in a table at the
end. Verify examples against the package in the checkout by running them. Site builds never run the
examples, launch servers, or import the Python runtime.

### Example datasets

The homepage and `/featureless/#example` explore the six cases as entity relationship diagrams. These
are hypothetical source-table layouts, with illustrative PK/FK columns added to
make joins explicit. The matching schemas consume nested observations and do not
require a relational database or the extra join keys as model inputs. Targets
remain at their actual schema depth. Column types describe source values.

`src/data/datasets.ts` owns the source-table entities, column descriptions, and
relationships. The reusable `DataExplorer.astro` renders accessible HTML cards;
`src/lib/datasets/erd.ts` measures their positions to attach SVG relationships on
desktop and in the stacked mobile layout. The same relationships are written
below each diagram for readers and assistive technology. No diagram library,
Python runtime, or Typst is required.

Column descriptions open on hover, focus, or tap and close with Escape or an
outside tap. Static descriptions and native title hints remain without JavaScript.
The shared use-case selector remembers the choice across pages.

### Describe data anywhere

`DataViews` shows a dataset, its model, and its schema in one viewer:

```mdx
<DataViews id="claims" dataset={dataset} schema={schema} headingLevel={3} />
```

Give every instance a page-unique `id`. `headingLevel` sets entity headings to
fit the surrounding document. Author the `Dataset` contract from
`src/lib/datasets/types.ts`: entities contain columns with names, source-value types,
descriptions, and roles; relationships name their entities and optional column
anchors. Shared children and disconnected entities render once. Mark repeated
records with a collection column and relationship; primitive lists remain one
column. A single flat record needs one entity and an empty relationships array.
The renderer validates entity IDs and relationship anchors before building.


Core Concepts reuses the nested observation contracts in
`src/data/observations.ts`, with original field meanings and no source-only join
keys.
Descriptions are authored deliberately, independent of example values, so an
empty list, null value, or short fixture cannot silently redefine the dataset.
Keep measured Evidence in its existing result views.

### Visualize hierarchies, values, and predictions

`Tree.astro` renders conceptual hierarchies such as model collections and nesting.
Its nodes use `label`, optional `detail`, and optional `children`; `TreeNode.astro`
renders them recursively with native disclosures. The connector lines, spacing,
and disclosure styles live in
`src/styles/tree.css` and are also used by the value and prediction trees.

```mdx
<Tree label="Schema structure" nodes={[
  { label: 'readings', detail: 'Branch · repeated records', children: [
    { label: 'value', detail: 'Number' },
  ] },
]} />
```

`ValueTree.astro` is the reusable view for nested values. Pass a page-unique `id`
and `value`. Enable `predictions` for a complete prediction row; rich views apply
to its answers, which are the records with a `present` probability. Pass matching `inputs`
to identify repeated record slots with their known context. Ordinary nested data uses the
same component without that flag, preserving objects that happen to look like answers.

```mdx
<ValueTree
  id="number-output"
  {...outputs.number}
  predictions
  heading="Illustrative prediction output"
/>
```

The standalone reference shapes above come from `src/data/data-types/predictions.ts`.
Any page can supply its own `value` without a dataset or scenario. Optional
`notes` map JSON Pointer paths to display descriptions. These notes never enter copied
JSON. The shared `Value` and `ValueNotes` contracts live in `src/lib/values/types.ts`.

The renderer shows scalar answers, Boolean probabilities of True, returned
classification candidates, independent membership probabilities, and vector
coordinates. It preserves original ordering and label types without inventing
numeric ranges, uncertainty, or confidence. Empty lists and nulls stay distinct.
`Returned fields` exposes every field of an answer as another value tree. The toolbar expands or collapses the entire
hierarchy, including all returned fields and their nested values, and
copies the unchanged complete row as JSON. Native disclosures work without
JavaScript and all controls support the keyboard.

`src/lib/values/tree.ts` owns the display projection; `ValueNode.astro` renders it
recursively and `src/styles/values.css` owns prediction-specific styles. The leaf
type references and Data flow use this view. Results remain
static illustrations with their existing values and notes; no model executes
during rendering. Source inputs and training answers remain inspectable YAML.

### Context inside code

Contextual notes apply automatically to every code example:

````md
```python
orders = Order(length=32, overflow="tail")
```
````

For a component, use `<Code code={source} lang="python" />`.
`src/data/reference.mjs` owns the shared type, method, option, workflow, output, and
contract explanations. Edit wording there to update every matching code note.
Its `representations` group supplies the fixed type representations used by the
model diagrams. Static notes have `{ title, text }`; parameterized notes are functions
with named arguments.

Other Astro components or MDX pages can import these same entries. For example,
from a component in `src/components/`:

```astro
---
import { reference } from '../data/reference.mjs';
---

<p>{reference.types.Number.text}</p>
```

`src/lib/code/config-notes.mjs` owns trigger matching, lexical context, annotation
ranges, and field highlighting. Change it when adding or changing a trigger.
Generated HTML carries the explanation attributes and native `title` fallback;
authors do not write those attributes into examples. These are authored notes,
not inferred Python type information. Review matching when adding a block and
keep essential workflow instructions in page text.

Page summaries remain in frontmatter, and dataset column meanings remain in
their dataset definitions. Those sources already feed the sidebar and data
explorer tooltips, respectively; context-specific descriptions do not need to
be copied into the shared API reference.

Every individual leaf type page uses the same six reference sections modeled on Number: **Input values**,
**Standardization and processor pipelines**, **How is this leaf trained?**,
**Leaf-specific parameters**, **Errors raised**, and **Relevant evidence**.
Use `Option | Default | Purpose` for options tables, class schemas with a short
docstring for examples, and verified input/output contracts. The overview at
`/concepts/data-types/` introduces field representations; the individual leaf type
reference pages describe their detailed contracts.
Describe the embedder's representation and the decoder's readout in plain
language; name the actual state and content objectives. Keep leaf-specific
validation failures distinct from measured learning limitations.
`LeafEvidence` renders `Proof ID | Hypothesis being tested | Status per release
version` from the central catalog and selected publication. Historical, pending,
and missing runs retain their real status; no authored page supplies an outcome.
What a field learned is read with `model.profiled.learned("/field")`; show it in a short
example. Only Group has helpers of its own, in a `Method | Returns | Purpose` table.

Each page opens with a short declaration that runs, before the first section. Predictions close Input
values, so a reader sees what goes in and what comes out together. How a value becomes a vector and how a leaf
learns are folded, with their headings left visible. Footguns names the two mistakes people make
most, each with its remedy.

The leaf type inventory, schema declarations, and workflow APIs follow the
checked-out source. Recorded Evidence and benchmark runs retain their own revisions.

`ec.config.mjs` registers the plugin for both Markdown fences and the `Code`
component, alongside the syntax themes and shared code formatting.

`src/lib/code/notes-client.ts` supports hover, focus, and tap; `src/styles/notes.css` provides the visual
cue and popup styles. Notes render outside the code, so explanations never
enter copied Python or change the schema panel's height. Escape dismisses a
note without moving focus. Without JavaScript, native title hints remain.

`src/lib/ui/tooltip.ts` owns the shared popup lifecycle for code notes, sidebar
summaries, and dataset columns. Keep opening, dismissal, positioning, and accessible
description restoration there; adapters own their content and trigger semantics.
Only one popup opens at a time. The code annotation plugin uses a small lexical
context filter to distinguish constructor and fit presets and avoid annotating
unrelated calls, comments, or strings. It does not resolve arbitrary Python types.

Tooltip events are delegated by root instead of attached to every token or
column. Dataset diagrams begin enhancement near the viewport and pause resize
observation when hidden or offscreen. Resize updates are grouped per frame, with
geometry read before SVG paths are written.

Prefer a concrete task, a short declaration, and an interpretable result.
Introduce an implementation detail when it helps a reader make progress.
Describe the known inputs, prediction targets, and observation boundary before
asking the reader to apply the workflow to their own records.

### API map

`src/data/api-map.ts` is the curated static API catalog. `ApiMap.astro` groups
it by workflow, searches names and purposes, and links entries to the existing
guides and exact source definitions. Keep it consistent with what the package exports.
Site builds do not import the Python package or inspect an installed runtime.

The map supports section filters, shareable search URLs, entry anchors, and
readable full content without JavaScript. Verify filtering, reset, direct entry
links, source targets, narrow layouts, and both themes when changing it.

## Preserve Evidence

The canonical experiment sources and learning protocol remain under the
repository's `evidence/` directory. Their identifiers, generators, controls,
seeds, budgets, checks, and provenance are independent of this website.

`src/evidence/data.ts` reads one record of a run, `evidence/results.json`, which
`python evidence/run.py --json` writes: a schema-1 publication with the full
records, check dictionaries, nested measurements, and execution provenance.
`RELFLOW_EVIDENCE_PUBLICATION` names another one for a local build:

```sh
RELFLOW_EVIDENCE_PUBLICATION=/absolute/path/to/publication.json npm run build
```

Without a record, builds show current declarations with pending measurements. A
selected empty publication stays empty; a missing or invalid explicit path fails.

Every result count, outcome, criterion, readout, and measurement derives from
that input. Experiment descriptions come from the canonical declarations.
Readout declarations contain metric paths and display formats;
their numbers are looked up in the selected record. The renderer enumerates
canonical experiment declarations without importing Python. A result counts only for the
exact script it was measured with, by its recorded SHA256: a script that changed since
shows its result as out of date.

Each experiment has a page at `/evidence/Pxxx/`. Its interrogative title leads
into **How is the question modeled?**, followed by a single **Primary comparison**.
Each script's YAML `evidence-review` owns its authored question, modeling
explanation, primary comparison, criterion labels, and scope note. Shared
`src/evidence/metadata.ts` validates the contract without listing experiment IDs.
`src/evidence/catalog.ts` owns the shared vocabulary for five capabilities
(Computation, Structure, Representation, Training, Reliability), primary leaf types,
and evaluation conditions. Each experiment owns its assignments in its PEP 723
`[tool.relflow.evidence]` table; there are no central ID membership lists. Every current proof has one capability and at least one
reviewed condition. Conditions describe the protocol, independently of its outcome:
an experiment that varies collection sizes already seen during fitting is not
labeled as length extrapolation. The catalog composes shareable `group`, `type`,
`condition`, `status`, and `q` filters, with complete reading without JavaScript.
Cards show the question, tags, verdict, and check totals; numeric comparisons live
on the individual reports. Unmet checks use an amber bottom band and label;
execution errors use red, alongside the explicit text verdict in both themes.
Tag discovery reads TOML statically and validates vocabulary, duplicates, and required
fields without importing experiments.
`LeafEvidence type="Number"` and the catalog's shareable `?type=Number` filter
consume that same mapping. Tags describe primary test subjects, not every type
used incidentally in a generator.

`src/evidence/comparison.ts` resolves the reviewed condition labels and metric
paths, never supplying measurements or inferring outcomes. Standard source-unit RMSE/MAE/MSE take priority when
recorded for every plotted condition. AUC and accuracy retain distinct meanings.
Constant-prediction baselines, information-bound references, before/after results,
and controlled comparisons are labeled separately. A proof without a matched
comparison says so. Missing values are never synthesized from source commentary.
`EvidenceComparison` renders semantic HTML with CSS bars, exact numeric labels,
and a shared zero-based axis; it needs no browser chart library or JavaScript.

Check totals and the recorded verdict remain visible, including unmet checks.
`src/evidence/criteria.ts` expands opaque condition prefixes and metric
abbreviations for display. Original criterion names remain on hover and in
`data-check-name`, source, and raw records. Individual criteria, illustrative
records, and the full investigation are native
disclosures closed by default. Measurements, Method, Reproduce,
and Code panels retain complete results and source context. Authored interpretation
is labeled as source commentary rather than an automatic verdict. Unmet checks and missing measurements remain visible. The selected
publication downloads byte-identically from `/evidence/selected.json`; individual
record and exact-source downloads are generated from the same selection.

`npm test` changes publication inputs to verify that checks, metrics, and outcomes
follow the record, pending results stay pending, and invalid
selections fail. The complete raw record remains available alongside readable
nested metric tables. No per-experiment result files are authored or maintained.

`public/benchmarks/` holds the frozen comparative records and parameter counts, and
`inference.py`, which writes the record of `/benchmarks/inference/`.
Keep named task cohorts, counting boundaries, dates, and source revisions
attached to comparative claims. A presentation change creates no new
measurement and must not relabel a historical run as current execution.

Before handing off changes, run the type check and production build, then check
links, search, copying, narrow screens, and both themes. The root publisher owns
hosted version paths. There are no compatibility routes.

## API reference

The API map and dedicated symbol pages read the checked-out Python source on
each build. The locked `griffe` dependency in `docs/pyproject.toml` performs
static analysis with runtime inspection disabled. No SDK or training dependency
is installed or imported. Run `uv sync --project docs --locked` before the first build.

`src/data/api-map.ts` defines only navigation choices: public names, grouping,
order, and guide links. `docs/api.py` extracts
signatures, overloads, defaults, type hints, and docstrings. An attribute or a constructor
that the source says nothing of is internal, and stays out of the page.
`src/lib/api/reference.ts` supplies those definitions to the Astro renderers. Change
API wording in the corresponding Python docstring, not in the site catalog.
Source links use the exact documentation checkout revision; external dependency
re-exports link to their upstream reference. `RELFLOW_DOCS_PYTHON` can select an
alternate isolated docs interpreter.
