import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { hostedURLs } from './src/lib/site/build.mjs';
import { repository } from './src/lib/site/repository.mjs';

const address = new URL(process.env.RELFLOW_DOCS_URL || 'https://www.relflow.ai/');
const revision = process.env.RELFLOW_DOCS_REVISION;
if (revision && !/^[a-f0-9]{40}$/.test(revision))
  throw new Error('RELFLOW_DOCS_REVISION must be the complete checkout Git revision.');

export default defineConfig({
  site: address.origin,
  base: address.pathname,
  output: 'static',
  trailingSlash: 'always',
  devToolbar: { enabled: false },
  integrations: [
    starlight({
      title: 'relflow',
      tableOfContents: false,
      description:
        'Build predictive neural models from typed Python schemas, nested records, and histories.',
      favicon: '/favicon.svg',
      logo: {
        light: './src/assets/branding/header.light.svg',
        dark: './src/assets/branding/header.dark.svg',
        replacesTitle: true,
        alt: '',
      },
      components: {
        PageFrame: './src/components/PageFrame.astro',
        Sidebar: './src/components/Sidebar.astro',
        EditLink: './src/components/SourceLink.astro',
      },
      head: [{ tag: 'meta', attrs: { name: 'readthedocs-addons-api-version', content: '1' } }],
      ...(revision
        ? {
            editLink: {
              baseUrl: `${repository}/blob/${revision}/docs/starlight/`,
            },
          }
        : {}),
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/relflow/relflow' },
        { icon: 'discord', label: 'Discord', href: 'https://discord.gg/DVyZUkvTFA' },
        { icon: 'linkedin', label: 'LinkedIn', href: 'https://www.linkedin.com/company/relflow' },
      ],
      customCss: ['./src/styles/site.css', './src/styles/notes.css'],
      sidebar: [
        {
          label: 'Get started',
          items: [
            { label: 'What is relflow?', slug: '' },
            { label: 'Installation', slug: 'installation' },
            { label: 'Your first model', slug: 'concepts/models' },
          ],
        },
        {
          label: 'Core concepts',
          items: [
            { label: 'Leaf types', slug: 'concepts/data-types' },
            { label: 'Lists of records', slug: 'concepts/branches' },
            { label: 'Targets', slug: 'concepts/targets' },
            { label: 'Train, check & predict', slug: 'concepts/runtime' },
          ],
        },
        {
          label: 'Why relflow',
          items: [
            { label: 'Featureless modeling', slug: 'featureless' },
            { label: 'Modular modeling', slug: 'modular' },
            { label: 'Model scaling', slug: 'scaling' },
          ],
        },
        {
          label: 'Leaf types',
          items: [
            {
              label: 'Continuous data',
              items: [
                { label: 'Number', slug: 'data-types/number' },
                { label: 'Vector', slug: 'data-types/vector' },
                { label: 'Coordinates', slug: 'data-types/coordinates' },
                { label: 'Ordinal', slug: 'data-types/ordinal' },
              ],
            },
            {
              label: 'Discrete data',
              items: [
                { label: 'Category', slug: 'data-types/category' },
                { label: 'Boolean', slug: 'data-types/boolean' },
                { label: 'Enum', slug: 'data-types/enum' },
                { label: 'Hash', slug: 'data-types/hash' },
                { label: 'Set', slug: 'data-types/set' },
                { label: 'Group', slug: 'data-types/group' },
              ],
            },
            {
              label: 'Calendar data',
              items: [
                { label: 'Period', slug: 'data-types/period' },
                { label: 'Duration', slug: 'data-types/duration' },
              ],
            },
            {
              label: 'Text data',
              items: [{ label: 'Text', slug: 'data-types/text' }],
            },
          ],
        },
        {
          label: 'Advanced usage',
          collapsed: true,
          items: [
            { label: 'Overview', slug: 'advanced' },
            {
              label: 'Data',
              items: [
                { label: 'Data modules', slug: 'advanced/data-modules' },
                { label: 'Profiles', slug: 'advanced/profiles' },
                { label: 'Hurdle', slug: 'advanced/hurdle' },
              ],
            },
            {
              label: 'Modeling',
              items: [
                { label: 'Chronological branches', slug: 'advanced/chronological-branches' },
                { label: 'Masking', slug: 'advanced/masking' },
                { label: 'Pretraining', slug: 'advanced/pretraining' },
                { label: 'Regularization', slug: 'advanced/regularization' },
              ],
            },
            {
              label: 'Model state',
              items: [
                { label: 'Training & learned state', slug: 'advanced/training' },
                { label: 'Online vocabulary', slug: 'advanced/online-vocabulary' },
                { label: 'Checkpoints & model state', slug: 'advanced/checkpoints-and-state' },
                { label: 'Mutations', slug: 'advanced/mutations' },
              ],
            },
            {
              label: 'Production',
              items: [
                { label: 'Predict in bulk', slug: 'advanced/batch-prediction' },
                { label: 'Serve a model', slug: 'advanced/serving' },
                { label: 'Embeddings', slug: 'advanced/embeddings' },
                { label: 'Command line', slug: 'advanced/command-line' },
              ],
            },
            {
              label: 'How it works',
              items: [
                { label: 'Data flow', slug: 'concepts/data-flow' },
                { label: 'States & addresses', slug: 'advanced/states-and-addresses' },
              ],
            },
          ],
        },
        { label: 'API map', slug: 'api-map' },
        {
          label: 'Benchmarks',
          items: [
            { label: 'Predictive accuracy', slug: 'benchmarks' },
            { label: 'Inference speed', slug: 'benchmarks/inference' },
          ],
        },
        { label: 'Evidence', slug: 'evidence' },
        { label: 'License', slug: 'license' },
      ],
      pagination: true,
      disable404Route: true,
      credits: false,
    }),
    hostedURLs(address.pathname),
  ],
});
