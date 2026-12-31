// The repository that source links lead to: the one Read the Docs builds, as docs/publish.py names it, or relflow's own.
export const repository =
  process.env.RELFLOW_DOCS_REPOSITORY || 'https://github.com/relflow/relflow';
