import { test, expect } from '@playwright/test';

test('API map opens source-derived options and their documentation', async ({ page }) => {
  await page.goto('/api-map/?q=rf.Coordinates');
  const map = page.locator('[data-api-map]');
  await expect(map.locator('[data-api-entry]:visible')).toHaveCount(1);
  await page.goto('/api-map/?q=rf.Number');
  await map.getByRole('link', { name: 'rf.Number', exact: true }).click();
  await expect(page).toHaveURL(/\/api\/rf-number\/$/);
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('rf.Number');
  const reference = page.locator('.api-reference');
  await expect(reference).toContainText('Integers, floats and decimals');
  const row = (name: RegExp) =>
    reference
      .locator('.api-table')
      .getByRole('row')
      .filter({ has: page.getByRole('rowheader', { name }) });
  await expect(row(/^hurdle/)).toContainText('A value that many cells hold exactly');
  await expect(row(/^active/)).toContainText('Whether the model reads or predicts it');
  await expect(reference.locator('nav a').last()).toHaveAttribute(
    'href',
    /\/blob\/[a-f0-9]{40}\/python\/relflow\/leaves\.pyi#L\d+$/,
  );
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
    await page.evaluate(() => innerWidth),
  );
});

test('model methods show source parameter documentation and typed returns', async ({
  page,
  context,
}) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('/api/model-update/');
  const reference = page.locator('.api-reference');
  await expect(
    reference
      .locator('table')
      .filter({ has: page.locator('caption').filter({ hasText: 'Parameters' }) }),
  ).toContainText('Which nodes to change.');
  await expect(reference).toContainText('Fail if a selected node has no such setting.');
  await expect(
    reference
      .locator('table')
      .filter({ has: page.locator('caption').filter({ hasText: 'Returns' }) }),
  ).toContainText('None');
  const code = reference.locator('.expressive-code').last();
  await code.locator('.copy button').click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain('model.update(');
  await page.goto('/api/rf-enum/');
  await page.locator('.api-overloads summary').click();
  await expect(page.locator('.api-overloads .expressive-code')).toHaveCount(2);
  await page.goto('/api/rf-model/');
  await page.locator('.api-method-link a').filter({ hasText: 'rf.Model.fit' }).click();
  await expect(page).toHaveURL(/\/api\/model-fit\/$/);
  await expect(page.locator('.api-reference')).toContainText('checkpoint');
});

test('options of a data source are listed one by one, and internals stay out', async ({ page }) => {
  await page.goto('/api/rf-data/');
  const reference = page.locator('.api-reference');
  for (const option of ['sample', 'readers', 'chunk'])
    await expect(
      reference
        .locator('.api-table')
        .first()
        .getByRole('rowheader', { name: new RegExp(`^${option}`) }),
    ).toHaveCount(1);
  await page.goto('/api/rf-profile/');
  await expect(reference.getByRole('heading', { name: 'Signature' })).toHaveCount(0);
  await expect(reference).toContainText('What one pass over some data measured');
  await expect(reference.locator('.api-fields')).not.toContainText('native');
});

test('API navigation and signatures remain readable without JavaScript', async ({ browser }) => {
  const context = await browser.newContext({
    javaScriptEnabled: false,
    viewport: { width: 390, height: 844 },
  });
  const page = await context.newPage();
  try {
    await page.goto('/api-map/');
    await page
      .locator('[data-api-entry]')
      .getByRole('link', { name: 'rf.Model', exact: true })
      .click();
    await expect(page.getByRole('heading', { level: 1 })).toHaveText('rf.Model');
    await expect(page.locator('.api-signature').first()).toContainText('preset: str');
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(
      await page.evaluate(() => innerWidth),
    );
  } finally {
    await context.close();
  }
});
