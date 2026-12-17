/* Real Streamlit browser checks against checks.browser_service fixture predictions.
   Usage: NODE_PATH=<playwright packages> node checks/browser_responsive.cjs */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');
const assert = require('assert/strict');
const output = path.resolve('logs/ui-check');
fs.mkdirSync(output, { recursive: true });

(async () => {
  const browser = await chromium.launch(process.env.LOAN_BROWSER_EXE
    ? { executablePath: process.env.LOAN_BROWSER_EXE, headless: true }
    : { channel: 'msedge', headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    await page.goto(process.env.LOAN_BROWSER_URL || 'http://127.0.0.1:17860');
    const navigation = page.locator('[data-testid="stHorizontalBlock"]:has(.brand-marker)');
    const navButton = name => navigation.getByRole('button', { name, exact: true });
    await navButton('Workspace').waitFor();
    async function checkPrimaryContrast(button) {
      await button.hover();
      const contrast = await button.evaluate(element => {
        const text = element.querySelector('p') || element;
        const luminance = color => {
          const rgb = color.match(/\d+(?:\.\d+)?/g).slice(0, 3).map(value => {
            const channel = Number(value) / 255;
            return channel <= .04045 ? channel / 12.92 : ((channel + .055) / 1.055) ** 2.4;
          });
          return rgb[0] * .2126 + rgb[1] * .7152 + rgb[2] * .0722;
        };
        const values = [luminance(getComputedStyle(text).color),
                        luminance(getComputedStyle(element).backgroundColor)].sort((a, b) => b - a);
        return (values[0] + .05) / (values[1] + .05);
      });
      assert.ok(contrast >= 4.5, `Primary hover contrast below 4.5: ${contrast}`);
      console.log(`Primary hover contrast: ${contrast.toFixed(2)}:1 PASS`);
    }
    async function check(name, width) {
      await page.setViewportSize({ width, height: 1000 });
      await page.waitForTimeout(300);
      const issues = await page.evaluate(() => {
        const main = document.querySelector('[data-testid="stAppViewContainer"] .main');
        const overflow = document.documentElement.scrollWidth > innerWidth + 2;
        const controls = [...document.querySelectorAll('.main input, .main button, .main [data-baseweb="select"]')]
          .filter(el => el.getBoundingClientRect().width && el.getBoundingClientRect().height &&
                        el.checkVisibility({ opacityProperty: true, visibilityProperty: true }))
          .filter(el => {
            const r = el.getBoundingClientRect();
            for (let parent = el.parentElement; parent; parent = parent.parentElement) {
              if (['hidden', 'clip', 'auto', 'scroll'].includes(getComputedStyle(parent).overflowX)) {
                const clip = parent.getBoundingClientRect();
                if (r.right <= clip.left || r.left >= clip.right) return false;
              }
            }
            return true;
          })
          .filter(el => { const r = el.getBoundingClientRect(); return r.left < -2 || r.right > innerWidth + 2; })
          .map(el => ({ text: el.textContent || el.getAttribute('aria-label'), rect: el.getBoundingClientRect().toJSON() }));
        const clippedTables = [...document.querySelectorAll('.lr-table-frame')]
          .filter(el => el.checkVisibility() && el.scrollWidth > el.clientWidth + 2)
          .map(el => el.querySelector('table')?.getAttribute('aria-label'));
        return { overflow, controls, clippedTables, mainWidth: main?.getBoundingClientRect().width };
      });
      assert.equal(issues.overflow, false, `${name}/${width}: page overflows`);
      assert.deepEqual(issues.clippedTables, [], `${name}/${width}: clipped table`);
      assert.deepEqual(issues.controls, [], `${name}/${width}: clipped controls: ${JSON.stringify(issues.controls)}`);
      const headerButtons = await page.locator('[data-testid="stHorizontalBlock"]:has(.brand-marker) button')
        .evaluateAll(buttons => buttons.map(button => button.getBoundingClientRect().toJSON()));
      assert.equal(headerButtons.length, 4);
      for (let i = 0; i < headerButtons.length; i++) {
        for (let j = i + 1; j < headerButtons.length; j++) {
          const a = headerButtons[i], b = headerButtons[j];
          assert.ok(a.right <= b.left + 1 || b.right <= a.left + 1 ||
                    a.bottom <= b.top + 1 || b.bottom <= a.top + 1,
                    `${name}/${width}: overlapping header buttons`);
        }
      }
      assert.equal(await page.getByTestId('stException').count(), 0, `${name}: Streamlit exception`);
      await page.screenshot({ path: path.join(output, `${name}-${width}.png`), fullPage: true });
      console.log(`${name} ${width}px: PASS`);
    }
    async function sizes(name) {
      for (const width of [1440, 1024, 768, 390, 320]) await check(name, width);
      await page.setViewportSize({ width: 1440, height: 1000 });
      await page.waitForTimeout(700);
    }
    async function workflow(name) {
      const label = page.getByTestId('stSidebar').getByRole('button', { name, exact: true });
      const bounds = await label.boundingBox();
      if (!bounds || bounds.x < 0) {
        await page.getByTestId('collapsedControl').click();
        await page.waitForTimeout(700);
      }
      await label.click();
      await page.getByRole('heading', { name: name.charAt(0) + name.slice(1).toLowerCase(), exact: true }).waitFor();
    }
    await sizes('landing');
    await page.setViewportSize({ width: 390, height: 844 });
    await navButton('Workspace').click();
    await page.getByRole('heading', { name: 'New applicant', exact: true }).waitFor();
    await navButton('Home').click();
    await page.locator('.hero').waitFor();
    await navButton('Workspace').click();
    await page.getByRole('heading', { name: 'New applicant', exact: true }).waitFor();
    await sizes('new-applicant');
    await page.getByLabel('CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Run assessment →', exact: true }).click();
    await page.getByRole('heading', { name: 'Assessment results', exact: true }).waitFor();
    await page.getByText('Model explanation details (SHAP)', {exact: true}).click();
    await page.locator('.lr-table.shap').first().waitFor();
    assert.equal(await page.getByRole('button', {name:'Download CSV', exact:true}).count(), 2);
    await sizes('results');
    await workflow('Existing Loan');
    await page.getByLabel('Assigned interest rate (%)', { exact: true }).waitFor();
    await sizes('existing-loan');
    await workflow('Applicant Profile');
    await page.getByLabel('Applicant CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Find applicant', exact: true }).click();
    await page.getByText('Searching for the applicant and fetching profile details', {exact:false}).waitFor();
    await page.getByRole('heading', { name: 'Applicant summary', exact: true }).waitFor();
    await sizes('profile');
    await workflow('Bank Assessment History');
    await page.getByLabel('Applicant CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Find assessments', exact: true }).click();
    await page.getByText('Searching for the applicant and fetching assessment history', {exact:false}).waitFor();
    await page.locator('.lr-table.history').waitFor();
    await sizes('bank-history');
    const csv = page.waitForEvent('download');
    await page.getByRole('button', {name:'Download CSV', exact:true}).click();
    const downloaded = await csv;
    assert.ok(downloaded.suggestedFilename().endsWith('.csv'));
    await page.locator('.lr-table.history').waitFor();
    assert.equal(await page.getByLabel('Search table', {exact:true}).count(), 0);
    console.log('CSV download and retained history: PASS');
    await page.getByRole('button', { name: '◐', exact: true }).click();
    await check('dark-bank-history', 1440);
    await check('dark-bank-history', 390);
    await page.reload();
    await page.locator('.hero').waitFor();
    assert.equal(await page.getByRole('button', {name:'Log out',exact:true}).count(),0);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
