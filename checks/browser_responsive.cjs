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
    await navButton('Log in').waitFor();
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
        return { overflow, controls, mainWidth: main?.getBoundingClientRect().width };
      });
      assert.equal(issues.overflow, false, `${name}/${width}: page overflows`);
      assert.deepEqual(issues.controls, [], `${name}/${width}: clipped controls: ${JSON.stringify(issues.controls)}`);
      const headerButtons = await page.locator('[data-testid="stHorizontalBlock"]:has(.brand-marker) button')
        .evaluateAll(buttons => buttons.map(button => button.getBoundingClientRect().toJSON()));
      assert.equal(headerButtons.length, 5);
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
    assert.equal(await navButton('Workspace').count(), 0);
    assert.equal(await page.getByRole('button', { name: 'Get started →', exact: true }).count(), 0);
    await navButton('Log in').click();
    const login = page.getByRole('heading', { name: 'Welcome back', exact: true });
    await login.waitFor();
    await page.waitForFunction(() => document.querySelector('.auth-story')?.getBoundingClientRect().height === 0);
    assert.ok((await login.boundingBox()).y < 400, 'Login heading should appear near the top on mobile');
    await checkPrimaryContrast(page.getByRole('button', { name: 'Log in →', exact: true }));
    await navButton('Create account').click();
    await page.getByLabel('Full name', { exact: true }).waitFor();
    const signup = page.getByRole('heading', { name: 'Create your account', exact: true });
    assert.ok((await signup.boundingBox()).y < 400, 'Signup heading should appear near the top on mobile');
    await sizes('signup');
    await page.getByLabel('Full name', { exact: true }).fill('Browser Check');
    await page.getByLabel('Email address', { exact: true }).fill(`browser-${Date.now()}@example.com`);
    await page.getByLabel('Password', { exact: true }).fill('browser-password-123');
    await page.getByLabel('Confirm password', { exact: true }).fill('browser-password-123');
    await page.getByRole('button', { name: 'Create account →', exact: true }).click();
    await page.getByRole('heading', { name: 'New applicant', exact: true }).waitFor();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(() => Boolean(JSON.parse(
      sessionStorage.getItem('loan-risk-assessment.session.v1') || '{}').token));
    await page.getByRole('button', { name: /Loan Risk Assessment/ }).click();
    await page.locator('.hero').waitFor();
    await page.waitForFunction(() => JSON.parse(
      sessionStorage.getItem('loan-risk-assessment.session.v1') || '{}').page === 'Home');
    await page.addInitScript(() => {
      window.landingFlashed = false;
      new MutationObserver(() => {
        if (document.querySelector('.hero')) window.landingFlashed = true;
      }).observe(document, { childList: true, subtree: true });
    });
    await page.reload();
    await page.getByRole('heading', { name: 'New applicant', exact: true }).waitFor();
    assert.equal(await page.evaluate(() => window.landingFlashed), false,
      'Signed-in refresh displayed Home before restoring the workspace');
    await page.getByRole('button', { name: /Loan Risk Assessment/ }).click();
    await page.locator('.hero').waitFor();
    await page.getByRole('button', { name: 'Log out', exact: true }).waitFor();
    await page.getByRole('button', { name: 'Workspace', exact: true }).click();
    await page.getByRole('heading', { name: 'New applicant', exact: true }).waitFor();
    await sizes('new-applicant');
    await page.getByLabel('CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Run assessment →', exact: true }).click();
    await page.getByRole('heading', { name: 'Assessment results', exact: true }).waitFor();
    await sizes('results');
    await workflow('Existing Loan');
    await page.getByLabel('Assigned interest rate (%)', { exact: true }).waitFor();
    await sizes('existing-loan');
    await workflow('Applicant Profile');
    await page.getByLabel('Applicant CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Find applicant', exact: true }).click();
    await page.getByRole('heading', { name: 'Applicant summary', exact: true }).waitFor();
    await sizes('profile');
    await workflow('Bank Assessment History');
    await page.getByLabel('Applicant CNIC', { exact: true }).fill('42101-1234567-1');
    await page.getByRole('button', { name: 'Find assessments', exact: true }).click();
    await sizes('bank-history');
    await page.getByRole('button', { name: '◐', exact: true }).click();
    await check('dark-bank-history', 1440);
    await page.getByRole('button', { name: 'Log out', exact: true }).click();
    await page.getByRole('heading', { name: 'Welcome back', exact: true }).waitFor();
    await page.waitForFunction(() => !sessionStorage.getItem('loan-risk-assessment.session.v1'));
    await sizes('login');
    await check('dark-login', 390);
    await checkPrimaryContrast(page.getByRole('button', { name: 'Log in →', exact: true }));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
