const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');
const { chromium } = require('playwright');

(async () => {
  const [reportDir, auditDir] = process.argv.slice(2);
  const relocated = path.join(auditDir, 'relocation-test', 'report');
  fs.mkdirSync(path.dirname(relocated), { recursive: true });
  fs.cpSync(reportDir, relocated, { recursive: true, dereference: false });
  const browser = await chromium.launch({ executablePath: '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', headless: true, args: ['--disable-background-networking', '--no-first-run'] });
  globalThis.qaBrowser = browser;
  const context = await browser.newContext({ viewport: { width: 1500, height: 1050 }, deviceScaleFactor: 1 });
  const external = [], errors = [];
  await context.route(/^https?:/, route => { external.push(route.request().url()); return route.abort(); });
  const page = await context.newPage();
  page.on('pageerror', err => errors.push(String(err)));
  await page.goto(pathToFileURL(path.join(relocated, 'index.html')).href, { waitUntil: 'load' });
  const result = await page.evaluate(async () => {
    const refs = [...document.querySelectorAll('[src], [href]')].flatMap(el => ['src', 'href'].map(k => el.getAttribute(k)).filter(Boolean));
    const badRefs = refs.filter(value => value.startsWith('/') || /^[A-Za-z][A-Za-z0-9+.-]*:/.test(value));
    const images = [...document.images];
    images.forEach(img => { img.loading = 'eager'; });
    await Promise.all(images.map(img => img.decode().catch(() => {})));
    return { title: document.title, sections: document.querySelectorAll('section.metric').length,
      references: refs.length, badRefs, images: images.length,
      brokenImages: images.filter(img => !img.complete || img.naturalWidth === 0).map(img => img.getAttribute('src')),
      absoluteLocalPathText: document.documentElement.outerHTML.includes('/Users/'), initialView: document.body.dataset.view };
  });
  if (result.sections !== 13 || result.badRefs.length || result.brokenImages.length || result.absoluteLocalPathText || result.initialView !== 'matched') throw new Error(JSON.stringify(result));
  await page.screenshot({ path: path.join(auditDir, 'desktop-top.png') });
  await page.locator('#metric-search').fill('embedding');
  if (await page.locator('nav a[data-search]:visible').count() !== 1) throw new Error('Metric navigation search failed');
  await page.locator('#metric-search').fill('');
  await page.locator('[data-set-view="all"]').click();
  if (await page.evaluate(() => document.body.dataset.view) !== 'all') throw new Error('All-available view toggle failed');
  await page.locator('[data-set-view="matched"]').click();
  const section = page.locator('#embedding_support_loo');
  await section.scrollIntoViewIfNeeded();
  await section.screenshot({ path: path.join(auditDir, 'metric-embedding.png') });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(pathToFileURL(path.join(relocated, 'index.html')).href, { waitUntil: 'load' });
  await page.screenshot({ path: path.join(auditDir, 'mobile-top.png') });
  const overflow = await page.evaluate(() => ({ viewport: innerWidth, document: document.documentElement.scrollWidth }));
  if (overflow.document > overflow.viewport + 2) throw new Error('Mobile horizontal overflow: ' + JSON.stringify(overflow));
  result.mobileWidth = overflow;
  result.externalRequests = external;
  result.pageErrors = errors;
  result.relocatedCopyWorks = true;
  result.metricSearchWorks = true;
  result.viewToggleWorks = true;
  if (external.length || errors.length) throw new Error(JSON.stringify(result));
  fs.writeFileSync(path.join(auditDir, 'browser_validation.json'), JSON.stringify(result, null, 2));
  await browser.close();
  process.stdout.write(JSON.stringify(result) + '\n');
})().catch(async err => { process.stderr.write(String(err.stack || err) + '\n'); if (globalThis.qaBrowser) await globalThis.qaBrowser.close().catch(() => {}); process.exitCode = 1; });
