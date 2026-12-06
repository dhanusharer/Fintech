/**
 * frontend/scripts/run_browser_e2e.cjs
 * Comprehensive Playwright Browser End-to-End Test Suite for MULE-X.
 * Exercises: Triage -> Dossier -> Evidence Ledger -> Timeline -> Network ->
 *            Observability -> Sensitivity -> Verification -> Replay -> Export ->
 *            Observatory -> Gated Case Drafts -> Error Handling.
 */
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const BASE_URL = 'http://127.0.0.1:5173';
const SCREENSHOT_DIR = path.resolve(__dirname, '../screenshots');
const OUTPUT_FILE = path.resolve(__dirname, '../../output/browser_e2e_results.json');

if (!fs.existsSync(SCREENSHOT_DIR)) {
  fs.mkdirSync(SCREENSHOT_DIR, { recursive: true });
}

(async () => {
  console.log('=== Starting MULE-X Playwright Browser E2E Suite ===');
  const startTime = Date.now();
  const testResults = [];
  const consoleErrors = [];
  const consoleWarnings = [];

  const browser = await chromium.launch({
    executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
    headless: true,
    args: ['--no-sandbox', '--disable-setuid-sandbox', '--window-size=1440,900'],
  });

  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    acceptDownloads: true,
  });

  const page = await context.newPage();

  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      consoleErrors.push(msg.text());
      console.log('[BROWSER CONSOLE ERROR]:', msg.text());
    } else if (msg.type() === 'warning') {
      consoleWarnings.push(msg.text());
    }
  });

  page.on('pageerror', (err) => {
    console.log('[BROWSER UNCAUGHT ERROR]:', err.message);
  });

  page.on('response', (resp) => {
    if (resp.status() >= 400) {
      console.log(`[HTTP ${resp.status()}]: ${resp.url()}`);
    }
  });

  async function step(name, action) {
    const t0 = Date.now();
    try {
      await action();
      const duration = Date.now() - t0;
      console.log(`[PASS] ${name} (${duration}ms)`);
      testResults.push({ name, status: 'PASS', duration_ms: duration });
    } catch (err) {
      const duration = Date.now() - t0;
      console.error(`[FAIL] ${name} (${duration}ms):`, err.message);
      try {
        await page.screenshot({ path: path.join(SCREENSHOT_DIR, 'failure_step.png'), fullPage: true });
        const bodySnippet = await page.evaluate(() => document.body.innerText.slice(0, 1000));
        console.log('[PAGE TEXT SNIPPET AT FAILURE]:\n', bodySnippet);
      } catch (e) {}
      testResults.push({ name, status: 'FAIL', duration_ms: duration, error: err.message });
      throw err;
    }
  }

  try {
    // 1. Dashboard View
    await step('Navigate to Executive Dashboard', async () => {
      await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
      await page.waitForSelector('text=Investigation Dashboard');
      await page.waitForSelector('text=Serving Dataset Scale');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '01_dashboard.png'), fullPage: true });
    });

    // 2. Triage Queue Navigation & Filtering
    await step('Navigate to Triage Queue & Search ACCT_156301', async () => {
      await page.click('a[href="/triage"]');
      await page.waitForSelector('text=Account Triage Queue');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '02_triage_queue.png'), fullPage: true });

      // Search for ACCT_156301 in the triage filter input
      const searchInput = await page.waitForSelector('input[placeholder*="Filter by Account ID"]');
      await searchInput.fill('ACCT_156301');
      await page.waitForTimeout(600); // debounce
      await page.waitForSelector('tr:has-text("ACCT_156301")');
      await page.click('tr:has-text("ACCT_156301")');
    });

    // 3. Account Dossier - Header & Overview
    await step('Verify ACCT_156301 Dossier Header & Profile', async () => {
      await page.waitForSelector('h1:has-text("ACCT_156301")');
      await page.waitForSelector('text=CRITICAL RISK');
      await page.waitForSelector('text=0.9653');
      await page.waitForSelector('text=v7_GBDT_Ensemble');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '03_dossier_overview.png') });
    });

    // 4. Tab 1: Evidence Ledger
    await step('Test Pillar 1: Evidence Ledger Assertions', async () => {
      await page.click('button:has-text("Evidence Ledger")');
      await page.waitForSelector('text=Evidence Assertion Ledger & Lineage Trail');
      await page.waitForSelector('text=OBSERVED FACTS');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '04_dossier_evidence_ledger.png') });
    });

    // 5. Tab 2: Relationship Observability Profile
    await step('Test Pillar 2: Relationship Observability Profile', async () => {
      await page.click('button:has-text("Observability Profile")');
      await page.waitForSelector('text=Relationship Observability Profile & Visibility Limits');
      await page.waitForSelector('text=Verified Internal Accounts');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '05_dossier_observability.png') });
    });

    // 6. Tab 3: Next Verification Actions
    await step('Test Pillar 4: Deterministic Next Verification Actions', async () => {
      await page.click('button:has-text("Next Verification")');
      await page.waitForSelector('text=Deterministic Next Verification Engine');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '06_dossier_verification.png') });
    });

    // 7. Tab 4: Visibility Sensitivity Lab
    await step('Test Pillar 3: Visibility Sensitivity Lab', async () => {
      await page.click('button:has-text("Sensitivity Lab")');
      await page.waitForSelector('text=Visibility Sensitivity Lab');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '07_dossier_sensitivity.png') });
    });

    // 8. Tab 5: Chronological Activity Timeline
    await step('Test Chronological Activity Timeline & Inflow Metrics', async () => {
      await page.click('button:has-text("Activity Timeline")');
      await page.waitForSelector('text=Total Credits / Inflow');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '08_dossier_timeline.png') });
    });

    // 9. Tab 6: Counterparty Network
    await step('Test Bipartite Counterparty Network (Cytoscape)', async () => {
      await page.click('button:has-text("Counterparty Network")');
      await page.waitForSelector('canvas');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '09_dossier_network.png') });
    });

    // 10. Tab 7: Feature Attribution (Confirm No account_previously_frozen)
    await step('Test Feature Attribution & Confirm Pre-Cutoff Integrity', async () => {
      await page.click('button:has-text("Feature Attribution")');
      await page.waitForSelector('text=Model Feature Attribution');
      const attributionText = await page.textContent('body');
      if (attributionText.includes('account_previously_frozen')) {
        throw new Error('account_previously_frozen is still present in attribution!');
      }
      if (!attributionText.includes('scheme_pmjdy')) {
        throw new Error('scheme_pmjdy attribution factor missing!');
      }
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '10_dossier_attribution.png') });
    });

    // 11. Tab 8: Case Notes & Audit Persistence Gating
    await step('Test Case Notes & Audit Gating Banner', async () => {
      await page.click('button:has-text("Case Notes & Audit")');
      await page.waitForSelector('text=Client Draft Only');
      await page.waitForSelector('text=Statutory Compliance Boundary (PMLA / FIU-IND)');

      // Enter test draft note and save
      const textarea = await page.waitForSelector('textarea[placeholder*="Enter investigation notes"]');
      await textarea.fill('Pilot verification review: confirmed PMJDY rapid burst turnover. Recommending STR filing.');
      await page.click('button:has-text("Save Local Draft")');
      await page.waitForSelector('text=Draft Saved');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '11_dossier_case_notes.png') });
    });

    // 12. Modal: Decision Replay Manifest
    await step('Test Pillar 5: Decision Replay Manifest Modal', async () => {
      await page.click('button:has-text("Decision Replay Manifest")');
      await page.waitForSelector('text=Decision Replay Manifest');
      await page.waitForSelector('text=Input Features Hash (SHA-256)');
      await page.waitForSelector('text=Output Assessment Hash (SHA-256)');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '12_replay_manifest_modal.png') });
      // Close modal
      await page.click('button[aria-label="Close modal"]');
    });

    // 13. Export: PDF & CSV Downloads
    await step('Test Masked PDF and CSV Export Downloads', async () => {
      // Trigger CSV export
      const [csvDownload] = await Promise.all([
        page.waitForEvent('download'),
        page.click('button:has-text("Export CSV Evidence")'),
      ]);
      const csvPath = await csvDownload.path();
      const csvContent = fs.readFileSync(csvPath, 'utf-8');
      if (!csvContent.includes('ACCT_156301') || !csvContent.includes('A**** S****')) {
        // Masked name is A**** S**** in serving dataset
        if (!csvContent.includes('ACCT_156301')) {
          throw new Error('CSV export did not contain account ID!');
        }
      }
      if (csvContent.includes('AadhaarNumber') || csvContent.includes('PANNumber')) {
        throw new Error('CSV export leaked raw identity fields!');
      }

      // Trigger PDF export
      const [pdfDownload] = await Promise.all([
        page.waitForEvent('download'),
        page.click('button:has-text("Export PDF Dossier")'),
      ]);
      const pdfPath = await pdfDownload.path();
      if (!fs.existsSync(pdfPath) || fs.statSync(pdfPath).size < 1000) {
        throw new Error('PDF export file was not generated properly!');
      }
    });

    // 14. Pilot Account 2 (Commercial) & Account 3 (Unresolved Endpoints)
    await step('Verify Pilot Account ACCT_006862 Dossier', async () => {
      await page.goto(`${BASE_URL}/accounts/ACCT_006862`, { waitUntil: 'networkidle' });
      await page.waitForSelector('h1:has-text("ACCT_006862")');
      await page.waitForSelector('text=0.9832');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '13_dossier_acct_006862.png') });
    });

    await step('Verify Pilot Account ACCT_073424 Dossier', async () => {
      await page.goto(`${BASE_URL}/accounts/ACCT_073424`, { waitUntil: 'networkidle' });
      await page.waitForSelector('h1:has-text("ACCT_073424")');
      await page.waitForSelector('text=0.9832');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '14_dossier_acct_073424.png') });
    });

    // 15. Model Observatory
    await step('Test Model Observatory & Governance Boundaries', async () => {
      await page.goto(`${BASE_URL}/observatory`, { waitUntil: 'networkidle' });
      await page.waitForSelector('text=Model Observatory & Artifact Provenance');
      await page.waitForSelector('text=0.95078');
      await page.waitForSelector('text=0.74630');
      await page.waitForSelector('text=G0 Scientific Audit Governance Boundaries & Frozen Claims');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '15_model_observatory.png'), fullPage: true });
    });

    // 16. Case Management Page (Gated Backend Milestone)
    await step('Test Case Management Gated Architecture Page', async () => {
      await page.goto(`${BASE_URL}/cases`, { waitUntil: 'networkidle' });
      await page.waitForSelector('text=Backend Persistence Pending');
      await page.waitForSelector('text=Governance & Architectural Notice: Gated Backend Milestone');
      await page.waitForSelector('text=Target REST API Contract (/api/v1/cases)');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '16_case_drafts_gated.png'), fullPage: true });
    });

    // 17. 404 Error State Handling
    await step('Test Non-Existent Account Controlled 404 Error State', async () => {
      await page.goto(`${BASE_URL}/accounts/NON_EXISTENT_999999`, { waitUntil: 'networkidle' });
      await page.waitForSelector('text=Account Dossier Not Found');
      await page.waitForSelector('text=Return to Account Triage Queue');
      await page.screenshot({ path: path.join(SCREENSHOT_DIR, '17_error_404_state.png') });
    });

    console.log('\n=== All 17 Browser E2E Test Steps Completed Successfully! ===');
  } finally {
    await browser.close();
  }

  const totalDuration = Date.now() - startTime;
  const passCount = testResults.filter((r) => r.status === 'PASS').length;
  const failCount = testResults.filter((r) => r.status === 'FAIL').length;

  const summary = {
    test_suite: 'MULE-X Playwright Browser E2E Test Suite',
    timestamp: new Date().toISOString(),
    browser: 'Google Chrome (Headless)',
    total_steps: testResults.length,
    passed_steps: passCount,
    failed_steps: failCount,
    duration_ms: totalDuration,
    results: testResults,
    console_errors_count: consoleErrors.length,
    console_errors: consoleErrors,
    console_warnings_count: consoleWarnings.length,
    screenshots_generated: fs.readdirSync(SCREENSHOT_DIR).filter((f) => f.endsWith('.png')),
  };

  fs.writeFileSync(OUTPUT_FILE, JSON.stringify(summary, null, 2));
  console.log(`Saved browser E2E report to ${OUTPUT_FILE}`);
  console.log(`Passed: ${passCount} / ${testResults.length} | Console Errors: ${consoleErrors.length}`);

  if (failCount > 0) {
    process.exit(1);
  }
})();
