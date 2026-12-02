// Install Playwright and its Chromium browser before running this check.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.SAFEPAY_PLAYWRIGHT_MODULE || "playwright");

const [url, output] = process.argv.slice(2);
const user = { user_id: "u_demo" };
const resetBalance = 10_000_000;
const receipt = path.join(__dirname, "receipts", "mp-001.png");

async function main() {
  if (!url || !output) {
    throw new Error("Usage: node qa/check_t14_ui.cjs <demo-url> <report.json>");
  }
  const appUrl = new URL(url);
  assert(
    appUrl.protocol === "https:" || ["127.0.0.1", "localhost", "[::1]"].includes(appUrl.hostname),
    "Use HTTPS for remote deployments.",
  );
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH,
    args: ["--no-sandbox", "--disable-dev-shm-usage"],
  });
  const report = { url: appUrl.origin, flows: [], reset_ui: false };
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
    page.setDefaultTimeout(20000);
    const response = await page.goto(appUrl.origin);
    assert.equal(response.status(), 200);

    async function wallet() {
      const response = await page.request.get(new URL("/api/wallet/state", appUrl).href, { params: user });
      assert.equal(response.status(), 200);
      return response.json();
    }

    async function post(route, click) {
      const [response] = await Promise.all([
        page.waitForResponse((response) => {
          const requestUrl = new URL(response.url());
          return requestUrl.origin === appUrl.origin && requestUrl.pathname === route &&
            response.request().method() === "POST";
        }),
        click(),
      ]);
      assert.equal(response.status(), 200);
      return response.json();
    }

    const resetButton = page.getByRole("button", { name: "Reset Demo", exact: true }).first();
    async function reset() {
      const payload = await post("/api/demo/reset", () => resetButton.click());
      const state = await wallet();
      assert.equal(payload.status, "RESET_OK");
      assert.equal(state.balance, resetBalance);
      assert.equal(state.daily_transferred, 0);
      assert.deepEqual(state.recent_transactions.map((row) => row.tx_id), ["tx_seed_001"]);
      return state;
    }

    const initial = await reset();
    const contact = initial.contacts.find((row) => row.contact_id === "C_001");
    assert(contact, "Seeded demo contact is missing.");
    const accountText = [contact.account_number, contact.bank_code].filter(Boolean).join(" · ");
    const recipientOnCard = page.getByText(accountText, { exact: true });
    const flows = [
      { name: "simple_alias", message: "Chuyển 500k cho thằng Nam", amount: 500000, limitMs: 4000 },
      { name: "complex_ocr", message: "Chia hóa đơn cho 4 người rồi chuyển cho Nam",
        amount: 325000, file: receipt, limitMs: 10000 },
    ];
    for (const flow of flows) {
      if (flow.file) await page.locator('input[type="file"]').setInputFiles(flow.file);
      await page.getByPlaceholder(/Nhập lệnh thanh toán|Chia hóa đơn/).fill(flow.message);
      const send = page.getByRole("button", { name: "Gửi lệnh" });
      const start = performance.now();
      const result = await post("/api/chat", () => send.click());
      await recipientOnCard.waitFor({ state: "visible" });
      const elapsed = performance.now() - start;
      const state = await wallet();
      const checks = {
        browser_slo: elapsed < flow.limitMs,
        correct_amount: result.draft?.amount === flow.amount,
        visible_account_matches_vault: result.draft?.recipient_account === contact.account_number,
        pin_pending: result.decision === "REQUIRE_HITL" && result.draft?.status === "DRAFT",
        no_debit: state.balance === resetBalance,
        gatekeeper_slo: typeof result.gatekeeper_latency_ms === "number" &&
          result.gatekeeper_latency_ms < 50,
      };
      if (flow.file) checks.actual_ocr = result.draft?.source_type === "OCR_RECEIPT";
      report.flows.push({
        name: flow.name, ms_to_hitl_card: Number(elapsed.toFixed(3)), limit_ms: flow.limitMs,
        gatekeeper_latency_ms: result.gatekeeper_latency_ms, checks,
      });
      if (!flow.file) {
        await page.getByRole("button", { name: "Xác nhận thanh toán", exact: true }).click();
        await page.getByPlaceholder(/Nhập mã PIN/).fill("123456");
        const confirmation = await post(
          `/api/drafts/${result.draft.tx_id}/confirm`,
          () => page.getByRole("button", { name: "Xác nhận PIN", exact: true }).click(),
        );
        assert.equal(confirmation.new_balance, resetBalance - flow.amount);
      }
      await reset();
      await recipientOnCard.waitFor({ state: "hidden" });
    }
    report.reset_ui = true;
  } finally {
    await browser.close();
    fs.mkdirSync(path.dirname(output), { recursive: true });
    fs.writeFileSync(output, JSON.stringify(report, null, 2) + "\n");
    console.log(JSON.stringify(report, null, 2));
  }
  if (!report.reset_ui || report.flows.some(({ checks }) => Object.values(checks).includes(false))) {
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
