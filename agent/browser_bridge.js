/**
 * Browser Bridge — lightweight Playwright server that the Python agent
 * can communicate with over a local WebSocket for action execution.
 *
 * Usage:
 *   node browser_bridge.js [--port 9222] [--headless]
 */

const { chromium } = require("playwright");
const http = require("http");

const PORT = parseInt(process.argv.find((_, i, a) => a[i - 1] === "--port") || "9222");
const HEADLESS = process.argv.includes("--headless");

let page = null;
let browser = null;

async function init() {
  browser = await chromium.launch({ headless: HEADLESS });
  const ctx = await browser.newContext({
    viewport: { width: 1280, height: 800 },
    userAgent:
      "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
  });
  page = await ctx.newPage();
  console.log(`[bridge] Browser ready (headless=${HEADLESS})`);
}

const server = http.createServer(async (req, res) => {
  if (req.method !== "POST") {
    res.writeHead(405);
    return res.end("POST only");
  }

  let body = "";
  req.on("data", (chunk) => (body += chunk));
  req.on("end", async () => {
    try {
      const cmd = JSON.parse(body);
      const result = await handleCommand(cmd);
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: true, result }));
    } catch (err) {
      res.writeHead(500, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ ok: false, error: err.message }));
    }
  });
});

async function handleCommand(cmd) {
  switch (cmd.action) {
    case "goto":
      await page.goto(cmd.url, { timeout: 15000 });
      return { url: page.url() };

    case "screenshot":
      const buf = await page.screenshot({ type: "jpeg", quality: 70 });
      return { image: buf.toString("base64") };

    case "click":
      await page.click(cmd.selector, { timeout: 5000 });
      return { clicked: cmd.selector };

    case "fill":
      await page.fill(cmd.selector, cmd.value, { timeout: 5000 });
      return { filled: cmd.selector };

    case "press":
      await page.press(cmd.selector || "body", cmd.key, { timeout: 5000 });
      return { pressed: cmd.key };

    case "html":
      const html = await page.content();
      return { html };

    case "close":
      await browser.close();
      process.exit(0);

    default:
      throw new Error(`Unknown action: ${cmd.action}`);
  }
}

(async () => {
  await init();
  server.listen(PORT, "127.0.0.1", () => {
    console.log(`[bridge] Listening on http://127.0.0.1:${PORT}`);
  });
})();
