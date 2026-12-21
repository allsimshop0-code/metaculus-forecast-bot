// forecast-llm: OpenAI-compatible /v1/chat/completions proxy to Workers AI (free tier) for the Metaculus bot.
// Auth: "Authorization: Bearer <LLM_KEY>" (worker secret). Logs usage to D1 income-ledger? no - keep stateless.
const DEFAULT_MODEL = "@cf/openai/gpt-oss-120b";
const ALLOWED = new Set(["@cf/openai/gpt-oss-120b", "@cf/openai/gpt-oss-20b", "@cf/deepseek-ai/deepseek-v4.1-flash-1214", "@cf/meta/llama-3.3-70b-instruct-fp8-fast"]);

function extractText(r) {
  if (!r) return "";
  if (typeof r === "string") return r;
  if (typeof r.response === "string") return r.response;
  if (r.choices && r.choices[0] && r.choices[0].message) return r.choices[0].message.content || "";
  if (Array.isArray(r.output)) {
    let t = "";
    for (const item of r.output) {
      if (item.type === "message" && Array.isArray(item.content)) {
        for (const c of item.content) if (c.type === "output_text" && c.text) t += c.text;
      }
    }
    if (t) return t;
  }
  if (typeof r.output_text === "string") return r.output_text;
  return "";
}

function json(obj, status) {
  return new Response(JSON.stringify(obj), { status: status || 200, headers: { "content-type": "application/json" } });
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (url.pathname === "/health") return json({ ok: true });
    const auth = request.headers.get("authorization") || "";
    if (!env.LLM_KEY || auth !== "Bearer " + env.LLM_KEY) return json({ error: { message: "unauthorized" } }, 401);
    if (url.pathname.endsWith("/models")) return json({ object: "list", data: [...ALLOWED].map(id => ({ id, object: "model" })) });
    if (!url.pathname.endsWith("/chat/completions") || request.method !== "POST") return json({ error: { message: "not found" } }, 404);
    let body;
    try { body = await request.json(); } catch (e) { return json({ error: { message: "bad json" } }, 400); }
    let model = body.model || DEFAULT_MODEL;
    if (!ALLOWED.has(model)) model = DEFAULT_MODEL;
    const input = { messages: body.messages || [] };
    // gpt-oss spends tokens on reasoning first; the platform default (256) leaves an empty answer.
    input.max_tokens = Math.max(Number(body.max_tokens || body.max_completion_tokens || 0), 8000);
    if (typeof body.temperature === "number") input.temperature = body.temperature;
    let r;
    try {
      r = await env.AI.run(model, input);
    } catch (e) {
      const msg = String(e && e.message || e);
      const status = /neuron|quota|limit|429|capacity/i.test(msg) ? 429 : 502;
      return json({ error: { message: msg, type: "upstream_error" } }, status);
    }
    const text = extractText(r);
    if (!text) return json({ error: { message: "empty answer from model", type: "upstream_error" } }, 502);
    const usage = r && r.usage ? r.usage : {};
    return json({
      id: "chatcmpl-" + crypto.randomUUID(),
      object: "chat.completion",
      created: Math.floor(Date.now() / 1000),
      model,
      choices: [{ index: 0, message: { role: "assistant", content: text }, finish_reason: "stop" }],
      usage: { prompt_tokens: usage.prompt_tokens || usage.input_tokens || 0, completion_tokens: usage.completion_tokens || usage.output_tokens || 0, total_tokens: usage.total_tokens || 0 }
    });
  }
};
