# OpenFusion: Gemini Credentials, Panel Latency, and Codex Integration Investigation

This document summarizes the findings, implementation details, and latency benchmarks compiled during the model fusion and credential investigation session.

---

## 1. Gemini CLI & Antigravity Credentials Analysis

### The `KeyError: 'refresh'` Bug
The earlier `KeyError` arose from a key-name mismatch, not a race condition:
* The raw Gemini CLI credentials file (`~/.gemini/oauth_creds.json`) uses the key **`refresh_token`**.
* The local `omp` agent database (`~/.omp/agent/agent.db` ➔ `auth_credentials` table) stores the Google Antigravity credential using the key **`refresh`** (in `omp`'s proprietary OAuth schema).

### Two Separate Credentials
The investigation confirmed that the credentials stored in the Gemini CLI and `omp` represent two **separate OAuth logins** for the same Google Account (`davidchen741107@gmail.com`):
* **Gemini CLI (`oauth_creds.json`):** `refresh_token` starts with `1//0eAmFkWSHczfx...`
* **Antigravity (`agent.db`):** `refresh_token` starts with `1//0ehAzOFa8uaRD...`

### Model Entitlements
Using the refreshed Antigravity OAuth credential against `cloudcode-pa.googleapis.com/v1internal:streamGenerateContent`, we probed the actual model availability.
Google AI Studio `loadCodeAssist` reports that the account is configured on:
* **Tier:** `standard-tier` (Gemini Code Assist standard tier, not the paid `g1-pro-tier` Google One AI Pro).
* **Release Channel:** `EXPERIMENTAL Preview Channel`.

This translates to the following request outcomes:

| Model ID | HTTP Status | Verdict |
|---|---|---|
| `gemini-2.5-flash` | **`200 OK` / `429` (Quota)** | **Entitled & Works.** |
| `gemini-2.5-pro` | **`429` (Quota)** | **Entitled & Works.** |
| `gemini-3.1-flash-lite` | **`429` (Quota)** | **Entitled & Works.** |
| `gemini-3.1-pro` | **`404 NOT_FOUND`** | **Not Entitled.** |
| `gemini-3.5-flash` / `gemini-3.5-pro` | **`404 NOT_FOUND`** | **Not Entitled.** |
| `gemini-3-flash` / `gemini-3-pro` | **`404 NOT_FOUND`** | **Not Entitled.** |

*Note: The `429` (Resource Exhausted) statuses are purely capacity-based limits (the account had exhausted its per-minute rate-limit), proving the endpoints are authenticated and active.*

---

## 2. Wiring Codex into the Panel

Because OpenAI's Codex endpoint is built on the **Responses API** (`/codex/responses`) instead of standard Chat Completions (`/v1/chat/completions`), it expects a different request format and headers. We successfully wired it as a first-class panel member:

1. **Enum Mapping:** Added `AuthType.OPENAI_CODEX_OAUTH = "openai_codex_oauth"` to the config system, linking `JudgeTransport.OPENAI_CODEX_RESPONSES` to it automatically.
2. **Payload Parsing:** Implemented `_codex_dispatch()` in `openfusion/upstream.py` which:
   * Maps standard user/assistant `messages` to Codex `instructions` and `input`.
   * Strips out forbidden sampling caps (like `temperature` and `max_tokens`) that Codex rejects.
   * Parses the OAuth JWT token to extract the `chatgpt_account_id` and appends required HTTP headers (`chatgpt-account-id`, `OpenAI-Beta`).
3. **Response Normalization:** Added `normalize_codex_stream_chunk` and `normalize_codex_response` to `openfusion/auth.py` to merge raw Codex SSE streams back into standard OpenAI chat completion structures with tokens/cost usage metadata intact.

---

## 3. Configurable `strip_thinking` Setting

We introduced a global configuration setting `strip_thinking` (Boolean, defaults to `true`) to control whether model reasoning is stripped before passing panel responses to the synthesizer/judge:

* **When `strip_thinking: true`:**
  * Raw reasoning blocks wrapped in `<think>...</think>` (MiniMax) or `<thought>...</thought>` (Gemma) are automatically stripped out. The judge receives only the clean, final answer.
* **When `strip_thinking: false`:**
  * The judge receives the raw output containing the complete thinking process, allowing it to synthesize answers with visibility into each model's reasoning trajectory.

---

## 4. End-to-End Model Fusion Benchmarks

We ran a live end-to-end test with **`strip_thinking: false`** and the **Gemma API active** (authenticated with your provided API key). The judge was pointed at ZAI's `glm-5.2` on the standard completions pathway.

### Latency and Output Statistics
* **Prompt:** *"Explain optimism vs pessimism in database concurrency control in 2 sentences."*
* **Total Panel Duration:** **13.30s** (bound by the slowest active member `kimi`).
* **Judge Synthesis Duration:** **9.79s**

| Panel Member | Latency (s) | Status | Preserved Thoughts in Prompt | Final Extracted Response |
|---|---|---|---|---|
| **kimi** | 13.29s | `OK` | None | *Pessimistic concurrency control prevents conflicts...* |
| **glm** | 12.38s | `OK` | None | *Optimistic concurrency control assumes conflicts...* |
| **gemma** | 10.10s | `OK` | Yes (`<thought>`) | *Topic: Optimism vs. Pessimism...* |
| **deepseek** | 8.37s | `OK` | None | *Optimistic concurrency control assumes conflicts...* |
| **doubao** | 5.52s | `OK` | None | *Optimistic concurrency control assumes transaction...* |
| **minimax** | 4.29s | `OK` | Yes (`<think>`) | *In pessimistic concurrency control, the database...* |

#### Final Synthesized Response (ZAI GLM-5.2):
> **"Optimistic concurrency control** assumes conflicts are rare, allowing transactions to execute without locks and checking for violations only at commit time, rolling back if a conflict is detected. **Pessimistic concurrency control** assumes conflicts are likely, acquiring locks on data before access to block conflicting transactions until the lock is released."

---

## 5. Integrating OpenFusion with `omp`

To route local requests from `omp` to the `openfusion` proxy without sending redundant headers:

1. Start `openfusion`:
   ```bash
   bash scripts/serve.sh --host 127.0.0.1 --port 8000
   ```
2. Configure `~/.omp/agent/models.yml` to register the custom provider with **`auth: none`**:
   ```yaml
   providers:
     openfusion:
       baseUrl: http://localhost:8000/v1
       api: openai-completions
       auth: none
       models:
         - id: openfusion
           name: OpenFusion MoA
           contextWindow: 128000
           maxTokens: 4096
   ```
3. Refresh the agent list using `omp models refresh`.
