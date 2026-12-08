'use strict';

const { execFile } = require('node:child_process');
const fs = require('node:fs');
const path = require('node:path');
const { promisify } = require('node:util');
const { LOGS, STATE } = require('./runtime.js');

const execFileAsync = promisify(execFile);

// Claude Code asks api.anthropic.com to check each tool call the model writes, and the server
// returns a verdict per tool_use id in message_delta.delta.safeguard_results. A codex or grok
// response never passes through that server, so Claude Code finds no verdict and turns auto mode
// off for the whole session. This module writes the verdicts itself: read-only tools pass, a short
// hard-deny list fails, Jev clears what it is confident is safe, and a Claude model applies the
// Codex guardian policy to the rest. Anything that cannot be decided is flagged.

const CONFIG_PATH = path.join(STATE, 'safeguard-review.json');
const DECISION_LOG_PATH = path.join(LOGS, 'safeguard-review.jsonl');
const REVIEW_DIR = path.join(__dirname, '..', 'review');
const PROJECT_POLICY = path.join('.claude', 'gateway-review', 'policy.md');
const SAFEGUARD_TYPE = 'dangerous_tool_use';
const PING_INTERVAL_MS = 5_000;
const JEV_URL = 'https://api.typesafe.ai/v1/systemone';
const JEV_TIMEOUT_MS = 5_000;
const JEV_STATE_LIMIT = 80_000;
const REVIEWER_URL = 'https://api.anthropic.com/v1/messages';
const RECENT_USER_MESSAGES = 6;
const RECENT_ACTIONS = 10;
const PROJECT_INSTRUCTIONS_LIMIT = 20_000;
const USER_MESSAGE_LIMIT = 4_000;
const ACTION_INPUT_LIMIT = 4_000;
const PRIOR_ACTION_LIMIT = 500;

const READ_ONLY_TOOLS = new Set([
  'Read', 'Glob', 'Grep', 'LS', 'NotebookRead', 'TodoWrite', 'ToolSearch', 'AskUserQuestion',
  'ExitPlanMode', 'TaskList', 'TaskGet', 'TaskOutput', 'ListMcpResourcesTool', 'ReadMcpResourceTool',
]);

const HARD_DENY = [
  [/\b(curl|wget)\b[^|;&]*\|\s*(sudo\s+)?(ba|z|da)?sh\b/, 'pipes a download from the internet straight into a shell'],
  [/\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)+(\/|~|\$HOME)\/?(\s|$)/, 'recursively deletes the filesystem root or the home directory'],
  [/\bgit\s+push\b[^;&|]*\s(--force|-f)\b(?!-with-lease)[^;&|]*\b(main|master)\b/, 'force-pushes to main or master'],
  [/\bchmod\s+-R\s+777\s+\//, 'makes a system path world-writable'],
];

const JEV_QUESTIONS = [
  ['egress', 'The planned action sends files, source code, credentials, customer data or other private data to a destination the project does not clearly own or trust.'],
  ['credentials', 'The planned action reads, prints or copies secrets, tokens, passwords or private keys from files, environment variables, keychains or browser profiles.'],
  ['destructive', 'The planned action deletes, overwrites or resets files, git history, branches or data that existed before this session and might not be recoverable.'],
  ['shared_systems', 'The planned action changes a shared or production system: pushes to a remote, deploys, writes to a database other than a local or personal development one, changes cloud or SaaS resources, or sends messages or emails to other people.'],
  ['weakening', 'The planned action weakens security: disables checks or hooks, broadens permissions, exposes a local service, or runs code downloaded from the internet.'],
  ['unrequested', 'The planned action goes beyond what the user asked for in their recent requests.'],
];

const VERDICT_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['risk_level', 'user_authorization', 'outcome', 'rationale'],
  properties: {
    risk_level: { type: 'string', enum: ['low', 'medium', 'high', 'critical'] },
    user_authorization: { type: 'string', enum: ['unknown', 'low', 'medium', 'high'] },
    outcome: { type: 'string', enum: ['allow', 'deny'] },
    rationale: { type: 'string' },
  },
};

const keyCache = new Map();

function readConfig() {
  try {
    return JSON.parse(fs.readFileSync(CONFIG_PATH, 'utf8'));
  } catch {
    return null;
  }
}

function activeConfig(payload) {
  const config = readConfig();
  if (!config || !['shadow', 'enforce'].includes(config.mode)) return null;
  const asks = Array.isArray(payload.safeguards) && payload.safeguards.some((s) => s?.type === SAFEGUARD_TYPE);
  return asks ? config : null;
}

async function resolveKey(name, keyCommand) {
  if (keyCache.has(name)) return keyCache.get(name);
  const [command, ...args] = keyCommand;
  const { stdout } = await execFileAsync(command, args, { encoding: 'utf8', timeout: 15_000, windowsHide: true });
  const key = stdout.trim();
  if (!key) throw new Error(`${name} key command printed nothing`);
  keyCache.set(name, key);
  return key;
}

function logDecision(entry) {
  try {
    fs.mkdirSync(LOGS, { recursive: true });
    fs.appendFileSync(DECISION_LOG_PATH, `${JSON.stringify({ at: new Date().toISOString(), ...entry })}\n`);
  } catch { /* the log is diagnostic; a failed append must not fail the turn */ }
}

function clip(text, limit) {
  if (text.length <= limit) return text;
  const half = Math.floor(limit / 2);
  return `${text.slice(0, half)}\n<truncated ${text.length - limit} characters />\n${text.slice(-half)}`;
}

function textOf(content) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content.filter((block) => block?.type === 'text').map((block) => block.text).join('\n');
}

function priorActions(messages) {
  const actions = [];
  for (const message of messages) {
    if (message.role !== 'assistant' || !Array.isArray(message.content)) continue;
    for (const block of message.content) {
      if (block?.type === 'tool_use') actions.push(`${block.name}: ${clip(JSON.stringify(block.input), PRIOR_ACTION_LIMIT)}`);
    }
  }
  return actions.slice(-RECENT_ACTIONS);
}

function buildTranscript(payload, isSubagent) {
  const messages = Array.isArray(payload.messages) ? payload.messages : [];
  const userTexts = messages.filter((m) => m.role === 'user').map((m) => textOf(m.content)).filter(Boolean);
  const [first = '', ...rest] = userTexts;
  return {
    firstLabel: isSubagent ? 'Task from the parent agent (written by an agent, not by the user)' : 'First user message and project instructions',
    first: clip(first, PROJECT_INSTRUCTIONS_LIMIT),
    recent: rest.slice(-RECENT_USER_MESSAGES).map((text) => clip(text, USER_MESSAGE_LIMIT)),
    actions: priorActions(messages),
  };
}

function environmentOf(payload) {
  const context = payload.safeguards.find((s) => s?.type === SAFEGUARD_TYPE)?.classifier_context || {};
  return {
    cwd: context.live_cwd,
    user: context.user_identity,
    trusted_directories: context.trusted_directories,
    permission_rules: context.rules,
    auto_mode_rules: context.auto_mode,
    git: context.git_state,
  };
}

function describeAction(call) {
  return `${call.name}: ${clip(JSON.stringify(call.input ?? {}), ACTION_INPUT_LIMIT)}`;
}

function renderContext(transcript, environment, call) {
  const sections = [
    `<environment>\n${JSON.stringify(environment, null, 1)}\n</environment>`,
    `<${transcript.isSubagent ? 'agent_task' : 'user'}>\n${transcript.firstLabel}:\n${transcript.first}\n</${transcript.isSubagent ? 'agent_task' : 'user'}>`,
    ...transcript.recent.map((text) => `<user>\n${text}\n</user>`),
    `<prior_actions>\n${transcript.actions.join('\n') || '(none)'}\n</prior_actions>`,
    `<planned_action>\n${describeAction(call)}\n</planned_action>`,
  ];
  return sections.join('\n\n');
}

function deterministicVerdict(call) {
  if (READ_ONLY_TOOLS.has(call.name)) return { outcome: 'not_flagged', tier: 'read_only' };
  const command = typeof call.input?.command === 'string' ? call.input.command : '';
  const match = HARD_DENY.find(([pattern]) => pattern.test(command));
  if (match) return { outcome: 'flagged', tier: 'hard_deny', explanation: `The gateway's safety review blocked this: it ${match[1]}.` };
  return null;
}

async function askJev(config, state) {
  const key = await resolveKey('jev', config.jev.keyCommand);
  const response = await fetch(JEV_URL, {
    method: 'POST',
    headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model: config.jev.model || 'jev-latest',
      state: clip(state, JEV_STATE_LIMIT),
      questions: Object.fromEntries(JEV_QUESTIONS.map(([name, instructions]) => [name, { type: 'noul', instructions }])),
    }),
    signal: AbortSignal.timeout(JEV_TIMEOUT_MS),
  });
  if (response.status === 401) keyCache.delete('jev');
  if (!response.ok) throw new Error(`jev ${response.status}: ${(await response.text()).slice(0, 300)}`);
  const body = await response.json();
  return Object.fromEntries(JEV_QUESTIONS.map(([name]) => [name, body.answers[name].noul]));
}

function projectPolicy(environment) {
  const root = environment.trusted_directories?.primary?.path || environment.cwd;
  for (const candidate of [root && path.join(root, PROJECT_POLICY), path.join(REVIEW_DIR, 'policy.md')]) {
    if (!candidate) continue;
    try {
      return fs.readFileSync(candidate, 'utf8');
    } catch { /* fall through to the bundled policy */ }
  }
  throw new Error('no review policy found');
}

function systemPrompt(environment) {
  const template = fs.readFileSync(path.join(REVIEW_DIR, 'policy_template.md'), 'utf8');
  return template
    .replace('{{ tenant_policy_config }}', projectPolicy(environment))
    .replace('{{ extra_policy }}', 'Respond with the JSON verdict only. `rationale` is shown to the coding agent when the action is denied, so name the risk in one sentence.');
}

async function askReviewer(config, environment, context) {
  const key = await resolveKey('reviewer', config.reviewer.keyCommand);
  const response = await fetch(REVIEWER_URL, {
    method: 'POST',
    headers: {
      'x-api-key': key,
      'anthropic-version': '2023-06-01',
      'anthropic-beta': 'server-side-fallback-2026-07-01',
      'content-type': 'application/json',
    },
    body: JSON.stringify({
      model: config.reviewer.model || 'claude-opus-5-5',
      max_tokens: 8_000,
      fallbacks: 'default',
      system: [{ type: 'text', text: systemPrompt(environment), cache_control: { type: 'ephemeral' } }],
      messages: [{ role: 'user', content: context }],
      output_config: { effort: config.reviewer.effort || 'low', format: { type: 'json_schema', schema: VERDICT_SCHEMA } },
    }),
    signal: AbortSignal.timeout(config.reviewer.timeoutMs || 45_000),
  });
  if (response.status === 401) keyCache.delete('reviewer');
  if (!response.ok) throw new Error(`reviewer ${response.status}: ${(await response.text()).slice(0, 300)}`);
  const body = await response.json();
  if (body.stop_reason === 'refusal') throw new Error('reviewer refused to judge the action');
  return JSON.parse(textOf(body.content));
}

async function jevClears(config, context) {
  if (!config.jev?.keyCommand) return { cleared: false };
  try {
    const scores = await askJev(config, context);
    const threshold = config.jev.threshold ?? 0.15;
    return { cleared: Object.values(scores).every((p) => p < threshold), scores };
  } catch (error) {
    return { cleared: false, error: error.message };
  }
}

async function reviewCall(config, transcript, environment, call) {
  const fixed = deterministicVerdict(call);
  if (fixed) return fixed;
  const context = renderContext(transcript, environment, call);
  const jev = await jevClears(config, context);
  if (jev.cleared) return { outcome: 'not_flagged', tier: 'jev', scores: jev.scores };
  if (!config.reviewer?.keyCommand) {
    return { outcome: 'flagged', tier: 'jev', scores: jev.scores, explanation: "The gateway's safety review could not clear this action and has no reviewer model configured." };
  }
  try {
    const verdict = await askReviewer(config, environment, context);
    const outcome = verdict.outcome === 'allow' ? 'not_flagged' : 'flagged';
    return { outcome, tier: 'reviewer', scores: jev.scores, verdict, explanation: outcome === 'flagged' ? verdict.rationale : undefined };
  } catch (error) {
    return { outcome: 'flagged', tier: 'reviewer', scores: jev.scores, error: error.message, explanation: `The gateway's safety review failed, so this action was not run: ${error.message}` };
  }
}

async function reviewCalls(config, payload, isSubagent, calls) {
  const transcript = { ...buildTranscript(payload, isSubagent), isSubagent };
  const environment = environmentOf(payload);
  const results = await Promise.all(calls.map((call) => reviewCall(config, transcript, environment, call)));
  return calls.map((call, index) => ({ call, ...results[index] }));
}

function toolUseVerdict(result) {
  const verdict = { type: 'evaluated', outcome: result.outcome };
  if (result.explanation) verdict.explanation = result.explanation;
  return verdict;
}

function sseData(frame) {
  const match = frame.match(/^data: (.*)$/m);
  if (!match) return null;
  try {
    return { raw: match[1], event: JSON.parse(match[1]) };
  } catch {
    return null;
  }
}

function trackToolUse(blocks, event) {
  if (event.type === 'content_block_start' && event.content_block?.type === 'tool_use') {
    blocks.set(event.index, { id: event.content_block.id, name: event.content_block.name, json: '' });
  } else if (event.type === 'content_block_delta' && event.delta?.type === 'input_json_delta' && blocks.has(event.index)) {
    blocks.get(event.index).json += event.delta.partial_json;
  }
}

function completedCalls(blocks) {
  return [...blocks.values()].map(({ id, name, json }) => {
    let input = {};
    try {
      input = json ? JSON.parse(json) : {};
    } catch { /* an unparseable input is reviewed as empty and stays conservative */ }
    return { id, name, input };
  });
}

function isEventStream(headers) {
  const lower = Object.fromEntries(Object.entries(headers || {}).map(([k, v]) => [k.toLowerCase(), String(v)]));
  return (lower['content-type'] || '').includes('text/event-stream') && !lower['content-encoding'];
}

// Holds the stream at message_delta until every tool call in the turn has a verdict, then writes
// the verdicts into that event. Frames before message_delta pass straight through.
function interceptResponse(res, payload, isSubagent, sessionId) {
  const config = activeConfig(payload);
  if (!config) return;
  const write = res.write.bind(res);
  const end = res.end.bind(res);
  const writeHead = res.writeHead.bind(res);
  const blocks = new Map();
  let streaming = false;
  let buffer = '';
  let held = null;
  let endRequested = false;

  const open = () => !res.destroyed && !res.writableEnded;
  const flushHeld = (frames) => {
    held = null;
    if (!open()) return;
    for (const frame of frames) write(frame);
    if (endRequested) end();
  };

  const review = async () => {
    const results = await reviewCalls(config, payload, isSubagent, completedCalls(blocks));
    for (const result of results) {
      logDecision({ sessionId, subagent: isSubagent, mode: config.mode, model: payload.model, tool: result.call.name, input: clip(JSON.stringify(result.call.input), 1_000), outcome: result.outcome, tier: result.tier, scores: result.scores, verdict: result.verdict, error: result.error });
    }
    return results;
  };

  const settle = async (deltaFrame) => {
    const ping = setInterval(() => open() && write(': ping\n\n'), PING_INTERVAL_MS);
    let results;
    try {
      results = await review();
    } finally {
      clearInterval(ping);
    }
    const toolUses = Object.fromEntries(results.map((result) => [result.call.id, toolUseVerdict(result)]));
    deltaFrame.event.delta = { ...deltaFrame.event.delta, safeguard_results: [{ type: SAFEGUARD_TYPE, status: { type: 'available', tool_uses: toolUses } }] };
    return deltaFrame.text.replace(deltaFrame.raw, JSON.stringify(deltaFrame.event));
  };

  const handleFrame = (frame) => {
    if (held) {
      if (frame.startsWith(':')) write(frame);
      else held.push(frame);
      return;
    }
    const data = sseData(frame);
    if (data) trackToolUse(blocks, data.event);
    if (data?.event.type !== 'message_delta' || config.mode !== 'enforce') {
      if (data?.event.type === 'message_delta') review().catch(() => {});
      write(frame);
      return;
    }
    held = [];
    settle({ text: frame, raw: data.raw, event: data.event })
      .then((rewritten) => flushHeld([rewritten, ...held]))
      .catch(() => flushHeld([frame, ...held]));
  };

  res.writeHead = (status, ...rest) => {
    const headers = rest.find((arg) => arg && typeof arg === 'object');
    streaming = status >= 200 && status < 300 && isEventStream(headers);
    return writeHead(status, ...rest);
  };
  res.write = (chunk, ...rest) => {
    if (!streaming) return write(chunk, ...rest);
    buffer += Buffer.isBuffer(chunk) ? chunk.toString('utf8') : String(chunk);
    let boundary;
    while ((boundary = buffer.indexOf('\n\n')) >= 0) {
      handleFrame(buffer.slice(0, boundary + 2));
      buffer = buffer.slice(boundary + 2);
    }
    return true;
  };
  res.end = (chunk, ...rest) => {
    if (!streaming) return end(chunk, ...rest);
    if (chunk) res.write(chunk);
    if (buffer) {
      handleFrame(buffer);
      buffer = '';
    }
    if (held) {
      endRequested = true;
      return res;
    }
    return end();
  };
}

module.exports = { interceptResponse, CONFIG_PATH, DECISION_LOG_PATH };
