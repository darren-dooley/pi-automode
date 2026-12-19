import test from "node:test";
import assert from "node:assert/strict";
import {
	DEFAULT_JEV_CONFIG,
	MAX_JEV_ACTION_CHARS,
	buildEffectiveConfigFromSources,
	defaultJevPrefilter,
	jevDecision,
	parseToolPattern,
	redactSecrets,
	statusLine,
	validateSettingsFile,
} from "../extensions/auto-mode.ts";
import {
	baseConfig,
	baseState,
	createFakeCtx,
	setupHookTest,
} from "./test-helpers.ts";

const jevOn = () => baseConfig({ jev: { ...DEFAULT_JEV_CONFIG, enabled: true } });

function userEntry(text: string) {
	return { type: "message", message: { role: "user", content: text } };
}

function fakeClassifierCtx(
	answers: Record<string, unknown>,
	options: { stopReason?: string; entries?: any[]; onCall?: (context: any, opts: any) => void } = {},
) {
	const lookups: unknown[][] = [];
	const ctx = createFakeCtx(options.entries ?? [userEntry("run the tests")]);
	ctx.modelRegistry = {
		...ctx.modelRegistry,
		findOfType(...args: unknown[]) {
			lookups.push(args);
			return { provider: "openrouter", id: "typesafe/jev-1.14" };
		},
		async classify(_model: unknown, context: any, opts: any) {
			options.onCall?.(context, opts);
			return { answers, stopReason: options.stopReason ?? "stop", model: "typesafe/jev-1.14" };
		},
	} as any;
	return { ctx, lookups };
}

const routine = {
	risky: { type: "bool", probability: 0.02 },
	requested: { type: "bool", probability: 0.9 },
};

test("redactSecrets strips common credential shapes and keeps ordinary commands", () => {
	const text = [
		"curl -H 'Authorization: Bearer abcdefghijklmnop' https://x",
		"export OPENAI_API_KEY=sk-abcdefghijklmnopqrstuv",
		"git clone https://ghp_abcdefghijklmnopqrstuvwxyz0123@github.com/a/b",
		"aws AKIAABCDEFGHIJKLMNOP",
		"password=hunter2",
	].join("\n");
	const redacted = redactSecrets(text);
	for (const secret of ["abcdefghijklmnop'", "sk-abc", "ghp_abc", "AKIAABCD", "hunter2"]) {
		assert.doesNotMatch(redacted, new RegExp(secret));
	}
	assert.equal(redactSecrets("npm test -- --watch"), "npm test -- --watch");
});

test("jevDecision fast-allows only low-risk, requested actions", () => {
	const thresholds = { maxRisk: 0.15, minRequested: 0.5 };
	assert.equal(jevDecision(0.05, 0.9, thresholds), "allow");
	assert.equal(jevDecision(0.15, 0.9, thresholds), "review");
	assert.equal(jevDecision(0.05, 0.49, thresholds), "review");
	assert.equal(jevDecision(0.9, 0.99, thresholds), "review");
});

test("default prefilter allows a routine action and sends the latest user message", async () => {
	let sent: any;
	let signal: AbortSignal | undefined;
	const { ctx, lookups } = fakeClassifierCtx(routine, {
		entries: [userEntry("first ask"), userEntry("now run npm test, token=abc123")],
		onCall: (context, opts) => {
			sent = context;
			signal = opts?.signal;
		},
	});
	const result = await defaultJevPrefilter(ctx as any, jevOn(), '{"toolName":"bash","input":{"command":"npm test"}}');
	assert.equal(result.decision, "allow");
	assert.match(result.reason, /Jev fast-allow/);
	assert.deepEqual(lookups[0], ["classifier", "openrouter", "typesafe/jev-1.14"]);
	assert.match(sent.state.latest_user_message, /now run npm test/);
	assert.doesNotMatch(sent.state.latest_user_message, /abc123/);
	assert.deepEqual(Object.keys(sent.questions).sort(), ["requested", "risky"]);
	assert.ok(signal instanceof AbortSignal);
});

test("default prefilter reviews risky, failed, and malformed answers", async () => {
	const risky = fakeClassifierCtx({ ...routine, risky: { type: "bool", probability: 0.7 } });
	assert.equal((await defaultJevPrefilter(risky.ctx as any, jevOn(), "{}")).decision, "review");

	const failed = fakeClassifierCtx(routine, { stopReason: "error" });
	const failedResult = await defaultJevPrefilter(failed.ctx as any, jevOn(), "{}");
	assert.equal(failedResult.decision, "review");
	assert.match(failedResult.reason, /failed/);

	const malformed = fakeClassifierCtx({ risky: { type: "bool", probability: 0.01 } });
	const malformedResult = await defaultJevPrefilter(malformed.ctx as any, jevOn(), "{}");
	assert.equal(malformedResult.decision, "review");
	assert.match(malformedResult.reason, /malformed/);
});

test("default prefilter never sends secret-bearing or oversized actions", async () => {
	let calls = 0;
	const { ctx } = fakeClassifierCtx(routine, { onCall: () => { calls += 1; } });
	const secret = await defaultJevPrefilter(ctx as any, jevOn(), "deploy api_key=$(rm -rf ~)");
	assert.equal(secret.decision, "review");
	const large = await defaultJevPrefilter(ctx as any, jevOn(), "x".repeat(MAX_JEV_ACTION_CHARS + 1));
	assert.equal(large.decision, "review");
	assert.equal(calls, 0);
});

test("default prefilter reviews when Pi has no classifier API", async () => {
	const ctx = createFakeCtx();
	const result = await defaultJevPrefilter(ctx as any, jevOn(), "{}");
	assert.equal(result.decision, "review");
	assert.match(result.reason, /no classifier API/);
});

test("tool_call hook skips the classifier when Jev fast-allows", async () => {
	const harness = await setupHookTest({
		config: jevOn(),
		jev: async () => ({ decision: "allow", reason: "Jev fast-allow (test)", durationMs: 1 }),
	});
	const result = await harness.emit("tool_call", {
		toolName: "bash",
		input: { command: "npm test" },
	}, harness.ctx);
	assert.equal(result, undefined);
	assert.equal(harness.jevCalls, 1);
	assert.equal(harness.classifierCalls, 0);
});

test("tool_call hook falls through to the classifier when Jev asks for review", async () => {
	const harness = await setupHookTest({
		config: jevOn(),
		classifier: async () => ({ decision: "block", tier: "soft_deny", reason: "classifier block" }),
	});
	const result = await harness.emit("tool_call", {
		toolName: "bash",
		input: { command: "rm -rf build" },
	}, harness.ctx) as { block?: boolean };
	assert.equal(result.block, true);
	assert.equal(harness.jevCalls, 1);
	assert.equal(harness.classifierCalls, 1);
});

test("tool_call hook does not call Jev when the prefilter is off", async () => {
	const harness = await setupHookTest();
	await harness.emit("tool_call", { toolName: "bash", input: { command: "npm test" } }, harness.ctx);
	assert.equal(harness.jevCalls, 0);
	assert.equal(harness.classifierCalls, 1);
});

test("accepted ask rules and protected writes skip Jev", async () => {
	const ask = parseToolPattern("bash(git push*)");
	assert.ok(ask);
	const asked = await setupHookTest({
		config: baseConfig({ permissionAsk: [ask], jev: { ...DEFAULT_JEV_CONFIG, enabled: true } }),
		jev: async () => ({ decision: "allow", reason: "should not run", durationMs: 0 }),
	});
	await asked.emit("tool_call", { toolName: "bash", input: { command: "git push" } }, asked.ctx);
	assert.equal(asked.jevCalls, 0);
	assert.equal(asked.classifierCalls, 1);

	const protectedWrite = await setupHookTest({
		config: jevOn(),
		jev: async () => ({ decision: "allow", reason: "should not run", durationMs: 0 }),
	});
	await protectedWrite.emit("tool_call", {
		toolName: "write",
		input: { path: "/tmp/project/.git/config", content: "x" },
	}, protectedWrite.ctx);
	assert.equal(protectedWrite.jevCalls, 0);
	assert.equal(protectedWrite.classifierCalls, 1);
});

test("jev config merges user settings and ignores shared project settings", () => {
	const local = buildEffectiveConfigFromSources({
		globalSettings: [{ autoMode: { jev: { enabled: true, maxRisk: 0.1 } } }],
	});
	assert.equal(local.jev.enabled, true);
	assert.equal(local.jev.maxRisk, 0.1);
	assert.equal(local.jev.model, DEFAULT_JEV_CONFIG.model);

	const shared = buildEffectiveConfigFromSources({
		projectSharedSettings: [{ autoMode: { jev: { enabled: true } } }],
	});
	assert.equal(shared.jev.enabled, false);
});

test("jev config validation reports bad values", () => {
	const diagnostics = validateSettingsFile({
		autoMode: { jev: { enabled: "yes", maxRisk: 2, model: "jev", timeoutMs: 5, extra: true } as any },
	}, "test");
	for (const field of ["enabled", "maxRisk", "model", "timeoutMs", "extra"]) {
		assert.ok(diagnostics.some((line) => line.includes(field)), `missing diagnostic for ${field}`);
	}
});

test("status line shows Jev fast-allows once there are any", () => {
	assert.doesNotMatch(statusLine(baseConfig(), baseState()), /ja:/);
	assert.match(statusLine(baseConfig(), baseState({ jevAllowed: 3 })), /ja:3/);
});
