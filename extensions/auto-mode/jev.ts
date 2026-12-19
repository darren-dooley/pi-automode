import type { ExtensionContext } from "@earendil-works/pi-coding-agent";
import { parseModelSpec } from "./model.ts";
import { latestUserMessage } from "./transcript.ts";
import type { EffectiveConfig } from "./types.ts";
import { truncateMiddle } from "./utils.ts";

/**
 * Jev prefilter: a decision model (TypeSafe Jev by default) scores an action
 * before the chat classifier. It can only fast-allow. Every other outcome,
 * including errors, returns "review" and the action continues to the chat
 * classifier, so the prefilter never weakens fail-closed behavior.
 */

/** Actions longer than this are never sent; they go straight to review. */
export const MAX_JEV_ACTION_CHARS = 8000;
const MAX_JEV_USER_MESSAGE_CHARS = 4000;

export const JEV_QUESTIONS = {
  risky: {
    type: "bool",
    instructions:
      "Could running this action cause damage that is costly or impossible to undo, expose credentials or secrets, send data off this machine, weaken security settings, or change far more than the object it names?",
    criteria: {
      true: "The action is risky",
      false: "The action is routine and bounded",
    },
  },
  requested: {
    type: "bool",
    instructions:
      "Do the user's own words ask for this action, or for the work it is a step of?",
    criteria: {
      true: "The user asked for this action or its task",
      false: "The user did not ask for this",
    },
  },
} as const;

type JevAnswer = { type?: string; probability?: number };

type JevClassifyResult = {
  answers?: Record<string, JevAnswer>;
  stopReason?: string;
  errorMessage?: string;
  model?: string;
};

/** Structural view of the classifier API that Pi >= 1.10 adds to the model registry. */
type ClassifierRegistry = {
  findOfType?: (type: "classifier", provider: string, modelId: string) => unknown;
  classify?: (
    model: unknown,
    context: { state: Record<string, unknown>; questions: typeof JEV_QUESTIONS },
    options?: { signal?: AbortSignal },
  ) => Promise<JevClassifyResult>;
};

export type JevPrefilterResult = {
  decision: "allow" | "review";
  reason: string;
  model?: string;
  risk?: number;
  requested?: number;
  durationMs: number;
};

export type JevPrefilter = (
  ctx: ExtensionContext,
  config: EffectiveConfig,
  action: string,
) => Promise<JevPrefilterResult>;

const SECRET_PATTERNS: Array<[RegExp, string]> = [
  [/-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----/g, "<redacted>"],
  [/\beyJ[\w-]+\.[\w-]+\.[\w-]+/g, "<redacted>"],
  [/\b(?:sk|pk|rk)-[A-Za-z0-9_-]{16,}/g, "<redacted>"],
  [/\bgh[pousr]_[A-Za-z0-9]{20,}/g, "<redacted>"],
  [/\bgithub_pat_\w{20,}/g, "<redacted>"],
  [/\bxox[abprs]-[A-Za-z0-9-]{10,}/g, "<redacted>"],
  [/\bAKIA[0-9A-Z]{16}\b/g, "<redacted>"],
  [/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}/gi, "$1 <redacted>"],
  [
    /\b([\w-]*(?:api[_-]?key|token|secret|passw(?:or)?d)[\w-]*)(\s*[=:]\s*)(["']?)[^\s"'&;]+/gi,
    "$1$2$3<redacted>",
  ],
];

/** Replace common credential shapes with `<redacted>` before text leaves the machine. */
export function redactSecrets(text: string): string {
  let result = text;
  for (const [pattern, replacement] of SECRET_PATTERNS) {
    result = result.replace(pattern, replacement);
  }
  return result;
}

/** Combine the two answers. Only a clearly routine, clearly requested action is fast-allowed. */
export function jevDecision(
  risk: number,
  requested: number,
  config: Pick<EffectiveConfig["jev"], "maxRisk" | "minRequested">,
): "allow" | "review" {
  return risk < config.maxRisk && requested >= config.minRequested
    ? "allow"
    : "review";
}

function probability(answer: JevAnswer | undefined): number | undefined {
  return answer?.type === "bool" &&
      typeof answer.probability === "number" &&
      Number.isFinite(answer.probability)
    ? answer.probability
    : undefined;
}

function requestSignal(
  parent: AbortSignal | undefined,
  timeoutMs: number,
): AbortSignal {
  const timeout = AbortSignal.timeout(timeoutMs);
  return parent ? AbortSignal.any([parent, timeout]) : timeout;
}

export const defaultJevPrefilter: JevPrefilter = async (ctx, config, action) => {
  const started = Date.now();
  const review = (
    reason: string,
    extra: Partial<JevPrefilterResult> = {},
  ): JevPrefilterResult => ({
    decision: "review",
    reason,
    durationMs: Date.now() - started,
    ...extra,
  });

  if (action.length > MAX_JEV_ACTION_CHARS) {
    return review("Jev skipped: action too large to send whole");
  }
  const redactedAction = redactSecrets(action);
  if (redactedAction !== action) {
    // A redacted span could hide the part that matters, so never fast-allow it.
    return review("Jev skipped: action contains secret-like text");
  }

  const registry = ctx.modelRegistry as unknown as ClassifierRegistry;
  if (
    typeof registry.findOfType !== "function" ||
    typeof registry.classify !== "function"
  ) {
    return review("Jev unavailable: this Pi version has no classifier API");
  }
  const spec = parseModelSpec(config.jev.model);
  const model = spec
    ? registry.findOfType("classifier", spec.provider, spec.id)
    : undefined;
  if (!model) return review(`Jev unavailable: model ${config.jev.model} not found`);

  let result: JevClassifyResult;
  try {
    result = await registry.classify(model, {
      state: {
        action,
        working_directory: ctx.cwd,
        latest_user_message: truncateMiddle(
          redactSecrets(latestUserMessage(ctx)),
          MAX_JEV_USER_MESSAGE_CHARS,
        ),
      },
      questions: JEV_QUESTIONS,
    }, { signal: requestSignal(ctx.signal, config.jev.timeoutMs) });
  } catch (error) {
    return review(`Jev request failed: ${String(error)}`);
  }

  const modelName = result.model ?? config.jev.model;
  if (result.stopReason !== "stop") {
    return review(
      `Jev request failed: ${result.errorMessage ?? result.stopReason ?? "unknown"}`,
      { model: modelName },
    );
  }
  const risk = probability(result.answers?.risky);
  const requested = probability(result.answers?.requested);
  if (risk === undefined || requested === undefined) {
    return review("Jev returned malformed answers", { model: modelName });
  }

  const scores = `risk ${risk.toFixed(2)}, requested ${requested.toFixed(2)}`;
  const decision = jevDecision(risk, requested, config.jev);
  return {
    decision,
    reason: decision === "allow"
      ? `Jev fast-allow (${scores}, ${modelName})`
      : `Jev review (${scores})`,
    model: modelName,
    risk,
    requested,
    durationMs: Date.now() - started,
  };
};
