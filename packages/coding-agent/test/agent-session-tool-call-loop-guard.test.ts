import { beforeAll, describe, expect, it } from "bun:test";
import { type } from "@oh-my-pi/omptype";
import type { AgentTool } from "@oh-my-pi/pi-agent-core";
import { createMockModel, type MockResponse } from "@oh-my-pi/pi-ai/providers/mock";
import { type CustomMessage, convertToLlm } from "@oh-my-pi/pi-coding-agent/session/messages";
import { toolCallResponse, useSessionHarness } from "./helpers/agent-session-8";

describe("AgentSession tool-call loop guard", () => {
	const harness = useSessionHarness();
	beforeAll(() => harness.authStorage.keys.setRuntime("openai", "openai-test-key"));

	function mockTool(name: string, output: string): AgentTool {
		return {
			name,
			label: name,
			description: `Mock ${name}`,
			parameters: type({ "command?": "string", "path?": "string", "sessions?": "string[]", "timeout?": "number" }),
			execute: async () => ({ content: [{ type: "text", text: output }] }),
		};
	}

	/** Runs one prompt whose model makes `calls` in turn, then answers; returns the mock and the loop redirects. */
	function run(tool: AgentTool, calls: [string, Record<string, unknown>][], exemptTools?: string[]) {
		return runResponses(
			tool,
			calls.map(([name, args], i) => toolCallResponse(name, args, `tc-${i}`)),
			exemptTools,
		);
	}

	async function runResponses(tool: AgentTool, responses: MockResponse[], exemptTools?: string[]) {
		const mock = createMockModel({
			provider: "openai",
			responses: [...responses, { content: ["Done."] }],
		});
		const { session, settings } = harness.create({
			mock,
			model: mock,
			tools: [tool],
			agent: { convertToLlm },
			settings: {
				"todo.enabled": false,
				"model.toolCallLoopGuard.enabled": true,
				"model.toolCallLoopGuard.threshold": 2,
				...(exemptTools && { "model.toolCallLoopGuard.exemptTools": exemptTools }),
			},
		});
		settings.setModelRole("default", `${mock.provider}/${mock.id}`);
		await session.prompt("go");
		await session.waitForIdle();
		const redirects = session.agent.state.messages.filter(
			(message): message is CustomMessage =>
				message.role === "custom" && message.customType === "tool-call-loop-redirect",
		);
		return { mock, session, redirects };
	}

	it("injects a hidden redirect before the next model call", async () => {
		const bash = mockTool("bash", "1263 passed, 4 skipped");
		const call: [string, Record<string, unknown>] = ["bash", { command: "pytest -q" }];
		const { mock, redirects } = await run(bash, [call, call], ["wait"]);

		expect(mock.calls).toHaveLength(3);
		const lastContext = JSON.stringify(mock.calls[2]!.context.messages);
		expect(lastContext).toContain("tool_call_loop_detected");
		expect(lastContext).toContain("1263 passed, 4 skipped");
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.display).toBe(false);
	});

	it.each([
		{
			scenario: "two alternating batches of Git checks",
			batches: [
				["git status", "ls .git/modules"],
				["git -C worktree status", "ls .git/worktrees"],
			],
			result: "Git metadata unavailable",
		},
		{
			scenario: "three alternating batches of source reads",
			batches: [
				["sed -n '1,40p' cache.cpp", "sed -n '50,80p' cache.h"],
				["sed -n '80,120p' cache.cpp", "sed -n '90,120p' cache.h"],
				["sed -n '150,190p' cache.cpp", "sed -n '140,170p' cache.h"],
			],
			result: "unchanged source",
		},
	])("sends a redirect when the model repeats $scenario", async ({ batches, result }) => {
		const responses: MockResponse[] = [...batches, ...batches].map(commands => ({
			content: commands.map(command => ({ type: "toolCall", name: "bash", arguments: { command } })),
		}));
		const { mock, redirects } = await runResponses(mockTool("bash", result), responses);

		expect(mock.calls).toHaveLength(responses.length + 1);
		expect(JSON.stringify(mock.calls[responses.length - 1]!.context.messages)).not.toContain(
			"tool_call_loop_detected",
		);
		expect(JSON.stringify(mock.calls[responses.length]!.context.messages)).toContain("tool_call_loop_detected");
		expect(redirects).toHaveLength(1);
	});

	it("lets alternating tool calls continue when their results change", async () => {
		let check = 0;
		const tool: AgentTool = {
			...mockTool("bash", ""),
			execute: async () => ({ content: [{ type: "text", text: `Completed work: ${++check}` }] }),
		};
		const status: [string, Record<string, unknown>] = ["bash", { command: "git status" }];
		const tests: [string, Record<string, unknown>] = ["bash", { command: "gh pr checks" }];
		const { mock, redirects } = await run(tool, [status, tests, status, tests]);

		expect(mock.calls).toHaveLength(5);
		expect(redirects).toHaveLength(0);
	});

	it("ends the request with an error when the model continues cycling after the redirect", async () => {
		const status: [string, Record<string, unknown>] = ["bash", { command: "git status" }];
		const worktrees: [string, Record<string, unknown>] = ["bash", { command: "git worktree list" }];
		const calls = [status, worktrees, status, worktrees, status, worktrees, status, worktrees];
		const { mock, session, redirects } = await run(mockTool("bash", "unchanged"), calls);

		expect(mock.calls).toHaveLength(calls.length);
		expect(JSON.stringify(mock.calls[4]!.context.messages)).toContain("tool_call_loop_detected");
		expect(redirects).toHaveLength(1);
		expect(session.agent.state.messages.at(-1)).toMatchObject({
			role: "assistant",
			stopReason: "error",
			errorFromAgentLoop: true,
			errorMessage: expect.stringContaining("continued after a loop redirect"),
		});

		await session.prompt("new request");
		await session.waitForIdle();
		expect(mock.calls).toHaveLength(calls.length + 1);
		expect(session.agent.state.messages.at(-1)).toMatchObject({ role: "assistant", stopReason: "stop" });
	});

	it.each([
		{
			scenario: "exempt tool command",
			command: "mcp__peers_wait --json {}",
			exempt: "mcp__peers_wait",
			redirects: 0,
		},
		{ scenario: "other tool command", command: "mcp__other_tool --json {}", exempt: "mcp__peers_wait", redirects: 1 },
		{ scenario: "reserved shell command", command: "grep -r toolCommands", exempt: "grep", redirects: 1 },
		{ scenario: "transport exemption", command: "git status", exempt: "bash", redirects: 0 },
	])("applies loop exemptions to $scenario", async ({ command, exempt, redirects }) => {
		const call: [string, Record<string, unknown>] = ["bash", { command }];
		const result = await run(mockTool("bash", "No new results"), [call, call], [exempt]);

		expect(result.mock.calls).toHaveLength(3);
		expect(result.session.agent.state.messages.filter(message => message.role === "toolResult")).toHaveLength(2);
		expect(result.redirects).toHaveLength(redirects);
	});

	it.each([
		{ scenario: "still-running poll", result: "Still running", noop: false, redirects: 0 },
		{
			scenario: "empty poll with no turn in flight",
			result: "No turns in flight to wait for.",
			noop: true,
			redirects: 2,
		},
	])(
		"exempts repeated vibe_wait calls by default unless the poll is noop (issue #15011): $scenario",
		async ({ result, noop, redirects }) => {
			const call: [string, Record<string, unknown>] = ["vibe_wait", { sessions: ["worker"], timeout: 600 }];
			const tool: AgentTool = {
				...mockTool("vibe_wait", result),
				execute: async () => ({ content: [{ type: "text", text: result }], useless: true, noop }),
			};
			const outcome = await run(tool, [call, call, call]);

			expect(outcome.mock.calls).toHaveLength(4);
			expect(outcome.redirects).toHaveLength(redirects);
		},
	);

	it("redirects a streak of varied calls to tools that do not exist (issue #10876)", async () => {
		const { mock, redirects } = await run(
			mockTool("write", "written"),
			[
				["wri", { path: "a.txt" }],
				["ed", { path: "b.txt" }],
			],
			[],
		);

		expect(mock.calls).toHaveLength(3);
		expect(redirects).toHaveLength(1);
		expect(redirects[0]!.details).toMatchObject({ kind: "unresolved_tool_call", toolName: "ed", count: 2 });
		expect(JSON.stringify(redirects[0]!.content)).toContain("tools that do not exist");
	});
});
