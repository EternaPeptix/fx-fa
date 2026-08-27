```
 ⠀⠀⠀⠀⠀⠀⣠⣾⣿⣿⣿⠀⠀⠀⠀⠀⠀⠀⠀
 ⠀⠀⠀⠀⠀⢰⣿⡿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
 ⠀⠀⠀⣠⣶⣿⣿⣷⣶⡶⣶⣶⣆⠀⠀⠀⣴⣶⣶⠆
 ⠀⠀⠀⠉⢹⣿⣿⠉⠉⠀⠘⢿⣿⣧⣀⣾⣿⡿⠃⠀             Tiny, open, embeddable, native coding agent.
 ⠀⠀⠀⠀⣼⣿⡏⠀⠀⠀⠀⠀⠻⣿⣿⣿⠟⠀⠀⠀
 ⠀⠀⠀⢀⣿⣿⠃⠀⠀⠀⠀⢠⣦⠘⢿⣿⣷⡀⠀⠀             github.com/EternaPeptix/fx-fa
 ⠀⠀⠀⣸⣿⡟⠀⠀⠀⠀⣰⣿⣿⠗⠀⠻⣿⣿⣄⠀
 ⠀⠀⠀⣿⣿⠇⠀⠀⠀⠾⠿⠿⠋⠀⠀⠀⠘⠿⠿⠦             Status: Experimental. Use at your own risk.
  ⠀⣸⣿⡿⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
 ⣿⣿⣿⠟⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀
```

fx-fa is EternaPeptix's performance-preserving fork of fx: a coding-agent
harness and CLI written in Zig, optimized for research and embeddability as
part of larger systems. The executable remains named `fx` for compatibility.

It keeps fx's small native control plane while adding bounded agent-team
coordination and the Apodex local-cluster research surfaces. It does not embed
Python, a database, or model execution into the interactive binary.

For end users, its CLI output style and form factor aim to be closer to a Unix shell than a heavy "IDE in the terminal" TUI.

It's open source (Apache-2.0), model-agnostic, and suitable for both local and cloud inference.

## What fx-fa adds

| Area | Added capability |
| --- | --- |
| FrontierAgent-style teams | Atomic team-wide depth, parallel-work, and retained-task bounds on native fx subagents. |
| Task board and evaluation | A read-only board over the durable child tree with open, in-progress, blocked, resolved, failed, paused, and cancelled states; cancelled work leaves the active denominator. |
| Checkpoint and recovery evidence | Stable tree revisions, deterministic page SHA-256 digests, explicit incomplete-page diagnostics, idempotent create replay, and existing fx session recovery. |
| Intervention and fan-in | FIFO safe-turn steering through `subagent.message.send`, bounded `subagent.inspect.wait`, and team-level completion summaries without polling loops. |
| Cluster control plane | Capability manifests, immutable session pins, profile-aware routing, and a separate `apodex-harness` inspection CLI for five DGX Sparks and two Mac Studios. |
| Long-context and state transfer | Static YaRN profiles, conservative context admission, prefill/decode routing contracts, and integrity-checked transactional `PrefillCapsule v1` staging. |
| Drafting and training lanes | One verifier-owned ABI for serial, native or fine-tuned MTP, DFlash2, EAGLE, n-gram, and a fail-closed DSpark 2 slot pending primary artifacts. |
| Speculative tools | Claim-once execution for explicitly pure, deterministic, bounded, cancelable tools; mutation and secret-bearing calls remain ineligible. |

The FrontierAgent port reuses fx's canonical sessions, permissions, sandbox,
logs, and terminal runtime. It intentionally does not copy FrontierAgent's
Python observer stack, separate task database, reporter process, or provider
stack. See [the exact feature map](docs/apodex/FRONTIER_AGENT_PORT.md) and
[Apodex architecture](docs/apodex/ARCHITECTURE.md).

## Performance versus upstream fx

No material startup degradation was observed. The comparison used the same Zig
0.16.0 ReleaseSafe toolchain on Apple Silicon macOS, pinned upstream fx commit
`cca8be575bf1f860ed138cfabbd85f5363b24d42`, identical fixtures, disabled
Keychain lookup, 20 warmups, and 1,000 alternating measured launches per binary
for each command.

| Command | Upstream median | fx-fa median | Median change | p95 change |
| --- | ---: | ---: | ---: | ---: |
| `help` | 2.013 ms | 2.030 ms | +0.81% | -0.22% |
| `--version` | 2.122 ms | 2.150 ms | +1.32% | +1.12% |
| `status --json` | 2.164 ms | 2.203 ms | +1.77% | +2.94% |
| `doctor --json` | 2.186 ms | 2.206 ms | +0.95% | +1.29% |
| `sessions --json` | 3.027 ms | 3.060 ms | +1.09% | -0.43% |
| `background --json` | 3.252 ms | 3.271 ms | +0.58% | +1.46% |

Every median and p95 comparison remains well inside fx's 10% candidate gate.
The ReleaseSafe Mach-O executable grew from 10,424,544 to 10,441,024 bytes:
16,480 bytes, or 0.158%. A separate worst-case 100-task coordination benchmark
runs admission in at most 100 ns and full board hashing plus JSON rendering in
at most 39 microseconds across three consecutive runs. Benchmark code is not
linked into the normal `fx` executable.

## Install

```bash
git clone https://github.com/EternaPeptix/fx-fa.git
cd fx-fa
zig build -Doptimize=ReleaseSafe
./zig-out/bin/fx
```

## Run fx-fa

Sign in with Vercel AI Gateway:

```bash
fx login
```

Or use an eligible ChatGPT subscription through OpenAI Codex OAuth:

```bash
fx login codex
fx
```

Or use an eligible Grok subscription through xAI OAuth:

```bash
fx login grok
fx
```

`fx login codex` and `fx login grok` select that provider and a model from its authenticated catalog. Inside fx, open `/setup` and choose **Model provider** to move between Gateway, Codex, and Grok. `/model` lists the active provider's fetched models. Subscription model IDs are the raw IDs returned by each authenticated catalog. Use `/logout codex` or `/logout grok` to remove that subscription session without affecting other providers; choosing it again from **Model provider** starts sign-in.

The OpenAI Codex route uses ChatGPT subscription access directly and never sends its OAuth token to Vercel AI Gateway. The session is stored privately at `~/.fx/chatgpt-auth.json` and refreshed when needed. On supported Codex models, `/fast` requests OpenAI's priority service tier and consumes ChatGPT credits at the higher Fast mode rate.

The Grok route uses subscription access directly at xAI and never sends its OAuth token to Vercel AI Gateway or OpenAI. Its session is stored privately at `~/.fx/grok-auth.json`, refreshed when needed, and used only with the authenticated xAI catalog and Responses API.

To use an AI Gateway API key instead:

```bash
fx setup
```

Run fx from a project:

```bash
cd your_project
fx
```

The current directory becomes the primary workspace. Enter a prompt, or run `/help` to browse interactive commands.

The status line hides the workspace path and Git branch by default. Enable the `Status line workspace` option in `/settings`, run `/statusline workspace`, or set it in `~/.fx/settings.json`:

```json
{
  "statusLine": {
    "workspace": true
  }
}
```

List saved sessions with `fx sessions`. Resume the latest session for the current workspace, or select an exact session ID, through the same command group:

```bash
fx session resume last
fx session resume --id <id>
```

Each interactive session names its terminal tab. The title prefers the session name, falls back to the workspace name, and keeps the active model as secondary context. Renaming or resuming a session updates the tab, and exiting clears the fx-owned title. Noninteractive commands do not emit terminal-title controls.

Run `/feedback` to open the feedback form at `fx.sh/feedback`. It does not create a diagnostic or change the clipboard.

Run `/trace` to create a private Markdown diagnostic with logs, session context, runtime state, permissions, and recent activity. On macOS, fx copies the `.md` file to the clipboard; on other platforms, it saves the file and prints its path. Review and redact the trace before sharing it.

Use `fx ask` for a single request:

```bash
fx ask "explain the changes in this repository"
```

Foreground terminal commands run with an explicit finite deadline. fx uses durable terminal sessions for services, watchers, GUI applications, and other long-lived work, and keeps captured foreground output available through an opaque bounded-read handle for the active session or `--no-save` process.

fx starts in `auto` permission mode. Routine understood development actions run directly. Each unresolved action receives one narrow safety review based on the current user request and the exact pending action. A clear result authorizes only that action. A caution or unavailable review holds the action and returns advice to the agent without opening a permission prompt or ending the turn. See [Permissions](https://fx.sh/docs/configure-fx/permissions) for other modes and persistent rules.

JSON and quiet requests stay noninteractive by default. Add `--prompt-permissions` to allow configured approval prompts when stdin is a TTY. Automatic safety review never opens that prompt. Prompt text is written to stderr, so JSON stdout stays parseable and quiet stdout stays empty. Piped or redirected stdin remains noninteractive and fails instead of waiting for approval.

Inside a saved session, `/permissions remember <allow|deny> <tool-name> <arguments-json>` stores an exact confirmed rule without running the action. `/permissions` lists stable rule IDs, and `/permissions revoke <rule-id>` removes a stored rule even when its original workspace or file state has changed.

## Embed fx

fx builds as a native binary or WebAssembly. Applications embedding fx can provide network transport, session storage, configuration, permission handling, and terminal I/O.

| Surface | Use |
| --- | --- |
| `fx acp` | Connect the native agent to editors and other Agent Client Protocol clients. |
| `createFxAgent()` | Embed the agent core in a JavaScript host with `fx-core.wasm`. |
| `createFxTerminal()` | Embed the interactive terminal with `fx-term.wasm`. |

The WebAssembly SDK is experimental. See the [WebAssembly SDK](sdk/README.md) and [ACP documentation](https://fx.sh/docs/using-fx/acp).

## Extend fx

Add reusable instructions with [skills](https://fx.sh/docs/capabilities/skills), connect external tools through [MCP](https://fx.sh/docs/capabilities/mcp), or delegate independent work to [subagents](https://fx.sh/docs/capabilities/subagents). Inside fx, `/mcp add <name> <command> [args...]` saves a local server and `/mcp add --transport http <name> <url>` saves a remote Streamable HTTP server. Project instruction files may link within their scope, and read-only workspace or compatibility skill directories and their primary `SKILL.md` files may link within their owning workspace or home; managed skills, secondary resources, and escaping links remain no-follow. Skills installed via symlinks that resolve outside home or workspace (e.g. Nix store paths) are loaded when their resolved target is inside a directory listed in the `FX_SKILL_SYMLINK_AUTHORITIES` environment variable (colon-separated absolute paths). `fx status` and `fx doctor` report an invalid trusted MCP profile without starting its servers.

## Documentation

Read the [fx documentation](https://fx.sh/docs).

## Build from source

Building fx requires [Zig 0.16.0+](https://ziglang.org/download/):

```bash
git clone https://github.com/EternaPeptix/fx-fa.git
cd fx-fa
zig build -Doptimize=ReleaseSafe
./zig-out/bin/fx
```

Run the test suite with `zig build test`. See [CONTRIBUTING.md](CONTRIBUTING.md) for development and contribution guidelines.

## License

[Apache-2.0](LICENSE)

Third-party licenses and attributions are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Credits

Interface sounds by [cuelume](https://github.com/Danilaa1/cuelume).
