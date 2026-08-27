# FrontierAgent coordination port

This fork uses FrontierAgent as a design reference for coordination behavior,
not as a source-code dependency. The implementation stays inside fx's native
Zig subagent runtime and adds no Python process, database, polling loop, or
third-party package.

## Selected behavior

| FrontierAgent behavior | Native fx implementation |
| --- | --- |
| Live task board | `subagent.board` projects the canonical persisted child tree into task resolutions. |
| Bounded teams | `subagent.create.team` checks depth, team-wide nonterminal work, and total task count while holding the existing root create lock. |
| Checkpoints | Every board page includes the authoritative tree revision and a deterministic SHA-256 digest. Per-turn restart recovery remains owned by fx session checkpoints. |
| Intervention | `subagent.message.send` is the safe-turn steering path for persistent coordinators and workers. Messages remain FIFO and never interrupt a running tool halfway through. |
| Fan-in | `subagent.inspect.wait` waits for a selected child; `subagent.board` summarizes a bounded subtree page as running, complete, failed, blocked, paused, or empty. A complete first page covers the whole selected subtree. |
| Evaluation artifacts | Board JSON includes stable task resolutions, completion counts, revision, and page digest. Existing inspect sections retain bounded messages, events, failures, and tool activity. |

Cancelled tasks are reported but excluded from the active completion
denominator, matching the useful FrontierAgent task-board behavior. A board
whose work was entirely cancelled is complete because no active task remains.
Failed, approval-blocked, and paused tasks remain explicit instead of being
collapsed into cancellation or running work.

## Model-facing commands

A coordinated assignment uses the ordinary asynchronous create command with
an opt-in team policy:

```json
{
  "command": {
    "create": {
      "name": "validate-dflash2-shard",
      "mode": "one_off",
      "prompt": "Validate the assigned shard and report exact evidence.",
      "team": {
        "max_parallel": 3,
        "max_depth": 1,
        "max_tasks": 32
      }
    }
  }
}
```

When the `team` object is present but individual values are omitted, those
same limits are used. The hard contract caps are 32 parallel children, depth
8, and 100 retained tasks. `max_parallel` cannot exceed `max_tasks`.

The caller reads a bounded board page without polling individual workers:

```json
{
  "command": {
    "board": {
      "limit": 32,
      "include_terminal": true
    }
  }
}
```

`root_id` may select an attached coordinator subtree; otherwise the caller is
the board root. A returned cursor continues the same canonical tree traversal.
The page digest covers exactly the returned page, so `complete_page` must be
true before treating it as a full-team evaluation artifact.

## Admission and recovery semantics

The bound check and child-ID reservation share fx's durable root create lock.
Two concurrent create calls therefore cannot both consume the last advertised
slot. Idempotent retries replay their existing reservation before a fresh
admission check, preserving the existing operation-receipt contract. Unlike
FrontierAgent's in-process semaphore, an over-limit fx create returns a typed
rejection rather than hiding work in an in-memory queue; the coordinator can
fan in settled work before retrying.

Every nonterminal child consumes a parallel slot: idle, queued, running,
approval-blocked, and interrupted. This preserves the bound across restart,
later resume, and safe-turn messages. The parallel count is team-wide across
the selected root tree, not multiplied independently at each nesting level.
Completed, failed, cancelled, and archived children release their slot. All
retained descendants count toward `max_tasks`. A stale, paginated, diagnostic,
truncated, or unavailable tree fails closed with a typed team error instead of
admitting unbounded work.

The board treats one-off children as task rows. Persistent children are
reusable workers: an idle worker remains `open`, while its individual settled
turns stay available through `subagent.inspect`. Approval waits are `blocked`,
and process interruptions are `paused`. `complete_page` is false whenever the
tree requires a restart, continuation cursor, or contains incomplete diagnostic
data. The page digest covers every emitted semantic field other than the digest
itself.

`create.team` deliberately owns only team shape. Existing fx controls continue
to own model-step limits, foreground command deadlines, tool permissions,
sandboxing, result-size limits, and session recovery. Keeping those limits in
their canonical owners avoids a second budget system and keeps ordinary startup
unchanged.

The board itself is a read-only projection. Child control records, queue
transitions, relationships, messages, and recovery checkpoints remain the
authoritative durable data; there is no second coordination store to reconcile.

## Deliberate omissions

The Python observer framework, explicit dependency/lease task database,
benchmark subprocess runner, and optional reporter agent were not copied. fx
already has lifecycle hooks, durable session logs, terminal execution, child
inspection, and structured tool results. Re-implementing parallel versions
would increase binary size, startup work, and failure modes without adding a
distinct capability.

This keeps the port lazy: ordinary fx sessions allocate no board state, and a
board request performs one bounded tree traversal plus one linear digest/render
pass.

## Performance check

The standalone benchmark exercises a worst-case 99-task admission scan and a
complete 100-task board render without linking benchmark code into `fx`:

```sh
zig build run-bench-team-coordination -Doptimize=ReleaseSafe
```

Optional arguments set admission and board iteration counts, respectively.
The output reports nanoseconds per operation, rendered board bytes, and a
checksum that keeps both production paths observable to the optimizer. CI runs
the benchmark three times and enforces conservative cross-platform ceilings of
10 microseconds for admission and 2 milliseconds for a complete board render.
