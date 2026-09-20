---
name: explain-code-flow
description: Explain unfamiliar code (a PR, a subsystem, a module) by building the
  call sequence first, then the structural map, then details — with verified file:line
  anchors. Use when the user says they can't tell what code is doing, asks to walk
  through a PR/file/folder, or asks "what does X do / where does it go / who calls it".
  Not for writing code or reviewing it for defects.
---

# Explain code flow

Make unfamiliar code legible by establishing **order of execution** before anything else.

The default failure mode is explaining lines in file order. File order is not execution
order, and a reader who doesn't know execution order cannot attach meaning to any
individual line.

## Sequence (do not reorder)

### 1. Get accurate line anchors first

Every claim must be anchored to `path:line`. Before explaining anything, make sure the
line numbers are real.

- Code in the working tree: read the file directly.
- Code in an unmerged PR: `gh pr diff N > diff.txt`, then **reconstruct the post-change
  files** and verify the reconstruction:

    python3 - <<'EOF'
    import pathlib
    src = pathlib.Path("diff.txt").read_text().splitlines()
    out = pathlib.Path("files"); out.mkdir(exist_ok=True)
    cur=None; buf=[]
    def flush():
        if cur and buf:
            (out/cur.replace("/","__")).write_text("\n".join(buf)+"\n")
            print(f"{len(buf):5d}  {cur}")
    for line in src:
        if line.startswith("diff --git"):
            flush(); buf=[]; cur = line.split(" b/")[-1]
        elif line.startswith(("@@","---","+++","index ","new file")):
            continue
        elif cur and line.startswith("+"):
            buf.append(line[1:])
    flush()
    EOF

Check the reconstructed line counts against the diff's `@@ -0,0 +1,N @@` headers. They
must match, or the anchors are wrong.

Then get the skeleton in one shot:

    grep -n "^\(class \|    \(async \)\?def \)" file.py

Never estimate a line number. A wrong anchor destroys trust in everything else.

### 2. Find the entry points

Ask who calls in from outside. Usually: the public API, the tests, or the HTTP/CLI layer.

If tests exist, **read the tests first and say so**. Tests are executable specs written
from the caller's view: setup → action → assert. A 100-line test teaches the calling
sequence faster than a 500-line implementation.

Extract the bare API skeleton from the simplest test:

    ref = await coordinator.open_session(request, stages=[...])
    output = coordinator.session_outputs(ref)
    await coordinator.append_session(ref, chunk(0, eos=True))
    data = await anext(output)
    await output.aclose()

Six lines like this is the whole subject. Everything else is detail hanging off them.

### 3. Trace the happy path only

First pass: **skip every `except`, `finally`, validation branch, and cleanup routine.**
In systems code these are 70%+ of the lines and 0% of the answer to "what does this do".

State the main path in four or five lines of prose before drawing anything:

> open → 逐个 stage 发 open → 启动 pump
> append → 校验 → 进缓冲 → wake
> pump → 取出 → 发命令 → 补回执
> outputs → 取出 → 过滤 → yield

If the reader can follow that, they have the subject. Error handling is then legible as
"protecting these four lines".

### 4. Draw the call flow

One diagram per operation. Rules:

- Every step names a **real function** with its `path:line`
- Mark process/thread boundaries explicitly (`│ ZMQ`, `│ relay`, `worker 线程取走`)
- Mark extension points the framework does not own (`★钩子`)
- Mark the load-bearing invariants (`★epoch+1`, `★★ fencing 第2道`)
- Put "what exists now" checkpoints after major steps

    调用方
     └─ await coordinator.open_session(request, stages=[...])        S:91
         ├─ 校验 …                                                    S:100
         ├─ session = _Session(SessionRef(id, secrets.randbelow(…)))  S:133
         ├─ for owner in owners:
         │   └─ await session_command(session, "open", owner=owner)   S:146
         │            │ ZMQ
         │            ▼
         │      【进程A】Stage → scheduler.inbox.put
         │            └─ _SessionInbox.put                            C:83
         │                └─ register_command  取号                    C:125
         │      worker 线程取走
         │            └─ compute → compute_session → hooks.open  ★钩子 C:255
         └─ return session.ref                                        S:159

Use short file aliases (`S:` / `C:`) and define them once. Full paths in every line make
the diagram unreadable.

### 5. Then the structural map

Only after the flow is clear. Per file:

1. **骨架** — classes and line numbers, nothing else
2. **数据结构** — each field with a one-line purpose, grouped by role
   (identity / buffers / concurrency / flags)
3. **主路径** — the flow diagram from step 4
4. **分派** — the branch table (`op == "open" / "close" / "abort" / "append"`)
5. **横切关注点** — lock ordering, which callbacks come from the parent class, invariants

### 6. Decode assertions through the fixture

Test assertions are unreadable without knowing what the fakes do. Read the fixture's fake
implementation first, state its rules, then decode the assertions against it:

> `cadence` = 一次 append 产出几个 chunk;`emit_every` = 每几次 append 才产出
> 所以 `assert first.payload == [1, 0]` 是第 1 次 append 的第 0 个输出

Then show the expected output table and check each assertion against it. This turns a wall
of asserts into a contract the reader can hold.

## Answering follow-up questions

**One sentence, then stop.** These questions are literal and want literal answers.

| Question shape | Answer with |
|---|---|
| "X 是什么" | the type and where it's defined — `order` 是 `_Order` 对象,dataclass,定义在 `session.py:70` |
| "为什么这样能 X" | the mechanism in one line — 一次字典键查找加一个 `raise`,函数终止,后面的投递不执行 |
| "X 在哪定义" | `path:line`, plus "不在这个仓库,是标准库的" when true |
| "谁调用 X" | a table of call sites with the enclosing function and what's passed |

Do not add: analogies, the name of the pattern, why it's placed there, security/architecture
theory. Those are answers to questions that were not asked.

**When the user pushes back, cut — do not rephrase.** Restating the same explanation in new
vocabulary makes it worse. Pushback means too long, not unclear.

**When challenged on a claim, verify it before defending it.** If asked "why does that
actually block anything", go read whether the input is even reachable — then answer with the
evidence chain. Re-asserting without checking is how a hand-wavy answer survives.

## Standing rules

- **Never estimate a line number.** Grep for it.
- **Never claim a repo has something without grepping.** "同仓库有 `_CountingInbox` 这个先例"
  is a checkable claim; check it.
- **Separate main path from defensive code** every time. Say which one you're in.
- **Name the process and thread** for each step in concurrent systems. "这行在 coordinator
  的事件循环里" vs "这行在 stage 进程的 worker 线程里" changes what the code means.
- **Distinguish framework guarantees from caller contracts.** A docstring saying "append must
  stop using state before returning" is a soft contract with no enforcement — say so, and say
  what happens when it's violated.

## When the user is struggling

If they say the code is hard to follow, the usual cause is one of these — name it rather than
explaining harder:

1. Reading a diff instead of the reconstructed file (no context, no jump-to-definition)
2. Reading the implementation before ever seeing it called
3. Reading error-handling code while trying to learn the main path

The fix is the sequence above: tests → happy path → flow diagram → details.
