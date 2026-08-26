# Agent guidance

Repository-specific, reusable knowledge lives under `.agents/skills/`.

For any task that writes, uses, debugs, reviews, or improves TensorPC RPC
services or the server stack in `tensorpc/core`, read
`.agents/skills/tensorpc-core-servers/SKILL.md` first and follow its routing to
the architecture, usage, and improvement references. Treat source and focused
tests as authoritative, and update the skill when server behavior changes.

This applies to all coding agents, not only Codex. Preserve unrelated worktree
changes and use the narrowest relevant tests described by the skill.
