# Agent guidance

Repository-specific, reusable knowledge lives under `.agents/skills/`.

For any task that writes, uses, debugs, reviews, or improves TensorPC RPC
services or the server stack in `tensorpc/core`, read
`.agents/skills/tensorpc-core-servers/SKILL.md` first and follow its routing to
the architecture, usage, and improvement references. Treat source and focused
tests as authoritative, and update the skill when server behavior changes.

This applies to all coding agents, not only Codex. Preserve unrelated worktree
changes and use the narrowest relevant tests described by the skill.

## Branches and pull requests

- Use `main` as the only long-lived integration branch. `develop` was the
  last general-purpose branch.
- Start each change from the latest `origin/main` on a short-lived branch
  such as `feat/<topic>`, `fix/<topic>`, or `refactor/<topic>`. Use a separate
  worktree when the current checkout has unrelated edits.
- Use the GitHub CLI (`gh`) to open a PR against `main`, review the diff and
  check CI. After the checks pass, squash merge with `gh pr merge --squash`.
  Retire the merged branch and start the next change from the updated `main`.
- Keep releases separate from merges. Leave tagging and publishing GitHub
  releases to the maintainer unless explicitly asked.
