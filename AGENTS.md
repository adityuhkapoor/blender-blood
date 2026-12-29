# Contributor & Agent Workflow (`blender-blood`)

## Autonomy: Fix Gaps End-to-End
When you encounter a missing subcommand, flag, format feature, audit bug, or parity gap in `blender-blood`, you are encouraged and authorized to fix it via **branch -> PR -> local tests -> self-merge -> atomic install**:

1. Check open PRs first (`gh pr list -R adityuhkapoor/blender-blood`) so you do not duplicate active work.
2. Branch from `origin/main` (`git fetch origin && git checkout -b <type>/<topic> origin/main`).
3. Implement the fix with regression tests (`blood test` and/or `scripts/test_cli.sh`).
4. Verify locally:
   ```sh
   blood check
   blood test
   ./scripts/build.sh
   ./scripts/test_cli.sh
   ```
5. Open a PR, verify the diff is clean, and **self-merge once local tests pass** (`gh pr merge --squash --delete-branch`, or fast-forward merge to preserve a generic git author).
6. Install the built binary via **atomic rename** (never overwrite an active binary in place):
   ```sh
   cp ./build/blender-blood ~/.local/bin/blender-blood.tmp.$$ && mv -f ~/.local/bin/blender-blood.tmp.$$ ~/.local/bin/blender-blood
   ```

## Gap Ledger
Inspect recorded unsupported flags, blocked `bpy` calls, and explicit upstream bypasses anytime with:
```sh
blender-blood fallback-stats   # or gaps, --json, --clear
```

## Public Repo OPSEC
This repository is **public**. Never commit personal names or personal emails, absolute local machine paths, credentials/secrets, or references to private repositories or private assets.
