# CLAUDE.md

Paired self-improvement test around a frozen tabular foundation model (TabICLv2) on spatial processes.
Design: `PROPOSAL.md`. Plan and status: `tasks/todo.md` (local only, not in the public repo). Registration: `docs/PREREG.md`. Journal: `docs/JOURNAL.md`.

- Python 3.11, NumPy; TabICLv2 runs only on the GPU host (run torch with `env -u LD_LIBRARY_PATH`).
  Tests on the Mac use a linear stand-in model and need no weights: `python3 -m unittest discover -s tests -v`.
- Modules with saved runs are pinned by SHA-256. Do not edit them after a run; add a new script.
- Public repository (github.com/mraad/geofm-rsi): no personal names, e-mail, user names, private host names or absolute home paths in
  committed files; no videos.
- Keep evaluation partitions intact: the audit is scored once, after freezing, and never shown to the improver.
- Preserve unfavourable results. Do not tune to make the baseline lose.
