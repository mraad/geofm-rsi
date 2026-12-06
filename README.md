# geofm-rsi

Can the improver of a geographic foundation model improve?

A frozen tabular foundation model (TabICLv2) predicts spatial processes from coordinates and covariates.
An improver edits the harness around it: context, coordinate features, neighbour features, a local blend
and the target transform. The question is not only whether the improver helps the model (bounded
self-refinement), but whether an improver updated from its own past campaigns beats the frozen improver
on fresh processes (the first rung of recursive self-improvement), measured with paired seeds and
pre-registered gates.

Status: in progress. Process: [`docs/JOURNAL.md`](docs/JOURNAL.md). Design: [`PROPOSAL.md`](PROPOSAL.md).
Journal: [`docs/JOURNAL.md`](docs/JOURNAL.md).
