# 0013. A cached bounding box also names the rules it was inferred by

## Status

Accepted. It changes what a fingerprint covers in [0010-stored-bbox-basis.md](0010-stored-bbox-basis.md). The rest of that record stands.

## Context

A cached box is used while the part's envelope and parameter intervals are the ones it was inferred over. The rules that turn those into a box can change too. The rules before this decision could give a box that cuts the part, for example one with a `smooth_union` or a shell, or one under a matrix that is no rotation. A file saved then holds such a box, and nothing in the part has changed since, so its basis still holds.

## Decision

The fingerprint also covers a version of the inference rules, `_BOX_RULES` in `sdf/bbox.py`. Whoever changes what the rules give raises it.

A cache made under other rules is reported `stale`, and the reader infers the box again. An authored box has no fingerprint and stays as the author chose it. A box without a record stays `unlabelled`.

## Consequences

A part saved by an older release gets its box anew at the first read, and again at each read until the file is saved with a new one. An older release does the same with a file of a newer one.

A change of the rules that nobody marks leaves old boxes in use, as before.
