# AutoSaddler V2 source subset

This directory contains the engine, policy, storage, prompting, harness and
provider modules used by `lrp_editing.evolution`. It is not a full AutoSaddler
distribution. V1, task plugins, experiment configurations and generated artifacts
are omitted.

The integration activates `src/` directly from its configured `autosaddler_root`.
Install the main project's `evolution` extra for the dependencies of this subset;
do not install this directory as a standalone package. The original MIT license
is retained in `LICENSE`.
