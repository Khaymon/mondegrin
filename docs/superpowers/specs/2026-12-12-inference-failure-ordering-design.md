# Inference failure ordering

Report the earliest failing dataset line when row parsing, audio preparation, and model inference overlap. Keep the existing dataset path, line number, audio context, and exception chaining.

## Approaches

A general failure resolver could accept errors from both the loader and workers. The selected, smaller approach reuses the pool’s ordered finish operation. Consolidating only the loader messages would leave the recursive collection path in place.

## Changes

- Make _collect consume one future. The loader submits paths in dataset order, so finish can walk pending jobs once and propagate the first failure it encounters.
- In submit, collect completed successful jobs opportunistically. After observing a completed future, call check_failure before collecting it. A worker publishes its model failure before its future completes, so this check can settle earlier jobs before raising. Other exceptions still propagate from the future.
- In load, handle row parsing errors where their source line is known and settle earlier jobs before raising. Format inference errors once around the row loop and final finish. Keep inference errors distinct from ordinary row errors because InferenceError subclasses ValueError.

## Verification

Run the pool and loader tests, including competing worker failures and a worker failure preceding malformed JSON. Cover the complementary outcome in which the earlier worker succeeds and the later parse error is reported. Run the full suite and report the production line-count delta.
