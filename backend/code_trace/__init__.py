"""Which code a cached result was computed by (`provider`), the engine's
own code hash, which is that answer under `GlobalHash` (`engine_hash`), the
memo mechanism that keeps the answer honest (`memo`), what counts as a
semantic edit of source (`source`), and what a process imported when it
sealed (`import_state`). Stdlib only; imports nothing else from `backend`,
though `engine_hash` does name the engine trees by path and read their
source — reading a file is not importing it."""
