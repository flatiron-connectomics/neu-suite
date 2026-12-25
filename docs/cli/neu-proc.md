# `neu-proc`

From `neu-proc`. Operations that need a whole volume rather than an array.

`python -m neu_proc.cli` is equivalent.

`separate-contacts` writes a copy of a segmentation in which the listed bodies no longer
touch themselves, for [`neu-morpho`](neu-morpho.md) to mesh in place of the original. How
contacts are chosen, and what to check afterwards, is in the
[package README](../_generated/neu-proc-readme.md).

```{argparse}
:module: clitools
:func: neu_proc_parser
:prog: neu-proc
```
