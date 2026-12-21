# ab-harness

This folder holds development tools for `decibri-resampler`. Two of them show whether two builds of the crate give the same output, bit for bit. The other two measure time. The harness has its own manifest and is not part of the published package.

## Tools

| Tool | What it does |
| --- | --- |
| `dump` | Runs the resampler over a fixed set of generated streams and writes every output sample to a file |
| `cmp` | Compares two dump files sample for sample |
| `bench` | Times steady-state processing for one rate pair |
| `construct` | Times the construction of a resampler for one rate pair |

Run each tool from this folder.

```sh
cargo run --release --bin <tool> -- <arguments>
```

### dump

```text
dump <in_rate> <out_rate> <target_outputs> <out_path>
```

`dump` writes the output to `<out_path>` as raw little-endian `f32` values. It runs whole streams until the output count reaches `<target_outputs>`, so the file holds the target or a little more.

One fixed generator drives the whole run, so two builds of the crate receive the same calls.

- The signal is broadband noise in the range -1 to 1.
- A chunk holds 1 to 4096 samples, and a chunk of one sample is more frequent than any other size.
- Some `process` calls are empty.
- A stream holds 20,000 to 219,999 input samples.
- Every stream ends with `flush`, then `reset`.

The run therefore covers many chunk boundaries, flush tails and restarts. Two builds that give the same output write identical files.

`dump` prints one line with the rate pair, the output count and the stream count.

### cmp

```text
cmp <file_a> <file_b>
```

`cmp` compares the bit pattern of each sample in two dump files. Two samples that are equal as numbers but differ in bits, such as `0.0` and `-0.0`, count as different.

It prints one line with these fields.

| Field | Meaning |
| --- | --- |
| `n` | The samples compared |
| `diffs` | The samples whose bits differ |
| `diffs_per_million` | `diffs` for each million samples |
| `max_abs_diff` | The largest absolute difference |
| `max_ulp` | The largest difference in units in the last place |
| `nan_disagree` | The samples that are NaN in one file only |
| `first` | The first five differing samples, each with its index and both values |

The exit code states the result, so a script can test it.

| Exit code | Meaning |
| --- | --- |
| 0 | The files are bit-identical |
| 1 | One sample or more differs |
| 2 | The arguments are wrong, or the files differ in length |
| 101 | A file is missing or unreadable |

### bench

```text
bench <in_rate> <out_rate> [seconds=60] [iters=10]
```

`bench` generates `seconds` of audio at the input rate. Each iteration processes it in chunks of 480 samples, then calls `flush` and `reset`. Two warm-up iterations run first. `bench` then prints the median and the minimum time of the `iters` timed iterations in milliseconds, the output count, and the time of each iteration.

### construct

```text
construct <in_rate> <out_rate> [reps=50]
```

`construct` builds a resampler `reps` times after three warm-up constructions. It prints the median and the minimum construction time in milliseconds.

## Compare two builds

1. Put the two versions of the crate in two folders. For example, add a worktree of the earlier commit with `git worktree add`. If that commit has no `tools/ab-harness` folder, copy this folder into it.
2. In the `tools/ab-harness` folder of each version, run the same `dump` command. Write the file outside the repository.
3. Run `cmp` on the two files.

Run this command in the earlier version.

```sh
cargo run --release --bin dump -- 48000 16000 10500000 <DUMP_FOLDER>/base-48000-16000.raw
```

Run this command in the later version.

```sh
cargo run --release --bin dump -- 48000 16000 10500000 <DUMP_FOLDER>/new-48000-16000.raw
```

Each command prints this line.

```text
DUMP 48000 16000 outputs=10517798 streams=263
```

Then compare the two files.

```sh
cargo run --release --bin cmp -- <DUMP_FOLDER>/base-48000-16000.raw <DUMP_FOLDER>/new-48000-16000.raw
```

```text
CMP n=10517798 diffs=0 diffs_per_million=0.0000 max_abs_diff=0.000e0 max_ulp=0 nan_disagree=0 first=[]
```

`diffs=0` with exit code 0 shows that the two builds gave the same output for that rate pair.

The rate pairs below cover both engines in both directions. A dump of 10,500,000 outputs is about 40 MiB.

| Rate pair | Engine |
| --- | --- |
| 48000 to 16000 | exact, `L = 1` |
| 44100 to 16000 | exact, `L = 160` |
| 16000 to 48000 | exact, `L = 3` |
| 44101 to 16000 | general |
| 16000 to 44101 | general |

The comparison covers the output samples. The coefficient tables have a check of their own, the tests `prototype_hashes_are_pinned` and `shipped_tables_are_byte_pinned` in the crate.
