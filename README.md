# ELF core memory reader

A crash investigator can open a Linux ELF64 core file and request captured bytes by virtual address. `CoreImage.read(address, size)` joins adjacent file-backed portions of `PT_LOAD` entries. It reports the first unavailable address and distinguishes a mapped range whose bytes were omitted from an unmapped address. A real zero byte is returned as data. The caller must keep the file immutable for the life of `CoreImage`.

The accepted profile is little-endian x86-64 or AArch64 `ET_CORE` with at most 4096 ordinary program headers and non-overlapping load ranges. Reads are at most 1 MiB. The reader ignores note entries and section tables. It does not interpret registers or symbols.

Use Python 3.11 on POSIX with `pread`. The ELF64 fixture is assembled from synthetic bytes and uses the System V ELF header and program-header layouts. The tests compare literal virtual-address bytes and exercise invalid geometry and truncated inputs.

## Supplemental captures

`CoreImage` only sees the immutable original. `CaptureStore(base, directory, window)`
layers crash-safe page-sized re-captures on top of it.

- `window` is `(start, count)`: a 4096-byte aligned start and 1–512 contiguous,
  fully mapped pages; it may cross adjacent `PT_LOAD` entries.
- The first construction uses an empty working directory and starts at
  generation `0`. Every process reopens with the same three arguments.
- `publish(pages, *, checkpoint=None)` takes 1–32 `(address, bytes)` pairs of
  distinct, window-aligned pages of exactly 4096 bytes. Each successful call
  applies one whole batch atomically and returns the next integer generation.
  Invalid input raises `ValueError` without changing the previous generation or
  any stored byte. The callback receives `"staged"` once all bytes are durable
  but the previous generation is still authoritative, and `"committed"` once the
  atomic manifest switch is visible to any reopened process. A writer killed at
  the staged point leaves the old revision (the batch can simply be resubmitted);
  a writer killed at or after the committed point leaves the full new revision.
- `pin(name)` returns a closeable context manager exposing `generation` and
  `read(address, size)`. The first use of a name fixes the current generation;
  reopening under the same name in another process yields that same evidence.
  Names use 1–32 ASCII letters, digits, `_` or `-`, and at most two names are
  retained. `release(name)` frees a name once all of its views are closed.
- Reads from a pinned view use replacement pages for the fixed generation and
  fall back to the immutable core elsewhere, including across page and
  `PT_LOAD` boundaries, preserving real zero bytes and the first unavailable
  address with its `unmapped` / `not captured` reason. Generation `0` behaves
  exactly like a plain `CoreImage`; the original core is never modified.
- On Linux the working directory is self-contained: one fixed-size slot pool,
  one JSON manifest (swapped atomically) and two lock files. Allocated space
  (`st_blocks`, counted per inode including open-deleted work files) stays under
  7 MiB regardless of how many commits replace the same pages. One publish call
  and any number of analyst processes may be open at the same time.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo reads `b'AB\x00DEFGH'` at `0x1000`, reports `not captured` at `0x1008` and `unmapped` at `0x100c`.

## Redacted external releases

`prepare_release(source, destination, blocked, *, read_at=None)` creates an
atomic, standalone ELF64 core for external analysis and returns a JSON-serializable
receipt. `blocked` is an iterable of at most 256 page-aligned half-open virtual
intervals. A blocked page removes the corresponding source file bytes from the
deduplicated physical payload; every virtual alias of those bytes is represented
as a mapped but `not captured` range. Other captured bytes, including zero bytes,
are copied unchanged, and the original source is opened read-only.

The release uses only zeroed candidate metadata (`e_entry`, `e_flags`,
`p_flags`, `p_paddr`, and ELF ident bytes after `e_version`), no section header
table, and at most 4096 `PT_LOAD` headers. Publication writes a temporary file in
the destination directory and atomically renames it over the destination; an
error removes the temporary file and leaves an existing destination intact.

`accept_release(candidate, receipt, *, read_at=None)` verifies the machine type,
exact normalized mapping/capture coverage and SHA-256 page evidence without the
source file. It accepts reordered or page-split program headers, changed physical
offsets, shared or duplicated payload storage, and sparse files. Structural
non-compliance raises `InvalidCore`; mapping or byte mismatches include
`evidence mismatch`; nonzero bytes outside the ELF header, program header table and
referenced payloads include `extra bytes`. When `read_at` is supplied, every file
byte read is performed through that `pread`-like callback.
