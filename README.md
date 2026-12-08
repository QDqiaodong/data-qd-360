# ELF core memory reader

A crash investigator can open a Linux ELF64 core file and request captured bytes by virtual address. `CoreImage.read(address, size)` joins adjacent file-backed portions of `PT_LOAD` entries. It reports the first unavailable address and distinguishes a mapped range whose bytes were omitted from an unmapped address. A real zero byte is returned as data. The caller must keep the file immutable for the life of `CoreImage`.

The accepted profile is little-endian x86-64 or AArch64 `ET_CORE` with at most 4096 ordinary program headers and non-overlapping load ranges. Reads are at most 1 MiB. The reader ignores note entries and section tables. It does not interpret registers or symbols.

Use Python 3.11 on POSIX with `pread`. The ELF64 fixture is assembled from synthetic bytes and uses the System V ELF header and program-header layouts. The tests compare literal virtual-address bytes and exercise invalid geometry and truncated inputs.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo reads `b'AB\x00DEFGH'` at `0x1000`, reports `not captured` at `0x1008` and `unmapped` at `0x100c`.
