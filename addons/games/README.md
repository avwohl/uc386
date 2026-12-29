# DOS game port tests

These ports test the compiler on large C programs. The DOOM test
links multiple files with platform stubs and runs startup in
`uc386.dos_emu`. It checks the initialization messages in order through
`W_Init: Init WADfiles.` and expects exit code 1 when no WAD is present.
This test does not exercise gameplay.

## Run the startup test

From the uc386 checkout, use the [development environment](../../AGENTS.md#development-environment)
and a Unix shell.

```sh
addons/games/doom/fetch.sh
addons/games/doom/build.sh
python -m pytest addons/games/doom/test_doom_smoke.py -q
```

`ci/build_ports.sh` builds and tests both BWK awk and DOOM. For other
ports, read the port's `NOTES.md` before running its scripts. A successful
compile of each source file leaves linking and runtime checks open.

## Historical compile results

The table records the May 1, 2026 run. The counts apply to the selected
source files in that run. Only DOOM has a startup test in the port build.

| Port | Source | Files compiled | Scope |
| --- | --- | ---: | --- |
| DOOM | id Software | 58 / 58 | Linked with platform stubs |
| Heretic | chocolate-doom | 47 / 47 | Individual files |
| Hexen | chocolate-doom | 48 / 48 | Individual files |
| Duke3D | jfduke3d | 35 / 35 | 16 game and 19 engine files, seven platform files excluded |
| ROTT | Apogee | 52 / 52 | Excludes TEXTURE.C, unused by the upstream makefile |
| Descent | dxx-rebirth | N/A | C++ source, outside the scope of the C compiler |

## Archive contents

[The packager](../harness/package.py) includes port scripts, notes,
stubs, configuration and any fetched source trees present in the game
directories. It omits the build directories. If `doom/build/doom.bin`
exists, it adds that flat image as `uc386-games/bin/doom/doom.bin`
in `uc386-games-build-scripts-<version>.tar.gz`.

Keep game data outside the source trees. Check the license for each
upstream project. The [FreeDOS add-on CD](../../docs/freedos.md)
contains MicroPython and C examples. It has no game packages.
