# uc386 add-ons

These programs exercise the compiler, DOS runtime and emulator. See
[the installation guide](../docs/INSTALL.md) for host tools and
[the add-on report](STATUS.md) for background on the ports.

## Install on FreeDOS

Use the [FreeDOS add-on CD or repository ZIP](../docs/freedos.md) on an
installed FreeDOS system. Run `INSTALL.BAT` from the CD or extracted
directory. Select either or both packages under Development in FDIMPLES.

- `MPYTHON` installs MicroPython and sample scripts.
- `UC386` installs HELLO, FACTOR, HEAD and WC with their C sources.

The compiler runs on the host. The media include `HOST.ZIP` with the
compiler, build tools and instructions in `BUILD.TXT`. Supply Python
3.11 or later and NASM.

## Build and test from source

Run these commands from the uc386 checkout in a virtual environment.

```sh
python -m pip install pytest unicorn upyle -e .
python -m addons.harness.build smoke
python -m addons.harness.build gnu echo
python -m addons.harness.build gnu all
python -m addons.harness.exe addons/gnu/echo/main.c -o ECHO.EXE
```

`smoke` builds and runs `examples/hello.c` in the emulator. The `gnu`
commands use the manifests under `gnu/`. The 17 programs include
utilities, runtime tests and three sbase ports. The last command
makes a DOS/32A executable.

Use a Unix shell, Bison and a host C compiler for the separate BWK awk
and [DOOM](games/README.md) builds. Build both before the full test run.

```sh
ci/build_ports.sh
python -m pytest tests/ addons/ ci/test_checks.py -rs
```

For the optional MicroPython startup test, set `FREEDOS_MP_BIN` to the
absolute path of `build/micropython.bin` from
[freedos_micro_python](https://github.com/avwohl/freedos_micro_python).
See [the media build instructions](../docs/freedos.md#build) for the
port build, wheel directory and `addons.harness.freedos` command.

## Release archives

Run `python -m addons.harness.package --version dev` to create local
archives under `dist/`. Use `--foss-only` or `--games-only` to build one.

- `uc386-foss-addons-dev.tar.gz` contains the sources, test runner and
  flat images that built successfully. The packager adds existing
  `build/exe/<name>.exe` files and the BWK `awk.bin` if available.
  See the [archive README](RELEASE_README.md).
- `uc386-games-build-scripts-dev.tar.gz` contains the game port files
  and fetched source trees when present. The only optional game image
  is `bin/doom/doom.bin`. The startup test runs without game data.

The FreeDOS installer has its own [media builder](harness/freedos.py).
See [releases](https://github.com/avwohl/uc386/releases) for published
artifacts and [size comparisons](../docs/size.md) for the difference
between a flat image and a DOS executable.

The project's add-on code uses GPL-3.0-or-later. Third-party sources
retain their upstream licenses.
