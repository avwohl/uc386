# FreeDOS add-on CD

The CD is for an installed FreeDOS system with FDIMPLES and FDINST.
Boot FreeDOS from the system drive. The add-on uses an ISO 9660 level 1
data CD. Use a 386 or later processor. The FreeDOS tests use 16 MiB of RAM.

## Install

Mount UC386MP.ISO, or extract U386REPO.ZIP into an empty directory.
Change to the CD or the extracted directory. Run INSTALL.BAT. In
Development, press Space to select MPYTHON, UC386 or both. Tab to OK
and press Enter. To open the same menu directly for drive D, run

~~~bat
FDIMPLES D:\PACKAGES
~~~

For a direct install, use either package ZIP with FDINST.

~~~bat
FDINST INSTALL D:\PACKAGES\DEVEL\MPYTHON.ZIP
FDINST INSTALL D:\PACKAGES\DEVEL\UC386.ZIP
~~~

MPYTHON installs MP.EXE and sample scripts. Try the interpreter and
the script from the default installation directory.

~~~bat
C:
CD \DEVEL\MPYTHON
MP HELLO.PY
MP
~~~

The sample prints a greeting and 55. Ctrl-D leaves the interpreter.
The port uses a fixed build date and the label uc386-triage in the
banner. The package version identifies the FreeDOS port.

UC386 installs four DOS examples and their C source files. On drive C, run

~~~bat
CD \DEVEL\UC386
HELLO
FACTOR 84
HEAD -n 3 < README.TXT
WC < README.TXT
~~~

The compiler runs on a modern host. Extract HOST.ZIP there and follow
BUILD.TXT. The archive includes the local wheels, compiler sources,
prepared MicroPython sources and headers, and the flat emulator image.
Install Python 3.11 or later and NASM on the host first.

Leave the installation directories before you remove a package.

~~~bat
CD \
FDINST REMOVE MPYTHON
FDINST REMOVE UC386
~~~

This product uses DOS/32 Advanced DOS Extender technology.
Each ZIP includes the extender license. The media use the package
managers on the FreeDOS machine.

## Build

Use sibling checkouts of [freedos_micro_python](https://github.com/avwohl/freedos_micro_python)
and [upeep386](https://github.com/avwohl/upeep386). From the uc386 source
directory, activate a fresh virtual environment. Use a Unix shell with
Git, curl, Perl, awk, tar and NASM on the path.

~~~sh
python -m pip install build pytest unicorn upyle pycdlib -e ../upeep386 -e . -e ../freedos_micro_python
mkdir -p work/mp work/media/wheels
export NASMENV="-O1 -Werror=number-overflow"
(cd work/mp && freedos-micropython fetch && freedos-micropython build && freedos-micropython port)
python -m addons.harness.exe work/mp/build/micropython.asm -o work/mp/build/MP.EXE
unset NASMENV
python -m pip wheel -w work/media/wheels . ../upeep386 ../freedos_micro_python upyle
python -m build --sdist --outdir "$PWD/work/media/wheels" ../upeep386
python -m addons.harness.freedos --work work/mp --wheels work/media/wheels
~~~

Use an empty wheel directory for a new set of versions. NASM -O1
limits the branch optimization passes on the large MicroPython file.
The default output directory is dist/freedos. SHA256SUMS covers the ISO,
repository, packages, host archive and instructions.

## Test

Point the tests at the flat image and the fetched source tree.

~~~sh
export FREEDOS_MP_BIN="$PWD/work/mp/build/micropython.bin"
export FREEDOS_MP_UPSTREAM="$PWD/work/mp/upstream"
python -m pytest tests/test_micropython_integration.py ../freedos_micro_python/tests
~~~

For the [installer tests](../ci/freedos_media.py), set DOSBOX to DOSBox
Staging with AUTOTYPE. Install QEMU for i386 and mtools. Set FREEDOS_ZIP
to the FreeDOS 1.4 Floppy Edition archive, FDNPKG_ZIP to fdnpkg.zip
and FDIMPLES_ZIP to fdimples.zip from FreeDOS 1.4. For the QEMU CD test,
set HIMEMX_ZIP, UDVD2_ZIP and SHSUCDX_ZIP to the corresponding FreeDOS
1.4 packages. Use the original ZIP files. Set UC386_MEDIA if you used a
different output directory.

~~~sh
python -m pytest ci/freedos_media.py -q
~~~

The tests compare the ISO and ZIP contents, check the package indexes,
install from both menus and by repository name, and boot FreeDOS in
QEMU. They run the installed programs and remove both packages on
temporary disks. No physical drive is used.
