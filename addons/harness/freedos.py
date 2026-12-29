"""Build the UC386 and MPYTHON FreeDOS add-on CD and repository ZIP."""

import argparse
import gzip
import hashlib
import importlib.util
from io import BytesIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import zipfile
import zlib
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = {
    "HELLO": "examples/hello.c",
    "FACTOR": "addons/gnu/factor/main.c",
    "HEAD": "addons/gnu/head/main.c",
    "WC": "addons/gnu/wc/main.c",
}
NOTICE = "This product uses DOS/32 Advanced DOS Extender technology."


def dos(text):
    return text.replace("\r\n", "\n").replace("\n", "\r\n").encode("cp437")


def archive(files, date):
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files.items():
            info = zipfile.ZipInfo(name, date.timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 0
            info.external_attr = 0x20
            z.writestr(info, data)
    return buf.getvalue()


def version(root):
    return tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]["version"]


def port_tools(repo):
    path = repo / "release/mkfdpkg.py"
    spec = importlib.util.spec_from_file_location("mkfdpkg", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sources():
    paths = ["README.md", "LICENSE", "pyproject.toml", "CHANGELOG.md",
             "docs/INSTALL.md", "docs/codegen.md", "docs/freedos.md",
             "addons/harness/__init__.py", "addons/harness/exe.py",
             "addons/harness/freedos.py", *EXAMPLES.values()]
    paths.extend(p.relative_to(ROOT).as_posix()
                 for p in sorted((ROOT / "src/uc386").rglob("*"))
                 if p.is_file() and p.suffix in {".py", ".typed", ".asm", ".c", ".h"})
    return {name: (ROOT / name).read_bytes() for name in paths}


def compiler_package(work, date, source, license_text):
    files = {
        "APPINFO/UC386.LSM": dos(f"""Begin3
Title:          uc386
Version:        {version(ROOT)}
Entered-Date:   {date.date()}
Description:    C23 examples and DOS programs for the 386
Summary:        Run four examples on DOS. Use the compiler on a modern host.
Keywords:       C23, DOS, examples, 386, development
Author:         uc386 developers
Primary-Site:   https://github.com/avwohl/uc386
Platforms:      DOS on a 386 or later
Copying-Policy: GPL-3.0-or-later. See DOC\\UC386 for notices.
End
"""),
        "DOC/UC386/LICENSE.TXT": dos(source["LICENSE"].decode("latin1").replace("©", "(C)")),
        "DOC/UC386/DOS32A.TXT": license_text,
        "SOURCE/UC386/SOURCES.ZIP": archive(source, date),
        "DEVEL/UC386/README.TXT": dos(f"""uc386 {version(ROOT)} for FreeDOS

Run these commands from this directory.

HELLO
FACTOR 84
HEAD -n 3 < README.TXT
WC < README.TXT

Each EXE has a matching C source file. The compiler runs on a host
with Python 3.11 or later and NASM. Extract HOST.ZIP from the add-on
CD or repository ZIP on that host. Follow BUILD.TXT in the archive.

{NOTICE}
"""),
    }
    for name, path in EXAMPLES.items():
        exe = work / f"{name}.EXE"
        subprocess.run([sys.executable, "-m", "addons.harness.exe", path,
                        "--extender", "dos32a", "-o", str(exe)], cwd=ROOT, check=True)
        files[f"DEVEL/UC386/{name}.EXE"] = exe.read_bytes()
        files[f"DEVEL/UC386/{name}.C"] = source[path]
    return files


def repository(mp, packages, host, date):
    files = {
        "README.TXT": dos(f"""uc386 and MicroPython for FreeDOS - {date.date()}

Use a 386 or later with FreeDOS, FDIMPLES and FDINST installed.
Boot FreeDOS from the system drive. Mount UC386MP.ISO as a data CD
or extract U386REPO.ZIP. Change to the CD or extracted directory.
Run INSTALL.BAT. Under Development, select MPYTHON or UC386 with Space.
Select both if desired. Tab to OK and press Enter.

To open the same menu directly, replace D: with your CD drive and run

FDIMPLES D:\\PACKAGES

To install without the menu, use either or both of these commands.

FDINST INSTALL D:\\PACKAGES\\DEVEL\\MPYTHON.ZIP
FDINST INSTALL D:\\PACKAGES\\DEVEL\\UC386.ZIP

MPYTHON installs MicroPython and sample scripts. With the default
FreeDOS paths, run

C:
CD \\DEVEL\\MPYTHON
MP HELLO.PY
MP

HELLO.PY prints a greeting and 55. Press Ctrl-D to leave the
interpreter. UC386 installs four DOS programs and their C sources.
To try two of the examples, run

C:
CD \\DEVEL\\UC386
HELLO
FACTOR 84

The Python-based C compiler runs on a modern host. Extract HOST.ZIP
there and read BUILD.TXT. Supply Python 3.11 or later and NASM.
See TESTS.TXT for expected results and removal instructions.

{NOTICE}
"""),
        "INSTALL.BAT": dos("@echo off\nFDIMPLES .\\PACKAGES\n"),
        "TESTS.TXT": dos(r"""With the default FreeDOS directories, run

C:
CD \DEVEL\MPYTHON
MP HELLO.PY

Expect Hello from MicroPython! and 55 on separate lines.
Read README.TXT here for script arguments and network setup.

CD \DEVEL\UC386
HELLO
FACTOR 84

Expect Hello, DOS! followed by 84: 2 2 3 7.
To remove either package, leave its directory and run

CD \
FDINST REMOVE MPYTHON
FDINST REMOVE UC386
"""),
        "HOST.ZIP": host,
    }
    rows = []
    for name, payload in packages.items():
        for path in payload:
            mp.check_83(path)
        package = archive(payload, date)
        lsm = payload[f"APPINFO/{name}.LSM"]
        fields = dict(line.split(":", 1) for line in lsm.decode("cp437").splitlines()
                      if ":" in line and not line.startswith(" "))
        rows.append(dict(package=name.lower(), version=fields["Version"].strip(),
                         description=fields["Description"].strip(),
                         crc32=f"{zlib.crc32(package):08X}"))
        files[f"PACKAGES/DEVEL/{name}.ZIP"] = package
        files[f"PACKAGES/PKG_INFO/{name}.LSM"] = lsm
        files[f"PACKAGES/PKG_INFO/{name}.LST"] = dos(
            "".join(p.replace("/", "\\") + "\n" for p in payload)
        )
    index = mp.build_index_lst(rows, "devel", int(date.timestamp()))
    files["PACKAGES/DEVEL/INDEX.LST"] = index
    files["PACKAGES/DEVEL/INDEX.GZ"] = gzip.compress(index, mtime=0)
    for path in files:
        mp.check_83(path)
    return files


def write_iso(path, files):
    import pycdlib

    iso = pycdlib.PyCdlib()
    iso.new(interchange_level=1, vol_ident="UC386MP")
    try:
        for folder in ("/PACKAGES", "/PACKAGES/DEVEL", "/PACKAGES/PKG_INFO"):
            iso.add_directory(iso_path=folder)
        for name, data in files.items():
            iso.add_fp(BytesIO(data), len(data), iso_path=f"/{name};1")
        iso.write(str(path))
    finally:
        iso.close()


def host_kit(repo, work, wheels, source, date):
    """Keep long host filenames inside a ZIP, outside the DOS installation."""
    files = dict(source)
    for project in ("uc386", "upeep386", "uc_core", "uplox", "upyle", "freedos_micro_python"):
        wheel, = wheels.glob(f"{project}-*-py3-none-any.whl")
        files["wheels/" + wheel.name] = wheel.read_bytes()
    optimizer, = wheels.glob("upeep386-*.tar.gz")
    files[optimizer.name] = optimizer.read_bytes()
    files["BUILD.TXT"] = dos("""UC386 and MicroPython - offline host kit

Extract this whole ZIP on a modern computer with Python 3.11+ and NASM.
Activate a fresh virtual environment. In the extracted directory, run

python -m pip install --no-index --find-links wheels uc386 upyle freedos-micro-python
python -m addons.harness.exe examples/hello.c -o HELLO.EXE

Copy HELLO.EXE to DOS. For other C examples use addons/gnu/NAME/main.c
where NAME is factor, head or wc. See wheels/ for the exact versions
of the compiler, optimizer and other Python packages.

The mp directory contains the prepared port inputs and flat emulator
image. To rebuild MP.EXE, use a Unix shell in this directory and run

export UC386_LIB_INCLUDE="$PWD/src/uc386/lib/include"
export PYTHON="$(command -v python)"
export NASMENV="-O1 -Werror=number-overflow"
(cd mp && bash build_port.sh)
python -m addons.harness.exe mp/build/micropython.asm -o MP.EXE

The source package inside MPYTHON.ZIP has the original port scripts.
The startup banner uses the upstream port's fixed triage tag and date.
This product uses DOS/32 Advanced DOS Extender technology.
""")
    script = repo / "src/freedos_micro_python/scripts/build_port.sh"
    files["mp/build_port.sh"] = script.read_bytes().replace(b"\r\n", b"\n")
    for rel in ("upstream/LICENSE", "build/_port_sources.txt", "build/micropython.bin"):
        files["mp/" + rel] = (work / rel).read_bytes()
    for folder in ("uc386-dos", "build/genhdr", "upstream/py", "upstream/extmod",
                   "upstream/shared", "upstream/ports/minimal", "upstream/lib"):
        for path in sorted((work / folder).rglob("*")):
            if path.is_file() and (path.suffix in {".c", ".h", ".inc"} or
                                  path.name.startswith(("LICENSE", "COPYING"))):
                files["mp/" + path.relative_to(work).as_posix()] = path.read_bytes()
    for name in (work / "build/_port_sources.txt").read_text().splitlines():
        if "mp/" + name not in files:
            raise ValueError(f"Missing port source {name}")
    # Keep the upstream identifier generator for the port's qstr tests.
    files["mp/upstream/py/makeqstrdata.py"] = (work / "upstream/py/makeqstrdata.py").read_bytes()
    return archive(files, date)


def interpreter_package(mp, repo, work, date, license_text):
    day = date.date().isoformat()
    exe = work / "build/MP.EXE"
    if exe.read_bytes()[:2] != b"MZ":
        raise ValueError(f"Expected a bound DOS executable in {exe}")
    payload = mp.build_package(
        exe, version(repo), day, day + ".0", "MicroPython interpreter for FreeDOS",
        "Run Python scripts or start the interactive prompt. Includes examples.",
        version(ROOT),
    )
    with zipfile.ZipFile(BytesIO(payload)) as package:
        files = {name: package.read(name) for name in package.namelist()}
    files["DEVEL/MPYTHON/HELLO.PY"] = dos(
        'print("Hello from MicroPython!")\nprint(sum(i * i for i in range(6)))\n'
    )
    files["DEVEL/MPYTHON/README.TXT"] += dos(
        f"\nTry MP HELLO.PY here. The script prints a greeting and 55.\n\n{NOTICE}\n"
    )
    files["DOC/MPYTHON/DOS32A.TXT"] = license_text
    files["DOC/MPYTHON/MPY.TXT"] = mp.crlf((work / "upstream/LICENSE").read_text("utf-8"))
    for name, path in (("LWIP", "lwip/src/core/init.c"), ("AXTLS", "axtls/ssl/tls1.c"),
                       ("LIBSSH2", "libssh2/src/session.c")):
        text = (work / "upstream/lib" / path).read_text("utf-8")
        start = text.rindex("/*", 0, text.index("Copyright"))
        files[f"DOC/MPYTHON/{name}.TXT"] = mp.crlf(text[start:text.index("*/", start) + 2] + "\n")
    return files


def main():
    import upyle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=Path, default=ROOT.parent / "freedos_micro_python")
    parser.add_argument("--work", type=Path, required=True, help="MicroPython build workdir")
    parser.add_argument("--wheels", type=Path, required=True, help="offline wheels and optimizer source")
    parser.add_argument("--out", type=Path, default=ROOT / "dist/freedos")
    args = parser.parse_args()
    date = datetime.now(timezone.utc)
    mp = port_tools(args.port.resolve())
    source = sources()
    notice = dos(Path(upyle.__file__).with_name("LICENSE.dos32a").read_text("utf-8"))
    interpreter = interpreter_package(mp, args.port, args.work, date, notice)
    host = host_kit(args.port, args.work, args.wheels, source, date)
    with TemporaryDirectory() as tmp:
        compiler = compiler_package(Path(tmp), date, source, notice)
    files = repository(mp, {"MPYTHON": interpreter, "UC386": compiler}, host, date)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    write_iso(out / "UC386MP.ISO", files)
    (out / "U386REPO.ZIP").write_bytes(archive(files, date))
    for name in ("MPYTHON.ZIP", "UC386.ZIP"):
        (out / name).write_bytes(files["PACKAGES/DEVEL/" + name])
    for name in ("README.TXT", "TESTS.TXT", "HOST.ZIP"):
        (out / name).write_bytes(files[name])
    (out / "SHA256SUMS").write_text(
        "".join(f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}\n"
                for name in ("UC386MP.ISO", "U386REPO.ZIP", "MPYTHON.ZIP", "UC386.ZIP",
                             "HOST.ZIP", "README.TXT", "TESTS.TXT")),
        encoding="ascii", newline="\n",
    )
    print(f"FreeDOS media in {out.resolve()}")


if __name__ == "__main__":
    main()
