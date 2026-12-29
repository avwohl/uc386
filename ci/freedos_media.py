"""Check a built FreeDOS add-on. See docs/freedos.md for test tools."""

import gzip
import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import struct
import subprocess
import zipfile
import zlib

import pytest

MEDIA = Path(os.getenv("UC386_MEDIA", "dist/freedos")).resolve()
PACKAGES = ("MPYTHON", "UC386")


def test_cd_and_repository():
    import pycdlib

    for line in (MEDIA / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((MEDIA / name).read_bytes()).hexdigest() == digest
    iso = pycdlib.PyCdlib()
    iso.open(str(MEDIA / "UC386MP.ISO"))
    try:
        with zipfile.ZipFile(MEDIA / "U386REPO.ZIP") as repo:
            files = {name: repo.read(name) for name in repo.namelist()}
        for name, data in files.items():
            buf = BytesIO()
            iso.get_file_from_iso_fp(buf, iso_path=f"/{name};1")
            assert buf.getvalue() == data, name
    finally:
        iso.close()
    index = files["PACKAGES/DEVEL/INDEX.LST"]
    assert files["HOST.ZIP"] == (MEDIA / "HOST.ZIP").read_bytes()
    with zipfile.ZipFile(BytesIO(files["HOST.ZIP"])) as kit:
        assert kit.testzip() is None
        assert kit.read("mp/build/micropython.bin")
        for src in kit.read("mp/build/_port_sources.txt").decode().splitlines():
            assert "mp/" + src in kit.namelist()
        for project in ("uc386", "uc_core", "uplox", "upeep386", "upyle", "freedos_micro_python"):
            assert any(f.startswith(f"wheels/{project}-") for f in kit.namelist())
    assert gzip.decompress(files["PACKAGES/DEVEL/INDEX.GZ"]) == index
    header, *rows = index.decode("ascii").splitlines()
    assert header.startswith("FD-REPOv1\t") and header.endswith("\tdevel\t2")
    for name, row in zip(PACKAGES, rows, strict=True):
        pkg, version, description, crc = row.split("\t")
        assert pkg.upper() == name and description and version
        data = files[f"PACKAGES/DEVEL/{name}.ZIP"]
        assert data == (MEDIA / f"{name}.ZIP").read_bytes()
        assert int(crc, 16) == zlib.crc32(data)
        with zipfile.ZipFile(BytesIO(data)) as package:
            assert package.testzip() is None
            assert package.read(f"APPINFO/{name}.LSM") == files[f"PACKAGES/PKG_INFO/{name}.LSM"]
            listing = files[f"PACKAGES/PKG_INFO/{name}.LST"].decode("ascii").splitlines()
            assert listing == [p.replace("/", "\\") for p in package.namelist()]
            assert package.read(f"DOC/{name}/DOS32A.TXT")
            assert package.read(f"SOURCE/{name}/SOURCES.ZIP")


def batch(path, commands):
    path.write_bytes(("\r\n".join(commands) + "\r\n").encode("ascii"))


def unpack_tool(folder, variable, *names):
    with zipfile.ZipFile(os.environ[variable]) as tools:
        for name in names:
            (folder / name).write_bytes(tools.read("BIN/" + name))


def exercise():
    return [
        r"if not exist C:\FREEDOS\PACKAGES\MPYTHON.LST goto failed",
        r"if not exist C:\FREEDOS\PACKAGES\UC386.LST goto failed",
        "C:",
        r"cd \DEVEL\UC386",
        r"hello > C:\HELLO.OUT",
        r"factor 84 > C:\FACTOR.OUT",
        r"head -n 1 < README.TXT > C:\HEAD.OUT",
        r"wc < README.TXT > C:\WC.OUT",
        r"cd \DEVEL\MPYTHON",
        r"mp hello.py > C:\MP.OUT",
        "if errorlevel 1 goto failed",
        "cd \\",
        "fdinst remove MPYTHON",
        "if errorlevel 1 goto failed",
        "fdinst remove UC386",
        "if errorlevel 1 goto failed",
        r"if exist C:\DEVEL\MPYTHON\MP.EXE goto failed",
        r"if exist C:\DEVEL\UC386\HELLO.EXE goto failed",
        r"if exist C:\FREEDOS\PACKAGES\MPYTHON.LST goto failed",
        r"if exist C:\FREEDOS\PACKAGES\UC386.LST goto failed",
        r"echo passed>C:\PASS.TXT",
        ":failed",
    ]


def check_results(folder):
    assert (folder / "PASS.TXT").exists()
    assert (folder / "HELLO.OUT").read_text().strip() == "Hello, DOS!"
    assert (folder / "FACTOR.OUT").read_text().strip() == "84: 2 2 3 7"
    assert (folder / "HEAD.OUT").read_text().strip().startswith("uc386 ")
    assert len([int(n) for n in (folder / "WC.OUT").read_text().split()]) == 3
    assert (folder / "MP.OUT").read_text().splitlines() == ["Hello from MicroPython!", "55"]


@pytest.mark.parametrize("mode", ["iso", "directory", "index"])
def test_installer(tmp_path, mode):
    tools = tmp_path / "FREEDOS/BIN"
    tools.mkdir(parents=True)
    unpack_tool(tools, "FDNPKG_ZIP", "FDINST.EXE", "FDNPKG.CFG")
    commands = [
        "@echo off", r"set DOSDIR=C:\FREEDOS", r"set TEMP=C:\FREEDOS",
        r"set PATH=C:\FREEDOS\BIN;%PATH%", "set DOS32A=/NOWARN:9004",
    ]
    mount = f'imgmount d "{MEDIA / "UC386MP.ISO"}" -t iso'
    if mode == "index":
        unpack_tool(tools, "FDNPKG_ZIP", "FDNPKG.EXE")
        batch(tools / "FDNPKG.CFG", [r"dir devel C:\DEVEL", "installsources 0",
                                     r"REPO D:\PACKAGES\DEVEL"])
        for name in PACKAGES:
            commands.extend([f"fdnpkg install {name}", "if errorlevel 1 goto failed"])
    else:
        unpack_tool(tools, "FDIMPLES_ZIP", "FDIMPLES.EXE")
        if mode == "directory":
            with zipfile.ZipFile(MEDIA / "U386REPO.ZIP") as repo:
                repo.extractall(tmp_path / "MEDIA")
            mount = ""
            commands.append(r"cd \MEDIA")
        else:
            commands.append("D:")
        commands += ["autotype -w 1 -p 0.2 tab space down space tab tab enter",
                     "call INSTALL.BAT", "if errorlevel 1 goto failed"]
    batch(tmp_path / "RUN.BAT", commands + exercise() + ["exit"])
    config = tmp_path / "DOSBOX.CONF"
    config.write_text(
        "[sdl]\nfullscreen=false\n[cpu]\ncore=normal\ncputype=386\ncycles=50000\n"
        f'[autoexec]\nmount c "{tmp_path}"\n{mount}\nc:\nrun.bat\nexit\n', encoding="utf-8"
    )
    cmd = [os.environ["DOSBOX"], "-conf", str(config)]
    if os.name == "nt":
        cmd += ["-noprimaryconf", "-nolocalconf", "-set", "output=texture"]
    subprocess.run(cmd, cwd=tmp_path, timeout=60, check=True,
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                   env=dict(os.environ, SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy"))
    check_results(tmp_path)


@pytest.mark.parametrize("cd", [False, True], ids=["zip", "cd"])
def test_freedos(tmp_path, cd):
    """Use a FreeDOS 1.4 boot floppy and a private 32 MiB FAT16 disk."""
    def tool(*args):
        return subprocess.run(args, cwd=tmp_path, check=True, timeout=30,
                              stdout=subprocess.PIPE).stdout

    with zipfile.ZipFile(os.environ["FREEDOS_ZIP"]) as z:
        floppy = z.read("144m/x86BOOT.img")
    (tmp_path / "original.img").write_bytes(floppy)
    tool("mcopy", "-i", "original.img", "::KERNEL.SYS", "::FREEDOS/BIN/COMMAND.COM", ".")
    boot = bytearray(len(floppy))
    boot[:512] = floppy[:512]
    for sector in (1, 10):
        boot[sector * 512:sector * 512 + 3] = b"\xf0\xff\xff"
    (tmp_path / "boot.img").write_bytes(boot)
    config = ["FILES=40", "LASTDRIVE=Z", r"SHELL=A:\COMMAND.COM A:\ /E:2048 /P=A:\RUN.BAT"]
    drivers = []
    if cd:
        unpack_tool(tmp_path, "HIMEMX_ZIP", "HimemX.exe")
        unpack_tool(tmp_path, "UDVD2_ZIP", "UDVD2.SYS")
        unpack_tool(tmp_path, "SHSUCDX_ZIP", "shsucdx.com")
        drivers = ["HimemX.exe", "UDVD2.SYS", "shsucdx.com"]
        config.append(r"DEVICE=A:\HIMEMX.EXE")
        config.append(r"DEVICE=A:\UDVD2.SYS /D:UC386CD")
    batch(tmp_path / "FDCONFIG.SYS", config)
    # Exit through QEMU's debug port even if the checks fail.
    (tmp_path / "DONE.COM").write_bytes(b"\xba\xf4\x00\xb0\x2a\xee\xf4")
    unpack_tool(tmp_path, "FDNPKG_ZIP", "FDINST.EXE")
    commands = [
        "@echo off", "set DOS32A=/NOWARN:9004", r"set DOSDIR=C:\FREEDOS",
        r"set TEMP=C:\FREEDOS", "set PATH=A:\\", r"mkdir C:\FREEDOS",
        r"mkdir C:\FREEDOS\BIN", r"echo dir devel C:\DEVEL>C:\FREEDOS\BIN\FDNPKG.CFG",
        r"echo installsources 0>>C:\FREEDOS\BIN\FDNPKG.CFG",
    ]
    if cd:
        commands += [r"A:\SHSUCDX /D:UC386CD /L:D > A:\INST.LOG",
                     r"if not exist D:\INSTALL.BAT goto failed"]
    source = r"D:\PACKAGES\DEVEL" if cd else "C:"
    for name in PACKAGES:
        commands += [rf"fdinst install {source}\{name}.ZIP >> A:\INST.LOG", "if errorlevel 1 goto failed"]
    batch(tmp_path / "RUN.BAT", commands + exercise() + [r"A:\DONE.COM"])
    tool("mcopy", "-i", "boot.img", "KERNEL.SYS", "COMMAND.COM", "FDCONFIG.SYS",
         "RUN.BAT", "FDINST.EXE", "DONE.COM", *drivers, "::")

    start = 63
    sectors = 64 * 16 * 63 - start
    mbr = bytearray(512)
    struct.pack_into("<B3sB3sII", mbr, 446, 0, b"\1\1\0", 6, bytes([15, 63, 63]), start, sectors)
    mbr[510:] = b"\x55\xaa"
    with (tmp_path / "target.img").open("wb") as disk:
        disk.write(mbr)
        disk.truncate((start + sectors) * 512)
    partition = f"target.img@@{start * 512}"
    tool("mformat", "-i", partition, "-h", "16", "-s", "63", "-c", "8",
         "-T", str(sectors), "-H", str(start), "::")
    if not cd:
        for name in PACKAGES:
            shutil.copyfile(MEDIA / f"{name}.ZIP", tmp_path / f"{name}.ZIP")
            tool("mcopy", "-i", partition, f"{name}.ZIP", "::")
    result = subprocess.run([
        os.getenv("QEMU", "qemu-system-i386"), "-cpu", "486", "-m", "16",
        "-drive", "file=boot.img,format=raw,if=floppy",
        "-drive", "file=target.img,format=raw,if=ide,index=0",
        *(["-cdrom", str(MEDIA / "UC386MP.ISO")] if cd else []),
        "-boot", "a", "-nic", "none", "-display", "none", "-serial", "none",
        "-monitor", "none", "-no-reboot", "-device", "isa-debug-exit,iobase=0xf4,iosize=0x04",
    ], cwd=tmp_path, timeout=180, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert result.returncode == 2 * 42 + 1
    print(tool("mcopy", "-i", "boot.img", "::INST.LOG", "-").decode("cp437"))
    tool("mcopy", "-i", partition, "::*.OUT", "::PASS.TXT", ".")
    check_results(tmp_path)
