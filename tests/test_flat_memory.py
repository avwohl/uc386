"""Check that DOS memory and a flat program occupy separate addresses."""

from pathlib import Path
import shutil
import subprocess

import pytest

from uc386.dos_emu import run
from uc386.dos_emu_netsim import NetworkSimulator, PKTDRV_HANDLER_LINEAR
from uc386.main import main


pytest.importorskip("unicorn")
pytestmark = pytest.mark.skipif(not shutil.which("nasm"), reason="NASM is unavailable")


def assemble(source: Path) -> bytes:
    image = source.with_suffix(".bin")
    subprocess.run(["nasm", "-f", "bin", str(source), "-o", str(image)], check=True)
    return image.read_bytes()


@pytest.mark.parametrize("options", [[], ["--no-peephole"]])
def test_large_bss_preserves_environment(tmp_path, options):
    source = tmp_path / "buffer.c"
    source.write_text("""
        extern char *getenv(const char *);
        volatile char buffer[1048576];
        int main(void) {
            char *value = getenv("CHECK");
            return buffer[sizeof(buffer)-1] || !value || *value != 'Y';
        }
    """)
    asm = source.with_suffix(".asm")
    assert main([str(source), "-o", str(asm), *options]) == 0
    image = assemble(asm)
    assert len(image) < 0x100000
    result = run(image, env={"CHECK": "Y"})
    assert result.error is None
    assert result.exit_code == 0


@pytest.mark.parametrize("size", [0x50003, 0xF8004])
def test_dos_and_dpmi_allocate_outside_image(tmp_path, size):
    """Test both sides of the usual PSP address with an unaligned image."""
    asm = tmp_path / "blocks.asm"
    asm.write_text(f"""
        bits 32
        push    regs
        push    0x21
        call    wrapper
        add     esp, 8
        test    eax, eax
        jnz     bad
        movzx   esi, word [regs]
        cmp     esi, {(size + 15) >> 4}
        jb      bad
        mov     ah, 0x62
        int     0x21
        add     bx, 0x100
        cmp     si, bx
        jb      bad
        mov     dword [regs], 0x100
        push    regs
        push    0x31
        call    wrapper
        add     esp, 8
        test    eax, eax
        jnz     bad
        movzx   edi, word [regs]
        cmp     di, [regs + 12]
        jne     bad
        add     esi, 2
        cmp     edi, esi
        jb      bad
        mov     dword [regs], 0x100
        mov     dword [regs + 4], 0xffff
        push    regs
        push    0x31
        call    wrapper
        test    eax, eax
        jz      bad
        mov     ax, 0x4c00
        int     0x21
bad:
        mov     ax, 0x4c01
        int     0x21
wrapper:
        push    ebp
        mov     ebp, esp
        push    esi
        push    edi
        push    ebx
        push    es
        int     0
regs:   dd      0x4800, 2, 0, 0, 0, 0, 0, 0
        times   {size} - ($ - $$) db 0
    """)
    result = run(assemble(asm))
    assert result.error is None
    assert result.exit_code == 0


def test_packet_driver_must_fit_above_psp():
    image = bytes(PKTDRV_HANDLER_LINEAR)
    result = run(image, net=NetworkSimulator())
    assert result.error and "packet driver" in result.error
