"""Put CUDA's math functions where a wheel for NVIDIA's cards holds them: python scripts/libdevice.py

They are LLVM bitcode, the same on every system, from NVIDIA's own package. Its license lets an application ship this
file (the CUDA Toolkit's EULA, attachment A), and THIRD-PARTY-NOTICES.txt says so. It needs pip.
"""

import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PACKAGE = "nvidia-nvvm==13.5.79"
INTO = Path(__file__).resolve().parent.parent / "python/relflow/cuda/nvvm/libdevice/libdevice.10.bc"


def main():
    with tempfile.TemporaryDirectory() as folder:
        fetch = ["download", "-q", "--no-deps", "--only-binary", ":all:", "--platform", "manylinux_2_17_x86_64"]
        subprocess.run([sys.executable, "-m", "pip", *fetch, "-d", folder, PACKAGE], check=True)
        (wheel,) = Path(folder).glob("*.whl")
        with zipfile.ZipFile(wheel) as package:
            (name,) = [name for name in package.namelist() if name.endswith("libdevice.10.bc")]
            INTO.parent.mkdir(parents=True, exist_ok=True)
            INTO.write_bytes(package.read(name))
    print(f"wrote {INTO}: {INTO.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
