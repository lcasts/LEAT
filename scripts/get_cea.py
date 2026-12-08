"""Download the open-source NASA CEA used by LEAT (cea_backend = "open").

Usage (from the LEAT folder):  python scripts/get_cea.py

Downloads the command line program and its thermo.lib / trans.lib of NASA CEA v3.3.4
from https://github.com/nasa/cea/releases/tag/v3.3.4 into NASA_CEA/open/ and checks
the SHA-256 checksums of the release. NASA CEA is licensed under the Apache License 2.0
(LICENSE.txt and NOTICE.txt are downloaded alongside).
"""
import hashlib
import os
import platform
import stat
import sys
import urllib.request

VERSION = "3.3.4"
RELEASE_URL = f"https://github.com/nasa/cea/releases/download/v{VERSION}/"
SOURCE_URL = f"https://raw.githubusercontent.com/nasa/cea/v{VERSION}/"
TARGET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "NASA_CEA", "open")

# Release asset prefix per platform and SHA-256 of the assets (SHA256SUMS.txt of v3.3.4)
PLATFORMS = {
    ("Windows", "AMD64"): ("cea-cli-windows-amd64-gfortran", ".exe"),
    ("Linux", "x86_64"): ("cea-cli-linux-x86_64-gfortran", ""),
    ("Linux", "aarch64"): ("cea-cli-linux-aarch64-gfortran", ""),
    ("Darwin", "arm64"): ("cea-cli-macos-arm64-gfortran", ""),
    ("Darwin", "x86_64"): ("cea-cli-macos-x86_64-gfortran", ""),
}
SHA256 = {
    "cea-cli-windows-amd64-gfortran__source__cea.exe": "012f90ee625136723edf3a3d4cd92b4e59666bf176cc73910f7417a8780e1910",
    "cea-cli-windows-amd64-gfortran__thermo.lib": "93ae62dbe49108a4d88992442c55a2d66587eb8813fb39430be3f2bdb5651116",
    "cea-cli-windows-amd64-gfortran__trans.lib": "c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111",
    "cea-cli-linux-x86_64-gfortran__source__cea": "ca616e949d74246acbc7638b481ff62f35f344d9ff4450b6efc5eabc4352efb7",
    "cea-cli-linux-x86_64-gfortran__thermo.lib": "93ae62dbe49108a4d88992442c55a2d66587eb8813fb39430be3f2bdb5651116",
    "cea-cli-linux-x86_64-gfortran__trans.lib": "c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111",
    "cea-cli-linux-aarch64-gfortran__source__cea": "2c9ef32ed5fe72d2c0867436b8443dc134757bd87981337ea0c8ea433252aa37",
    "cea-cli-linux-aarch64-gfortran__thermo.lib": "dab359a56d3001c6d2c320aaf5eee9c2dc4069cb74ad0c7e36ecd1f61d905e7d",
    "cea-cli-linux-aarch64-gfortran__trans.lib": "c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111",
    "cea-cli-macos-arm64-gfortran__source__cea": "c93791ba04bdc663589c9e11bb5efb829925d858a573cdb828335b37761503ce",
    "cea-cli-macos-arm64-gfortran__thermo.lib": "dab359a56d3001c6d2c320aaf5eee9c2dc4069cb74ad0c7e36ecd1f61d905e7d",
    "cea-cli-macos-arm64-gfortran__trans.lib": "c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111",
    "cea-cli-macos-x86_64-gfortran__source__cea": "6104e198e4efa01502474e188b2aa4faaf14edef531a624b6cf7a8ec8d8dd0ad",
    "cea-cli-macos-x86_64-gfortran__thermo.lib": "93ae62dbe49108a4d88992442c55a2d66587eb8813fb39430be3f2bdb5651116",
    "cea-cli-macos-x86_64-gfortran__trans.lib": "c203d9330746405e1b57008cd697354745ab991694b4ca11ed556b18cb834111",
}


def download(url, path, sha256=None):
    with urllib.request.urlopen(url) as response:
        data = response.read()
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise RuntimeError(f"Checksum mismatch for {url}")
    with open(path, "wb") as file:
        file.write(data)


def main():
    key = (platform.system(), platform.machine())
    if key not in PLATFORMS:
        sys.exit(f"No NASA CEA v{VERSION} release build for {key}. Build it from source "
                 f"(https://github.com/nasa/cea) and put cea, thermo.lib and trans.lib into {TARGET}.")
    prefix, suffix = PLATFORMS[key]
    os.makedirs(TARGET, exist_ok=True)

    files = {
        f"{prefix}__source__cea{suffix}": f"cea{suffix}",
        f"{prefix}__thermo.lib": "thermo.lib",
        f"{prefix}__trans.lib": "trans.lib",
    }
    for asset, name in files.items():
        print(f"Downloading {asset} -> {os.path.join(TARGET, name)}")
        download(RELEASE_URL + asset, os.path.join(TARGET, name), SHA256[asset])
    for name in ("LICENSE.txt", "NOTICE.txt"):
        download(SOURCE_URL + name, os.path.join(TARGET, name))

    executable = os.path.join(TARGET, f"cea{suffix}")
    os.chmod(executable, os.stat(executable).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print(f"NASA CEA v{VERSION} installed in {TARGET} (cea_backend = \"open\").")


if __name__ == "__main__":
    main()
