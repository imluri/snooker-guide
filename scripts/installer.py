"""Package the portable Windows x64 app as a per-user MSI using WiX 3.14."""

import argparse
import re
import subprocess
from pathlib import Path
from uuid import UUID, uuid5
from xml.etree import ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
NAME = "Snooker Guide"
EXE = "SnookerGuide.exe"
UPGRADE_CODE = UUID("5ac8ae59-c337-4cbe-97af-648f268b951d")


def msi_version(value: str) -> str:
    """MSI compares only three numeric fields during major upgrades."""
    if re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,5}", value):
        major, minor, build = map(int, value.split("."))
        if major <= 255 and minor <= 255 and build <= 65535:
            return f"{major}.{minor}.{build}"
    raise argparse.ArgumentTypeError("Expected major.minor.build, maximum 255.255.65535")


def write_license(path: Path) -> None:
    text = (ROOT / "LICENSE").read_text(encoding="ascii").strip()
    text = re.sub(r"([\\{}])", r"\\\1", text)
    paragraphs = [part.replace("\n", " ") for part in text.split("\n\n")]
    path.write_text(
        r"{\rtf1\ansi{\fonttbl{\f0 Segoe UI;}}\f0\fs18 "
        + r"\par\par ".join(paragraphs) + "}",
        encoding="ascii",
    )


def add_payload(product: ET.Element, app: Path) -> None:
    """Use one stable component per installed file, keyed in the user's hive."""
    target = ET.SubElement(product, "Directory", Id="TARGETDIR", Name="SourceDir")
    for folder in ("ProgramMenuFolder", "DesktopFolder"):
        ET.SubElement(target, "Directory", Id=folder)
    local = ET.SubElement(target, "Directory", Id="LocalAppDataFolder")
    install = ET.SubElement(local, "Directory", Id="INSTALLFOLDER", Name=NAME)
    feature = ET.SubElement(product, "Feature", Id="Main", Title=NAME, Level="1")
    directories = {Path(): install}

    # Directory and component identities depend only on the install path.
    # Rebuilding on another computer or upgrading must preserve these IDs.
    for source in sorted(app.rglob("*")):
        relative = source.relative_to(app)
        parent = directories[relative.parent]
        identity = uuid5(UPGRADE_CODE, relative.as_posix().casefold())
        if source.is_dir():
            directories[relative] = ET.SubElement(
                parent, "Directory", Id="D" + identity.hex, Name=source.name
            )
            continue
        component_id = "C" + identity.hex
        component = ET.SubElement(parent, "Component", Id=component_id, Guid=str(identity))
        ET.SubElement(feature, "ComponentRef", Id=component_id)
        ET.SubElement(
            component, "RegistryValue", Root="HKCU", Key=r"Software\imluri\Snooker Guide\Installer",
            Name=relative.as_posix(), Type="integer", Value="1", KeyPath="yes",
        )
        file_id = "F" + identity.hex
        ET.SubElement(component, "File", Id=file_id, Source=str(source))
        if relative == Path(EXE):
            main = component
            for folder in ("ProgramMenuFolder", "DesktopFolder"):
                ET.SubElement(
                    component, "Shortcut", Id="Launch" + folder, Directory=folder, Name=NAME,
                    Target=f"[#{file_id}]", WorkingDirectory="INSTALLFOLDER", Icon="Guide.ico",
                )
    # RemoveFolder only removes empty folders. Preserve any user-added content.
    for directory in directories.values():
        key = directory.attrib["Id"]
        ET.SubElement(main, "RemoveFolder", Id="Remove" + key, Directory=key, On="uninstall")


def build(wix: Path, app: Path, out: Path, version: str) -> None:
    if not (app / EXE).is_file() or not (app / "_internal").is_dir():
        raise SystemExit(f"Build the portable app first. No complete bundle at {app}")
    if out == app or out.is_relative_to(app):
        raise SystemExit("Choose an output directory outside the app bundle.")
    work = out / "build" / "installer"
    work.mkdir(parents=True, exist_ok=True)
    license_rtf = work / "License.rtf"
    write_license(license_rtf)
    root = ET.Element("Wix", xmlns="http://schemas.microsoft.com/wix/2006/wi")
    product = ET.SubElement(
        root, "Product", Name=NAME, Manufacturer="imluri", Language="1033",
        Id=str(uuid5(UPGRADE_CODE, "product/" + version)), UpgradeCode=str(UPGRADE_CODE),
        Version=version,
    )
    ET.SubElement(
        product, "Package", InstallerVersion="500", Compressed="yes",
        InstallScope="perUser", InstallPrivileges="limited",
    )
    ET.SubElement(
        product, "MajorUpgrade", Schedule="afterInstallInitialize",
        DowngradeErrorMessage="A newer version of Snooker Guide is already installed.",
    )
    ET.SubElement(product, "Media", Id="1", Cabinet="SnookerGuide.cab", EmbedCab="yes")
    ET.SubElement(product, "Icon", Id="Guide.ico", SourceFile=str(ROOT / "assets" / "guide.ico"))
    ET.SubElement(product, "Property", Id="ARPPRODUCTICON", Value="Guide.ico")
    ET.SubElement(product, "UIRef", Id="WixUI_Minimal")
    ET.SubElement(product, "WixVariable", Id="WixUILicenseRtf", Value=str(license_rtf))
    add_payload(product, app)

    source = work / "SnookerGuide.wxs"
    obj = source.with_suffix(".wixobj")
    msi = out / f"SnookerGuide-{version}-windows-x64.msi"
    ET.indent(root)
    ET.ElementTree(root).write(source, encoding="utf-8", xml_declaration=True)
    subprocess.run(
        [wix / "candle.exe", "-nologo", "-arch", "x64", "-out", obj, source],
        cwd=work, check=True,
    )
    subprocess.run(
        [wix / "light.exe", "-nologo", "-ext", wix / "WixUIExtension.dll",
         "-spdb", "-out", msi, obj],
        cwd=work, check=True,
    )
    print(f"Built {msi}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wix", type=Path, required=True, help="WiX 3.14 bin directory")
    parser.add_argument("--app", type=Path, default=ROOT / "dist" / "SnookerGuide")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    parser.add_argument("--version", type=msi_version, required=True)
    args = parser.parse_args()
    build(args.wix.resolve(), args.app.resolve(), args.out.resolve(), args.version)
