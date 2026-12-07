#!/usr/bin/env python3
"""Combine independently built Symmetrix variants into one wheel."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath


DESCRIPTOR = re.compile(r"(?:^|/)symmetrix/(_symmetrix_[A-Za-z_][A-Za-z0-9_]*)\.json$")


def _read_wheel(path):
    with zipfile.ZipFile(path) as archive:
        return {
            name: (archive.getinfo(name), archive.read(name))
            for name in archive.namelist()
        }


def _single_file(entries, suffix):
    matches = [name for name in entries if name.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"expected one {suffix} entry, found {matches!r}")
    return matches[0]


def _identity(entries):
    metadata_name = _single_file(entries, ".dist-info/METADATA")
    wheel_name = _single_file(entries, ".dist-info/WHEEL")
    metadata = Parser().parsestr(entries[metadata_name][1].decode())
    wheel = Parser().parsestr(entries[wheel_name][1].decode())
    return (
        metadata["Name"],
        metadata["Version"],
        tuple(sorted(wheel.get_all("Tag", []))),
    )


def _variants(entries):
    variants = {}
    for descriptor_path, (_, data) in entries.items():
        match = DESCRIPTOR.search(descriptor_path)
        if not match:
            continue
        descriptor = json.loads(data)
        architecture = descriptor["architecture"]
        module = descriptor["module"]
        if module != match.group(1) or module != f"_symmetrix_{architecture}":
            raise ValueError(f"inconsistent descriptor {descriptor_path}")

        package_dir = str(PurePosixPath(descriptor_path).parent)
        prefix = f"{package_dir}/{module}."
        extensions = [
            name
            for name in entries
            if name.startswith(prefix) and name.endswith((".so", ".pyd", ".dylib"))
        ]
        if len(extensions) != 1:
            raise ValueError(
                f"expected one extension for architecture {architecture!r}, "
                f"found {extensions!r}"
            )
        variants[architecture] = (descriptor_path, extensions[0], descriptor)
    if not variants:
        raise ValueError("wheel contains no Symmetrix architecture descriptor")
    return variants


def _record_line(name, data):
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return name, f"sha256={encoded}", str(len(data))


def assemble(wheels, output_dir, default=None):
    base_path = wheels[0]
    combined = _read_wheel(base_path)
    identity = _identity(combined)
    variants = _variants(combined)

    record_path = _single_file(combined, ".dist-info/RECORD")
    for name in list(combined):
        if name == record_path or name.endswith(("RECORD.jws", "RECORD.p7s")):
            del combined[name]

    for path in wheels[1:]:
        entries = _read_wheel(path)
        if _identity(entries) != identity:
            raise ValueError(
                f"wheel {path} has different name, version, or compatibility tags"
            )
        for architecture, variant in _variants(entries).items():
            if architecture in variants:
                raise ValueError(f"duplicate architecture {architecture!r}")
            descriptor_path, extension_path, descriptor = variant
            combined[descriptor_path] = entries[descriptor_path]
            combined[extension_path] = entries[extension_path]
            variants[architecture] = variant

    architectures = sorted(variants)
    if default is None:
        default = "cpu" if "cpu" in variants else architectures[0]
    if default not in variants:
        raise ValueError(
            f"default architecture {default!r} is unavailable; choose from {architectures!r}"
        )

    first_descriptor = next(iter(variants.values()))[0]
    package_dir = str(PurePosixPath(first_descriptor).parent)
    manifest_path = f"{package_dir}/architectures.json"
    manifest = (
        json.dumps(
            {"default": default, "architectures": architectures}, indent=2
        ).encode()
        + b"\n"
    )
    manifest_info = zipfile.ZipInfo(manifest_path)
    manifest_info.compress_type = zipfile.ZIP_DEFLATED
    combined[manifest_path] = (manifest_info, manifest)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / base_path.name
    if output_path.resolve() in {path.resolve() for path in wheels}:
        raise ValueError("output wheel would overwrite an input wheel")

    record_rows = [
        _record_line(name, data) for name, (_, data) in sorted(combined.items())
    ]
    record_rows.append((record_path, "", ""))
    record_buffer = io.StringIO(newline="")
    csv.writer(record_buffer, lineterminator="\n").writerows(record_rows)
    record_data = record_buffer.getvalue().encode()
    record_info = zipfile.ZipInfo(record_path)
    record_info.compress_type = zipfile.ZIP_DEFLATED
    combined[record_path] = (record_info, record_data)

    with zipfile.ZipFile(output_path, "w") as output:
        for name, (info, data) in sorted(combined.items()):
            output.writestr(info, data)
    return output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", type=Path, nargs="+", help="wheel files to be merged")
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        required=True,
        help="Directory for output wheel",
    )
    parser.add_argument(
        "--default-architecture",
        "-d",
        help="Default architecture to fall back to at runtime if none specified",
    )
    args = parser.parse_args()
    output = assemble(args.wheels, args.output_dir, args.default_architecture)
    print(output)


if __name__ == "__main__":
    main()
