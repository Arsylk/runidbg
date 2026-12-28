#!/usr/bin/env python3
"""Writes src/jni/binder_methods.txt.gz, the methods of Android's Binder proxies by API level.

  framework_methods.py <dir>   with <api>.csv for 31, 33, 34, 35 and 36: the member lists of
                               https://dl.google.com/developers/android/<sc|tm|udc|vic|baklava>/non-sdk/hiddenapi-flags.csv

They list every member of the boot class path, hidden ones included. API 32 has the interfaces of 31.
A line without indentation names an interface; below it, per method, the levels that have it as a
bit mask (hex) and its name with the descriptor.
"""
import collections, gzip, os, sys
APIS = [31, 33, 34, 35, 36]
PROXY = "$Stub$Proxy"
classes = collections.defaultdict(lambda: collections.defaultdict(int))
for bit, api in enumerate(APIS):
    for line in open(os.path.join(sys.argv[1], f"{api}.csv"), encoding="utf-8"):
        cls, _, member = line.split(",", 1)[0].strip().partition(";->")
        if "(" in member and cls.endswith(PROXY):
            classes[cls[1 : -len(PROXY)]][member] |= 1 << bit
out = []
for cls in sorted(classes):
    out.append(cls)
    out += [f" {mask:x} {member}" for member, mask in sorted(classes[cls].items())]
path = os.path.join(os.path.dirname(__file__), "../src/jni/binder_methods.txt.gz")
with open(path, "wb") as raw, gzip.GzipFile("", "wb", 9, raw, 0) as f:
    f.write(("\n".join(out) + "\n").encode())
print(len(classes), "interfaces,", len(out) - len(classes), "methods,", os.path.getsize(path), "bytes")
