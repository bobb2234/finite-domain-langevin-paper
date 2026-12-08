#!/usr/bin/env python3
"""Phase 22 build step 3: normalize every page MediaBox to exact A4.

Chrome's Page.printToPDF quantizes the page box to 1/300 inch (0.24 pt), so a
requested 210 x 297 mm (595.27559 x 841.88976 pt) becomes 595.91998 x 841.91998 pt,
i.e. 210.236 x 297.011 mm. Exact A4 therefore cannot be produced by the printer
itself. This step rewrites the page box in place.

The replacement strings have exactly the same byte length as the originals, so no
xref offset changes and the file stays structurally valid. Page content streams are
untouched; only the MediaBox numbers change (the difference is 0.64 pt of right and
0.03 pt of bottom margin, far inside the 20 mm / 22 mm print margins).
"""
import re
import sys

PDF = sys.argv[1] if len(sys.argv) > 1 else "../FINAL_MANUSCRIPT.pdf"
OLD = b"595.91998 841.91998"
NEW = b"595.27559 841.88976"  # 210 mm x 297 mm in points (72/25.4)
W_PT, H_PT = 595.2755905511812, 841.8897637795276

assert len(OLD) == len(NEW), "replacement must preserve byte length"

with open(PDF, "rb") as f:
    data = f.read()

n = data.count(OLD)
assert n > 0, "expected page-size token not found"
data = data.replace(OLD, NEW)

with open(PDF, "wb") as f:
    f.write(data)

# --- structural verification: classic xref must still resolve to every object ---
m = list(re.finditer(rb"startxref\s+(\d+)\s+%%EOF\s*$", data))
assert m, "startxref not found"
xref_off = int(m[-1].group(1))
assert data[xref_off:xref_off + 4] == b"xref", "startxref does not point at an xref table"
hdr = re.match(rb"xref\s+(\d+)\s+(\d+)\s*\n", data[xref_off:])
assert hdr, "malformed xref header"
first, count = int(hdr.group(1)), int(hdr.group(2))
pos = xref_off + hdr.end()
bad = 0
for i in range(count):
    entry = data[pos:pos + 20]
    pos += 20
    fields = entry.split()
    if len(fields) >= 3 and fields[2] == b"n":
        off = int(fields[0])
        objnum = first + i
        expect = ("%d 0 obj" % objnum).encode()
        if not data[off:off + 24].startswith(expect):
            bad += 1
assert bad == 0, "%d xref entries point at the wrong object" % bad

boxes = re.findall(rb"/MediaBox\s*\[([^\]]*)\]", data)
sizes = sorted(set(boxes))
assert all(b.startswith(b"0 0 " + NEW) for b in boxes), "unexpected MediaBox remaining"
print("patched MediaBox occurrences:", n)
print("xref entries verified:", count, "(first object", first, ") bad:", bad)
print("MediaBox now: 0 0 %s %s" % (NEW.decode().split()[0], NEW.decode().split()[1]))
print("mm: %.6f x %.6f" % (W_PT * 25.4 / 72, H_PT * 25.4 / 72))
print("file size:", len(data))
