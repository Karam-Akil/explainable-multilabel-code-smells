"""DACOSX loader checks against a synthetic dump matching the real schema."""
import os, sys, zipfile, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
from cmes_pipeline.data import parse_sql_dump
from cmes_pipeline.dacos_extended import (
    SourceArchive, build_dacos_extended, _extract_method, granularity_mask, _canon_smell)

LABELS = ["Complex Method", "Long Parameter List", "Multifaceted Abstraction"]
JAVA = """package a.b;
public class Widget {
    private int x;
    public int compute(int a, int b, int c, int d, int e) {
        if (a > b) { return a; }
        return b + c + d + e;
    }
    public void tiny() { x = 1; }
}
"""
ok = fail = 0
def check(cond, msg):
    global ok, fail
    if cond: ok += 1; print("PASS ", msg)
    else:    fail += 1; print("FAIL ", msg)

tmp = tempfile.mkdtemp()
zp = os.path.join(tmp, "files.zip")
with zipfile.ZipFile(zp, "w") as z:
    z.writestr("projA/src/Widget.java", JAVA)
    z.writestr("projB/src/Other.java", JAVA.replace("Widget", "Other"))

arch = SourceArchive(zp)
check(arch.get("projA/src/Widget.java") is not None, "resolve by full path")
check(arch.get("Widget.java") is not None, "resolve by basename")
check(arch.get("Widget") is not None, "resolve by stem")
check(arch.get("nope.java") is None, "unknown ref returns None")

m = _extract_method(JAVA, "compute")
check(m and m.count("{") == m.count("}") and "tiny" not in m, "brace-matched method extraction")
check(_extract_method(JAVA, "nosuch") is None, "missing method returns None")

for raw, want in [("Complex Method", "Complex Method"), ("complexmethod", "Complex Method"),
                  ("long_parameter_list", "Long Parameter List"),
                  ("Multifaceted Abstraction", "Multifaceted Abstraction"), ("junk", None)]:
    check(_canon_smell(raw) == want, f"canonicalise {raw!r}")

# --- real schema: entry(sampleId, votes, smellPresented) + sample(file, smell)
sql = os.path.join(tmp, "DACOSExtended.sql")
open(sql, "w").write("""
CREATE TABLE `sample` (`id` int, `filePath` varchar(500), `className` varchar(200),
  `methodName` varchar(200), `smell` varchar(80)) ENGINE=InnoDB;
INSERT INTO `sample` (`id`,`filePath`,`className`,`methodName`,`smell`) VALUES
(10,'projA/src/Widget.java','Widget','compute','Long Parameter List'),
(11,'projA/src/Widget.java','Widget','tiny','Complex Method'),
(12,'projA/src/Widget.java','Widget',NULL,'Multifaceted Abstraction'),
(13,'projB/src/Other.java','Other','compute','Complex Method'),
(14,'missing/Nope.java','Nope','x','Complex Method');
CREATE TABLE `entry` (`id` int, `sampleId` int, `positiveAnnotations` int,
  `negativeAnnotations` int, `smellPresented` int) ENGINE=InnoDB;
INSERT INTO `entry` (`id`,`sampleId`,`positiveAnnotations`,`negativeAnnotations`,`smellPresented`) VALUES
(1,10,3,0,1),(2,11,0,4,1),(3,12,2,1,1),(4,13,1,3,1),(5,14,5,0,1);
""")
tables = parse_sql_dump(sql)
check(set(tables) >= {"entry", "sample"}, f"parsed tables {sorted(tables)}")
check(len(tables["entry"]) == 5 and len(tables["sample"]) == 5, "row counts")

df = build_dacos_extended(tables, arch, LABELS, vote_threshold=0.5)
check(len(df) == 4, f"4 elements resolved, 1 unresolved dropped (got {len(df)})")

w = df[(df.method_name == "compute") & df.file_path.str.contains("Widget")]
check(float(w["Long Parameter List"].iloc[0]) == 1.0, "3-0 vote -> positive")
t = df[df.method_name == "tiny"]
check(float(t["Complex Method"].iloc[0]) == 0.0, "0-4 vote -> negative")
o = df[(df.method_name == "compute") & df.file_path.str.contains("Other")]
check(float(o["Complex Method"].iloc[0]) == 0.0, "1-3 vote -> negative")

cls = df[df.granularity == "class"]
check(cls["Long Parameter List"].isna().all(), "method label undefined on class elements")
check(float(cls["Multifaceted Abstraction"].iloc[0]) == 1.0, "2-1 vote -> positive")

mask = granularity_mask(df, LABELS)
check(mask.shape == (4, 3) and mask.sum() == 4, f"mask marks {mask.sum()}/12 scoreable")
check(df["project_id"].nunique() == 2, "project ids from path")

# --- alternate schema: smell ids 1-6 on entry
sql2 = os.path.join(tmp, "alt.sql")
open(sql2, "w").write("""
CREATE TABLE `sample` (`id` int, `filePath` varchar(500), `className` varchar(200),
  `methodName` varchar(200)) ENGINE=InnoDB;
INSERT INTO `sample` (`id`,`filePath`,`className`,`methodName`) VALUES
(10,'projA/src/Widget.java','Widget','compute'),
(12,'projA/src/Widget.java','Widget',NULL);
CREATE TABLE `entry` (`id` int, `sampleId` int, `smellPresented` int) ENGINE=InnoDB;
INSERT INTO `entry` (`id`,`sampleId`,`smellPresented`) VALUES (1,10,2),(2,12,4),(3,10,3);
""")
df2 = build_dacos_extended(parse_sql_dump(sql2), arch, LABELS)
check(len(df2) == 2, f"id-encoded dump resolves ({len(df2)} elements)")
r = df2[df2.method_name == "compute"]
check(float(r["Long Parameter List"].iloc[0]) == 1.0, "smell id 2 -> LPL positive")
check(float(df2[df2.granularity == "class"]["Multifaceted Abstraction"].iloc[0]) == 0.0,
      "smell id 4 -> MA negative")


# ============================================================================
# The REAL DACOS schema, as reported by inspect_dacos on the Zenodo dump:
#   sample: id, designite_id, has_smell, is_class, path_to_file, project_name,
#           sample_constraints, smells
#   entry:  id, sampleId, positiveAnnotations, negativeAnnotations, smellPresented
# path_to_file points at a per-sample snippet file, and there is no method-name
# column, so the file content IS the element.
# ============================================================================
tmp2 = tempfile.mkdtemp()
zp2 = os.path.join(tmp2, "files.zip")
SNIP_M = "public int compute(int a, int b, int c, int d, int e) { return a+b+c+d+e; }"
SNIP_C = "public class Widget { private int x; public void tiny() { x = 1; } }"
with zipfile.ZipFile(zp2, "w") as z:
    z.writestr("snippets/1.java", SNIP_M)
    z.writestr("snippets/2.java", SNIP_C)
    z.writestr("snippets/3.java", SNIP_M)
arch2 = SourceArchive(zp2)

sql3 = os.path.join(tmp2, "real.sql")
open(sql3, "w").write("""
CREATE TABLE `sample` (`id` int, `designite_id` int, `has_smell` int, `is_class` int,
  `path_to_file` varchar(500), `project_name` varchar(120),
  `sample_constraints` varchar(80), `smells` varchar(120)) ENGINE=InnoDB;
INSERT INTO `sample` (`id`,`designite_id`,`has_smell`,`is_class`,`path_to_file`,`project_name`,`sample_constraints`,`smells`) VALUES
(101,9,1,0,'snippets/1.java','alpha','none','Long Parameter List'),
(102,9,0,1,'snippets/2.java','beta','none','Multifaceted Abstraction'),
(103,9,1,0,'snippets/3.java','alpha','none','Complex Method'),
(104,9,1,0,'snippets/missing.java','gamma','none','Complex Method');
CREATE TABLE `entry` (`id` int, `sampleId` int, `positiveAnnotations` int,
  `negativeAnnotations` int, `smellPresented` int) ENGINE=InnoDB;
INSERT INTO `entry` (`id`,`sampleId`,`positiveAnnotations`,`negativeAnnotations`,`smellPresented`) VALUES
(1,101,0,0,2),(2,102,0,0,4),(3,103,0,0,3),(4,104,0,0,6);
""")
t3 = parse_sql_dump(sql3)
check(set(t3) >= {"entry", "sample"}, "real-schema dump parses")

d3 = build_dacos_extended(t3, arch2, LABELS)
check(len(d3) == 3, f"3 of 4 resolve, 1 missing snippet dropped (got {len(d3)})")
check(set(d3["project_id"]) == {"alpha", "beta"}, "project_name used, not path prefix")

lpl = d3[d3.file_path.str.endswith("1.java")]
check(float(lpl["Long Parameter List"].iloc[0]) == 1.0, "smellPresented 2 -> LPL positive")
check(lpl["granularity"].iloc[0] == "method", "is_class=0 -> method")
check(lpl["code"].iloc[0].strip() == SNIP_M, "snippet file used verbatim, no extraction")

ma = d3[d3.file_path.str.endswith("2.java")]
check(float(ma["Multifaceted Abstraction"].iloc[0]) == 0.0, "smellPresented 4 -> MA negative")
check(ma["granularity"].iloc[0] == "class", "is_class=1 -> class")
check(ma["Complex Method"].isna().all(), "method labels undefined on class element")

cm = d3[d3.file_path.str.endswith("3.java")]
check(float(cm["Complex Method"].iloc[0]) == 1.0, "smellPresented 3 -> CM positive")

m3 = granularity_mask(d3, LABELS)
check(m3.sum() == 3, f"one scoreable cell per element (got {m3.sum()})")


print("\n" + "=" * 60)
print(f"passed {ok}   failed {fail}")
print("=" * 60)
sys.exit(1 if fail else 0)
