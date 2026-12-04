#!/usr/bin/env python3
"""Tests for tools/check.py check 10 (stack) and the per-mod budget. Standard library only:
python3 -m unittest discover -s tools -p 'test_*.py'

The fixture is a three-mod series on one base file, each mod stacked on the one before. Its caps are set from the
first mod alone, so the full series crosses every stack cap; the first mod alone crosses none."""
import contextlib, io, json, os, shutil, sys, tempfile, unittest, warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check as c  # noqa: E402

BASE = "".join(f"line{i}\n" for i in range(1, 11))
# 01 adds A after line2; 02 adds B after A (A is its context: stacked, depends on 01); 03 adds C after B (depends on 02)
PATCHES = {
    "01-a.patch": "--- a/src/f.c\n+++ b/src/f.c\n@@ -2,2 +2,3 @@ int run(void)\n line2\n+A\n line3\n",
    "02-b.patch": "--- a/src/f.c\n+++ b/src/f.c\n@@ -3,2 +3,3 @@ int run(void)\n A\n+B\n line3\n",
    "03-c.patch": "--- a/src/f.c\n+++ b/src/f.c\n@@ -4,2 +4,3 @@ int run(void)\n B\n+C\n line3\n",
}
DEPS = {"a": [], "b": ["a"], "c": ["b"]}


def row(name, patch, added=1, budget=1):
    return {"name": name, "title": f"mod {name}", "patch": f"patches/{patch}", "engine": "eng", "base": "1.0",
            "switch": None, "switch_null_why": "fixture", "check": None, "marker": name.upper(), "files": ["src/f.c"],
            "lines": {"added": added, "removed": 0}, "budget": {"added": budget, "removed": 0},
            "depends_on": {"apply": DEPS[name], "run": []}, "static": {"hunks_removing_stock_lines": 0},
            "output": {"label": "untested", "evidence": {"numbers": "fixture"}},
            "rule_exceptions": [{"rule": "check", "why": "fixture"}, {"rule": "switch", "why": "fixture"}]}


def budget_for(spec_mods, folder, date="2026-11-18"):
    vals, _ = c.stack_values({"mods": spec_mods}, folder)
    n = len(spec_mods)
    return {"schema": "arkey_ie_mods.stack_budget.v1", "about": "fixture", "margin_rule": "one mod",
            "caps": {k: {"cap": c.stack_margin(v, n), "set": {"measured": v, "mods": n, "date": date}, "raised": []}
                     for k, v in vals.items()}}


def write(path, text):
    with open(path, "w") as fh:
        fh.write(text)


class Fixture(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", ResourceWarning)  # check.py reads files with bare open(), as it always has
        self.tmp = tempfile.mkdtemp(prefix="stack_test_")
        self.base = os.path.join(self.tmp, "base")
        self.folder = os.path.join(self.tmp, "engines", "eng", "1.0")
        os.makedirs(os.path.join(self.base, "src"))
        os.makedirs(os.path.join(self.folder, "patches"))
        write(os.path.join(self.base, "src", "f.c"), BASE)
        for n, t in PATCHES.items():
            write(os.path.join(self.folder, "patches", n), t)
        self.mods = [row(n, p) for n, p in zip("abc", PATCHES)]
        c.fails.clear()
        c.skips.clear()

    def tearDown(self):
        shutil.rmtree(self.tmp)
        c.fails.clear()
        c.skips.clear()

    def write_budget(self, sb):
        write(os.path.join(self.folder, "stack_budget.json"), json.dumps(sb))
    def stack(self, mods, head="committed", base=None):
        head = budget_for(self.mods[:1], self.folder) if head == "committed" else head
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.check_stack(self.folder, {"mods": mods}, base, head)
        return out.getvalue(), list(c.fails)


class Measure(Fixture):
    def test_values(self):
        for base in (None, self.base):
            vals, why = c.stack_values({"mods": self.mods}, self.folder, base)
            self.assertEqual(vals, {"total_lines": 3, "mods_per_file": 3, "overlap_hunks_per_file": 2, "depth": 3, "stacked_hunks": 2})
            self.assertEqual(why["chain"], ["a", "b", "c"])
            self.assertEqual(why["problems"], [])

    def test_offset_placement(self):
        # 02 says line 1, but its context (A, line3) is at line 3 once 01 applied: placed by text, like git apply
        write(os.path.join(self.folder, "patches", "02-b.patch"), 
            "--- a/src/f.c\n+++ b/src/f.c\n@@ -1,2 +1,3 @@ int run(void)\n A\n+B\n line3\n")
        vals, why = c.stack_values({"mods": self.mods}, self.folder, self.base)
        self.assertEqual(vals["stacked_hunks"], 2)
        self.assertEqual(why["problems"], [])

    def test_unplaceable_hunk_is_a_problem(self):
        write(os.path.join(self.folder, "patches", "03-c.patch"), 
            "--- a/src/f.c\n+++ b/src/f.c\n@@ -4,2 +4,3 @@\n nosuchline\n+C\n line3\n")
        _, why = c.stack_values({"mods": self.mods}, self.folder, self.base)
        self.assertTrue(why["problems"])

    def test_removed_line_starting_with_dashes_is_body(self):
        p = os.path.join(self.tmp, "x.patch")
        write(p, "--- a/g.sql\n+++ b/g.sql\n@@ -1,2 +1,1 @@\n-- old\n keep\n")
        (f, hs), = c.hunks(p)
        self.assertEqual(f, "g.sql")
        self.assertEqual(hs[0][5], [("-", "- old"), (" ", "keep")])

    def test_no_newline_marker_and_stripped_blank_context(self):
        p = os.path.join(self.tmp, "x.patch")
        write(p, "--- a/g.c\n+++ b/g.c\n@@ -1,3 +1,3 @@\n keep\n\n-old\n\\ No newline at end of file\n+new\n")
        (f, hs), = c.hunks(p)
        self.assertEqual(hs[0][5], [(" ", "keep"), (" ", ""), ("-", "old"), ("+", "new")])

    def test_deleted_file_and_several_files(self):
        p = os.path.join(self.tmp, "x.patch")
        write(p, "--- a/old.c\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-x\n-y\n"
                 "--- /dev/null\n+++ b/new.c\n@@ -0,0 +1,2 @@\n+x\n+y\n")
        self.assertEqual([f for f, _ in c.hunks(p)], ["old.c", "new.c"])

    def test_margin_formula(self):
        self.assertEqual(c.stack_margin(3513, 19), 3513 + 185)
        self.assertEqual(c.stack_margin(2, 19), 3)
        self.assertEqual(c.stack_margin(0, 6), 0)


class Caps(Fixture):
    def test_within_caps_passes_and_prints_summary(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        out, fails = self.stack(self.mods[:1], head=None)
        self.assertEqual(fails, [])
        self.assertIn("stack health", out)
        self.assertIn("hot spot  src/f.c", out)
        self.assertIn("headroom", out)

    def test_fixture_crosses_every_cap(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        _, fails = self.stack(self.mods)
        for name in c.STACK_METRICS:
            hit = [f for f in fails if f.startswith(f"stack   {name} ")]
            self.assertEqual(len(hit), 1, name)
            self.assertIn("> cap", hit[0])
            self.assertIn("Suggested refactor", hit[0])
            self.assertIn("Owner-approved YYYY-MM-DD", hit[0])

    def test_total_lines(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        _, fails = self.stack(self.mods)
        self.assertTrue(any(f.startswith("stack   total_lines 3 > cap 2") for f in fails))

    def test_hot_spot_names_file_function_and_mods(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        _, fails = self.stack(self.mods)
        f = next(f for f in fails if f.startswith("stack   mods_per_file"))
        self.assertIn("refactor: 3 mods patch src/f.c (a, b, c)", f)
        self.assertIn("3 mods patch src/f.c/int run(void)", f)
        self.assertIn("introduce an extension point", f)
        f = next(f for f in fails if f.startswith("stack   overlap_hunks_per_file"))
        self.assertIn("2 overlapping hunks in src/f.c", f)

    def test_depth(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        _, fails = self.stack(self.mods)
        f = next(f for f in fails if f.startswith("stack   depth"))
        self.assertIn("depth 3 > cap 2", f)
        self.assertIn("c -> b -> a", f)

    def test_rebase_fragility(self):
        self.write_budget(budget_for(self.mods[:1], self.folder))
        _, fails = self.stack(self.mods)
        f = next(f for f in fails if f.startswith("stack   stacked_hunks"))
        self.assertIn("b on a at src/f.c/int run(void)", f)
        self.assertIn("c on b", f)

    def test_missing_budget_file_fails_with_derived_caps(self):
        _, fails = self.stack(self.mods, head=None)
        self.assertTrue(any("stack_budget.json missing" in f and "total_lines 3 -> 4" in f for f in fails))

    def test_hand_picked_cap_fails(self):
        sb = budget_for(self.mods, self.folder)
        sb["caps"]["total_lines"]["cap"] = 100
        self.write_budget(sb)
        _, fails = self.stack(self.mods, head=None)
        self.assertTrue(any("total_lines: cap 100 is not the derived or last raised value 4" in f for f in fails))


class Raises(Fixture):
    def raise_to(self, **kw):
        sb = budget_for(self.mods[:1], self.folder)
        r = {"from": 2, "to": 3, "measured": 3, "why": "02 and 03 reviewed, cut to one line each", "date": "2026-11-18",
             "approved": "Owner-approved 2026-11-18"}
        r.update(kw)
        sb["caps"]["total_lines"]["raised"].append({k: v for k, v in r.items() if v is not None})
        sb["caps"]["total_lines"]["cap"] = r["to"]
        self.write_budget(sb)
        return sb

    def test_owner_approved_raise_to_measured_clears_the_cap(self):
        self.raise_to()
        _, fails = self.stack(self.mods)
        self.assertFalse(any(f.startswith("stack   total_lines") or "total_lines:" in f for f in fails))

    def test_raise_without_owner_approval_fails(self):
        self.raise_to(approved="approved by me")
        _, fails = self.stack(self.mods)
        self.assertTrue(any("is not 'Owner-approved YYYY-MM-DD'" in f for f in fails))

    def test_raise_without_why_fails(self):
        self.raise_to(why=None)
        _, fails = self.stack(self.mods)
        self.assertTrue(any("missing ['why']" in f for f in fails))

    def test_raise_must_be_todays_value(self):
        self.raise_to(to=999, measured=999)
        _, fails = self.stack(self.mods)
        self.assertTrue(any("new raise measured 999 is not today's value 3" in f for f in fails))

    def test_made_up_set_fails(self):
        sb = budget_for(self.mods, self.folder)
        sb["caps"]["depth"].update({"cap": 100, "set": {"measured": 50, "mods": 1, "date": "2026-11-18"}})
        self.write_budget(sb)
        _, fails = self.stack(self.mods, head=None)
        self.assertTrue(any("depth: set {measured 50, mods 1} is new against HEAD and is not today's measurement" in f for f in fails))

    def test_raise_must_be_the_measured_value(self):
        self.raise_to(to=10, measured=3)
        _, fails = self.stack(self.mods)
        self.assertTrue(any("raise to 10 is not its measured value 3" in f for f in fails))

    def test_raise_from_must_be_the_previous_cap(self):
        self.raise_to(**{"from": 1})
        _, fails = self.stack(self.mods)
        self.assertTrue(any("raise from 1, the cap before it is 2" in f for f in fails))

    def test_cap_up_against_head_needs_a_new_raise(self):
        self.write_budget(budget_for(self.mods, self.folder))  # re-derived from today's series: a silent raise
        _, fails = self.stack(self.mods)
        self.assertTrue(any("against HEAD without a new Owner-approved raise" in f for f in fails))

    def test_bad_json_is_a_failure(self):
        write(os.path.join(self.folder, "stack_budget.json"), "{")
        _, fails = self.stack(self.mods)
        self.assertTrue(any("is not JSON" in f for f in fails))

    def test_raises_are_append_only_against_head(self):
        head = self.raise_to()
        sb = budget_for(self.mods[:1], self.folder)
        sb["caps"]["total_lines"]["cap"] = 2
        self.write_budget(sb)
        _, fails = self.stack(self.mods[:1], head=head)
        self.assertTrue(any("append-only against HEAD" in f for f in fails))


class FillCounts(Fixture):
    """--write fills a patch row's files, lines and stock-line hunks from the patch; budgets are left to budget_raised."""

    def spec(self, modules=None, mods=None):
        spec = {"engine": "eng", "version": "1.0", "modules": modules or [], "mods": mods or []}
        write(os.path.join(self.folder, "mods.json"), json.dumps(spec))

    def load(self):
        return json.load(open(os.path.join(self.folder, "mods.json")))

    def test_module_row_counts_come_from_its_patch(self):
        write(os.path.join(self.folder, "patches", "m.patch"),
              "--- a/src/f.c\n+++ b/src/f.c\n@@ -2,2 +2,3 @@\n line2\n-line3\n+X\n+Y\n"
              "--- /dev/null\n+++ b/src/g.c\n@@ -0,0 +1 @@\n+Z\n")
        self.spec(modules=[{"name": "m", "patch": "patches/m.patch", "files": [], "lines": {"added": 0, "removed": 0},
                            "budget": {"added": 9, "removed": 9}, "static": {"hunks_removing_stock_lines": 0}}])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.fill_counts(self.folder), ["m"])
        m = self.load()["modules"][0]
        self.assertEqual(m["files"], ["src/f.c", "src/g.c"])
        self.assertEqual(m["lines"], {"added": 3, "removed": 1})
        self.assertEqual(m["static"]["hunks_removing_stock_lines"], 1)
        self.assertEqual(m["budget"], {"added": 9, "removed": 9})

    def test_rows_of_a_module_and_correct_rows_are_left_alone(self):
        good = row("a", "01-a.patch")
        feature = {"name": "f", "module": "m"}
        self.spec(mods=[good, feature])
        before = open(os.path.join(self.folder, "mods.json")).read()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(c.fill_counts(self.folder), [])
        self.assertEqual(open(os.path.join(self.folder, "mods.json")).read(), before)


class PerMod(Fixture):
    """rule 5: the per-mod budget (check 4) still runs beside the stack caps, through check_folder."""

    def run_folder(self, mods):
        spec = {"schema": "x", "engine": "eng", "version": "1.0", "base": {"kind": "git_commit", "commit": "0" * 40},
                "about": "fixture", "budget_rule": "measured", "mods": mods, "parked": [], "archived": [],
                "tested_trees_none": {"why": "fixture"}}
        write(os.path.join(self.folder, "mods.json"), json.dumps(spec))
        reg = {"engines": {"eng": {}}, "appliers": {"git_apply": {"implemented": True}},
               "lint": {"model_name_regex": "zzzmodel", "private_regex": "zzzprivate"}}
        erow = {"applier": "git_apply", "base_identity": {"kind": "git_commit"}, "switch_kinds": {},
                "switch_literal_regex": "\"(ZZZ_[A-Z]+)\"", "env_read_regex": "getenv\\(\"([^\"]+)\"\\)", "switch_presence": {}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.check_folder(self.folder, erow, reg, c.Lint(reg), [], False)
        return out.getvalue(), list(c.fails)

    def test_per_mod_budget_within(self):
        self.write_budget(budget_for(self.mods, self.folder))
        out, fails = self.run_folder(self.mods)
        self.assertEqual(fails, [], out)
        self.assertIn("stack health", out)

    def test_per_mod_over_budget_fails(self):
        self.write_budget(budget_for(self.mods, self.folder))
        self.mods[1]["lines"]["added"] = 1
        self.mods[1]["budget"]["added"] = 0
        self.mods[1]["budget_raised"] = [{"from": {"added": 1, "removed": 0}, "to": {"added": 0, "removed": 0}, "why": "x", "date": "2026-11-18"}]
        _, fails = self.run_folder(self.mods)
        self.assertTrue(any("OVER BUDGET" in f and " b " in f for f in fails))


RETIRED = {"date": "2026-11-18", "why": "fixture: decommissioned"}


class Ratchet(Fixture):
    """A metric that drops (a mod retired or shrunk) fails until its cap is lowered to the new margin."""

    def test_stale_headroom_fails_and_prints_the_new_caps(self):
        full = budget_for(self.mods, self.folder)
        self.write_budget(full)
        _, fails = self.stack(self.mods[:2], head=full)  # c retired: total 3 -> 2, cap 4 kept = stale headroom
        f = next(f for f in fails if "ratchet" in f)
        self.assertIn('caps.total_lines: "cap": 3, "set": {"measured": 2, "mods": 2', f)
        self.assertIn("(was cap 4, measured 3)", f)

    def test_lowered_to_the_new_margin_passes(self):
        full = budget_for(self.mods, self.folder)
        self.write_budget(budget_for(self.mods[:2], self.folder))
        _, fails = self.stack(self.mods[:2], head=full)
        self.assertEqual(fails, [])

    def test_freed_room_needs_a_raise_to_be_reused(self):
        lowered = budget_for(self.mods[:2], self.folder)
        self.write_budget(budget_for(self.mods, self.folder))  # c back, caps re-derived instead of raised
        _, fails = self.stack(self.mods, head=lowered)
        self.assertTrue(any("total_lines: cap 3 -> 4 against HEAD without a new Owner-approved raise" in f for f in fails))

    def test_raise_without_a_reason_still_refused(self):
        sb = budget_for(self.mods[:2], self.folder)
        sb["caps"]["total_lines"]["raised"].append({"from": 3, "to": 3, "measured": 3, "date": "2026-11-18",
                                                    "approved": "Owner-approved 2026-11-18"})
        self.write_budget(sb)
        _, fails = self.stack(self.mods, head=budget_for(self.mods[:2], self.folder))
        self.assertTrue(any("missing ['why']" in f for f in fails))

    def test_lowering_a_raised_cap_keeps_the_raise_as_history(self):
        sb = budget_for(self.mods[:1], self.folder)
        sb["caps"]["total_lines"].update({"cap": 3, "raised": [{"from": 2, "to": 3, "measured": 3, "why": "02 and 03", "date": "2026-11-18",
                                                                "approved": "Owner-approved 2026-11-18"}]})
        self.write_budget(sb)
        _, fails = self.stack(self.mods[:1], head=sb)  # b and c retired: total 1 under a cap raised for 3
        f = next(f for f in fails if "ratchet" in f)
        self.assertIn('"cap": 2, "set": {"measured": 1, "mods": 1', f)
        self.assertIn('"after_raises": 1', f)
        low = json.loads(json.dumps(sb))
        low["caps"]["total_lines"].update({"cap": 2, "set": {"measured": 1, "mods": 1, "date": "2026-11-18", "after_raises": 1}})
        self.write_budget(low)
        c.fails.clear()
        _, fails = self.stack(self.mods[:1], head=sb)
        self.assertEqual(fails, [])


class Retired(Fixture):
    """A retired mod or version: linted, never applied, never in the stack measurement or index.json's current lists."""

    def run_folder(self, mods, retired=(), version_retired=None, modules=None):
        spec = {"schema": "x", "engine": "eng", "version": "1.0", "base": {"kind": "git_commit", "commit": "0" * 40},
                "about": "fixture", "budget_rule": "measured", "mods": mods, "parked": [], "retired": list(retired), "archived": [],
                "tested_trees_none": {"why": "fixture"}, **({"modules": modules} if modules else {})}
        write(os.path.join(self.folder, "mods.json"), json.dumps(spec))
        self.erow = {"applier": "git_apply", "base_identity": {"kind": "git_commit"}, "switch_kinds": {},
                     "switch_literal_regex": "\"(ZZZ_[A-Z]+)\"", "env_read_regex": "getenv\\(\"([^\"]+)\"\\)", "switch_presence": {},
                     **({"retired_versions": {"1.0": version_retired}} if version_retired else {})}
        self.reg = {"engines": {"eng": self.erow}, "appliers": {"git_apply": {"implemented": True}},
                    "lint": {"model_name_regex": "zzzmodel", "private_regex": "zzzprivate"}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.check_folder(self.folder, self.erow, self.reg, c.Lint(self.reg), [], False)
        return out.getvalue(), list(c.fails)

    def retire(self, name):
        m = next(m for m in self.mods if m["name"] == name)
        os.makedirs(os.path.join(self.folder, "retired"), exist_ok=True)
        new = m["patch"].replace("patches/", "retired/")
        os.rename(os.path.join(self.folder, m["patch"]), os.path.join(self.folder, new))
        return dict(m, patch=new, retired=RETIRED)

    def index(self):
        root, c.ROOT = c.ROOT, self.tmp
        try:
            return json.loads(c.build_index(self.reg))
        finally:
            c.ROOT = root

    def test_retired_mod_is_linted_but_not_counted(self):
        gone = self.retire("c")
        self.write_budget(budget_for(self.mods[:2], self.folder))
        out, fails = self.run_folder(self.mods[:2], [gone])
        self.assertEqual(fails, [], out)
        self.assertIn("lines   c ", out)  # still linted
        self.assertIn("retired: 1", out)
        self.assertIn("stack health (2 series mods", out)
        self.assertRegex(out, r"total_lines +2 / cap 3")
        idx = self.index()
        self.assertEqual([m["id"] for m in idx["mods"]], ["eng/1.0/a", "eng/1.0/b"])
        self.assertEqual([(m["id"], m["was"], m["by"]) for m in idx["retired"]["mods"]], [("eng/1.0/c", "retired", "mod")])

    def test_retired_mod_needs_date_why_and_retired_folder(self):
        gone = self.retire("c")
        gone["retired"] = {"date": "soon"}
        self.write_budget(budget_for(self.mods[:2], self.folder))
        _, fails = self.run_folder(self.mods[:2], [gone])
        self.assertTrue(any("retired: needs exactly {date: YYYY-MM-DD, why}" in f for f in fails))
        idx = self.index()  # a malformed entry is neither current nor listed, and the export does not crash
        self.assertEqual(([m["id"] for m in idx["mods"]], idx["retired"]["mods"]), (["eng/1.0/a", "eng/1.0/b"], []))

    def test_series_mod_on_a_retired_mod_fails(self):
        gone = self.retire("b")
        self.write_budget(budget_for([self.mods[0], self.mods[2]], self.folder))
        _, fails = self.run_folder([self.mods[0], self.mods[2]], [gone])
        self.assertTrue(any("depends on retired ['b']" in f for f in fails))

    def test_retired_version_is_linted_but_not_counted(self):
        out, fails = self.run_folder(self.mods, version_retired=RETIRED)
        self.assertEqual(fails, [], out)
        self.assertIn("lines   c ", out)
        self.assertIn("retired version (2026-11-18)", out)
        self.assertNotIn("stack health", out)
        idx = self.index()
        self.assertEqual((idx["versions"], idx["mods"]), ([], []))
        self.assertEqual([v["version"] for v in idx["retired"]["versions"]], ["1.0"])
        self.assertEqual([(m["id"], m["was"], m["by"]) for m in idx["retired"]["mods"]],
                         [("eng/1.0/a", "series", "version"), ("eng/1.0/b", "series", "version"), ("eng/1.0/c", "series", "version")])

    def test_retired_version_keeps_no_stack_budget(self):
        self.write_budget(budget_for(self.mods, self.folder))
        _, fails = self.run_folder(self.mods, version_retired=RETIRED)
        self.assertTrue(any("a retired version keeps no stack_budget.json" in f for f in fails))


class Modules(Fixture):
    """A folder with modules: the three stacked mods as features of one module (one patch that applies alone)."""
    run_folder, index = Retired.run_folder, Retired.index
    ONE = "--- a/src/f.c\n+++ b/src/f.c\n@@ -2,2 +2,5 @@ int run(void)\n line2\n+A\n+B\n+C\n line3\n"

    def module_spec(self):
        write(os.path.join(self.folder, "patches", "m.patch"), self.ONE)
        for n in PATCHES:
            os.remove(os.path.join(self.folder, "patches", n))
        unit = {"name": "m", "title": "module m", "point": "f.c", "patch": "patches/m.patch", "files": ["src/f.c"],
                "lines": {"added": 3, "removed": 0}, "budget": {"added": 3, "removed": 0}, "static": {"hunks_removing_stock_lines": 0}}
        feats = [{k: v for k, v in dict(m, module="m", depends_on={"apply": [], "run": []}).items() if k not in c.MODULE_FACTS} for m in self.mods]
        return [unit], feats

    def run_modules(self, units, feats):
        spec = {"modules": units, "mods": feats}
        write(os.path.join(self.folder, "mods.json"), json.dumps(spec))
        loaded, _ = c.load_spec(os.path.join(self.folder, "mods.json"))
        vals, _ = c.stack_values(loaded, self.folder)
        self.write_budget({"schema": "arkey_ie_mods.stack_budget.v1", "about": "fixture", "margin_rule": "one mod", "caps": {
            k: {"cap": c.stack_margin(v, len(feats)), "set": {"measured": v, "mods": len(feats), "date": "2026-11-18"}, "raised": []} for k, v in vals.items()}})
        out, fails = self.run_folder(feats, modules=units)
        return vals, out, fails

    def test_one_module_has_no_stack_and_its_features_keep_their_ids(self):
        vals, out, fails = self.run_modules(*self.module_spec())
        self.assertEqual(fails, [], out)
        self.assertEqual(vals, {"total_lines": 3, "mods_per_file": 1, "overlap_hunks_per_file": 0, "depth": 1, "stacked_hunks": 0})
        self.assertIn("series: 1 patches (modules), 3 features, +3 -0", out)
        self.assertIn("stack health (1 modules, 3 series mods", out)
        idx = self.index()
        self.assertEqual([(m["id"], m["module"], m["patch"].split("/")[-1], m["lines"]["added"]) for m in idx["mods"]],
                         [("eng/1.0/a", "m", "m.patch", 3), ("eng/1.0/b", "m", "m.patch", 3), ("eng/1.0/c", "m", "m.patch", 3)])

    def test_a_feature_row_holds_no_patch_and_no_apply_dependency(self):
        units, feats = self.module_spec()
        feats[1]["patch"] = "patches/m.patch"
        feats[2]["depends_on"] = {"apply": ["a"], "run": []}
        _, _, fails = self.run_modules(units, feats)
        self.assertTrue(any("b: a feature row keeps ['patch'] in its module" in f for f in fails), fails)
        self.assertTrue(any("c: a feature row has no depends_on.apply" in f for f in fails), fails)

    def test_every_series_row_is_in_a_module_and_every_module_is_used(self):
        units, feats = self.module_spec()
        _, _, fails = self.run_modules(units + [dict(units[0], name="unused")], feats)
        self.assertTrue(any("same order, every module used" in f for f in fails), fails)

    def test_a_parked_row_cannot_be_in_a_module(self):
        units, feats = self.module_spec()
        write(os.path.join(self.folder, "mods.json"), json.dumps({"modules": units, "mods": feats[:2], "parked": feats[2:]}))
        _, bad = c.load_spec(os.path.join(self.folder, "mods.json"))
        self.assertTrue(any("c: a parked row cannot be in a module" in b for b in bad), bad)


class KernelBudget(Fixture):
    """A kernels row's lines or budget changed against HEAD needs a budget_raised entry {from, to, why, date}."""

    def kernels(self, row, old):
        d = os.path.join(self.folder, "kernels", "k")
        os.makedirs(d, exist_ok=True)
        write(os.path.join(d, "k.cu"), "x\n" * row["lines"])
        k = {"name": "k", "dir": "kernels/k/", "hook": "a", "files": {"k.cu": c.sha256(os.path.join(d, "k.cu"))}, "source": "k.cu",
             "output": {"label": "untested", "evidence": {"numbers": "fixture"}}, **row}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            c.check_kernels(self.folder, {"mods": self.mods, "kernels": [k]}, {"kernels": [{"name": "k", **old}]})
        return list(c.fails)

    def test_unchanged_row_needs_no_entry(self):
        self.assertEqual(self.kernels({"lines": 2, "budget": 10}, {"lines": 2, "budget": 10}), [])

    def test_change_without_entry_fails(self):
        for row in ({"lines": 3, "budget": 10}, {"lines": 2, "budget": 20}):
            c.fails.clear()
            self.assertTrue(any("without budget_raised" in f for f in self.kernels(row, {"lines": 2, "budget": 10})), row)

    def test_change_with_entry_passes_and_a_wrong_entry_fails(self):
        raised = [{"from": 10, "to": 20, "why": "fixture", "date": "2026-11-19"}]
        self.assertEqual(self.kernels({"lines": 12, "budget": 20, "budget_raised": raised}, {"lines": 2, "budget": 10}), [])
        for bad in ({"from": 5}, {"to": 30}, {"why": ""}):
            c.fails.clear()
            fails = self.kernels({"lines": 12, "budget": 20, "budget_raised": [{**raised[0], **bad}]}, {"lines": 2, "budget": 10})
            self.assertTrue(any("without budget_raised" in f for f in fails), bad)


if __name__ == "__main__":
    unittest.main()


class DefaultRunTest(unittest.TestCase):
    """switch.default_run: on/off with its why, on only for identical, every switched row once one row states it."""

    def mod(self, name, label="identical", **sw):
        return {"name": name, "switch": {"kind": "env", "name": name.upper(), "on": "1", **sw}, "output": {"label": label}}

    def test_absent_everywhere_is_fine(self):
        spec = {"mods": [self.mod("a"), self.mod("b")]}
        self.assertEqual(c.default_run_bad(spec["mods"][0], spec), [])

    def test_one_row_stating_it_needs_every_switched_row(self):
        a, b = self.mod("a", default_run="on", default_run_why="w"), self.mod("b")
        spec = {"mods": [a, b, {"name": "n", "switch": None}]}
        self.assertEqual(c.default_run_bad(a, spec), [])
        self.assertIn("switch.default_run missing", c.default_run_bad(b, spec)[0])
        self.assertEqual(c.default_run_bad(spec["mods"][2], spec), [])  # a switchless row states nothing
        self.assertEqual(c.default_run_bad(self.mod("old"), {**spec, "retired": [self.mod("old")]}), [])  # retired: not run

    def test_unknown_value_missing_why_and_on_for_a_gated_row_fail(self):
        bad = self.mod("a", default_run="maybe", default_run_why="w")
        self.assertTrue(any("not one of" in x for x in c.default_run_bad(bad, {"mods": [bad]})))
        nowhy = self.mod("a", default_run="off")
        self.assertIn("switch.default_run without switch.default_run_why", c.default_run_bad(nowhy, {"mods": [nowhy]}))
        gated = self.mod("a", label="quality-gated", default_run="on", default_run_why="w")
        self.assertIn("switch.default_run on for a row that is not identical", c.default_run_bad(gated, {"mods": [gated]}))
        off = self.mod("a", label="quality-gated", default_run="off", default_run_why="w")
        self.assertEqual(c.default_run_bad(off, {"mods": [off]}), [])

    def test_where_names_known_facts_on_an_on_row_only(self):
        ok = self.mod("a", default_run="on", default_run_why="w", default_run_where={"compute_capability": 1200, "sm_count": 170})
        self.assertEqual(c.default_run_bad(ok, {"mods": [ok]}), [])
        for w in ({"gpu": "5090"}, {}, {"sm_count": "170"}, [170], {"sm_count": True}):
            bad = self.mod("a", default_run="on", default_run_why="w", default_run_where=w)
            self.assertTrue(any("default_run_where must name" in x for x in c.default_run_bad(bad, {"mods": [bad]})), w)
        off = self.mod("a", default_run="off", default_run_why="w", default_run_where={"sm_count": 170})
        self.assertIn("switch.default_run_where on a row whose default_run is not on", c.default_run_bad(off, {"mods": [off]}))


class MatchGateTools(unittest.TestCase):
    """engines/<engine>/<version>/tools/match_gate: the match gate builds the replay from the tree's own matcher, so its
    include path must reach every header that matcher includes from its own folder (b12681: ext-src1q.cuh); its scripts
    parse; on b12681 a dry run whose server memcap refused ends the drive at once (no 300 s wait, no orphan)."""
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def gates(self):
        top = os.path.join(self.ROOT, "engines")
        for e in sorted(x for x in os.listdir(top) if os.path.isdir(os.path.join(top, x))):
            for v in sorted(os.listdir(os.path.join(top, e))):
                d = os.path.join(top, e, v, "tools", "match_gate")
                if os.path.isdir(d):
                    yield v, os.path.join(top, e, v), d

    def test_scripts_parse_and_the_matchers_local_headers_are_on_the_include_path(self):
        import re, subprocess
        seen = 0
        for v, folder, d in self.gates():
            for f in sorted(os.listdir(d)):
                if f.endswith(".sh"):
                    self.assertEqual(subprocess.run(["bash", "-n", os.path.join(d, f)]).returncode, 0, f"{v} {f}")
            patch = os.path.join(folder, "patches", "kernels.patch")
            text = ""
            if os.path.exists(patch):
                with open(patch, encoding="utf-8") as fh:
                    text = fh.read()
            part = text.split("+++ b/ggml/src/ggml-cuda/ext-kernels.cpp", 1)[1].split("\ndiff --git", 1)[0] if "ext-kernels.cpp" in text else ""
            local = re.findall(r'^\+#include "([^"/]+\.cuh?)"', part, re.M)
            with open(os.path.join(d, "gate_build.sh"), encoding="utf-8") as fh:
                build = fh.read()
            if local:
                self.assertIn("-I$(dirname $SRC)", build, f"{v}: ext-kernels.cpp includes {local} from its own folder")
            seen += 1
        self.assertGreaterEqual(seen, 2)

    def test_b12681_drive_ends_when_memcap_refused_the_server(self):
        import subprocess, time
        d = dict((v, g) for v, _, g in self.gates())["b12681"]
        with tempfile.TemporaryDirectory() as out:
            open(os.path.join(out, "server.log"), "w").write("memcap: refused -- cap would be 1M; need 12288M. Use --wait to queue.\n")
            open(os.path.join(out, "s.json"), "w").write('{"turns": []}')
            t0 = time.time()
            r = subprocess.run([sys.executable, "-I", os.path.join(d, "drive_session.py"), out, os.path.join(out, "s.json"), "1-1"], capture_output=True, text=True,
                               timeout=60, env={**os.environ, "DRY_PORT": "1"})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("server not started", r.stderr)
            self.assertLess(time.time() - t0, 10)

    # cuFuncGetAttribute (MAX_THREADS_PER_BLOCK, SHARED_SIZE_BYTES, NUM_REGS) on the RTX 5090, CUDA driver 13.2, for the
    # b12681 kernel artifacts in this repo (BoltBeam runtime/cuda_device, gpu_run --short, 2026-11-25;
    # boltbeam-runs/loopfix-recorder-20261125/gpu-attrs.json)
    DRIVER = {"region_down_silu_c2r4u5": (256, 8192, 44), "region_down_tail": (64, 0, 19), "region_ff96d2ea18a8": (16, 0, 19),
              "region_gdn_gate": (256, 1024, 38), "region_inject_tail": (256, 1024, 40), "region_shexp_gate": (256, 1024, 38),
              "rt_kproj_c2r4u1": (256, 8192, 58), "rt_router_c2r4u1": (256, 8192, 58), "sparse_exact_combine_72_256_r14": (256, 0, 58),
              "sparse_exact_combine_96_256_r10": (256, 0, 48), "sparse_mask_count_t3": (256, 32, 40), "sparse_mask_count_t4": (256, 32, 40),
              "sparse_mask_write_t3_l2051": (256, 96, 59), "sparse_mask_write_t4_l2051": (256, 96, 59),
              "sparse_q8_exact2_t3_h24_2_d256_l2051_r14": (64, 26624, 209), "sparse_q8_exact2_t4_h24_2_d256_l2051_r10": (64, 35328, 201)}

    def test_b12681_stub_reads_the_drivers_function_attributes_from_the_cubin(self):
        """The hook's loader checks a launches entry against these attributes; the stub answered 0 before, so a dry run
        dropped every launches entry the device keeps. Read from the cubin, they equal the driver's on every kernel here."""
        import glob, shutil, subprocess
        cu = os.environ.get("CUDA_INCLUDE", "/usr/local/cuda/include")
        if not (shutil.which("g++") and os.path.exists(os.path.join(cu, "cuda.h"))):
            self.skipTest("needs g++ and the CUDA headers")
        d = dict((v, g) for v, _, g in self.gates())["b12681"]
        main = r'''
#include <cuda.h>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
int main(int argc, char ** argv) {
    for (int i = 1; i + 1 < argc; i += 2) {
        std::ifstream f(argv[i], std::ios::binary); std::string b((std::istreambuf_iterator<char>(f)), {});
        CUmodule m; CUfunction fn; int t, s, r;
        cuModuleLoadData(&m, b.data()); cuModuleGetFunction(&fn, m, argv[i + 1]);
        cuFuncGetAttribute(&t, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn); cuFuncGetAttribute(&s, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
        cuFuncGetAttribute(&r, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
        printf("%s %d %d %d\n", argv[i + 1], t, s, r);
    }
}'''
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "main.cpp"), "w").write(main)
            exe = os.path.join(tmp, "attrs")
            got = subprocess.run(["g++", "-O1", "-std=c++17", "-w", os.path.join(tmp, "main.cpp"), os.path.join(d, "cudastub.cpp"), f"-I{cu}", "-o", exe], capture_output=True, text=True)
            self.assertEqual(got.returncode, 0, got.stderr[-800:])
            args = []
            for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(d)), "kernels", "*", "*.cubin"))):
                if os.path.basename(f)[:-6] in self.DRIVER:
                    args += [f, os.path.basename(f)[:-6]]
            out = subprocess.run([exe, *args], capture_output=True, text=True, check=True).stdout.split("\n")
            seen = {w[0]: tuple(map(int, w[1:])) for w in (x.split() for x in out) if w}
        self.assertGreaterEqual(len(seen), 12)
        self.assertEqual(seen, {k: v for k, v in self.DRIVER.items() if k in seen})


class HookEnvTest(unittest.TestCase):
    """A git hook runs with this repo's GIT_DIR / GIT_INDEX_FILE set; run() in another checkout must not read them."""

    def test_git_in_another_checkout_ignores_the_hooks_index(self):
        import subprocess
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            other, mine = os.path.join(d, "other"), os.path.join(d, "mine")
            clean = {k: v for k, v in os.environ.items() if k not in c.GIT_LOCAL_ENV}   # this test may itself run in the hook
            for w, f in ((other, "base.c"), (mine, "hook.c")):
                os.makedirs(w)
                subprocess.run(["git", "init", "-q", w], check=True, env=clean)
                with open(os.path.join(w, f), "w") as fh:
                    fh.write("x\n")
                subprocess.run(["git", "-C", w, "add", f], check=True, env=clean)
            env = {"GIT_DIR": os.path.join(mine, ".git"), "GIT_INDEX_FILE": os.path.join(mine, ".git", "index")}
            with mock.patch.dict(os.environ, env):
                self.assertEqual(c.run(["git", "ls-files"], other).stdout.split(), ["base.c"])


class PackRaw(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.old, c.ROOT = c.ROOT, self.root
        self.addCleanup(setattr, c, "ROOT", self.old)
        self.b = os.path.join(self.root, "benchmarks", "x")
        os.makedirs(os.path.join(self.b, "raw"))
        open(os.path.join(self.b, "README.md"), "w").write("# x\n")
        open(os.path.join(self.b, "raw", "a.txt"), "w").write("decode 1.0 tok/s\n")

    def test_packs_and_layout_passes(self):
        self.assertIsNone(c.pack_raw(self.b))
        d = json.load(open(os.path.join(self.b, "runs.json")))
        self.assertEqual(d, {"schema": "arkey_ie_mods.benchmark_raw.v1", "files": {"a.txt": "decode 1.0 tok/s\n"}})
        self.assertFalse(os.path.exists(os.path.join(self.b, "raw")))
        bad = []
        c.benchmark_files(bad)
        self.assertEqual(bad, [])

    def test_refuses_existing_runs_json(self):
        open(os.path.join(self.b, "runs.json"), "w").write("{}")
        self.assertIn("already exists", c.pack_raw(self.b))
        self.assertTrue(os.path.isdir(os.path.join(self.b, "raw")))

    def test_refuses_binary_and_subfolder(self):
        open(os.path.join(self.b, "raw", "b.bin"), "wb").write(b"\xff\xfe")
        self.assertIn("not UTF-8", c.pack_raw(self.b))
        os.remove(os.path.join(self.b, "raw", "b.bin"))
        os.makedirs(os.path.join(self.b, "raw", "sub"))
        self.assertIn("not a file", c.pack_raw(self.b))
        self.assertFalse(os.path.exists(os.path.join(self.b, "runs.json")))

    def test_refuses_outside_benchmarks(self):
        self.assertIn("not a benchmarks/<name> folder", c.pack_raw(self.root))


class PatchesAt(unittest.TestCase):
    def test_reads_committed_patch_and_refuses_unknown_commit(self):
        import subprocess
        repo = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, repo)
        # a pre-commit hook runs with GIT_DIR / GIT_INDEX_FILE set: without dropping them these calls would init and
        # commit into the repo being committed to (seen 12-04 from a worktree: junk commits, core.bare=true)
        env = {k: v for k, v in os.environ.items() if k not in c.GIT_LOCAL_ENV}
        env["GIT_CEILING_DIRECTORIES"] = os.path.dirname(repo)
        g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=repo, check=True,
                                      capture_output=True, text=True, env=env).stdout.strip()
        g("init", "-q")
        os.makedirs(os.path.join(repo, "v", "patches"))
        path = os.path.join(repo, "v", "patches", "a.patch")
        open(path, "w").write("old\n")
        g("add", "-A"); g("commit", "-qm", "1")
        first = g("rev-parse", "HEAD")
        open(path, "w").write("new\n")
        g("commit", "-qam", "2")
        old, c.GIT, oldroot, c.ROOT = c.GIT, repo, c.ROOT, repo
        self.addCleanup(setattr, c, "GIT", old)
        self.addCleanup(setattr, c, "ROOT", oldroot)
        d, err = c.patches_at(os.path.join(repo, "v"), ["patches/a.patch"], first)
        self.addCleanup(shutil.rmtree, d)
        self.assertIsNone(err)
        self.assertEqual(open(os.path.join(d, "a.patch")).read(), "old\n")
        d2, err = c.patches_at(os.path.join(repo, "v"), ["patches/a.patch"], "0" * 40)
        self.assertIsNone(d2)
        self.assertIn("not readable", err)
