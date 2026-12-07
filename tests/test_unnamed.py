"""The registry of FF records the option map cannot name.

A factory record on a block no field owns is either per-part data or a limit the
factory chose without anyone naming it, and the two are told apart by whether the
dies agree on the value. The registry is for the second kind: recognition, before
the day one of them shows up named. So these tests are that the table cannot
contradict the map beside it (no entry may claim a block a field owns), that a
readout is classified rather than ignored (a value nobody has read and a block
nobody has seen are reported, not swallowed), and that the provenance the table's
comment claims -- six blocks the three dies agree on -- is still true.

Rows here are synthetic: a classification depends on the (chain, block, data)
triple and on nothing else, which is the whole reason the table is keyed by block
rather than by row.
"""
import contextlib
import copy
import glob
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ffcalc import cli, ffrecord
from ffcalc import optionmap as om
from ffcalc.analyze import analyze
from ffcalc.dump import load_dump

SAMPLE = os.path.join(os.path.dirname(__file__), "..",
                      "samples", "blog_card_example.json")
CARDS = os.path.join(os.path.dirname(__file__), "..", "cards")
CLASSES = ("limit", "die", "one")


def quiet(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cli.main(argv)
    return rc, buf.getvalue()


def record(chain, block, data):
    return ffrecord.encode(chain, block, data)


class TheTableItself(unittest.TestCase):
    def test_no_entry_touches_a_block_a_field_owns(self):
        for chain, block, _values, _evidence in om.UNNAMED_BLOCKS:
            self.assertEqual(om.field_keys(chain, block), [],
                             "chain%d blk%d is both a field and unnamed"
                             % (chain, block))

    def test_shape_values_and_order(self):
        keys = [(e[0], e[1]) for e in om.UNNAMED_BLOCKS]
        self.assertEqual(keys, sorted(set(keys)),
                         "one block listed twice, or listed out of order")
        self.assertEqual(len(om.UNNAMED_BY_BLOCK), len(keys))
        for chain, block, values, evidence in om.UNNAMED_BLOCKS:
            self.assertTrue(0 <= chain <= 31 and 0 <= block <= 1023)
            self.assertTrue(isinstance(values, tuple) and values)
            self.assertEqual(list(values), sorted(set(values)))
            for data in values:
                self.assertTrue(0 <= data <= 0xFFFF)
            self.assertIn(evidence.split(" ")[0], CLASSES, evidence)

    def test_the_agreeing_blocks_are_the_six_the_comment_names(self):
        self.assertEqual(sorted((c, b) for c, b, _v, e in om.UNNAMED_BLOCKS
                                if e.startswith("limit")),
                         [(1, 4), (2, 19), (2, 20), (2, 21), (2, 77), (2, 81)])

    def test_a_block_listed_as_agreeing_carries_one_value(self):
        for _chain, _block, values, evidence in om.UNNAMED_BLOCKS:
            if evidence.startswith("limit"):
                self.assertEqual(len(values), 1, evidence)


class ClassifyingAReadout(unittest.TestCase):
    def test_a_listed_block_with_a_value_that_was_read_is_quiet(self):
        mapped = {222: record(2, 19, 0x0010)}
        self.assertEqual([r["seen_before"]
                          for r in om.unnamed_records(mapped)], [True])
        self.assertEqual(om.unknown_records(mapped), [])

    def test_a_listed_block_with_a_value_nobody_read_yet_is_named(self):
        recs = om.unnamed_records({222: record(2, 19, 0x0011)})
        self.assertEqual([r["seen_before"] for r in recs], [False])
        self.assertEqual(recs[0]["evidence"], "limit on 3 dies")

    def test_a_block_nobody_has_seen_is_reported_not_dropped(self):
        mapped = {222: record(2, 5, 0x0001)}
        self.assertEqual([(r["chain"], r["block"], r["data"])
                          for r in om.unknown_records(mapped)], [(2, 5, 1)])
        self.assertEqual(om.unnamed_records(mapped), [])

    def test_a_block_a_field_owns_is_nobodys_business_here(self):
        mapped = {222: record(1, 5, 0x1234)}
        self.assertEqual(om.unnamed_records(mapped) + om.unknown_records(mapped),
                         [])

    def test_a_word_with_the_iff_bit_set_is_skipped_not_fatal(self):
        mapped = {222: record(2, 19, 0x0010), 223: 0x20 | 0x04,
                  224: record(2, 5, 0x0001)}
        self.assertEqual([r["block"] for r in om.unnamed_records(mapped)], [19])
        self.assertEqual([r["block"] for r in om.unknown_records(mapped)], [5])

    def test_rows_outside_the_pool_are_not_classified(self):
        mapped = {om.FF_ROW_MIN - 1: record(2, 5, 1),
                  om.FF_ROW_MAX + 1: record(2, 5, 1)}
        self.assertEqual(om.unnamed_records(mapped) + om.unknown_records(mapped),
                         [])

    def test_the_reference_snapshot_is_fully_attributed(self):
        mapped = load_dump(SAMPLE)["ff_rows"]
        self.assertEqual(om.unnamed_records(mapped) + om.unknown_records(mapped),
                         [])


class ThroughTheReport(unittest.TestCase):
    """The section as a card sees it. The reference snapshot is the starting
    point because it is the one readout these tests can rely on being there."""

    def setUp(self):
        self.dump = copy.deepcopy(load_dump(SAMPLE))

    def card(self, rows):
        path = os.path.join(tempfile.mkdtemp(), "card.json")
        self.addCleanup(__import__("shutil").rmtree,
                        os.path.dirname(path), True)
        with open(path, "w") as handle:
            json.dump({"sku": self.dump["sku"], "ff_rows": dict(
                ("%d" % r, "0x%08x" % v) for r, v in rows.items())}, handle)
        return path

    def test_the_section_counts_the_pool(self):
        section = analyze(load_dump(SAMPLE))["ff_unnamed"]
        self.assertEqual(section["total"], 19)
        self.assertEqual([section["named"], section["listed"]], [19, 0])
        self.assertEqual(section["unknown"], [])

    def test_the_report_names_a_value_nobody_read_and_a_block_nobody_saw(self):
        mapped = dict(self.dump["ff_rows"])
        mapped[400] = record(2, 19, 0x0011)
        mapped[401] = record(2, 5, 0x0001)
        rc, out = quiet(["report", self.card(mapped)])
        self.assertEqual(rc, 0, out)
        self.assertIn("2 of this pool's 21 record(s)", out)
        self.assertIn("value these reads do not carry: chain2 blk19 = 0x0011",
                      out)
        self.assertIn("unseen block: chain2 blk5 = 0x0001", out)

    def test_the_agreeing_blocks_are_printed_as_the_candidates_they_are(self):
        mapped = dict(self.dump["ff_rows"])
        mapped[400] = record(2, 81, 0x0040)
        rc, out = quiet(["report", self.card(mapped)])
        self.assertEqual(rc, 0, out)
        self.assertIn("chain2 blk81=0x0040", out)
        self.assertIn("bPcieP2PFuseDisabled", out)


@unittest.skipUnless(glob.glob(os.path.join(CARDS, "*.json")),
                     "no local snapshots to check the table against")
class TheBenchSnapshots(unittest.TestCase):
    """Every record the bench's cards carry is either named or listed, with a
    value one of these reads really shows. The snapshots are local captures, so
    this runs where they exist and says nothing where they do not."""

    def test_no_card_carries_a_block_or_a_value_the_table_does_not_know(self):
        for path in glob.glob(os.path.join(CARDS, "*.json")):
            mapped = load_dump(path)["ff_rows"]
            where = os.path.basename(path)[:8]
            self.assertEqual(om.unknown_records(mapped), [], where)
            self.assertEqual([r["block"] for r in om.unnamed_records(mapped)
                              if not r["seen_before"]], [], where)


if __name__ == "__main__":
    unittest.main()
