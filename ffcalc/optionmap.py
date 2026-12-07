from dataclasses import dataclass

from . import ffrecord

FF_ROW_MIN = 222
# Where the IFF window starts is hardware state, not folklore: a factory
# CMP 170HX reads IFF_RECORD (0x00820050) as 0x01fb01e8, i.e. start
# 0x1e8 = 488, last 0x1fb = 507 (read on two cards). The FF pool ends where
# that window begins, so row 487 is writable and 488 is not.
IFF_ROW_MIN = 488
IFF_ROW_MAX = 507
FF_ROW_MAX = IFF_ROW_MIN - 1
# Physical fuse array: every row a snapshot or a rows file may name.
PHYS_ROW_MIN = 0
PHYS_ROW_MAX = 511

TOTAL_GPC = 8
TPC_PER_GPC = 8
SM_PER_TPC = 2
TOTAL_FBP = 12
BYTES_PER_FBP = {"8gb": 8, "10gb": 4}
# As-built counts on GA100 (NV_PTOP_SCAL_NUM_NVDECS / _NVJPGS and the 8 GR
# entries in NV_PTOP_DEVICE_INFO2), i.e. what a cleared disable word actually
# frees. The CMP 170HX is the same die as the A100 here: every one of these
# blocks is present and only the floorsweep fuse says otherwise.
TOTAL_SYS_PIPE = 8
TOTAL_NVDEC = 5
TOTAL_NVJPG = 1
TOTAL_OFA = 1

# ---- the Chain-1 bytes that carry the fused RECONFIG term -----------------
# Hardware builds each GPC's TPC status as
#     STATUS = DISABLE | DEFECTIVE | CTRL_OPT | (RECONFIG & ~RECONFIG_OVR),
# and the RECONFIG term is a *fused* byte: one byte per GPC, laid out as a
# contiguous run whose third byte is Chain-1 block 26's low byte. That anchor is
# not folklore, it is what four dies say: the two converted A100s of the 2026-12
# external reading carry block26=0x0001/block28=0x0001 while their RECONFIG
# registers name GPC3 and GPC7, the Allspark-shaped card carries block26=0x0101
# while its registers name GPC3 and GPC4, and this bench's own pre-burn snapshot
# of GPU-b6b9f653 shows STATUS-(DISABLE|DEFECTIVE) = GPC3+GPC5 bit0 exactly where
# its block26 low byte and block27 low byte are set. So GPC0 sits in block 24's
# high byte and the run ends with GPC7 in block 28's low byte; block 24's low
# byte and block 28's high byte belong to no GPC. GPC3/GPC4/GPC5/GPC7 are the
# positions that read that way on a real die, GPC0/GPC1/GPC2/GPC6 are the same
# stride extrapolated -- see ffcalc/reconfig.py, which refuses any bit the card's
# own three readouts do not agree on, so an extrapolated position cannot quietly
# damage anything: where the position is wrong the bit does not appear in that
# GPC's status word, it is judged `contradicted` and no row is planned at all, and
# where both fused sources agree while the GPC *name* is wrong the record still
# clears the byte the card really applies and only the label in the report is
# wrong. Either way a block's other content survives.
RECONFIG_BYTE0 = 24 * 16 + 8


def reconfig_bit(gpc):
    """Chain-1 bit index of GPC `gpc`'s RECONFIG byte (bit index of its bit0)."""
    return RECONFIG_BYTE0 + 8 * gpc


def reconfig_byte(gpc):
    """(block, shift) of GPC `gpc`'s RECONFIG byte inside Chain 1."""
    bit = reconfig_bit(gpc)
    return bit // 16, bit % 16


#: Chain-1 blocks that hold a RECONFIG byte (24..28).
RECONFIG_BLOCKS = tuple(sorted(set(reconfig_bit(g) // 16 for g in range(8))))
#: The two bytes of that window that belong to no GPC: (block, byte mask).
RECONFIG_UNASSIGNED = ((RECONFIG_BLOCKS[0], 0x00ff), (RECONFIG_BLOCKS[-1],
                                                      0xff00))


@dataclass(frozen=True)
class OptionField:
    key: str
    name: str
    chain: int
    bit: int
    width: int
    category: str
    defect_key: str = ""
    note: str = ""
    burnable: bool = True
    opt_in: bool = False
    # Readout words (`dump["info"]`) that carry this field's OPT_* and
    # STATUS_OPT_* values. Only category "engine" uses them: those engines have
    # no *_DEFECTIVE register, so STATUS_OPT_* -- which hardware computes as
    # OPT_DISABLE | OPT_DEFECTIVE -- is the only way to see whether a block is
    # there before spending an irreversible FF row on it. A field whose proof
    # words were not read is skipped, not guessed at.
    proof_keys: tuple = ()


def _tpc_fields():
    out = []
    for i in range(8):
        out.append(OptionField(
            "tpc_gpc%d_disable" % i,
            "NV_FUSE_OPT_TPC_GPC%d_DISABLE" % i,
            1, 187 + 8 * i, 8, "floorsweep", "tpc_gpc%d_defective" % i))
    return out


def _reconfig_fields():
    """The per-GPC RECONFIG byte: the fourth term of the TPC status equation.

    One 8-bit field per GPC rather than one field per block, because the pair of
    GPCs a die carries moves (3+4 on the Allspark-shaped card, 3+7 on the two
    converted A100s of the external reading, 3+5 on this bench's own die), and a
    per-GPC field is what lets the record value be *computed* from the card's own
    readout instead of copied: the two GPCs of one die can land in one block or in
    two, and the row cost follows from that (docs/BURNING.md section 14).
    """
    out = []
    for i in range(8):
        out.append(OptionField(
            "tpc_reconfig_gpc%d" % i,
            "NV_FUSE_OPT_TPC_RECONFIG_GPC%d" % i,
            1, reconfig_bit(i), 8, "floorsweep", "",
            "fused RECONFIG byte of GPC%d (Chain-1 blk%d); a runtime TPC disable, "
            "so clearing it only pays once SM_RECONFIG_OVR (0x820a40+%d*4) stops "
            "being written to 0xff -- which is what --a100 does to the host-side "
            "unlocker; target is computed per card by ffcalc/reconfig.py, never a "
            "constant" % (i, reconfig_bit(i) // 16, i),
            opt_in=True))
    return out


FIELDS = [
    OptionField("fbio_disable", "NV_FUSE_OPT_FBIO_DISABLE",
                1, 83, 24, "floorsweep", "fbio_defective"),
    OptionField("fbpa_disable", "NV_FUSE_OPT_FBPA_DISABLE",
                1, 107, 24, "floorsweep", "fbpa_defective"),
    OptionField("gpc_disable", "NV_FUSE_OPT_GPC_DISABLE",
                1, 131, 8, "floorsweep", "gpc_defective"),
] + _tpc_fields() + _reconfig_fields() + [
    OptionField("pes_disable", "NV_FUSE_OPT_PES_DISABLE",
                1, 251, 24, "floorsweep", "pes_defective"),
    OptionField("fbp_disable", "NV_FUSE_OPT_FBP_DISABLE",
                1, 307, 12, "floorsweep", "fbp_defective"),
    OptionField("rop_l2_disable", "NV_FUSE_OPT_ROP_L2_DISABLE",
                1, 319, 24, "floorsweep", "rop_l2_defective"),
    OptionField("nvlink_disable", "NV_FUSE_OPT_NVLINK_DISABLE",
                1, 368, 3, "nvlink", "nvlink_defective",
                "NVLink additionally needs the U11 bridge mod + ROM check bypass"),
    OptionField("sys_pipe_disable", "NV_FUSE_OPT_SYS_PIPE_DISABLE",
                1, 372, 8, "mig", "sys_pipe_defective",
                "MIG gates here; burnt 0 on our card, and a community card "
                "reports 8-way MIG after the clear (8 SYS_PIPEs -> "
                "8g/4g/2g/1g, more than a retail A100's 7g). ECC is a separate "
                "question this proves nothing about"),
    # ---- media-engine floorsweep bits (Chain 1 / TOP_FS) -----------------
    # These engines are physically present on the die and are held off by these
    # Chain-1 disable bits alone: not by a 10de:20c2 driver check, not by a
    # VBIOS lock. Our own readouts prove the silicon half of that -- on both
    # cards we captured, OPT_DISABLE == STATUS_OPT_* for all three engines, and
    # since hardware computes STATUS_OPT = OPT | DEFECTIVE, that equality says
    # every unit is there with no defects (the community card adds the PTOP
    # side: NV_PTOP_DEVICE_INFO2 slots go from all-zero to 5 NVDEC + NVJPG0 +
    # OFA0 once the bits are clear). The volatile route for these floorsweep
    # bits is inert on datacenter GA100: FUSE_EN_SW_OVERRIDE (0x820040) = 0, and
    # writes to the CTRL_OPT_*/OPT_* words never moved STATUS_OPT_*, even inside
    # the burn window -- which is why an FF record is the only lever for them.
    # (Scoped to this route: the 0x8238xx feature-override island is a separate
    # mechanism and is written every boot; see analyze.runtime_state.) They stay
    # `opt_in` so nothing reaches them by accident (`--set nvdec_disable=0` alone
    # is not enough), but the default plan does ask for them: the clear is
    # measured on our own card, and `--no-mig` is what leaves them fused.
    OptionField("nvdec_disable", "NV_FUSE_OPT_NVDEC_DISABLE",
                1, 139, 5, "engine", "",
                "5x hardware video decode (H264/HEVC/VP9/MPEG2/JPEG; no AV1, "
                "GA100's NVDEC predates the GA10x AV1 block); shares chain1 "
                "blk8 with fbpa_disable[23:21] and gpc_disable",
                opt_in=True, proof_keys=("nvdec_disable", "status_nvdec")),
    # bit146 and bit371 are a pair. The community bit-budget diff over three
    # dies leaves exactly these two as the only unclaimed 1-bits in chain 1 once
    # display and NVDEC are accounted for, and burning both took
    # STATUS_OPT_NVJPG (0x820c0c) and STATUS_OPT_OFA (0x820e34) to 0 together --
    # so {bit146, bit371} maps bijectively onto {NVJPG, OFA}, but which bit is
    # which was never separated (that takes a bus reset between the two rows on
    # the next card). We clear both together, exactly like the two
    # DISABLE_GEN3_SPEED bits. Our own captures read both OPT words as 0x1 with
    # STATUS equal, so both units exist on our dies and the pair costs the same
    # one row either way. bit371 sits in blk23 next to nvlink_disable[2:0] and
    # sys_pipe_disable[11:4], so one record writes all three fields.
    OptionField("nvjpg_ofa_disable_bit146",
                "NV_FUSE_OPT_NVJPG_DISABLE / NV_FUSE_OPT_OFA_DISABLE",
                1, 146, 1, "engine", "",
                "NVJPG/OFA pair, attribution not separated: chain1 blk9[2]; "
                "the other half is nvjpg_ofa_disable_bit371",
                opt_in=True,
                proof_keys=("nvjpg_disable", "status_nvjpg", "ofa_disable",
                            "status_ofa")),
    OptionField("nvjpg_ofa_disable_bit371",
                "NV_FUSE_OPT_NVJPG_DISABLE / NV_FUSE_OPT_OFA_DISABLE",
                1, 371, 1, "engine", "",
                "NVJPG/OFA pair, attribution not separated: chain1 blk23[3], "
                "in the same block as nvlink_disable and sys_pipe_disable",
                opt_in=True,
                proof_keys=("nvjpg_disable", "status_nvjpg", "ofa_disable",
                            "status_ofa")),
    # Device id as it is fused into the chip: lspci, the driver and the
    # vBIOS-vs-fuse boot gate compare *this*, not the ROM's own id. Chain-2
    # layout follows the community A100 conversion report (block37 = devida<<1,
    # block38 = devidb<<1, each id's 16th bit in bit0 of the next block, 0 for
    # both the CMP and the A100 id), so burning 0x20c2 -> 0x20b5 rewrites
    # blocks 37/38 to 0x416a / 0x41ea -- records 0x416A0942 and 0x41EA0982.
    # The encoding checks out against our own FF snapshots (which replay
    # 0x4184 for these blocks); the conversion itself we have not yet walked
    # on our own card.
    # opt_in: this is an identity change that only makes sense together with an
    # A100 vBIOS flash, so it never happens unless --a100 / --set asks for it.
    OptionField("pcie_devida", "NV_FUSE_OPT_PCIE_DEVIDA",
                2, 593, 16, "identity", "",
                "fused device id; --a100 rewrites it to 0x20b5 (A100)",
                opt_in=True),
    OptionField("pcie_devidb", "NV_FUSE_OPT_PCIE_DEVIDB",
                2, 609, 16, "identity", "",
                "fused device id (VF half, DEVIDA + 0x40), the SR-IOV/vGPU "
                "identity: stock board strapping makes the boot path read "
                "DEVIDA alone, so no boot depends on this half. --a100 "
                "rewrites it to 0x20f5 by default, because a real A100 "
                "carries the pair and it costs one row, not a second burn "
                "window; --skip pcie_devidb is the DEVIDA-only form of the "
                "external report (docs/BURNING.md section 10)",
                opt_in=True),
    OptionField("disable_gen3_speed_bit1", "NV_FUSE_OPT_DISABLE_GEN3_SPEED",
                2, 39 * 16 + 1, 1, "pcie", "",
                "which of bits 1/9 is unresolved upstream; burn both by default"),
    OptionField("disable_gen3_speed_bit9", "NV_FUSE_OPT_DISABLE_GEN3_SPEED",
                2, 39 * 16 + 9, 1, "pcie", "",
                "which of bits 1/9 is unresolved upstream; burn both by default"),
    OptionField("pcie_magic_gen4_dis", "NV_FUSE_OPT_PCIE_MAGIC_BITS_D[25]",
                2, 47 * 16 + 3, 1, "pcie", "", "Gen4 speed-disable flag"),
    OptionField("pcie_boot_gen23_dis", "NV_FUSE_OPT_PCIE_BOOT_GEN23_DISABLE",
                2, 49 * 16 + 6, 1, "pcie", ""),
    OptionField("pcie_boot_gen3_dis", "NV_FUSE_OPT_PCIE_BOOT_GEN3_DISABLE",
                2, 49 * 16 + 7, 1, "pcie", ""),
    # Whole MAGIC_BITS_D register (BAR0 0x820520). Chain-2 mapping confirmed
    # on three CMP 170HX cards: MAGIC = (block47<<22)|(block46<<6), matching
    # the upstream bit25=block47.3 anchor. opt_in: never a default target;
    # --a100 asks for it (and --skip magic_d refuses) because a card that takes
    # an A100 id should not keep declaring CMP-era capability. This word is a
    # PCIe *capability declaration*: it states what the link may train, it is
    # not a measured speed, which is why clearing bit25 alone (the default plan
    # does) is enough to run Gen4 and why the whole-word value is a guess.
    OptionField("magic_d", "NV_FUSE_OPT_PCIE_MAGIC_BITS_D",
                2, 730, 32, "identity", "",
                "whole MAGIC_BITS_D word; --a100 rewrites it, --set pins it",
                opt_in=True),
    # ---- compute-block rate selects (Chain 2) ------------------------------
    # Eight 3-bit rate selects (FFMA / FMLA16 / FMLA32 / IMLA0-4) packed back to
    # back from chain2 blk78 bit0 through blk79's low byte. Four dies read
    # 0xDB6D in blk78 and decode to eight 0x5 fields (1/32 rate), and the
    # registers agree: ss_ffma/ss_fmla16/ss_fmla32/ss_imla0..4 all read 0x5,
    # with FEAT_READOUT_1 at 0x016db6ed whenever no host-side override is
    # holding them. `--set rate_select=0` is the persistent form of what
    # feat_ovr_sm_spd_0 does for one boot; blk79's high byte is die-private and
    # the field width keeps it, which is why the record differs per card.
    # `opt_in` here means "no *_DEFECTIVE floor to derive a target from", not "the
    # plan has to be talked into it": generate.py seeds 0 in the default scope, so
    # every card asks for this unless --skip says otherwise. The reason it belongs
    # to the card itself and not to any identity change is that the eight selects
    # are the fused half of a state the host-side unlocker only holds open with a
    # volatile write (feat_ovr_sm_spd_0, re-written every boot); the fuse is what
    # decides in any boot without that write. Two rows, burned once here now (this
    # card's rows 335/336: on a cold boot with no override the eight ss_* words
    # read 0, docs/BURNING.md section 8), and FP64's own select is a column fuse no
    # FF record reaches, so this can never be the whole rate story --
    # FEAT_READOUT_1 keeps exactly its bit (bit6, 0x40) set.
    OptionField("rate_select", "NV_FUSE_OPT_SM_SPEED_SELECT",
                2, 78 * 16, 24, "rate", "",
                "eight compute-block rate selects; the default plan clears them "
                "(--set rate_select=HEX pins another value, --skip rate_select "
                "leaves them fused)",
                opt_in=True),
]

# The two halves of the fused device id, and what the community A100
# conversion burns them to. Everything that compares ids (lspci, the driver,
# the GSP/DevInit vBIOS boot gate) reads this, so an A100 vBIOS is refused on
# a card still fused as 0x20c2 and accepted, unmodified, on one fused 0x20b5.
DEVID_KEYS = ("pcie_devida", "pcie_devidb")
CMP_DEVID = 0x20C2
A100_DEVID = 0x20B5
# DEVIDB is the second half of the id pair, the SR-IOV/VF id. Every GA100 in the
# community reference table carries it as DEVIDA + 0x40 (an A100 80GB PCIe reads
# 0x20B5 / 0x20F5; our cards read 0x20C2 / 0x20C2 because the CMP ships one id in
# both halves), so `--a100` writes the pair a real A100 has rather than the same
# id twice. Allspark burns only DEVIDA and calls DEVIDB optional (vGPU only,
# after the vBIOS flash), which is what `--skip pcie_devidb` reproduces. It is a
# default `--a100` target all the same: with the board straps at stock
# (DEVID_SEL=0) the boot id comes from DEVIDA alone (external CMP schematic
# v2.2, P1001-B02 SKU200 p.15, a page this bench has not read itself), so what
# burning this half buys is fidelity to a real card's id pair plus the VF
# identity vGPU wants, at the price of one row inside the window the round opens
# anyway -- not a second burn window.
A100_DEVID_B = 0x20F5

# The three Chain-1 media-engine bits the media unlock clears, i.e. what is in the
# default plan and what `--no-mig` leaves alone (see the long comments on the
# fields above), and the two that only mean something as a pair.
ENGINE_KEYS = ("nvdec_disable", "nvjpg_ofa_disable_bit146",
               "nvjpg_ofa_disable_bit371")
ENGINE_PAIR_KEYS = ("nvjpg_ofa_disable_bit146", "nvjpg_ofa_disable_bit371")

#: The eight per-GPC RECONFIG bytes (Chain-1 blk24..28), i.e. the whole family.
#: In the default plan like any other unlock: a byte left fused disables that GPC's
#: TPC from the boot where nothing cancels it any more, which is a property of this
#: card, not of any identity change. No constant target either: what each byte
#: becomes is computed per card from that card's own three readouts (Chain-1 replay,
#: 0x820788 family, 0x820c38 family) by ffcalc/reconfig.py, which is why these keys
#: appear in no *_TARGETS table and why a card whose readout does not close loses
#: the family with the reason as a warning instead of burning a guessed byte.
RECONFIG_KEYS = tuple("tpc_reconfig_gpc%d" % g for g in range(8))
#: The address of the volatile half of the same term: the driver writes these to
#: 0xff to cancel RECONFIG for one boot (`report` reads them back).
RECONFIG_OVR_KEYS = tuple("tpc_reconfig_ovr_gpc%d" % g for g in range(8))
#: A fourth runtime TPC-disable term, read at 0x820838+4n on all three dies of
#: this bench (docs/BURNING.md section 12). Meaning unconfirmed, no FF lever; it
#: is read so the RECONFIG section can name it instead of leaving a gap.
RECONFIG_LATCH_KEYS = tuple("tpc_latch_gpc%d" % g for g in range(8))

#: `--skip`/`--only`/`--set` accept a family name for a group of fields that only
#: move together: `--skip tpc_reconfig` is eight keys, which is how a plan says it
#: is not buying the RECONFIG clear this round, and `--set tpc_reconfig=0x0` pins
#: all eight bytes at once (the per-card derivation still checks the value against
#: what this card's readout attributes).
KEY_GROUPS = {"tpc_reconfig": RECONFIG_KEYS}


def expand_keys(tokens):
    """--only/--skip/--set tokens with any family name replaced by its members."""
    out = []
    for token in tokens or ():
        out.extend(KEY_GROUPS.get(token, (token,)))
    return tuple(out)

# How to describe each engine in the report: (label, OPT word, STATUS_OPT word,
# as-built unit count, mask of the disable bits inside those words, the FF
# field(s) that gate it). Both word names are keys into ``dump["info"]``. NVJPG
# and OFA name the same two gating fields because those two bits have not been
# told apart -- they are always cleared together.
ENGINES = (
    ("NVDEC", "nvdec_disable", "status_nvdec", TOTAL_NVDEC, 0x1f,
     ("nvdec_disable",)),
    ("NVJPG", "nvjpg_disable", "status_nvjpg", TOTAL_NVJPG, 0x1,
     ENGINE_PAIR_KEYS),
    ("OFA", "ofa_disable", "status_ofa", TOTAL_OFA, 0x1, ENGINE_PAIR_KEYS),
)

# Community guess for the whole MAGIC_BITS_D word a real A100 is said to
# carry: UNTESTED, and the community conversion report does not touch this word
# at all (the boot gate compares the fused device id). Kept for
# `--set magic_d=...` experiments, where generate.py still warns about it.
A100_MAGIC_D = 0x00200000

# What `--a100` asks each identity target to become (see the notes on the two
# device-id fields and on this word for how far each of those values is proven).
#
# Identity, and nothing else. The two rate records and the RECONFIG family used to
# ride along here, which put them under the wrong heading: both clear a state the
# host-side unlocker only holds open with a volatile write, and it performs that
# write while the PCI id reads 0x20C2/0x2082 -- so a card that keeps its CMP id
# depends on that step exactly as much as one taking a new id. Both are in the
# default plan now (see the notes on those two fields); what the identity changes
# is when the host-side step stops standing in for the fuse, which is why
# A100_ID_WARNINGS still itemises the whole bill.
A100_TARGETS = {"pcie_devida": A100_DEVID, "pcie_devidb": A100_DEVID_B,
                "magic_d": A100_MAGIC_D}

#: What `--a100` asks for: the two halves of the id plus the capability word. The
#: rate selects and the RECONFIG bytes are gone from this list because they are not
#: conditional on the identity any more -- the default plan asks for them, and
#: `--skip`/`--only` decide for them as for every other field.
A100_KEYS = DEVID_KEYS + ("magic_d",)

BY_KEY = {f.key: f for f in FIELDS}

#: Chain blocks a factory FF record writes that no name above owns, as
#: ``(chain, block, values, evidence)``: every value the reads of this bench's
#: three dies show at that block, and what that says about the block. Derived from
#: the snapshots on disk by deduplicating whole FF pools (one card read twice
#: counts once) and keeping the records no field of this map touches.
#:
#: Keyed by (chain, block), not by row: the pool is a write-order log rather than
#: an address map, so the same block sits on row 223 of one die and row 226 of
#: another. Only the block number travels between cards.
#:
#: The first word of the evidence is its class:
#:   ``limit``     one identical value on every die that carries a record there,
#:                 which is what a factory-imposed capability bit looks like;
#:   ``die data``  the value differs per die, so per-part content (ids, keys,
#:                 trim) rather than a choice about the SKU;
#:   ``one die``   only one of the three dies carries a record at that block, so
#:                 the other two neither confirm nor deny it.
#:
#: Six blocks read as a limit on all three dies: chain1 blk4 and chain2
#: blk19/20/21/77/81. Those are where an answer to the one open PCIe question
#: would sit: what GSP calls PCIe P2P being fuse-disabled
#: (``bPcieP2PFuseDisabled`` of NV2080_CTRL_CMD_INTERNAL_GET_PCIE_P2P_CAPS). This
#: bench cannot name it, because every one of its cards was shipped with P2P off:
#: the dies agree on every field named above, a vBIOS flash moves none of these
#: rows, and a readout with nothing to compare against proves nothing either way.
#: A fusemap from one GA100 shipped with P2P on would settle it against this list.
#:
#: None of this is burnable from this module's point of view: a plan reaches a
#: block through a field and these have none, so the table exists to be recognised,
#: not to be written. Naming a block later means giving it a field here, and the
#: table shrinks by that entry. tests/test_unnamed.py keeps it in step.
UNNAMED_BLOCKS = (
    # ---- chain 1 ----
    (1, 4, (0xC000,), "limit on 3 dies"),
    # ---- chain 2 ----
    (2, 10, (0x7C10, 0xC410, 0xF410), "die data on 3 dies"),
    (2, 11, (0x8C9A, 0x979D, 0xA21E), "die data on 3 dies"),
    (2, 12, (0x108A, 0xB88A, 0xF68A), "die data on 3 dies"),
    (2, 13, (0xDB8D, 0xDF6D, 0xE10E), "die data on 3 dies"),
    (2, 14, (0x2000, 0xA000), "die data on 3 dies"),
    (2, 15, (0x1C5A, 0x225B, 0x7A59), "die data on 3 dies"),
    (2, 16, (0x5AA7, 0x5C07, 0x5C47), "die data on 3 dies"),
    (2, 17, (0x0E04, 0x1004), "die data on 3 dies"),
    (2, 18, (0x0470, 0x0490), "die data on 3 dies"),
    (2, 19, (0x0010,), "limit on 3 dies"),
    (2, 20, (0x9FB6,), "limit on 3 dies"),
    (2, 21, (0xFC7E,), "limit on 3 dies"),
    (2, 22, (0xB9ED, 0xC9ED, 0xE9ED), "die data on 3 dies"),
    (2, 23, (0x0371, 0x0391, 0x03D1), "die data on 3 dies"),
    (2, 25, (0x0200, 0x0800), "die data on 2 dies"),
    (2, 26, (0x2000,), "one die only"),
    (2, 27, (0x001D,), "one die only"),
    (2, 28, (0x0080,), "one die only"),
    (2, 29, (0x0200,), "one die only"),
    (2, 33, (0x9800,), "one die only"),
    (2, 34, (0x0001,), "one die only"),
    (2, 51, (0x7180, 0xD180, 0xF180), "die data on 3 dies"),
    (2, 52, (0x2082, 0x4002, 0x4011), "die data on 3 dies"),
    (2, 53, (0x00A5, 0x2043, 0xE061), "die data on 3 dies"),
    (2, 54, (0x0003, 0x0053, 0xA063), "die data on 3 dies"),
    (2, 55, (0x4000, 0xA140, 0xE054), "die data on 3 dies"),
    (2, 56, (0x6002, 0x8001, 0xE002), "die data on 3 dies"),
    (2, 57, (0x2001, 0x6012, 0xE001), "die data on 3 dies"),
    (2, 58, (0x6000, 0x6032, 0x8002), "die data on 3 dies"),
    (2, 59, (0x6041, 0x8001, 0xC032), "die data on 3 dies"),
    (2, 60, (0x4000, 0x4011, 0x4062), "die data on 3 dies"),
    (2, 61, (0x0BC2, 0x13C3, 0x1C02), "die data on 3 dies"),
    (2, 62, (0x0040, 0x3C5F, 0x403F), "die data on 3 dies"),
    (2, 63, (0x0300, 0x03F1), "die data on 3 dies"),
    (2, 64, (0x1004, 0x2008, 0x200C), "die data on 3 dies"),
    (2, 65, (0x0040, 0x00C0), "die data on 3 dies"),
    (2, 66, (0x4BC4, 0x6801, 0x6BC2), "die data on 3 dies"),
    (2, 67, (0x0278, 0xE100, 0xE380), "die data on 3 dies"),
    (2, 68, (0x0008, 0x078D, 0x2F89), "die data on 3 dies"),
    (2, 69, (0x0060, 0x0080, 0x807E), "die data on 3 dies"),
    (2, 70, (0x0201, 0x0401, 0x0601), "die data on 3 dies"),
    (2, 71, (0x4018, 0x5E10, 0x8010), "die data on 3 dies"),
    (2, 72, (0x3100, 0x5178, 0xB178), "die data on 3 dies"),
    (2, 73, (0x0064, 0x8071, 0x80C4), "die data on 3 dies"),
    (2, 74, (0x5720, 0x595F, 0xD79F), "die data on 3 dies"),
    (2, 75, (0x000F, 0x0011, 0x0012), "die data on 3 dies"),
    (2, 77, (0x2AB0,), "limit on 3 dies"),
    (2, 80, (0x64A6, 0x64AB, 0x64AF), "die data on 3 dies"),
    (2, 81, (0x0040,), "limit on 3 dies"),
    (2, 83, (0x001C, 0x201E), "die data on 3 dies"),
    (2, 84, (0x0008, 0xF000, 0xF004), "die data on 3 dies"),
    (2, 85, (0x07C1, 0x0802, 0xF843), "die data on 3 dies"),
    (2, 86, (0x80AC, 0x82B0), "die data on 3 dies"),
    # ---- chain 14 ----
    (14, 177, (0x0036,), "one die only"),
    (14, 237, (0x0F60,), "one die only"),
    # ---- chain 16 ----
    (16, 392, (0xC000,), "one die only"),
    (16, 393, (0x0006,), "one die only"),
    # ---- chain 18 ----
    (18, 45, (0x1140,), "one die only"),
    (18, 653, (0x00C0,), "one die only"),
    # ---- chain 22 ----
    (22, 514, (0x0B00,), "one die only"),
    (22, 772, (0x00C0,), "one die only"),
    # ---- chain 24 ----
    (24, 791, (0xDC00,), "one die only"),
    (24, 792, (0x0001,), "one die only"),
    # ---- chain 28 ----
    (28, 211, (0x4000,), "one die only"),
    (28, 212, (0x000C,), "one die only"),
)

#: The same table keyed for lookup, so a record can be answered in one step.
UNNAMED_BY_BLOCK = dict(((r[0], r[1]), r) for r in UNNAMED_BLOCKS)


def block_mask(field, blk):
    """Which bits of one 16-bit block belong to `field`.

    A field can straddle a block boundary (both device-id fields do), and two
    fields can share a block (the whole-word MAGIC_BITS_D and its bit25), so
    "would this record change anything this field owns?" is answered per block,
    not per field -- that is what makes a record's `fields` list say why that
    record has to be burnt.
    """
    mask = 0
    for i in range(field.width):
        b = field.bit + i
        if b // 16 == blk:
            mask |= 1 << (b % 16)
    return mask


def field_keys(chain, block):
    """Which named fields own any bit of one chain block."""
    return [f.key for f in FIELDS if f.chain == chain and block_mask(f, block)]


def pool_records(rows):
    """(row, chain, block, data) for every FF record in a row map.

    A word with bit 5 set is an IFF record rather than an FF one, and the first of
    them is where the FF pool ends; such a word is skipped instead of raised on,
    because a pool that ends early is a fact worth reporting, not an exception that
    hides the rest of the readout.
    """
    for row in sorted(rows):
        if not FF_ROW_MIN <= row <= FF_ROW_MAX:
            continue
        word = rows[row]
        if not word or (word >> 5) & 1:
            continue
        rec = ffrecord.decode(word)
        yield row, rec["chain"], rec["block"], rec["data"]


def unnamed_records(rows):
    """The records on a block UNNAMED_BLOCKS lists: known block, unknown bits.

    ``seen_before`` says the value is one these reads already carry; a new value
    on a known block is the interesting case, because it is the same factory
    decision made differently.
    """
    out = []
    for row, chain, block, data in pool_records(rows):
        if field_keys(chain, block):
            continue
        entry = UNNAMED_BY_BLOCK.get((chain, block))
        if entry:
            out.append({"row": row, "chain": chain, "block": block,
                        "data": data, "seen_before": data in entry[2],
                        "evidence": entry[3]})
    return out


def unknown_records(rows):
    """The records no field owns and UNNAMED_BLOCKS does not even list.

    Non-empty means this readout is not one these snapshots describe: another
    SKU, another chain layout, or a record somebody burned on a block nobody has
    named yet.
    """
    out = []
    for row, chain, block, data in pool_records(rows):
        if (chain, block) in UNNAMED_BY_BLOCK or field_keys(chain, block):
            continue
        out.append({"row": row, "chain": chain, "block": block, "data": data})
    return out


def get_bits(blocks_by_chain, chain, bit, width):
    value = 0
    chain_blocks = blocks_by_chain.get(chain, {})
    for i in range(width):
        b = bit + i
        blk = chain_blocks.get(b // 16, 0)
        value |= ((blk >> (b % 16)) & 1) << i
    return value


def set_bits(chain_blocks, bit, width, value):
    for i in range(width):
        b = bit + i
        blk = chain_blocks.get(b // 16, 0)
        blk = (blk & ~(1 << (b % 16))) | (((value >> i) & 1) << (b % 16))
        chain_blocks[b // 16] = blk


def decode_field(blocks_by_chain, field):
    return get_bits(blocks_by_chain, field.chain, field.bit, field.width)


def popcount(v):
    return bin(v).count("1")
