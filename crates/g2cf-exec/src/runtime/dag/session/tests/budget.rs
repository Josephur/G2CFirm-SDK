// SPDX-License-Identifier: MIT OR Apache-2.0
//! Byte totals and first refusals of a session budget, as literals.
//!
//! The values come from a separate model of the documented rules and were
//! checked against the code before it had a single budget definition. Never
//! regenerate a row from the implementation. A changed row is a changed
//! allocation or a changed diagnostic, and needs an issue of its own.
use super::*;
use DagProfile::*;
use Room::*;

#[derive(Clone, Copy, Debug)]
enum Room {
    /// Command pages and distinct kernel windows.
    Demand(usize, usize),
    /// A caller-selected arena.
    Bytes(u64),
}

/// Data, coefficients, Compact storage, alignment, arena, setup, then the
/// whole demand on `global_hbm` and on `hbm_shared`.
type Want = std::result::Result<[u64; 8], &'static str>;

#[rustfmt::skip]
const FIXTURES: &[(DagProfile, u64, Option<u64>, Room, Want)] = &[
    (Stock, 1_048_576, None, Demand(0, 0), Ok([1_048_576, 819_200, 0, 0, 262_144, 8192, 1_867_776, 270_336])),
    (Stock, 18_874_368, None, Demand(100, 0), Ok([18_874_368, 819_200, 0, 0, 409_600, 8192, 19_693_568, 417_792])),
    (Stock, 18_874_368, None, Demand(64, 1), Ok([18_874_368, 819_200, 0, 0, 389_120, 8192, 19_693_568, 397_312])),
    (Stock, 18_874_368, None, Demand(1200, 4), Ok([18_874_368, 819_200, 0, 0, 5_238_784, 8192, 19_693_568, 5_246_976])),
    (Stock, 18_874_368, Some(4_194_304), Demand(1200, 200), Ok([18_874_368, 819_200, 0, 0, 18_083_840, 8192, 19_693_568, 18_092_032])),
    (Stock, 18_874_368, None, Demand(32766, 0), Ok([18_874_368, 819_200, 0, 0, 134_209_536, 8192, 19_693_568, 134_217_728])),
    (Stock, 18_874_368, None, Demand(32767, 0), Err("invalid shared HBM capacity 134213632 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 18_874_368, None, Demand(32703, 3), Ok([18_874_368, 819_200, 0, 0, 134_209_536, 8192, 19_693_568, 134_217_728])),
    (Stock, 18_874_368, None, Demand(32704, 3), Err("invalid shared HBM capacity 134213632 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 18_874_368, None, Demand(29551, 200), Ok([18_874_368, 819_200, 0, 0, 134_209_536, 8192, 19_693_568, 134_217_728])),
    (Stock, 18_874_368, None, Demand(29552, 200), Err("invalid shared HBM capacity 134213632 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 18_874_368, Some(4_194_304), Bytes(134_209_536), Ok([18_874_368, 819_200, 0, 0, 134_209_536, 8192, 19_693_568, 134_217_728])),
    (Stock, 103_079_215_104, Some(51_539_607_552), Bytes(67_108_864), Ok([103_079_215_104, 819_200, 0, 0, 67_108_864, 8192, 103_080_034_304, 67_117_056])),
    (Stock, 1_099_510_808_576, None, Bytes(1_048_576), Ok([1_099_510_808_576, 819_200, 0, 0, 1_048_576, 8192, 1_099_511_627_776, 1_056_768])),
    (Stock, 1_099_510_812_672, None, Bytes(1_048_576), Err("invalid HBM data capacity 1099510812672 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 1_099_510_808_576, Some(1_099_510_808_576), Bytes(1_048_576), Ok([1_099_510_808_576, 819_200, 0, 0, 1_048_576, 8192, 1_099_511_627_776, 1_056_768])),
    (Stock, 0, None, Bytes(1_048_576), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 1_044_480, None, Bytes(1_048_576), Err("invalid HBM data capacity 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 18_874_496, None, Bytes(1_048_576), Err("invalid HBM data capacity 18874496 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 18_874_368, None, Bytes(258_048), Err("invalid shared HBM capacity 258048 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 18_874_368, None, Bytes(262_145), Err("invalid shared HBM capacity 262145 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 18_874_368, Some(1_044_480), Bytes(1_048_576), Err("invalid HBM segment size cap 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 18_874_368, Some(4_194_432), Bytes(1_048_576), Err("invalid HBM segment size cap 4194432 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 0, Some(0), Bytes(0), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 18_874_368, Some(0), Bytes(0), Err("invalid shared HBM capacity 0 (must be 4 KiB aligned in 262144..=134209536)")),
    (Stock, 1_099_510_808_576, Some(0), Bytes(1_048_576), Err("invalid HBM segment size cap 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Stock, 18_874_368, None, Demand(4_503_599_627_370_496, 0), Err("command size overflow")),
    (Stock, 18_874_368, None, Demand(4_503_599_627_370_495, 1), Err("shared command size overflow")),
    (Stock, 18_874_368, None, Demand(0, 281_474_976_710_656), Err("shared command size overflow")),
    (Stock, 0, Some(0), Demand(4_503_599_627_370_496, 281_474_976_710_656), Err("command size overflow")),
    (Stock, 18_446_744_073_709_547_520, None, Bytes(18_446_744_073_709_547_520), Err("invalid HBM data capacity 18446744073709547520 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 1_048_576, None, Demand(0, 0), Ok([1_048_576, 819_200, 0, 0, 262_144, 8192, 1_867_776, 270_336])),
    (StockWide, 18_874_368, None, Demand(100, 0), Ok([18_874_368, 819_200, 0, 0, 409_600, 8192, 19_693_568, 417_792])),
    (StockWide, 18_874_368, None, Demand(64, 1), Ok([18_874_368, 819_200, 0, 0, 389_120, 8192, 19_693_568, 397_312])),
    (StockWide, 18_874_368, None, Demand(1200, 4), Ok([18_874_368, 819_200, 0, 0, 5_238_784, 8192, 19_693_568, 5_246_976])),
    (StockWide, 18_874_368, Some(4_194_304), Demand(1200, 200), Ok([18_874_368, 819_200, 0, 0, 18_083_840, 8192, 19_693_568, 18_092_032])),
    (StockWide, 18_874_368, None, Demand(57342, 0), Ok([18_874_368, 819_200, 0, 0, 234_872_832, 8192, 19_693_568, 234_881_024])),
    (StockWide, 18_874_368, None, Demand(57343, 0), Err("invalid shared HBM capacity 234876928 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 18_874_368, None, Demand(57279, 3), Ok([18_874_368, 819_200, 0, 0, 234_872_832, 8192, 19_693_568, 234_881_024])),
    (StockWide, 18_874_368, None, Demand(57280, 3), Err("invalid shared HBM capacity 234876928 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 18_874_368, None, Demand(54127, 200), Ok([18_874_368, 819_200, 0, 0, 234_872_832, 8192, 19_693_568, 234_881_024])),
    (StockWide, 18_874_368, None, Demand(54128, 200), Err("invalid shared HBM capacity 234876928 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 18_874_368, Some(4_194_304), Bytes(234_872_832), Ok([18_874_368, 819_200, 0, 0, 234_872_832, 8192, 19_693_568, 234_881_024])),
    (StockWide, 103_079_215_104, Some(51_539_607_552), Bytes(67_108_864), Ok([103_079_215_104, 819_200, 0, 0, 67_108_864, 8192, 103_080_034_304, 67_117_056])),
    (StockWide, 1_099_510_808_576, None, Bytes(1_048_576), Ok([1_099_510_808_576, 819_200, 0, 0, 1_048_576, 8192, 1_099_511_627_776, 1_056_768])),
    (StockWide, 1_099_510_812_672, None, Bytes(1_048_576), Err("invalid HBM data capacity 1099510812672 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 1_099_510_808_576, Some(1_099_510_808_576), Bytes(1_048_576), Ok([1_099_510_808_576, 819_200, 0, 0, 1_048_576, 8192, 1_099_511_627_776, 1_056_768])),
    (StockWide, 0, None, Bytes(1_048_576), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 1_044_480, None, Bytes(1_048_576), Err("invalid HBM data capacity 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 18_874_496, None, Bytes(1_048_576), Err("invalid HBM data capacity 18874496 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 18_874_368, None, Bytes(258_048), Err("invalid shared HBM capacity 258048 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 18_874_368, None, Bytes(262_145), Err("invalid shared HBM capacity 262145 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 18_874_368, Some(1_044_480), Bytes(1_048_576), Err("invalid HBM segment size cap 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 18_874_368, Some(4_194_432), Bytes(1_048_576), Err("invalid HBM segment size cap 4194432 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 0, Some(0), Bytes(0), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 18_874_368, Some(0), Bytes(0), Err("invalid shared HBM capacity 0 (must be 4 KiB aligned in 262144..=234872832)")),
    (StockWide, 1_099_510_808_576, Some(0), Bytes(1_048_576), Err("invalid HBM segment size cap 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (StockWide, 18_874_368, None, Demand(4_503_599_627_370_496, 0), Err("command size overflow")),
    (StockWide, 18_874_368, None, Demand(4_503_599_627_370_495, 1), Err("shared command size overflow")),
    (StockWide, 18_874_368, None, Demand(0, 281_474_976_710_656), Err("shared command size overflow")),
    (StockWide, 0, Some(0), Demand(4_503_599_627_370_496, 281_474_976_710_656), Err("command size overflow")),
    (StockWide, 18_446_744_073_709_547_520, None, Bytes(18_446_744_073_709_547_520), Err("invalid HBM data capacity 18446744073709547520 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 1_048_576, None, Demand(0, 0), Ok([1_048_576, 819_200, 3_145_728, 0, 262_144, 12288, 5_013_504, 274_432])),
    (Compact, 18_874_368, None, Demand(100, 0), Ok([18_874_368, 819_200, 3_145_728, 0, 409_600, 12288, 22_839_296, 421_888])),
    (Compact, 18_874_368, None, Demand(64, 1), Ok([18_874_368, 819_200, 3_145_728, 0, 389_120, 12288, 22_839_296, 401_408])),
    (Compact, 18_874_368, None, Demand(1200, 4), Ok([18_874_368, 819_200, 3_145_728, 0, 5_238_784, 12288, 22_839_296, 5_251_072])),
    (Compact, 18_874_368, Some(4_194_304), Demand(1200, 200), Ok([18_874_368, 819_200, 3_145_728, 4_190_208, 18_083_840, 12288, 27_029_504, 18_096_128])),
    (Compact, 18_874_368, None, Demand(32765, 0), Ok([18_874_368, 819_200, 3_145_728, 0, 134_205_440, 12288, 22_839_296, 134_217_728])),
    (Compact, 18_874_368, None, Demand(32766, 0), Err("invalid shared HBM capacity 134209536 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 18_874_368, None, Demand(32702, 3), Ok([18_874_368, 819_200, 3_145_728, 0, 134_205_440, 12288, 22_839_296, 134_217_728])),
    (Compact, 18_874_368, None, Demand(32703, 3), Err("invalid shared HBM capacity 134209536 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 18_874_368, None, Demand(29550, 200), Ok([18_874_368, 819_200, 3_145_728, 0, 134_205_440, 12288, 22_839_296, 134_217_728])),
    (Compact, 18_874_368, None, Demand(29551, 200), Err("invalid shared HBM capacity 134209536 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 18_874_368, Some(4_194_304), Bytes(134_205_440), Ok([18_874_368, 819_200, 3_145_728, 4_190_208, 134_205_440, 12288, 27_029_504, 134_217_728])),
    (Compact, 103_079_215_104, Some(51_539_607_552), Bytes(67_108_864), Ok([103_079_215_104, 819_200, 3_145_728, 4_190_208, 67_108_864, 12288, 103_087_370_240, 67_121_152])),
    (Compact, 1_099_507_662_848, None, Bytes(1_048_576), Ok([1_099_507_662_848, 819_200, 3_145_728, 0, 1_048_576, 12288, 1_099_511_627_776, 1_060_864])),
    (Compact, 1_099_507_666_944, None, Bytes(1_048_576), Err("compact HBM capacity exceeds aperture")),
    (Compact, 1_099_507_662_848, Some(1_099_510_808_576), Bytes(1_048_576), Ok([1_099_507_662_848, 819_200, 3_145_728, 4_190_208, 1_048_576, 12288, 1_099_515_817_984, 1_060_864])),
    (Compact, 0, None, Bytes(1_048_576), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 1_044_480, None, Bytes(1_048_576), Err("invalid HBM data capacity 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 18_874_496, None, Bytes(1_048_576), Err("invalid HBM data capacity 18874496 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 18_874_368, None, Bytes(258_048), Err("invalid shared HBM capacity 258048 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 18_874_368, None, Bytes(262_145), Err("invalid shared HBM capacity 262145 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 18_874_368, Some(1_044_480), Bytes(1_048_576), Err("invalid HBM segment size cap 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 18_874_368, Some(4_194_432), Bytes(1_048_576), Err("invalid HBM segment size cap 4194432 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 0, Some(0), Bytes(0), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (Compact, 18_874_368, Some(0), Bytes(0), Err("invalid shared HBM capacity 0 (must be 4 KiB aligned in 262144..=134205440)")),
    (Compact, 1_099_510_808_576, Some(0), Bytes(1_048_576), Err("compact HBM capacity exceeds aperture")),
    (Compact, 18_874_368, None, Demand(4_503_599_627_370_496, 0), Err("command size overflow")),
    (Compact, 18_874_368, None, Demand(4_503_599_627_370_495, 1), Err("shared command size overflow")),
    (Compact, 18_874_368, None, Demand(0, 281_474_976_710_656), Err("shared command size overflow")),
    (Compact, 0, Some(0), Demand(4_503_599_627_370_496, 281_474_976_710_656), Err("command size overflow")),
    (Compact, 18_446_744_073_709_547_520, None, Bytes(18_446_744_073_709_547_520), Err("invalid HBM data capacity 18446744073709547520 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 1_048_576, None, Demand(0, 0), Ok([1_048_576, 819_200, 3_145_728, 0, 262_144, 12288, 5_013_504, 274_432])),
    (CompactWide, 18_874_368, None, Demand(100, 0), Ok([18_874_368, 819_200, 3_145_728, 0, 409_600, 12288, 22_839_296, 421_888])),
    (CompactWide, 18_874_368, None, Demand(64, 1), Ok([18_874_368, 819_200, 3_145_728, 0, 389_120, 12288, 22_839_296, 401_408])),
    (CompactWide, 18_874_368, None, Demand(1200, 4), Ok([18_874_368, 819_200, 3_145_728, 0, 5_238_784, 12288, 22_839_296, 5_251_072])),
    (CompactWide, 18_874_368, Some(4_194_304), Demand(1200, 200), Ok([18_874_368, 819_200, 3_145_728, 4_190_208, 18_083_840, 12288, 27_029_504, 18_096_128])),
    (CompactWide, 18_874_368, None, Demand(57341, 0), Ok([18_874_368, 819_200, 3_145_728, 0, 234_868_736, 12288, 22_839_296, 234_881_024])),
    (CompactWide, 18_874_368, None, Demand(57342, 0), Err("invalid shared HBM capacity 234872832 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 18_874_368, None, Demand(57278, 3), Ok([18_874_368, 819_200, 3_145_728, 0, 234_868_736, 12288, 22_839_296, 234_881_024])),
    (CompactWide, 18_874_368, None, Demand(57279, 3), Err("invalid shared HBM capacity 234872832 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 18_874_368, None, Demand(54126, 200), Ok([18_874_368, 819_200, 3_145_728, 0, 234_868_736, 12288, 22_839_296, 234_881_024])),
    (CompactWide, 18_874_368, None, Demand(54127, 200), Err("invalid shared HBM capacity 234872832 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 18_874_368, Some(4_194_304), Bytes(234_868_736), Ok([18_874_368, 819_200, 3_145_728, 4_190_208, 234_868_736, 12288, 27_029_504, 234_881_024])),
    (CompactWide, 103_079_215_104, Some(51_539_607_552), Bytes(67_108_864), Ok([103_079_215_104, 819_200, 3_145_728, 4_190_208, 67_108_864, 12288, 103_087_370_240, 67_121_152])),
    (CompactWide, 1_099_507_662_848, None, Bytes(1_048_576), Ok([1_099_507_662_848, 819_200, 3_145_728, 0, 1_048_576, 12288, 1_099_511_627_776, 1_060_864])),
    (CompactWide, 1_099_507_666_944, None, Bytes(1_048_576), Err("compact HBM capacity exceeds aperture")),
    (CompactWide, 1_099_507_662_848, Some(1_099_510_808_576), Bytes(1_048_576), Ok([1_099_507_662_848, 819_200, 3_145_728, 4_190_208, 1_048_576, 12288, 1_099_515_817_984, 1_060_864])),
    (CompactWide, 0, None, Bytes(1_048_576), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 1_044_480, None, Bytes(1_048_576), Err("invalid HBM data capacity 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 18_874_496, None, Bytes(1_048_576), Err("invalid HBM data capacity 18874496 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 18_874_368, None, Bytes(258_048), Err("invalid shared HBM capacity 258048 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 18_874_368, None, Bytes(262_145), Err("invalid shared HBM capacity 262145 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 18_874_368, Some(1_044_480), Bytes(1_048_576), Err("invalid HBM segment size cap 1044480 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 18_874_368, Some(4_194_432), Bytes(1_048_576), Err("invalid HBM segment size cap 4194432 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 0, Some(0), Bytes(0), Err("invalid HBM data capacity 0 (must be 4 KiB aligned in 1048576..=1099510808576)")),
    (CompactWide, 18_874_368, Some(0), Bytes(0), Err("invalid shared HBM capacity 0 (must be 4 KiB aligned in 262144..=234868736)")),
    (CompactWide, 1_099_510_808_576, Some(0), Bytes(1_048_576), Err("compact HBM capacity exceeds aperture")),
    (CompactWide, 18_874_368, None, Demand(4_503_599_627_370_496, 0), Err("command size overflow")),
    (CompactWide, 18_874_368, None, Demand(4_503_599_627_370_495, 1), Err("shared command size overflow")),
    (CompactWide, 18_874_368, None, Demand(0, 281_474_976_710_656), Err("shared command size overflow")),
    (CompactWide, 0, Some(0), Demand(4_503_599_627_370_496, 281_474_976_710_656), Err("command size overflow")),
    (CompactWide, 18_446_744_073_709_547_520, None, Bytes(18_446_744_073_709_547_520), Err("invalid HBM data capacity 18446744073709547520 (must be 4 KiB aligned in 1048576..=1099510808576)")),
];

fn images(profile: DagProfile) -> &'static [Images<'static>] {
    match profile {
        Stock | StockWide => &[Images::Stock, Images::StockSram],
        Compact | CompactWide => {
            &[Images::DagCompactMme, Images::DagCompactReports, Images::DagCompactSramB]
        }
    }
}

fn config(hbm_bytes: u64, room: Room) -> Result<DagConfig> {
    let shared_bytes = match room {
        Bytes(bytes) => bytes,
        Demand(command_pages, kernel_windows) => {
            CommandFootprint { command_pages, kernel_windows }.shared_bytes()?
        }
    };
    Ok(DagConfig { hbm_bytes, shared_bytes })
}

#[test]
fn reservations_match_the_recorded_bytes_and_first_refusals() {
    for &(profile, data, max_segment_bytes, room, want) in FIXTURES {
        let got = config(data, room)
            .and_then(|config| DagCandidate { config, max_segment_bytes }.reservation(profile))
            .map(|r| {
                let (global, shared) = (r.need.global_hbm, r.need.hbm_shared);
                [r.data, r.coefficients, r.compact, r.alignment, r.commands, r.setup, global, shared]
            })
            .map_err(|e| e.to_string());
        let want = want.map_err(str::to_owned);
        assert_eq!(got, want, "{profile:?} {data} {max_segment_bytes:?} {room:?}");
    }
}

/// Opening knows only the kind of image. It takes any arena up to the wide
/// limit here and checks the selected override afterwards.
#[test]
fn an_open_uses_the_recorded_bytes_and_refuses_for_the_same_reason() {
    for &(profile, data, max_segment_bytes, room, want) in FIXTURES {
        let Ok(config) = config(data, room) else { continue };
        for &images in images(profile) {
            let case = format!("{profile:?} {data} {max_segment_bytes:?} {room:?}");
            match want {
                Ok([_, coefficients, compact, alignment, _, _, _, shared]) => {
                    // The very value that open_with_plans allocates.
                    let candidate = DagCandidate { config, max_segment_bytes };
                    let storage = images.storage();
                    let request = candidate.request(storage, storage.shared_limit(true)).unwrap();
                    assert_eq!(request.private_bytes, coefficients + compact, "{case}");
                    assert_eq!(request.private_align(), alignment + PAGE, "{case}");
                    assert_eq!(request.hbm_bytes, data, "{case}");
                    assert_eq!(request.need.hbm_shared, shared, "{case}");
                    let sizes = max_segment_bytes.zip(request.segments.as_deref());
                    assert_eq!(sizes.is_some(), max_segment_bytes.is_some(), "{case}");
                    if let Some((cap, sizes)) = sizes {
                        assert_eq!(sizes.iter().sum::<u64>(), data, "{case}");
                        assert!(sizes.iter().all(|&n| n >= PAGE && n <= cap), "{case}");
                    }
                }
                Err(want) if matches!(profile, StockWide | CompactWide) => {
                    // A budget that passes here would go on to a device.
                    let candidate = DagCandidate { config, max_segment_bytes };
                    assert!(candidate.reservation(profile).is_err(), "{case}");
                    let opened = DagSession::open_inner(config, max_segment_bytes, images);
                    assert_eq!(opened.err().unwrap().to_string(), want, "{case}");
                }
                Err(_) => {}
            }
        }
    }
}

#[test]
fn recorded_sizes_hold_the_private_storage_and_every_command_and_window() {
    for &(profile, data, cap, room, want) in FIXTURES {
        let Ok([_, coefficients, compact, alignment, arena, _, global, shared]) = want else {
            continue;
        };
        let private = coefficients + compact;
        // Some page-aligned base loses all of the alignment reserve, none more.
        let align = alignment + PAGE;
        let lost = |base: u64| base.next_multiple_of(align) - base;
        let worst = (0..align / PAGE).map(|i| lost(HBM_BASE + i * PAGE)).max();
        assert_eq!(worst, Some(alignment));
        assert_eq!(global, data + private + alignment);

        let spans = (data <= 128 << 30).then(|| {
            let at = |base, bytes| Arena::hbm(base, bytes).unwrap().backing();
            (at(HBM_BASE + (4 << 30), private), at(HBM_BASE + (8 << 30), data), at(SHARED_BASE, shared))
        });
        if let Some((private, data, shared)) = spans {
            let compact = compact != 0;
            let state =
                ResidentState::from_pools(private, &[data], SRAM_BYTES, shared, &sync_pool(), compact)
                    .unwrap();
            assert_eq!(state.shared.backing.bytes(), arena, "{profile:?} {room:?}");
            assert_eq!(state.hbm.capacity(), data.bytes(), "{cap:?}");
        }
        let Demand(pages, windows) = room else { continue };
        for offset in 0..KERNEL_BYTES / PAGE {
            let span = Arena::hbm(SHARED_BASE + offset * PAGE, arena).unwrap().backing();
            let mut pool = SharedPool::new(span).unwrap();
            for _ in 0..windows {
                let (code, limit) = pool.peek_code().unwrap();
                pool.commit_code(code, limit).unwrap();
            }
            if pages > 0 {
                let (first, _) = pool.find_command_slot(pages, false).unwrap();
                pool.commit_command_slot(first, pages, 1).unwrap();
            }
        }
    }
}

#[test]
fn a_window_shared_by_two_programs_is_counted_once() {
    let mut state = make_state(4 << 20, 1 << 20);
    let kernel = table_free_kernel();
    let staged = stage_offline(&mut state, &kernel);
    let [a, b, c] =
        std::array::from_fn(|_| state.alloc_data(Memory::Hbm, 8192, CACHE_LINE).unwrap());
    let mut programs = vec![];
    for (from, to) in [(a, b), (b, c)] {
        let tensor = |b: ResidentBuffer| Tensor::dense(b.span(), &[128, 32]).unwrap();
        let space =
            IndexSpace { base: [0; 5], grid: [1, 32, 1, 1, 1], box_size: [1, 2, 1, 1, 1], first_tpc: 0 };
        let launch = state
            .bind_tpc_launch(staged, &kernel, &[tensor(from), tensor(to)], &[0x4000], space, Cache::Prefetch)
            .unwrap();
        let node = Node { op: Operation::Tpc(launch), after: vec![] };
        programs.push(prepare_offline(&mut state, &[node]).unwrap());
    }
    let pages = programs.iter().map(PreparedDag::command_pages).sum::<usize>();
    let footprint = |state: &ResidentState| CommandFootprint {
        command_pages: state.shared.total_command_pages() - state.shared.free_command_pages(),
        kernel_windows: state.staged_kernels.len(),
    };
    assert_eq!(footprint(&state), CommandFootprint { command_pages: pages, kernel_windows: 1 });
    // A second copy of the same text takes a window of its own.
    stage_offline(&mut state, &kernel);
    assert_eq!(footprint(&state), CommandFootprint { command_pages: pages, kernel_windows: 2 });
}

#[test]
fn limits_are_the_recorded_pool_and_aperture_bytes() {
    for (profile, data, commands, hbm_shared) in [
        (Stock, 1_099_510_808_576, 134_209_536, 134_217_728),
        (StockWide, 1_099_510_808_576, 234_872_832, 234_881_024),
        (Compact, 1_099_507_662_848, 134_205_440, 134_217_728),
        (CompactWide, 1_099_507_662_848, 234_868_736, 234_881_024),
    ] {
        let limits = profile.limits();
        assert_eq!(limits.global_hbm, 1_099_511_627_776);
        assert_eq!((limits.data, limits.commands), (data, commands));
        assert_eq!(limits.hbm_shared, hbm_shared);
        // The limits are exactly where a reservation starts to fail.
        let fits = |hbm_bytes, shared_bytes| {
            let config = DagConfig { hbm_bytes, shared_bytes };
            DagCandidate::from(config).reservation(profile).is_ok()
        };
        assert!(fits(data, commands));
        assert!(!fits(data + PAGE, commands));
        assert!(!fits(data, commands + PAGE));
    }
}

#[test]
fn a_breakdown_adds_up_for_every_recorded_reservation() {
    for &(profile, data, max_segment_bytes, room, want) in FIXTURES {
        let Demand(command_pages, kernel_windows) = room else { continue };
        let Ok([_, _, _, _, arena, _, _, shared]) = want else { continue };
        let resident = CommandFootprint { command_pages, kernel_windows };
        let config = config(data, room).unwrap();
        let candidate = DagCandidate { config, max_segment_bytes };
        let b = candidate.breakdown(profile, resident).unwrap();
        assert_eq!(b.reservation, candidate.reservation(profile).unwrap());
        assert_eq!(b.limits, profile.limits());
        assert_eq!(b.commands, command_pages as u64 * 4096);
        assert_eq!(b.code, kernel_windows as u64 * 65_536);
        assert_eq!(b.code_alignment, if kernel_windows == 0 { 0 } else { 61_440 });
        assert_eq!(b.commands + b.code + b.code_alignment + b.spare, arena);
        // An arena sized for the footprint has spare room only at the floor.
        assert!(b.spare == 0 || arena == 262_144);
        assert!(shared <= b.limits.hbm_shared);

        // Exactly the spare pages can still be used, and not one more.
        let spare = (b.spare / PAGE) as usize;
        let with = |extra| {
            let command_pages = command_pages + extra;
            candidate.breakdown(profile, CommandFootprint { command_pages, kernel_windows })
        };
        assert_eq!(with(spare).unwrap().spare, 0);
        let refused = with(spare + 1).unwrap_err().to_string();
        assert_eq!(refused, format!("resident programs need {} bytes of a {arena} byte command arena", arena + 4096));
    }
}

#[test]
fn a_breakdown_keeps_the_first_refusal_of_the_reservation() {
    let huge = |command_pages, kernel_windows| CommandFootprint { command_pages, kernel_windows };
    let good = DagCandidate::from(DagConfig::default());
    let error = |c: DagCandidate, f| c.breakdown(Stock, f).unwrap_err().to_string();
    assert_eq!(error(good, huge(usize::MAX, usize::MAX)), "command size overflow");
    assert_eq!(error(good, huge(1, usize::MAX)), "shared command size overflow");
    let mut bad = good;
    bad.config.hbm_bytes = 0;
    assert!(error(bad, huge(usize::MAX, 0)).starts_with("invalid HBM data capacity 0 "));
}
