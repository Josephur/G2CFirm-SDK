// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keep the older V3/V4 sets reproducible without silently admitting a
//! cross-product of untested worker, MME and scheduler generations.
use super::{ImagePin, Images, MME_SRAM_B, MME_SRAM_B_64, MmeLayout, Result, check_images};

pub(super) const COMPACT: &str = "f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff";
const PROFILES: &str = "dca3b85620811966ad48de8a38e012b0b15af9c268b9440633087f37a33fda00";
// The same build without the early end of Compact lists.
const PROFILES_FULL: &str = "abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05";
const EDMA: &str = "003cf10e39f00f316c429bcf34d5e23a0feb0027bc5bcdcdd633afdfc61a1947";
const TPC: &str = "4c0d2fc017effaaf056709b03d3ddf148fded95b947ba4a37ddd5215cb299f54";
const TYPED: &str = "056ec28ebf9d116677ef77d722cf9ee6344f7c078bb37d07503221c271d1087e";
const V3: &str = "033c67a687ecaabd73f6ec279d3f5ec349231f9a8c0c3fc0b0c7dc7261bc238e";
const V4: &str = "ebb96bfd56df74647c9aad003a30865a9809440b09fd553fd9f3e2e64376189b";
const BURST: &str = "38207e93829229698becb9259e1651873e302502839a0831cb975e5bd9e8d202";

const MODE5: &str = "ab4938bff1d93c2d864c06bdac0d1f61f60385ab872a1e068bf506c2b94dadb6";
const STREAM: &str = "baca538208fbd58b563652deb181caec3a73a8667ed7dc0d7a58bf2547ba442a";
const V5_PREFIX: &str = "fcef117486231ae9ab2d7f0b22c55dd1baaaffbff8752b056d02ac94aec9f4e1";
const V5: &str = "ef111947b29a081fd1614d7cb6a4204b2e699e44892c9b2898f86570126fc189";
const V5_STAGE_C: &str = "76161a4217d3917b08876c1ec6ea54d8c79eba4502e5b1398e568b51d858ad32";
const V5_PAGE256: &str = "100df607f9b3d62b4b203e7f354dd3e48a81248d9a876229b37e6b966d60a7c4";

type Set = [ImagePin; 4];

const fn workers(
    mme: &'static [&'static str],
    edma: &'static [&'static str],
    tpc: &'static [&'static str],
    sched: &'static [&'static str],
) -> Set {
    [
        ("eng_g2cf_mme.bin", mme),
        ("eng_g2cf_edma.bin", edma),
        ("eng_g2cf_tpc.bin", tpc),
        ("sched_g2cf_cmpt.bin", sched),
    ]
}

pub(super) const PREFIX_COMPACT: Set = workers(&[COMPACT], &[STREAM], &[MODE5], &[V5_PREFIX]);

fn sets(images: Images) -> Vec<Set> {
    let legacy = workers(
        MmeLayout::Compact.pins(),
        &["ca51f97217cbc07d398634d44c57c5998af3a9bc5e2a1828776e7674e2208cb7"],
        if matches!(images, Images::Mixed) {
            &["742c0e3c655d2ef52dd703a594cc747873430211694246fb733d64981e350a17"]
        } else {
            &["ba0a379df85dd0ecbbef98ace187d9a950b245c0be06409f4920f9b62b38439d"]
        },
        if matches!(images, Images::SchedulerGraph) {
            &[
                BURST,
                "d5d58e45a4b8d7359f6657d7aef3df947480a55fdaf39de6e81d9c05c5444cca",
                "4c8932eb69787c427b2ba689765cb2f80ffd527a17acaf13adcbf73c9911b913",
            ]
        } else {
            &["3da75a9a8572190d4d1f4a8130c67e408820f4905880d552485dfc17a180a280"]
        },
    );
    match images {
        Images::SchedulerProgramSram => vec![workers(
            &[MME_SRAM_B, MME_SRAM_B_64],
            &[STREAM],
            &[MODE5],
            &[V5_PREFIX, V5],
        )],
        Images::SchedulerProgram => vec![workers(
            &[COMPACT],
            &[STREAM],
            &[MODE5],
            &[V5_PREFIX, V5, V5_STAGE_C, V5_PAGE256],
        )],
        Images::SchedulerGraph => vec![
            workers(
                &[PROFILES, PROFILES_FULL, COMPACT],
                &[EDMA],
                &[TYPED],
                &[BURST],
            ),
            workers(&[COMPACT], &[EDMA], &[TYPED], &[V4]),
            legacy,
        ],
        Images::MixedTyped => vec![workers(&[COMPACT], &[EDMA], &[TYPED], &[V3]), legacy],
        Images::Mixed => vec![workers(&[COMPACT], &[EDMA], &[TPC], &[V3]), legacy],
        _ => Vec::new(),
    }
}

pub(super) fn check(images: Images) -> Result<()> {
    let mut failures = Vec::new();
    for pins in sets(images) {
        match check_images(include_bytes!("../../combined.json"), &pins) {
            Ok(()) => return Ok(()),
            Err(e) => failures.push(e.to_string()),
        }
    }
    failures.dedup();
    Err(format!("no matching combined image set ({})", failures.join(", ")).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts(kind: Images, hashes: [&str; 4]) -> bool {
        sets(kind).iter().any(|set| {
            set.iter()
                .zip(hashes)
                .all(|((_, pins), h)| pins.contains(&h))
        })
    }

    #[test]
    fn only_qualified_sets() {
        let graph = Images::SchedulerGraph;
        let v5 = Images::SchedulerProgram;
        let sram = Images::SchedulerProgramSram;
        assert!(accepts(sram, [MME_SRAM_B, STREAM, MODE5, V5]));
        assert!(accepts(sram, [MME_SRAM_B_64, STREAM, MODE5, V5]));
        assert!(accepts(sram, [MME_SRAM_B, STREAM, MODE5, V5_PREFIX]));
        assert!(!accepts(sram, [COMPACT, STREAM, MODE5, V5]));
        assert!(!accepts(sram, [MME_SRAM_B, STREAM, MODE5, V5_STAGE_C]));
        assert!(!accepts(v5, [MME_SRAM_B, STREAM, MODE5, V5]));
        for scheduler in [V5_PREFIX, V5, V5_STAGE_C, V5_PAGE256] {
            assert!(accepts(v5, [COMPACT, STREAM, MODE5, scheduler]));
            assert!(!accepts(v5, [COMPACT, EDMA, MODE5, scheduler]));
            assert!(!accepts(graph, [COMPACT, STREAM, MODE5, scheduler]));
        }
        assert!(!accepts(graph, [COMPACT, EDMA, MODE5, V5]));
        assert!(!accepts(v5, [COMPACT, EDMA, TYPED, V5]));
        assert!(!accepts(v5, [COMPACT, EDMA, MODE5, BURST]));
        assert!(accepts(graph, [PROFILES, EDMA, TYPED, BURST]));
        assert!(accepts(graph, [PROFILES_FULL, EDMA, TYPED, BURST]));
        assert!(accepts(graph, [COMPACT, EDMA, TYPED, BURST]));
        for kind in [graph, Images::Mixed, Images::MixedTyped] {
            let legacy = sets(kind).pop().unwrap();
            for &scheduler in legacy[3].1 {
                assert!(accepts(
                    kind,
                    [legacy[0].1[0], legacy[1].1[0], legacy[2].1[0], scheduler]
                ));
            }
        }
        assert!(accepts(graph, [COMPACT, EDMA, TYPED, V4]));
        assert!(accepts(Images::Mixed, [COMPACT, EDMA, TPC, V3]));
        assert!(accepts(Images::MixedTyped, [COMPACT, EDMA, TYPED, V3]));
        for bad in [
            [COMPACT, EDMA, TPC, V4],
            [COMPACT, EDMA, TYPED, V3],
            [PROFILES, EDMA, TYPED, V4],
            [MmeLayout::Compact.pins()[0], EDMA, TYPED, BURST],
        ] {
            assert!(!accepts(graph, bad));
        }
        assert!(!accepts(Images::Mixed, [COMPACT, EDMA, TYPED, V3]));
        assert!(!accepts(Images::MixedTyped, [COMPACT, EDMA, TPC, V3]));
        assert!(!accepts(Images::Stock, [COMPACT, EDMA, TPC, V3]));
    }
}
