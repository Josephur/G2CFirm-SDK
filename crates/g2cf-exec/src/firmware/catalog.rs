// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tier B SCAL Gaudi 2 configuration and Tier C 1.24.2 image identities.
//! Indices refer to the unpatched default, independently of enabled ports.
//! The slot order is canonical for the generated file list and patch.
use super::{Choice, Error, Image, MmeImage, Result, Source, digest};
use g2cf_proto::arc_engine::ArcImageKind;
use std::str::FromStr;

/// One binary name in the unmodified SCAL Gaudi 2 1.24.2 configuration.
/// The TPC, MME, compute eDMA and NIC slots each cover a whole cluster.
/// Network eDMA assigns three different images inside one cluster.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[repr(u8)]
pub enum Role {
    Compute,
    ScaleOutRecv,
    ScaleOutSend,
    GarbageReduction,
    ScaleUpRecv,
    ScaleUpSend,
    Tpc,
    Mme,
    Edma,
    EdmaNicPm,
    EdmaNicSm,
    EdmaNicSlave,
    PdmaRx,
    PdmaTx,
    NicScaleUp,
    NicScaleOut,
    Rot,
}

impl Role {
    /// JSON scheduler order, followed by cluster and member order.
    /// Scheduler indices 3 and 4 are physical ARCs 4 and 3 respectively.
    pub const ALL: [Self; 17] = [
        Self::Compute,
        Self::ScaleOutRecv,
        Self::ScaleOutSend,
        Self::GarbageReduction,
        Self::ScaleUpRecv,
        Self::ScaleUpSend,
        Self::Tpc,
        Self::Mme,
        Self::Edma,
        Self::EdmaNicPm,
        Self::EdmaNicSm,
        Self::EdmaNicSlave,
        Self::PdmaRx,
        Self::PdmaTx,
        Self::NicScaleUp,
        Self::NicScaleOut,
        Self::Rot,
    ];

    /// Stable manifest key, also accepted by [Role::from_str].
    pub fn key(self) -> &'static str {
        match self {
            Self::Compute => "sched-compute",
            Self::ScaleOutRecv => "sched-scaleout-recv",
            Self::ScaleOutSend => "sched-scaleout-send",
            Self::GarbageReduction => "sched-garbage-reduction",
            Self::ScaleUpRecv => "sched-scaleup-recv",
            Self::ScaleUpSend => "sched-scaleup-send",
            Self::Tpc => "tpc",
            Self::Mme => "mme",
            Self::Edma => "edma",
            Self::EdmaNicPm => "edma-nic-pm",
            Self::EdmaNicSm => "edma-nic-sm",
            Self::EdmaNicSlave => "edma-nic-slave",
            Self::PdmaRx => "pdma-rx",
            Self::PdmaTx => "pdma-tx",
            Self::NicScaleUp => "nic-scaleup",
            Self::NicScaleOut => "nic-scaleout",
            Self::Rot => "rot",
        }
    }

    /// Scheduler configuration entry and assigned physical core/QMAN.
    pub(super) fn scheduler(self) -> Option<(&'static str, &'static str, &'static str)> {
        Some(match self {
            Self::Compute => ("compute_media_scheduler", "ARCFARM_0", "DCORE1_TPC_0"),
            Self::ScaleOutRecv => ("scaleout_receive", "ARCFARM_1", "DCORE1_TPC_1"),
            Self::ScaleOutSend => ("scaleout_send", "ARCFARM_2", "DCORE1_TPC_2"),
            Self::GarbageReduction => (
                "network_garbage_collector_and_reduction",
                "DCORE1_MME_0",
                "DCORE1_MME_0",
            ),
            Self::ScaleUpRecv => ("scaleup_receive", "ARCFARM_3", "DCORE1_TPC_3"),
            Self::ScaleUpSend => ("scaleup_send", "DCORE3_MME_0", "DCORE3_MME_0"),
            _ => return None,
        })
    }

    pub fn kind(self) -> ArcImageKind {
        if self.scheduler().is_some() {
            ArcImageKind::Scheduler
        } else {
            ArcImageKind::Engine
        }
    }

    /// RFC 6901 pointer to the slot's binary_name in the stock document.
    pub fn pointer(self) -> String {
        if self.scheduler().is_some() {
            return format!("/gaudi2/cores/schedulers/{}/binary_name", self as u8);
        }
        let member = match self {
            Self::EdmaNicSm => "3/engines/1",
            Self::EdmaNicSlave => "3/engines/2",
            Self::EdmaNicPm => "3",
            Self::Tpc => "0",
            Self::Mme => "1",
            Self::Edma => "2",
            Self::PdmaRx => "4",
            Self::PdmaTx => "5",
            Self::NicScaleUp => "6",
            Self::NicScaleOut => "7",
            Self::Rot => "8",
            _ => unreachable!(),
        };
        format!("/gaudi2/cores/engine_clusters/{member}/binary_name")
    }

    // These are hashes, never firmware contents. Keep independent of the
    // Linux runtime and of private image directories in a portable SDK.
    pub(super) fn stock(self) -> (&'static str, &'static str) {
        match self {
            Self::Compute => (
                "sched_cmpt_media.bin",
                "abad562f2a0ab9e8bd91310dd68ae0799ef1be18194449174914ce41717a25d3",
            ),
            Self::ScaleOutRecv => (
                "sched_scaleout_recv.bin",
                "c50a9456a5b7d3836efd3e54229fc4baaf6409d95d52f4b9de4ff3c33c770c29",
            ),
            Self::ScaleOutSend => (
                "sched_scaleout_send.bin",
                "19bf126dcbc9b6f8bce46ac96336794be99461ca58b1898d9ed58e267f73f805",
            ),
            Self::GarbageReduction => (
                "sched_garbage_reduction.bin",
                "1097262de96657bc5d5e5b8476325cc19ba02831eec43fd1d6065ddc1196b93f",
            ),
            Self::ScaleUpRecv => (
                "sched_scaleup_recv.bin",
                "52e97ccd58cdbaef6f2a7e90c9126a5ac15507884c78322ea6fa5528cb5b999c",
            ),
            Self::ScaleUpSend => (
                "sched_scaleup_send.bin",
                "2281437c9c9f08882cdaeef440c5f99aeba977b4ecdd495bc8ffd0e7ca067dff",
            ),
            Self::Tpc => (
                "eng_tpc_cmpt.bin",
                "c0b4dca5cac030cfc5fd34aa67f97cbe370d4867eed580f485fbfdf3796b6a9e",
            ),
            Self::Mme => (
                "eng_mme_cmpt.bin",
                "c9627ff988010ab66f00cb0a20516208ca3e10019c9a96abeae276a38b9a3722",
            ),
            Self::Edma => (
                "eng_edma_cmpt.bin",
                "54a8296effb826cb8b1e34a9f0c947c314558283930ae983269c35392130bf63",
            ),
            Self::EdmaNicPm => (
                "eng_edma_nic_pm.bin",
                "fb21848242e7530c7f9e8de1f4cf9337e3f229665e8d1be0dc71aa2382ad5433",
            ),
            Self::EdmaNicSm => (
                "eng_edma_nic_sm.bin",
                "ce74491546ebf27e0b9401c418fe02f90bbcc5dcd0d29a142cab4404923f2294",
            ),
            Self::EdmaNicSlave => (
                "eng_edma_nic_slave.bin",
                "46915daa578f3c528701d848702a0acc42dd9c92c5c298faae6b387cbd7534d9",
            ),
            Self::PdmaRx => (
                "eng_pdma_rx.bin",
                "f232252ef8c7025e4b005ffa9d367b9b0958352e7749434106797a8c0efdd275",
            ),
            Self::PdmaTx => (
                "eng_pdma_tx.bin",
                "e5f780a2d0065baeee357b705bdc48f0dc8d30f061100d0683d3e259ffb5fca8",
            ),
            Self::NicScaleUp => (
                "eng_nic_scale_up.bin",
                "11d861de3d2b7eb5969919afbca35edade0bec744ab34298721e7da68a9b6a75",
            ),
            Self::NicScaleOut => (
                "eng_nic_scale_out.bin",
                "c38085f7843a6aa3763ca350740e9b504112f529963cd98c68152f9e894ba531",
            ),
            Self::Rot => (
                "eng_rot.bin",
                "3b19e55b7862130fb5bb1372c808df25c7bb3f670663dd04e5db080328ebc5fa",
            ),
        }
    }

    // One V5 Prefix + Compact build. The preview group uses the guarded
    // copy images, never the same-named staging-only eDMA set.
    pub(super) fn g2cf(self) -> Option<(&'static str, &'static str)> {
        Some(match self {
            Self::Compute => (
                "sched_g2cf_cmpt.bin",
                "fcef117486231ae9ab2d7f0b22c55dd1baaaffbff8752b056d02ac94aec9f4e1",
            ),
            Self::Tpc => (
                "eng_g2cf_tpc.bin",
                "ab4938bff1d93c2d864c06bdac0d1f61f60385ab872a1e068bf506c2b94dadb6",
            ),
            Self::Mme => (
                "eng_g2cf_mme.bin",
                "f84ceac2e650360ee2fbf0182e28094df96d77142d39ab4eec4113089f76bcff",
            ),
            Self::Edma => (
                "eng_g2cf_edma.bin",
                "baca538208fbd58b563652deb181caec3a73a8667ed7dc0d7a58bf2547ba442a",
            ),
            Self::ScaleOutRecv => (
                "sched_g2cf_scaleout_recv.bin",
                "8b61fbed51b43a21c1f9583e19f0f14df402ff9d65c91bdc83909e31110d7081",
            ),
            Self::ScaleOutSend => (
                "sched_g2cf_scaleout_send.bin",
                "3c1009f934d8f897a56952057e47f4fdc011aaf90efbc9b9bec40da03235bc8e",
            ),
            Self::GarbageReduction => (
                "sched_g2cf_garbage_reduction.bin",
                "8292b2ecf7c5cf88612305aa1bb8b44a8b9c114de084fad2b786d733da943b85",
            ),
            Self::ScaleUpRecv => (
                "sched_g2cf_scaleup_recv.bin",
                "6a3c1aa4f84d6ddff3e0886c9c48b500c2bb901eaf65994acd4b19a23787a931",
            ),
            Self::ScaleUpSend => (
                "sched_g2cf_scaleup_send.bin",
                "2168a7ad8dfef83cd401391ca1c138f3312274239a4df42dc19340217c9f8c90",
            ),
            Self::EdmaNicPm => (
                "eng_g2cf_edma_nic_pm.bin",
                "5d66ddae3801c97850a24f7613575e968f2f641511dae84eb929224df3a406bc",
            ),
            Self::EdmaNicSm => (
                "eng_g2cf_edma_nic_sm.bin",
                "dc165d15c63387af5750598831ec36c959aa5be8e134bbb68f2fdc4b4e372905",
            ),
            Self::EdmaNicSlave => (
                "eng_g2cf_edma_nic_slave.bin",
                "114fdadb4f6eb20640d44776c59e5ac68e653ebbabf5f0f7e2e0c2cd6bc5b7fc",
            ),
            Self::PdmaRx => (
                "eng_g2cf_pdma_rx.bin",
                "79f42fc4d95b1d230125e741509e5d403d0cb5595e4e5fb1f4059ec8e08def64",
            ),
            Self::PdmaTx => (
                "eng_g2cf_pdma_tx.bin",
                "bf5cf1efafa065be1bdafa95faa97817f7f50b699f537d263f2977835c5b86a5",
            ),
            Self::Rot => (
                "eng_g2cf_rot.bin",
                "8df0b4fe5b0c35c19947d2f417e0ca9b9baf51aad0affabb1c9c2b8d32206897",
            ),
            Self::NicScaleUp | Self::NicScaleOut => return None,
        })
    }

    pub(super) fn resolve(self, choice: &Choice) -> Result<Image> {
        let (source, (file, pin)) = match choice {
            Choice::Stock => (Source::Stock, self.stock()),
            Choice::G2cf => (Source::G2cf, self.g2cf().ok_or(Error::Unavailable(self))?),
            Choice::Mme(mme) => {
                if self != Self::Mme {
                    return Err(Error::Unavailable(self));
                }
                let (file, compact) = self.g2cf().ok_or(Error::Unavailable(self))?;
                let pin = match mme {
                    MmeImage::Compact => compact,
                    MmeImage::Reports => {
                        "dca3b85620811966ad48de8a38e012b0b15af9c268b9440633087f37a33fda00"
                    }
                    MmeImage::SramB => {
                        "26d0a54ac45332447ad3ac15ba38553566539019c040168747dc87fdc6147993"
                    }
                };
                (Source::G2cf, (file, pin))
            }
            Choice::External(custom) => {
                custom.abi.check(self)?;
                if let Some(fields) = custom.discovery {
                    if !matches!(self, Self::NicScaleUp | Self::NicScaleOut)
                        || custom.abi.control_offset > self.control_limit() - 4 * fields.words
                    {
                        return Err(Error::Abi(self));
                    }
                }
                return Ok(Image {
                    role: self,
                    filename: custom.filename.clone(),
                    sha256: custom.sha256,
                    source: Source::External(custom.abi),
                    tag: custom.tag,
                    discovery: custom.discovery,
                    zero_kind_arc_word: custom.zero_kind_arc_word,
                });
            }
            Choice::Inherit => unreachable!("baselines are resolved on construction"),
        };
        Ok(Image {
            role: self,
            filename: file.to_owned(),
            sha256: digest(pin)?,
            source,
            tag: None,
            discovery: None,
            zero_kind_arc_word: None,
        })
    }
}

impl FromStr for Role {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|role| role.key() == s)
            .ok_or(Error::UnknownRole)
    }
}
