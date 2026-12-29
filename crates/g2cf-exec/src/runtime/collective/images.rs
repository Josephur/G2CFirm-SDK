// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact tested input sets for SCAL 1.24.2. Stock files remain at their
//! installation path. The two NIC entries are always vendor images.
use super::{
    super::{ImagePin, ROT_PIN, check_image, check_images, pdma, worker_images},
    Profile, Result,
};
use std::{fs, path::Path};

const STOCK_NIC: [ImagePin; 2] = [
    (
        "eng_nic_scale_out.bin",
        &["c38085f7843a6aa3763ca350740e9b504112f529963cd98c68152f9e894ba531"],
    ),
    (
        "eng_nic_scale_up.bin",
        &["11d861de3d2b7eb5969919afbca35edade0bec744ab34298721e7da68a9b6a75"],
    ),
];

const STOCK_GROUP: [ImagePin; 8] = [
    (
        "eng_edma_nic_pm.bin",
        &["fb21848242e7530c7f9e8de1f4cf9337e3f229665e8d1be0dc71aa2382ad5433"],
    ),
    (
        "eng_edma_nic_slave.bin",
        &["46915daa578f3c528701d848702a0acc42dd9c92c5c298faae6b387cbd7534d9"],
    ),
    (
        "eng_edma_nic_sm.bin",
        &["ce74491546ebf27e0b9401c418fe02f90bbcc5dcd0d29a142cab4404923f2294"],
    ),
    (
        "sched_garbage_reduction.bin",
        &["1097262de96657bc5d5e5b8476325cc19ba02831eec43fd1d6065ddc1196b93f"],
    ),
    (
        "sched_scaleout_recv.bin",
        &["c50a9456a5b7d3836efd3e54229fc4baaf6409d95d52f4b9de4ff3c33c770c29"],
    ),
    (
        "sched_scaleout_send.bin",
        &["19bf126dcbc9b6f8bce46ac96336794be99461ca58b1898d9ed58e267f73f805"],
    ),
    (
        "sched_scaleup_recv.bin",
        &["52e97ccd58cdbaef6f2a7e90c9126a5ac15507884c78322ea6fa5528cb5b999c"],
    ),
    (
        "sched_scaleup_send.bin",
        &["2281437c9c9f08882cdaeef440c5f99aeba977b4ecdd495bc8ffd0e7ca067dff"],
    ),
];

const STOCK_LOCAL: [ImagePin; 7] = [
    (
        "eng_edma_cmpt.bin",
        &["54a8296effb826cb8b1e34a9f0c947c314558283930ae983269c35392130bf63"],
    ),
    (
        "eng_mme_cmpt.bin",
        &["c9627ff988010ab66f00cb0a20516208ca3e10019c9a96abeae276a38b9a3722"],
    ),
    (
        "eng_pdma_rx.bin",
        &["f232252ef8c7025e4b005ffa9d367b9b0958352e7749434106797a8c0efdd275"],
    ),
    (
        "eng_pdma_tx.bin",
        &["e5f780a2d0065baeee357b705bdc48f0dc8d30f061100d0683d3e259ffb5fca8"],
    ),
    (
        "eng_rot.bin",
        &["3b19e55b7862130fb5bb1372c808df25c7bb3f670663dd04e5db080328ebc5fa"],
    ),
    (
        "eng_tpc_cmpt.bin",
        &["c0b4dca5cac030cfc5fd34aa67f97cbe370d4867eed580f485fbfdf3796b6a9e"],
    ),
    (
        "sched_cmpt_media.bin",
        &["abad562f2a0ab9e8bd91310dd68ae0799ef1be18194449174914ce41717a25d3"],
    ),
];

const SCHEDULERS: [ImagePin; 5] = [
    (
        "sched_g2cf_garbage_reduction.bin",
        &["8292b2ecf7c5cf88612305aa1bb8b44a8b9c114de084fad2b786d733da943b85"],
    ),
    (
        "sched_g2cf_scaleout_recv.bin",
        &["8b61fbed51b43a21c1f9583e19f0f14df402ff9d65c91bdc83909e31110d7081"],
    ),
    (
        "sched_g2cf_scaleout_send.bin",
        &["3c1009f934d8f897a56952057e47f4fdc011aaf90efbc9b9bec40da03235bc8e"],
    ),
    (
        "sched_g2cf_scaleup_recv.bin",
        &["6a3c1aa4f84d6ddff3e0886c9c48b500c2bb901eaf65994acd4b19a23787a931"],
    ),
    (
        "sched_g2cf_scaleup_send.bin",
        &["2168a7ad8dfef83cd401391ca1c138f3312274239a4df42dc19340217c9f8c90"],
    ),
];

const STAGING: [ImagePin; 3] = [
    (
        "eng_g2cf_edma_nic_pm.bin",
        &["8bcf38c2223422bbf4b974defe84c50cb3cea5982fa4a85de3950f838d2bd070"],
    ),
    (
        "eng_g2cf_edma_nic_slave.bin",
        &["4472d02f45ba322df0d1cc098861ee95e892a5108061a04f61072ea267f94867"],
    ),
    (
        "eng_g2cf_edma_nic_sm.bin",
        &["90911429e358614f56bbb29f7f5865eecf714004c5dd9f476bf051feec53a7d0"],
    ),
];

const COPY: [ImagePin; 3] = [
    (
        "eng_g2cf_edma_nic_pm.bin",
        &["5d66ddae3801c97850a24f7613575e968f2f641511dae84eb929224df3a406bc"],
    ),
    (
        "eng_g2cf_edma_nic_slave.bin",
        &["114fdadb4f6eb20640d44776c59e5ac68e653ebbabf5f0f7e2e0c2cd6bc5b7fc"],
    ),
    (
        "eng_g2cf_edma_nic_sm.bin",
        &["dc165d15c63387af5750598831ec36c959aa5be8e134bbb68f2fdc4b4e372905"],
    ),
];

impl Profile {
    fn pins(self) -> (Vec<ImagePin>, Vec<ImagePin>) {
        let mut custom = Vec::new();
        let mut stock = STOCK_NIC.to_vec();
        if self.local() {
            custom.extend(worker_images::PREFIX_COMPACT);
            custom.extend([ROT_PIN, pdma::RX, pdma::TX]);
        } else {
            stock.extend(STOCK_LOCAL);
        }
        if self.group() {
            custom.extend(SCHEDULERS);
            custom.extend(if self.copy() { COPY } else { STAGING });
        } else {
            stock.extend(STOCK_GROUP);
        }
        (custom, stock)
    }

    fn config(self) -> &'static [u8] {
        match self {
            Self::StockNetwork => include_bytes!("../../../stock-network.json"),
            Self::Collective { .. } => include_bytes!("../../../collective.json"),
            Self::StockNic { .. } => include_bytes!("../../../stock-nic.json"),
        }
    }

    pub(in crate::runtime) fn check(self) -> Result<()> {
        let (custom, stock) = self.pins();
        check_images(self.config(), &custom)?;
        let dir = crate::host::library_env("HABANA_SCAL_BIN_PATH").ok_or("missing image path")?;
        let root = Path::new("/opt/habanalabs/engines_fw");
        for (name, sha) in stock {
            if fs::read_link(Path::new(&dir).join(name))? != root.join(name) {
                return Err(format!("incorrect stock image path for {name}").into());
            }
            check_image(root, name, sha)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn exactly_seventeen_roles_with_both_stock_nics_and_no_mixed_proof_images() {
        for (profile, count) in [
            (Profile::StockNetwork, 7),
            (Profile::Collective { copy: false }, 8),
            (Profile::Collective { copy: true }, 8),
            (Profile::StockNic { copy: false }, 15),
            (Profile::StockNic { copy: true }, 15),
        ] {
            let (custom, stock) = profile.pins();
            assert_eq!(custom.len(), count);
            assert_eq!(stock.len(), 17 - count);
            assert_eq!(stock[..2], STOCK_NIC);
            let mut names = BTreeSet::new();
            for (file, sha) in custom.iter().chain(&stock) {
                assert!(names.insert(file));
                assert_eq!(sha.len(), 1);
                assert_eq!(sha[0].len(), 64);
            }
            let config = std::str::from_utf8(profile.config()).unwrap();
            let mut replacements = BTreeSet::new();
            for line in config.lines().filter(|l| l.contains("\"op\":\"replace\"")) {
                assert!(!line.contains("/engine_clusters/6"));
                assert!(!line.contains("/engine_clusters/7"));
                if let Some((_, rhs)) = line.split_once("\"value\":\"") {
                    assert!(replacements.insert(format!("{}.bin", rhs.split('"').next().unwrap())));
                }
            }
            assert_eq!(
                replacements,
                custom.iter().map(|p| p.0.to_owned()).collect()
            );
            for (name, _) in STOCK_NIC {
                assert!(
                    config.lines().any(|l| l.contains("\"op\":\"test\"")
                        && l.contains(name.trim_end_matches(".bin")))
                );
            }
            for p in COPY {
                assert_eq!(custom.contains(&p), profile.copy());
            }
            for p in STAGING {
                assert_eq!(custom.contains(&p), profile.group() && !profile.copy());
            }
        }
    }
}
