// SPDX-License-Identifier: MIT OR Apache-2.0
//! Deterministic RFC 6902 for SCAL's original, *unpatched* 1.24.2 input.
//! Only catalog strings, validated ASCII filenames and numbers enter JSON.
use super::{Image, Layout, Plan, Role, Source};
use g2cf_proto::crypto::sha256;
use std::fmt::Write;

// The complete default list. A different pool layout refuses the patch.
const POOLS: &str = "memory/control_cores_memory_pools";
const DEFAULT_POOLS: &str = concat!(
    r#"[{"name":"global_hbm","region_base":0,"size":0,"type":"HBM"},"#,
    r#"{"fill_region":true,"name":"host_shared","region_base":9,"size":128,"type":"HOST"},"#,
    r#"{"name":"hbm_shared","region_base":5,"size":128,"type":"HBM"},"#,
    r#"{"name":"hbm_binary","region_base":0,"size":32,"type":"HBM"}]"#,
);

fn operation(op: &str, path: &str, value: &str) -> String {
    format!(r#"{{"op":"{op}","path":"/gaudi2/{path}","value":{value}}}"#)
}

fn test(path: &str, value: &str) -> String {
    operation("test", path, value)
}

fn name_test(path: &str, value: &str) -> String {
    test(path, &format!(r#""{value}""#))
}

fn stem(file: &str) -> &str {
    file.strip_suffix(".bin")
        .expect("checked firmware filename")
}

fn clusters(ops: &mut Vec<String>) {
    for (i, name) in [
        "compute_tpc",
        "mme",
        "compute_edma",
        "network_edma_0",
        "pdma_rx",
        "pdma_tx",
        "nic_scaleup",
        "nic_scaleout",
        "rotator",
    ]
    .iter()
    .enumerate()
    {
        ops.push(name_test(&format!("cores/engine_clusters/{i}/name"), name));
    }
    // PM is the cluster default, SM and slave have independent child names.
    // Guard the actual members (DCORE2_EDMA_1 is a string, not an object).
    for (field, value) in [
        ("2/qman", r#""DCORE1_MME_0""#),
        (
            "2/engines",
            r#"["DCORE0_EDMA_0","DCORE0_EDMA_1","DCORE1_EDMA_0","DCORE1_EDMA_1","DCORE2_EDMA_0"]"#,
        ),
        ("3/qman", r#""DCORE3_MME_0""#),
        (
            "3/engines",
            concat!(
                r#"["DCORE2_EDMA_1",{"binary_name":"eng_edma_nic_sm","name":"DCORE3_EDMA_0"},"#,
                r#"{"binary_name":"eng_edma_nic_slave","name":"DCORE3_EDMA_1"}]"#,
            ),
        ),
        (
            "3/queues",
            concat!(
                r#"[{"index":0,"scheduler":{"name":"scaleup_send","group":"EDMA_NETWORK_SCALE_UP_SEND_GROUP0","dup_trigger":"DATAQ_2_0"}},"#,
                r#"{"index":1,"scheduler":{"name":"network_garbage_collector_and_reduction","group":"EDMA_NETWORK_GC_REDUCTION_GROUP0","dup_trigger":"DATAQ_2_0"}},"#,
                r#"{"index":2,"scheduler":{"name":"scaleout_receive","group":"EDMA_NETWORK_SCALE_OUT_RECV_GROUP0","dup_trigger":"DATAQ_2_0"}}]"#,
            ),
        ),
        ("4/engines", r#"["PDMA_0"]"#),
        (
            "4/queues",
            concat!(
                r#"[{"index":0,"scheduler":{"dup_trigger":"DATAQ_7_0","group":"PDMA_RX_GROUP","name":"compute_media_scheduler"}},"#,
                r#"{"index":1,"scheduler":{"dup_trigger":"DATAQ_1_0","group":"PDMA_NETWORK_SCALE_OUT_SEND_GROUP","name":"scaleout_send"}}]"#,
            ),
        ),
        ("5/engines", r#"["PDMA_1"]"#),
        (
            "5/queues",
            concat!(
                r#"[{"index":0,"scheduler":{"dup_trigger":"DUP_TRIGGER_PDMA_0","group":"PDMA_TX_DATA_GROUP","name":"compute_media_scheduler"}},"#,
                r#"{"index":1,"scheduler":{"dup_trigger":"DUP_TRIGGER_PDMA_1","group":"PDMA_NETWORK_SCALE_OUT_RECV_GROUP","name":"scaleout_receive"}},"#,
                r#"{"index":2,"scheduler":{"dup_trigger":"DUP_TRIGGER_PDMA_2","group":"PDMA_TX_CMD_GROUP","name":"compute_media_scheduler"}}]"#,
            ),
        ),
        (
            "6/queues",
            concat!(
                r#"[{"index":0,"scheduler":{"name":"scaleup_send","group":"NIC_SEND_SCALE_UP_GROUP","dup_trigger":["DATAQ_6_0","DATAQ_13_0"]}},"#,
                r#"{"index":1,"scheduler":{"name":"scaleup_receive","group":"NIC_RECEIVE_SCALE_UP_GROUP","dup_trigger":["DATAQ_6_0","DATAQ_13_0"]}}]"#,
            ),
        ),
        (
            "7/queues",
            concat!(
                r#"[{"index":0,"scheduler":{"name":"scaleout_send","group":"NIC_SEND_SCALE_OUT_GROUP","dup_trigger":"DATAQ_8_0","bit_mask_offset":0}},"#,
                r#"{"index":1,"scheduler":{"name":"scaleout_receive","group":"NIC_RECEIVE_SCALE_OUT_GROUP","dup_trigger":"DATAQ_8_0","bit_mask_offset":0}}]"#,
            ),
        ),
        (
            "8",
            concat!(
                r#"{"name":"rotator","binary_name":"eng_rot","is_compute":1,"memory_group":"all_cores","engines":["ROT_0","ROT_1"],"#,
                r#""queues":[{"index":0,"scheduler":{"name":"compute_media_scheduler","dup_trigger":"DUP_TRIGGER_ROT_0","group":"RTR_COMPUTE_GROUP"}}]}"#,
            ),
        ),
    ] {
        ops.push(test(&format!("cores/engine_clusters/{field}"), value));
    }
}

fn sm2_stock_guards(ops: &mut Vec<String>) {
    let sm = "sync/sync_managers/2";
    ops.push(test(&format!("{sm}/dcore"), "2"));
    ops.push(test(&format!("{sm}/map_to_userspace"), "true"));
    // Guard every existing pool, including the absence of any later entry.
    ops.push(test(
        &format!("{sm}/sos_pools"),
        concat!(
            r#"[{"name":"completion_group_credits_sos","base_index":0,"size":54},"#,
            r#"{"name":"distributed_completion_group_credits_sos","base_index":54,"size":8},"#,
            r#"{"name":"compute_completion_queues_sfg_sos","base_index":62,"size":256},"#,
            r#"{"name":"host_fence_counters_sos","base_index":318,"size":16}]"#,
        ),
    ));
    ops.push(test(
        &format!("{sm}/monitors_pools"),
        concat!(
            r#"[{"name":"completion_group_credits_monitors","base_index":0,"size":162},"#,
            r#"{"name":"distributed_completion_group_credits_monitors","base_index":162,"size":24},"#,
            r#"{"name":"compute_completion_queue_sfg_monitors","base_index":186,"size":384},"#,
            r#"{"name":"host_fence_counters_monitors","base_index":570,"size":48}]"#,
        ),
    ));
}

fn resources(ops: &mut Vec<String>, layout: Layout, net_pools: bool) {
    for (index, name, region) in [(1, "host_shared", "9"), (2, "hbm_shared", "5")] {
        let pool = format!("memory/control_cores_memory_pools/{index}");
        ops.push(name_test(&format!("{pool}/name"), name));
        ops.push(test(&format!("{pool}/region_base"), region));
    }
    let sm = "sync/sync_managers/2";
    if layout == Layout::Stock {
        if net_pools {
            sm2_stock_guards(ops);
            ops.push(operation(
                "add",
                &format!("{sm}/sos_pools/-"),
                r#"{"name":"g2cf_net_sos","base_index":768,"size":64}"#,
            ));
            ops.push(operation(
                "add",
                &format!("{sm}/monitors_pools/-"),
                r#"{"name":"g2cf_net_monitors","base_index":768,"size":48}"#,
            ));
        }
        return;
    }
    let cg = "sync/sync_managers/3";
    ops.push(test(&format!("{cg}/dcore"), "3"));
    ops.push(test(
        &format!("{cg}/sos_pools/0"),
        r#"{"name":"compute_completion_queues_sos","base_index":1024,"size":384}"#,
    ));
    ops.push(test(
        &format!("{cg}/sos_pools/10"),
        r#"{"name":"compute_sos_set_sos","base_index":2048,"size":2048}"#,
    ));
    for (field, value) in [
        ("name_prefix", r#""compute_completion_queue""#),
        ("number_of_instances", "3"),
        ("sos_depth", "128"),
        ("sos_pool", r#""compute_completion_queues_sos""#),
    ] {
        ops.push(test(&format!("{cg}/completion_queues/0/{field}"), value));
    }
    ops.push(test("memory/tpc_barrier_in_sram", "true"));
    sm2_stock_guards(ops);
    ops.push(operation(
        "add",
        &format!("{sm}/sos_pools/-"),
        r#"{"name":"g2cf_sos","base_index":512,"size":8}"#,
    ));
    ops.push(operation(
        "add",
        &format!("{sm}/monitors_pools/-"),
        r#"{"name":"g2cf_monitors","base_index":640,"size":24}"#,
    ));
    if net_pools {
        ops.push(operation(
            "add",
            &format!("{sm}/sos_pools/-"),
            r#"{"name":"g2cf_net_sos","base_index":768,"size":64}"#,
        ));
        ops.push(operation(
            "add",
            &format!("{sm}/monitors_pools/-"),
            r#"{"name":"g2cf_net_monitors","base_index":768,"size":48}"#,
        ));
    }
    if layout == Layout::FullSram {
        ops.push(operation("replace", "memory/tpc_barrier_in_sram", "false"));
    }
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(2 * bytes.len());
    for b in bytes {
        write!(&mut s, "{b:02x}").unwrap();
    }
    s
}

impl Image {
    /// Lowercase SHA-256 of the entire wrapped file.
    pub fn sha256_hex(&self) -> String {
        hex(&self.sha256)
    }

    pub(super) fn manifest_entry(&self) -> String {
        let role = self.role.key();
        let path = self.role.pointer();
        let name = &self.filename;
        let sha = self.sha256_hex();
        let bytes = self.size();
        let (source, abi) = match self.source {
            Source::Stock => ("stock", "null".to_owned()),
            Source::G2cf => ("g2cf", "null".to_owned()),
            Source::External(abi) => {
                let [magic, version, caps, control_offset] = abi.words();
                let mut tag = self.guarded_tag().map_or_else(String::new, |t| {
                    format!(
                        r#","guarded_tag":{{"offset":{},"marker":{}}}"#,
                        t.offset, t.marker
                    )
                });
                if let Some(d) = self.nic_discovery() {
                    let arc = self.zero_kind_arc_word().map_or_else(String::new, |word| {
                        format!(r#","zero_kind_arc_word":{word}"#)
                    });
                    tag.push_str(&format!(
                        r#","nic_discovery":{{"words":{},"heartbeat_word":{}{arc}}}"#,
                        d.words, d.heartbeat_word
                    ));
                }
                (
                    "external",
                    format!(
                        r#"{{"magic":{magic},"version":{version},"caps":{caps},"control_offset":{control_offset}{tag}}}"#
                    ),
                )
            }
        };
        format!(
            r#"{{"role":"{role}","path":"{path}","file":"{name}","source":"{source}","bytes":{bytes},"sha256":"{sha}","external_abi":{abi}}}"#
        )
    }
}

impl Plan {
    /// Apply once to the original Gaudi 2 document. Every identity and
    /// resource guard precedes the first modification. Never append a
    /// second patch to a site override. Build a new layer and reverify it.
    pub fn patch_json(&self) -> String {
        let mut ops = Vec::new();
        for role in Role::ALL {
            if let Some((name, core, qman)) = role.scheduler() {
                let base = format!("cores/schedulers/{}", role as u8);
                ops.push(name_test(&format!("{base}/name"), name));
                ops.push(name_test(&format!("{base}/core"), core));
                ops.push(name_test(&format!("{base}/qman"), qman));
            }
            ops.push(name_test(
                &role.pointer()["/gaudi2/".len()..],
                stem(role.stock().0),
            ));
        }
        clusters(&mut ops);
        if self.wide_shared {
            ops.push(test(POOLS, DEFAULT_POOLS));
        }
        resources(&mut ops, self.layout, self.net_pools);
        if self.wide_shared {
            ops.push(operation("replace", &format!("{POOLS}/2/size"), "224"));
        }
        for image in &self.files {
            if image.source != Source::Stock {
                let ptr = image.role.pointer();
                let value = format!(r#""{}""#, stem(&image.filename));
                ops.push(operation("replace", &ptr["/gaudi2/".len()..], &value));
            }
        }
        format!("[\n  {}\n]\n", ops.join(",\n  "))
    }

    /// Reproducible distribution manifest. It names the files and hashes
    /// the exact patch bytes. It contains no file contents or site paths.
    pub fn manifest_json(&self) -> String {
        let patch_hash = hex(&sha256(self.patch_json().as_bytes()));
        let layout = match self.layout {
            Layout::Stock => "stock",
            Layout::PrivateSync => "private-sync",
            Layout::FullSram => "full-sram",
        };
        // Absent by default, so existing manifests keep their bytes.
        let pool = if self.wide_shared {
            r#""hbm_shared_mib":224,"#
        } else {
            ""
        };
        let net = if self.net_pools {
            r#""net_pools":true,"#
        } else {
            ""
        };
        let files = self
            .files
            .iter()
            .map(Image::manifest_entry)
            .collect::<Vec<_>>()
            .join(",\n    ");
        format!(
            "{{\n  \"schema\":1,\"target\":\"gaudi2\",\"scal\":\"1.24.2\",\"layout\":\"{layout}\",{pool}{net}\n  \"patch_sha256\":\"{patch_hash}\",\n  \"files\":[\n    {files}\n  ]\n}}\n"
        )
    }
}
