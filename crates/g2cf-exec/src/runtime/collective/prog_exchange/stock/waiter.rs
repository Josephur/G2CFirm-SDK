// SPDX-License-Identifier: MIT OR Apache-2.0
//! Select the compute arrival queue independently of the reader.
use super::*;

pub(super) fn trial(
    waiter: &str,
    mme_plain: bool,
    paired: bool,
    load: bool,
    report: JoinedReportOptions,
) -> Result<Trial> {
    if !(1..=16).contains(&report.steady_runs) {
        return Err("--steady-runs must be in 1..=16".into());
    }
    let reader = match waiter {
        "tpc" => Reader::Tpc,
        "dag-edma" => Reader::Edma,
        "mme" => {
            if mme_plain {
                Reader::MmePlain
            } else {
                Reader::MmeTiled
            }
        }
        "compact" => {
            if mme_plain {
                Reader::CompactPlain
            } else {
                Reader::CompactTiled
            }
        }
        other => return Err(format!("unsupported joined waiter '{other}'").into()),
    };
    if paired && reader != Reader::Tpc {
        return Err("paired qualification requires the TPC reader".into());
    }
    Ok(Trial {
        reader,
        paired,
        load,
        trace: CopyTrace::Off,
        report,
    })
}

impl ExchangeScale {
    /// Opt-in rank-zero compute eDMA arrival checks with the same traffic,
    /// reader, load and reporting choices as the default MME CP0 test.
    pub fn run_edma_waiter(
        self,
        cfg: ProgExchangeConfig,
        reader: &str,
        mme_plain: bool,
        paired: bool,
        load: bool,
        report: JoinedReportOptions,
    ) -> Result<u8> {
        let trial = trial(reader, mme_plain, paired, load, report)?;
        println!("exchange_waiter=edma0 reader={reader} monitor=642");
        run_on(self, cfg, trial, ExchangeWaiter::ComputeEdma(0))
    }
}

#[test]
fn edma_waiter_replays_loaded_readers_paired_arrivals_and_window_refills() -> Result<()> {
    use Reader::*;
    tests::replay_readers(
        &[
            (Edma, 2, 2, 14336, false, true),
            (Tpc, 2, 2, 256, false, true),
            (Tpc, 4, 2, 256, true, false),
            (MmePlain, 2, 2, 4096, false, true),
            (MmeTiled, 4, 2, 14336, false, true),
            (CompactPlain, 2, 2, 4096, false, true),
            (CompactTiled, 4, 2, 14336, false, true),
            (Edma, 2, 512, 256, false, false),
            (CompactTiled, 4, 145, 256, false, false),
        ],
        ExchangeWaiter::ComputeEdma(0),
    )
}
