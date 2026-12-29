// SPDX-License-Identifier: MIT OR Apache-2.0
//! The session owner when three of four cards never get one peer's part.
//! This fabric models the owner's control path only. It carries no payload.
use super::*;

#[test]
fn missing_part_ends_the_session_and_refuses_reuse() {
    let silent = 1;
    for (undrainable, state) in [(None, DrainState::Drained), (Some(3), DrainState::NotDrained)] {
        let mut core = build_fake_core(4, 8, &[0, 1]);
        core.arm(0).unwrap();
        let good = core.submit_report().unwrap();

        core.topology.timeout_secs = 1;
        let fab = core.fabric.as_mut().unwrap();
        fab.waiting = (0..4).filter(|&c| c != silent).collect();
        fab.undrainable = undrainable;
        core.arm(0).unwrap();
        let start = Instant::now();
        let err = core.submit_report().unwrap_err().to_string();
        assert!(start.elapsed() < Duration::from_secs(20), "{:?}", start.elapsed());
        assert_eq!(err, format!("compute exchange deadline ({})", state.as_str()));
        assert_eq!(core.failed, Some(state));
        // The report of the earlier run stays readable. Only the error above
        // tells a caller that the last run failed.
        assert_eq!(core.last_report.as_ref(), Some(&good));

        let fab = core.fabric.as_ref().unwrap();
        assert!(fab.qps_destroyed);
        for (c, card) in fab.cards.iter().enumerate() {
            // Teardown opened the fence of each waiting card with this counter.
            let kept = card.sobs[NET_ARR_OFFSET as usize] != 0;
            assert_eq!(kept, state == DrainState::NotDrained && c != silent);
        }

        // Drained or not, this owner takes no further work in any slot.
        for slot in [0, 1] {
            let err = core.arm(slot).unwrap_err().to_string();
            assert_eq!(err, ExchangeError::BusyWhileRunning.to_string());
        }
        assert!(core.submit_report().is_err());
        assert_eq!(core.abort(), state);
    }
}
