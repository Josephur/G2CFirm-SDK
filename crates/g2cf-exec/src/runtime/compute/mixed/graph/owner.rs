// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synchronous exclusive ownership. Only verified, generated pages can
//! reach the queues. No callback into user code while work is outstanding.
use super::*;

/// Terminal, independently checked scheduler and worker results.
pub struct Report {
    pub tokens: Vec<u32>,
    pub publications: usize,
    pub control: abi::Ctrl,
    pub trace: wire::Trace,
    pub mhz: f64,
    /// First CCB copy through last scheduler ACK and reason read.
    pub mailbox: Duration,
    /// Includes starting the worker, reading the final count and draining the worker.
    pub dispatch: Duration,
    pub gap_mean_us: f64,
    pub gap_p95_us: f64,
}

/// Live mappings never escape the owning callback. A failed device
/// operation permanently closes admission, even if its error is caught.
pub struct Owner<'a> {
    session: &'a Session,
    io: Mailbox<'a>,
    sync: Resources,
    pair: Pair,
    workers: Vec<edma::Worker>,
    engines: Vec<tpc_live::Engine>,
    layout: Layout,
    program: Option<Program>,
    generation: u32,
    total: u32,
    ci: [u32; wire::WORKERS],
    legacy: bool,
    failed: bool,
}

/// Acquire one fresh, exclusively leased SCAL context with the pinned
/// graph images. Pass the required page-aligned shared HBM allocation
/// size including metadata. No stock submissions or PDMA are permitted.
///
/// Register [crate::runtime::install_signal_restore_hook] before opening
/// SCAL to restore shutdown and SIGPIPE handling before `f`, on startup
/// failure and during teardown.
pub fn with_owner<T>(shared_bytes: u64, f: impl FnOnce(&mut Owner<'_>) -> Result<T>) -> Result<T> {
    with_image(shared_bytes, false, f)
}

pub(super) fn with_image<T>(
    shared_bytes: u64,
    legacy: bool,
    f: impl FnOnce(&mut Owner<'_>) -> Result<T>,
) -> Result<T> {
    if !(PAGE..=1 << 28).contains(&shared_bytes) || !shared_bytes.is_multiple_of(PAGE) {
        return Err("invalid graph shared allocation".into());
    }
    let images = if legacy {
        Images::MixedTyped
    } else {
        Images::SchedulerGraph
    };
    let s = Session::acquire_sized(images, 32 << 20, shared_bytes)?;
    let result = Owner::open(&s, legacy).and_then(|mut owner| {
        let value = f(&mut owner)?;
        owner.verify()?;
        Ok(value)
    });
    s.dev.finish(result)
}

fn trigger() -> Result<Vec<u8>> {
    let mut ecb = bytes(&packets::tpc_ecb(272)?);
    ecb.resize(PAGE as usize, 0);
    Ok(ecb)
}

fn pages(p: &Program) -> Result<Span> {
    Ok(p.layout.pages.subspan(0, p.pages.len() as u64)?)
}

impl<'a> Owner<'a> {
    fn open(session: &'a Session, legacy: bool) -> Result<Self> {
        let dev = &session.dev;
        let sync = Resources::discover(dev)?;
        dev.check_chain_pools()?;
        let pair = Pair::open(dev, MmeLayout::Compact)?;
        let workers = edma::discover(dev, g2cf_proto::edma::LOOP_CAPS)?;
        let engines = tpc_live::Engine::discover(dev, tpc_indirect::TYPED_CAPS)?;
        if sync.all_counters() != [0; 8]
            || workers.len() != 5
            || engines.len() != 24
            || pair.read()?.iter().any(|c| {
                c.cfg_seq
                    | c.mode
                    | c.wd_seq
                    | c.patched_count
                    | c.skipped_count
                    | c.passthrough_count
                    != 0
            })
        {
            return Err("non-idle graph worker at boot".into());
        }
        let caps = if legacy {
            abi::MIXED_CAPS
        } else {
            wire::GRAPH_CAPS
        };
        let mut io = Mailbox::with_caps(session, caps)?;
        let ci = io.audit()?;
        let layout = Layout::new(session.shared_span()?)?;
        Ok(Self {
            session,
            io,
            sync,
            pair,
            workers,
            engines,
            layout,
            ci,
            legacy,
            program: None,
            generation: 0,
            total: 0,
            failed: false,
        })
    }

    fn checked<T>(&mut self, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if std::mem::replace(&mut self.failed, true) {
            return Err("failed scheduler session".into());
        }
        let result = f(self)?;
        self.failed = false;
        Ok(result)
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Qualify staging at both ends of the allocation before engine work.
    pub(super) fn check_staging(&mut self) -> Result<()> {
        self.checked(|s| {
            if s.program.is_some() || s.generation != 0 {
                return Err("staging qualification requires a fresh session".into());
            }
            let shared = s.layout.shared;
            let last = shared.subspan(shared.bytes() - PAGE, PAGE)?;
            let first = s.layout.flag;
            let words: Vec<_> = (0..1024u32).map(|i| i * 0x10001 + 0x12340000).collect();
            let a = bytes(&words);
            let b: Vec<_> = a.iter().map(|x| !x).collect();
            // Interleave unlike pages so a stale staging slot cannot pass.
            s.io.put(last, &a)?;
            s.io.put(first, &b)?;
            if s.io.get(last)? != a
                || s.io.get(first)? != b
                || s.io.audit()? != s.ci
                || s.sync.all_counters() != [0; 8]
            {
                return Err("staging data, queue or counter mismatch".into());
            }
            Ok(())
        })
    }

    /// Stage the whole data image and verify each resident page. Switching
    /// programs requires the preceding graph to have drained and verified.
    /// Reuse one immutable instruction image throughout a session.
    pub fn install(&mut self, program: Program, image: &[u8]) -> Result<()> {
        if program.layout != self.layout || image.len() as u64 != program.data.bytes() {
            return Err("graph layout or initial data length mismatch".into());
        }
        if self
            .program
            .as_ref()
            .is_some_and(|p| p.code != program.code)
        {
            return Err("a different TPC image requires a fresh owner".into());
        }
        self.verify()?;
        self.checked(|s| {
            let l = s.layout;
            if s.program.is_none() {
                s.sync.mixed_monitors(&s.session.dev.api)?;
                s.io.put(l.code, &program.code)?;
                s.io.put(l.trigger, &trigger()?)?;
            }
            s.io.put(pages(&program)?, &program.pages)?;
            s.io.put(program.data, image)?;
            s.program = Some(program);
            Ok(())
        })?;
        self.verify()
    }

    fn verify(&mut self) -> Result<()> {
        self.checked(|s| {
            let Some(p) = &s.program else { return Ok(()) };
            if s.io.get(pages(p)?)? != p.pages
                || s.io.get(s.layout.code)? != p.code
                || s.io.get(s.layout.trigger)? != trigger()?
            {
                return Err("changed resident MME, code or trigger image".into());
            }
            Ok(())
        })
    }

    fn data_range(&self, span: Span) -> Result<()> {
        if !self.program.as_ref().is_some_and(|p| p.data.contains(span))
            || !span.address().is_multiple_of(PAGE)
            || !span.bytes().is_multiple_of(PAGE)
        {
            return Err("expected installed page-aligned graph data".into());
        }
        Ok(())
    }

    /// Replace complete pages between drains, e.g. to provide fresh inputs.
    pub fn write(&mut self, span: Span, image: &[u8]) -> Result<()> {
        self.data_range(span)?;
        if span.bytes() != image.len() as u64 {
            return Err("graph write length mismatch".into());
        }
        self.checked(|s| s.io.put(span, image))
    }

    pub fn read(&mut self, span: Span) -> Result<Vec<u8>> {
        self.data_range(span)?;
        self.checked(|s| s.io.get(span))
    }

    /// Run the resident graph through STOP, EOS or limit, including all
    /// quota continuations. Verify the child, both groups and every receipt.
    pub fn run(&mut self, options: Options) -> Result<Report> {
        self.checked(|s| s.execute(options))
    }

    fn execute(&mut self, options: Options) -> Result<Report> {
        let p = self.program.as_ref().ok_or("install a graph first")?;
        let limit = p.waves.len() as u32;
        if self.total > wire::SESSION_STEPS - limit
            || self.legacy && options.encoding != Encoding::Mixed
        {
            return Err("scheduler session limit or capability mismatch".into());
        }
        let before = self.pair.read()?;
        let generation = self
            .generation
            .checked_add(1)
            .ok_or("worker generation wrap")?;
        let l = p.layout;
        // These five complete pages are transferred before publication.
        // Validate all continuations before configuring any worker.
        let first = self
            .io
            .next()?
            .checked_add(5)
            .ok_or("scheduler sequence wrap")?;
        let commands = p.commands(first, options)?;
        let mut patch = p.patch;
        patch[1] = generation;
        patch[tpc_indirect::TYPED_WORDS - 1] = generation;
        let patch = bytes(&patch);
        let ring = p.ring(generation)?;
        self.io.put(l.patch, &patch)?;
        self.io.put(l.ring, &ring)?;
        if self.io.get(l.patch)? != patch || self.io.get(l.ring)? != ring {
            return Err("worker descriptor readback mismatch".into());
        }
        let stop = p.feedback.stop.unwrap_or(PAGE as u32 - 4) as usize;
        let mut flag = vec![POISON; PAGE as usize];
        flag[stop..stop + 4].fill(0);
        self.io.put(l.flag, &flag)?;
        self.io.check(l.flag)?;
        if first != self.io.next()? || self.sync.all_counters() != [0; 8] {
            return Err("unexpected graph cursor or non-idle SOBs".into());
        }
        let cfg = [
            l.patch.address() as u32,
            l.data.address() as u32,
            (l.data.address() >> 32) as u32,
            l.data.bytes().try_into()?,
        ];
        tpc_live::publish(&mut self.engines, &cfg, generation)?;
        self.io.poison();
        let job = child::Dispatch {
            ring: l.ring,
            generation,
            bytes: p.feedback.first.bytes().try_into()?,
            commands: &commands,
            expected: None,
        };
        let start = std::time::Instant::now();
        let (publications, mailbox) = job.run(&mut self.io, &self.workers[0], &self.sync)?;
        let dispatch = start.elapsed();
        let c = self.io.check(l.flag)?;
        let n = c.count;
        if !(1..=limit).contains(&n)
            || publications != n.div_ceil(options.quota) as usize
            || c.polls != n + publications as u32
            || c.gaps != n - 1
        {
            return Err(format!("invalid graph terminal progress {c:?}").into());
        }
        let last = &commands[publications - 1];
        let trace = self.io.trace();
        trace
            .check(&self.ci, self.total, n, last[1])
            .map_err(|e| e.to_string())?;
        let (gap_mean_us, gap_p95_us) = metrics(&trace, &c, self.io.mhz)?;
        mme::pair::check_progress(before, self.pair.read()?, None, n)?;
        let total = self.total + n;
        for engine in &mut self.engines {
            let t = engine.wait_ready(generation)?;
            if (t.dispatched, t.patched, t.last_generation, t.last_rows)
                != (total, total, generation, p.rows)
                || [t.page, t.pool_lo, t.pool_hi, t.pool_bytes] != cfg
                || t.ecr | t.eret | t.efa | t.erstatus | t.last_src_off | t.last_dst_off != 0
            {
                return Err(format!("graph TPC progress {t:#x?}").into());
            }
        }
        let mut slots = [u32::from_le_bytes([POISON; 4]); abi::SLOTS as usize];
        let mut tokens = Vec::with_capacity(n as usize);
        for i in 0..n {
            let slot = (options.head + i) % abi::SLOTS;
            let token = self.io.token(slot)?;
            slots[slot as usize] = token;
            tokens.push(token);
        }
        self.io.check_ccb(last, &slots, Some(n as usize))?;
        let reason = if c.flag != 0 {
            abi::STOP
        } else if c.last_token == options.eos {
            abi::EOS
        } else {
            abi::LIMIT
        };
        if tokens.last() != Some(&c.last_token)
            || tokens[..tokens.len() - 1].contains(&options.eos)
            || c.reason != reason
            || (n != limit && reason == abi::LIMIT)
        {
            return Err(format!("graph ring or exit mismatch {c:?}").into());
        }
        let counts = [
            4 * n,
            24 * n,
            if n < limit { 32767 } else { n },
            n,
            n,
            0,
            0,
            0,
        ];
        self.sync.clear_mixed(&self.session.dev.api, counts)?;
        let source = p.feedback.source(p.data, n as usize - 1)?;
        let prefix = source.address() % PAGE;
        let off = source.address() - p.data.address() - prefix;
        let buf = self.io.get(
            p.data
                .subspan(off, (prefix + source.bytes()).next_multiple_of(PAGE))?,
        )?;
        flag[..source.bytes() as usize]
            .copy_from_slice(&buf[prefix as usize..(prefix + source.bytes()) as usize]);
        let token = p.feedback.payload as usize;
        if self.io.get(l.flag)? != flag
            || flag[stop..stop + 4] != c.flag.to_le_bytes()
            || flag[token..token + 4] != c.last_token.to_le_bytes()
            || self.io.get(l.patch)? != patch
            || self.io.get(l.ring)? != ring
            || self.io.get(l.trigger)? != trigger()?
        {
            return Err("graph feedback, guard, trigger or worker page mismatch".into());
        }
        self.generation = generation;
        self.total = total;
        self.ci = trace.ci;
        Ok(Report {
            tokens,
            publications,
            control: c,
            trace,
            mhz: self.io.mhz,
            mailbox,
            dispatch,
            gap_mean_us,
            gap_p95_us,
        })
    }
}
