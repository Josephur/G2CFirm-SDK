// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check every operand before making any worker page available for staging.
use super::*;
use g2cf_mme_desc::BLayout;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Access {
    span: Span,
    kind: Element,
    // Dense views may reshape. A pitched edge must preserve every row gap.
    pitch: Option<(u32, u32, u32)>,
    writes: bool,
}

impl Access {
    fn new(span: Span, kind: Element, rows: u32, cols: u32, stride: u32, writes: bool) -> Self {
        let pitch = (rows > 1 && cols != stride).then_some((rows, cols, stride));
        Self {
            span,
            kind,
            pitch,
            writes,
        }
    }

    fn product(g: Gemm, data: Span) -> Result<Vec<Self>> {
        if g.tile_count() != 1 {
            return Err("a resident page must contain exactly one MME work descriptor".into());
        }
        let [m, k, n] = g.dimensions();
        let (b_rows, b_cols) = match g.b_layout() {
            BLayout::Kn => (k, n),
            BLayout::Nk => (n, k),
        };
        let input = match g.input() {
            Input::Bf16 => Element::Bf16,
            Input::Fp8_143 { .. } => Element::Fp8_143,
        };
        let mut accesses = Vec::new();
        for (i, (addr, len)) in g.matrix_spans().into_iter().enumerate() {
            let span = data.subspan(addr.checked_sub(data.address()).ok_or("MME base")?, len)?;
            let (rows, cols, kind) = [
                (m, k, input),
                (b_rows, b_cols, input),
                (m, n, Element::Bf16),
            ][i];
            accesses.push(Self::new(
                span,
                kind,
                rows,
                cols,
                g.row_strides()[i],
                i == 2,
            ));
        }
        Ok(accesses)
    }

    fn typed(t: &Launch) -> Result<Vec<Self>> {
        t.views
            .iter()
            .map(|v| {
                let [cols, rows, 1, 1, 1] = v.tensor.size else {
                    return Err("expected a checked pointwise matrix".into());
                };
                Ok(Self::new(
                    v.span,
                    v.operand.element(),
                    rows,
                    cols,
                    v.tensor.stride[1],
                    v.operand.writes(),
                ))
            })
            .collect()
    }

    fn matches(self, other: Self) -> bool {
        self.span == other.span && self.kind == other.kind && self.pitch == other.pitch
    }
}

// Reads resolve to the most recent completed writer. Reusing an exact
// output is legal only across drains, never concurrently or partially.
fn apply(accesses: &[Access], inputs: &[Span], written: &mut Vec<Access>) -> Result<()> {
    for &v in accesses {
        if let Some(old) = written.iter().find(|old| old.span.overlaps(v.span)) {
            if !old.matches(v) {
                return Err("incompatible producer span, element or pitch".into());
            }
        } else if v.writes {
            written.push(v);
        } else if !inputs.iter().any(|s| s.contains(v.span)) {
            return Err("graph read precedes initialization".into());
        }
    }
    Ok(())
}

fn dependency(mme: &[Access], tpc: &[Access]) -> Result<Edge> {
    let mut edge = Edge::Parallel;
    for m in mme {
        for t in tpc {
            if !(m.writes || t.writes) || !m.span.overlaps(t.span) {
                continue;
            }
            if !m.matches(*t) || (m.writes && t.writes) {
                return Err("partial, conflicting or incompatible cross-engine writes".into());
            }
            let next = if m.writes {
                Edge::MmeToTpc
            } else {
                Edge::TpcToMme
            };
            if edge != Edge::Parallel && edge != next {
                return Err("cyclic graph wave".into());
            }
            edge = next;
        }
    }
    Ok(edge)
}

impl Feedback {
    fn check(self) -> Result<()> {
        let len = u32::try_from(self.first.bytes())?;
        let offset = |x: u32| x.is_multiple_of(4) && x < len;
        if len > PAGE as u32
            || !len.is_multiple_of(128)
            || !offset(self.payload)
            || self.stop.is_some_and(|s| !offset(s) || s == self.payload)
            || (self.stop.is_none() && len == PAGE as u32)
        {
            return Err("invalid graph feedback packet".into());
        }
        Ok(())
    }

    pub(super) fn source(self, data: Span, index: usize) -> Result<Span> {
        let start = self
            .first
            .address()
            .checked_sub(data.address())
            .ok_or("feedback base")?;
        let off = start
            .checked_add(u64::from(self.advance) * index as u64)
            .ok_or("feedback advance")?;
        Ok(data.subspan(off, self.first.bytes())?)
    }
}

impl Layout {
    /// Authenticate a reviewed native kernel, bound all matrix and tensor
    /// operands, infer exact within-wave dependencies and prove every read.
    /// The image has a private single-writer page for each resident product.
    pub fn compile(self, req: Request<'_>) -> Result<Program> {
        let limit = u32::try_from(req.order.len())?;
        if !(1..=abi::SLOTS).contains(&limit)
            || !(1..=abi::SLOTS as usize).contains(&req.products.len())
            || req
                .order
                .iter()
                .any(|&p| usize::from(p) >= req.products.len())
        {
            return Err("invalid graph length or page index".into());
        }
        let owned: Vec<_> = req.inputs.iter().chain(req.outputs).copied().collect();
        if !Span::disjoint(&owned) || owned.iter().any(|&s| !self.data.contains(s)) {
            return Err("graph allocations overlap or escape data storage".into());
        }
        let last = owned
            .iter()
            .map(|s| s.address() + s.bytes())
            .max()
            .ok_or("empty graph data")?;
        let data = self
            .data
            .subspan(0, (last - self.data.address()).next_multiple_of(PAGE))?;
        req.feedback.check()?;
        let text = req.kernel.emit()?;
        let kernel = req.kernel.authenticate(Kernel::binary(&text)?)?;
        let typed = TypedPlan {
            grid: [1, req.rows_per_rank, 1, 1, 1],
            split: 1,
            ecb: self.trigger.address() as u32,
            completion: Some(ID + 1),
            hbm: Some(self.data),
            sram: None,
            code: self.code,
            bindings: req.bindings,
            repeat: limit,
            scalars: req.scalars,
            refresh: req.refresh,
        };
        let mut launches = Vec::new();
        let patch = typed.encode_with(&kernel, 1, |launch| launches.push(launch))?;
        let tpc = launches
            .iter()
            .map(Access::typed)
            .collect::<Result<Vec<_>>>()?;
        let mme = req
            .products
            .iter()
            .map(|&g| Access::product(g, data))
            .collect::<Result<Vec<_>>>()?;
        for a in mme.iter().chain(&tpc).flatten() {
            let sets = if a.writes { req.outputs } else { &owned };
            if !sets.iter().any(|s| s.contains(a.span)) {
                return Err("undeclared graph operand or write to input storage".into());
            }
        }
        let mut waves = Vec::new();
        let mut written = Vec::new();
        for (i, (&page, t)) in req.order.iter().zip(&tpc).enumerate() {
            let m = &mme[usize::from(page)];
            let edge = dependency(m, t)?;
            let order = if edge == Edge::TpcToMme {
                [t, m]
            } else {
                [m, t]
            };
            for accesses in order {
                apply(accesses, req.inputs, &mut written)?;
            }
            let source = req.feedback.source(data, i)?;
            if !req.inputs.iter().any(|s| s.contains(source))
                && !(m[2].pitch.is_none() && m[2].span.contains(source))
            {
                return Err("feedback must read input or this wave's contiguous MME result".into());
            }
            waves.push(Wave { mme: page, edge });
        }
        let mut pages = Vec::new();
        for (i, g) in req.products.iter().enumerate() {
            let mut program = Vec::new();
            for engine in 0..2 {
                program.extend(packets::mme_program(g.descriptor(0, engine, 0)?.words())?);
            }
            let (_, image) = pack(
                self.pages.subspan(PAGE * i as u64, PAGE)?,
                Group::Mme,
                4,
                &program,
                &packets::mme_context(CMD_COMMIT),
                &packets::mme_ecb(736, true)?,
            )?;
            pages.extend(image);
        }
        let p = Program {
            layout: self,
            waves,
            pages,
            code: kernel.image(),
            patch,
            feedback: req.feedback,
            rows: req.rows_per_rank,
            data,
        };
        p.ring(1)?;
        p.commands(
            1,
            Options {
                encoding: Encoding::Graph,
                quota: limit,
                policy: CiPolicy::Drain,
                head: 0,
                eos: u32::MAX,
            },
        )?;
        Ok(p)
    }
}

#[test]
fn transposed_dense_weight_edge_preserves_the_physical_view() {
    use crate::arena::Arena;
    use g2cf_mme_desc::Bf16Matrix;

    let mut arena = Arena::hbm(0x1001_6000_5000_0000, 32 << 20).unwrap();
    let (k, n) = (4096_u32, 2048_u32);
    let mut matrix = |rows, cols| {
        let s = arena.persistent(u64::from(rows * cols) * 2, 128).unwrap();
        Bf16Matrix::new(s.address(), s.bytes(), cols)
    };
    let last = Gemm::bf16_long_nk(1, k, n, matrix(1, k), matrix(n, k), matrix(1, n)).unwrap();
    assert!(Access::product(last, arena.backing()).is_err());
    let accesses = Access::product(last.with_repeated_nk(n).unwrap(), arena.backing()).unwrap();
    let weight = accesses[1].span;
    let writer = Access::new(weight, Element::Bf16, n, k, k, true);
    assert_eq!(dependency(&accesses, &[writer]).unwrap(), Edge::TpcToMme);
    let gapped = Access::new(weight, Element::Bf16, n, k - n + 1, k + 1, true);
    assert!(dependency(&accesses, &[gapped]).is_err());
}
