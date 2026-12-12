// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone BF16 products, with a fresh guard check after every drain.
//! The fixture dimensions below apply only to this standalone sweep.

use super::*;
use g2cf_mme_desc::Bf16Matrix;

// Each pair of rounds tests both physical engine assignments. Rotate the
// first of four placements after each pair to balance submission order.
const WARMUPS: usize = 2;
const SAMPLES: usize = 16;
const CASES: &[([u32; 3], [u32; 3])] = &[
    // M, K, N and extra row pitch in elements for A, B, C.
    ([1, 512, 2048], [0; 3]),
    ([1, 8192, 256], [0; 3]),
    ([1, 4096, 2048], [0; 3]),
    ([47, 1024, 1024], [0; 3]),
    ([5, 512, 321], [0; 3]),
    ([1, 512, 641], [0; 3]),
    ([1, 512, 1025], [0; 3]),
    ([7, 1024, 2051], [0; 3]),
    ([3, 512, 16385], [0; 3]),
    ([3, 4096, 1153], [64, 127, 63]),
    ([65, 64, 1025], [3, 7, 11]),
    ([1, 256, 1], [0; 3]),
];

struct Fixture {
    shape: [u32; 3],
    pitch: [u32; 3],
    a: Vec<u8>,
    b: Vec<u8>,
    guarded: Vec<u8>,
}

pub(super) fn sample(state: &mut u32) -> i32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    let magnitude = 1 + (*state % 15) as i32;
    if *state >> 31 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

pub(super) fn store(data: &mut [u8], index: usize, value: f32) {
    let bits = value.to_bits();
    let rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
    data[index * 2..][..2].copy_from_slice(&(rounded as u16).to_le_bytes());
}

impl Fixture {
    fn new(shape: [u32; 3], padding: [u32; 3]) -> Self {
        let [_, k, n] = shape;
        let [pa, pb, pc] = padding;
        let pitch = [k + pa, n + pb, n + pc];
        let [m, k, n] = shape.map(|v| v as usize);
        let [lda, ldb, ldc] = pitch.map(|v| v as usize);
        let mut a = vec![0x5a; m * lda * 2];
        let mut b = vec![0x5a; k * ldb * 2];
        let mut guarded = vec![POISON; 2 * (GUARD as usize + m * ldc)];
        let mut seed = 0x7b12_8a5d;
        let mut left = vec![0i32; m * k];
        let mut right = vec![0i32; n];
        let mut sums = vec![0i32; m * n];

        // Inputs are signed eighths. Pairs of opposite A values cancel
        // exactly in designated columns of B. All other B entries vary
        // independently. Even the absolute sum is below 2^21 in units of
        // 1/64, so every FP32 partial sum is exact regardless of tree order.
        for row in 0..m {
            for p in 0..k {
                let i = row * k + p;
                let x = if p % 2 == 0 {
                    sample(&mut seed)
                } else {
                    -left[i - 1]
                };
                left[i] = x;
                store(&mut a, row * lda + p, x as f32 / 8.0);
            }
        }
        for p in 0..k {
            for (col, y) in right.iter_mut().enumerate() {
                if p % 2 == 0 || col % 127 != 23 {
                    *y = sample(&mut seed);
                }
                store(&mut b, p * ldb + col, *y as f32 / 8.0);
            }
            for (row, output) in sums.chunks_exact_mut(n).enumerate() {
                let x = left[row * k + p];
                for (acc, y) in output.iter_mut().zip(&right) {
                    *acc += x * y;
                }
            }
        }
        for (row, output) in sums.chunks_exact(n).enumerate() {
            for (col, &acc) in output.iter().enumerate() {
                store(
                    &mut guarded[GUARD as usize..],
                    row * ldc + col,
                    acc as f32 / 64.0,
                );
            }
        }
        Self {
            shape,
            pitch,
            a,
            b,
            guarded,
        }
    }

    fn place(&self, pool: Span) -> Result<Matrices> {
        let a = pool.subspan(0, self.a.len() as u64)?;
        let offset = a.bytes().next_multiple_of(128);
        let b = pool.subspan(offset, self.b.len() as u64)?;
        let guarded = pool.subspan(
            (offset + b.bytes()).next_multiple_of(128),
            self.guarded.len() as u64,
        )?;
        let c = guarded.subspan(GUARD, guarded.bytes() - 2 * GUARD)?;
        Ok(Matrices { a, b, c, guarded })
    }

    fn plan(&self, ac: &Matrices, b: Span) -> Result<Gemm> {
        let [m, k, n] = self.shape;
        let [lda, ldb, ldc] = self.pitch;
        let view = |s: Span, pitch| Bf16Matrix::new(s.address(), s.bytes(), pitch);
        Ok(Gemm::bf16(
            m,
            k,
            n,
            view(ac.a, lda),
            view(b, ldb),
            view(ac.c, ldc),
        )?)
    }

    fn check(&self, data: &[u8]) -> Result<()> {
        if self.guarded.len() != data.len() {
            return Err("incorrect BF16 readback length".into());
        }
        if let Some(i) = data.iter().zip(&self.guarded).position(|(x, y)| x != y) {
            return Err(format!(
                "BF16 {:?} pitch {:?} guarded byte {i} got {:#04x}, expected {:#04x}",
                self.shape, self.pitch, data[i], self.guarded[i]
            )
            .into());
        }
        Ok(())
    }
}

impl Session {
    fn geometry_jobs(&mut self, plan: &Gemm, swap: u32, page: &mut u64) -> Result<Vec<Job>> {
        let mut jobs = Vec::new();
        for tile in 0..plan.tile_count() {
            let mut program = Vec::with_capacity(368);
            for engine in 0..2 {
                // On a narrow product the clipped plane can belong to
                // either physical engine. Both always have a valid WD.
                let desc = plan.descriptor(tile, engine ^ swap, 0)?;
                program.extend(packets::mme_program(desc.words())?);
            }
            jobs.push(self.put_page(
                *page,
                Group::Mme,
                &program,
                &packets::mme_context(CMD_COMMIT),
                &packets::mme_ecb(736, true)?,
            )?);
            *page += 1;
        }
        Ok(jobs)
    }

    fn geometry_case(&mut self, f: &Fixture) -> Result<()> {
        let before = self.compute.state.current_value;
        let tx = self.tx.state.current_value;
        let rx = self.rx.state.current_value;
        let h = f.place(self.hbm)?;
        let s = f.place(self.sram)?;
        let locations = [
            ("HHH", &h, h.b),
            ("HSH", &h, s.b),
            ("SSS", &s, s.b),
            ("SHS", &s, h.b),
        ];
        let mut pages = 0;
        let mut jobs = Vec::new();
        for swap in 0..2 {
            for (_, ac, b) in locations {
                jobs.push(self.geometry_jobs(&f.plan(ac, b)?, swap, &mut pages)?);
            }
        }
        let tiles = jobs[0].len() as u64;
        for dst in [&h, &s] {
            self.upload(dst.a, &f.a)?;
            self.upload(dst.b, &f.b)?;
        }
        let poison = vec![POISON; f.guarded.len()];
        let mut samples = [[Duration::ZERO; SAMPLES]; 4];
        eprintln!(
            "checking BF16 {:?} pitch {:?}, {tiles} tiles",
            f.shape, f.pitch
        );
        for round in 0..WARMUPS + SAMPLES {
            for slot in 0..locations.len() {
                let i = (round / 2 + slot) % locations.len();
                let swap = round % 2;
                let (name, ac, _) = locations[i];
                let group = &jobs[swap * locations.len() + i];
                self.upload(ac.guarded, &poison)?;
                let first = self.execute(&group[..1])?;
                let mut end = first.completed;
                for job in &group[1..] {
                    end = self.execute(&[*job])?.completed;
                }
                if round >= WARMUPS {
                    samples[i][round - WARMUPS] = end.duration_since(first.submitted);
                }
                f.check(&self.download(ac.guarded)?)
                    .map_err(|e| format!("{name} swap={swap} round={round}: {e}"))?;
            }
        }
        for dst in [&h, &s] {
            if self.download(dst.a)? != f.a || self.download(dst.b)? != f.b {
                return Err("BF16 input modified".into());
            }
        }
        // Every paired tile has a separately verified CG increment. PDMA
        // counts include staging chunks, command pages and guarded outputs.
        let products = (locations.len() * (WARMUPS + SAMPLES)) as u64;
        let copies = 2 * (h.a.bytes().div_ceil(STAGING) + h.b.bytes().div_ceil(STAGING))
            + pages
            + products * h.guarded.bytes().div_ceil(STAGING);
        if self.compute.state.current_value != before + products * tiles
            || self.tx.state.current_value != tx + copies
            || self.rx.state.current_value != rx + copies
        {
            return Err("BF16 completion count mismatch".into());
        }
        let [m, k, n] = f.shape;
        for ((name, _, _), mut times) in locations.into_iter().zip(samples) {
            times.sort_unstable();
            let median = (times[SAMPLES / 2 - 1] + times[SAMPLES / 2]).as_secs_f64() * 5e5;
            println!(
                "PASS BF16 M={m} K={k} N={n} ABC={name} exact + guards, tiles={tiles} samples={SAMPLES} host submit-to-drain p50={median:.3} us"
            );
        }
        println!(
            "PASS products={products} compute CG={} expected MME signals={} TX={} RX={}",
            products * tiles,
            products * tiles * u64::from(self.mme.num_completions),
            copies,
            copies
        );
        Ok(())
    }

    pub(in crate::runtime) fn geometry(&mut self) -> Result<()> {
        if self.hbm.overlaps(self.shared_span()?) {
            return Err("data overlaps persistent command storage".into());
        }
        for &(shape, padding) in CASES {
            self.geometry_case(&Fixture::new(shape, padding))?;
        }
        println!(
            "Total compute CG={} TX={} RX={}, device timestamps unavailable",
            self.compute.state.current_value,
            self.tx.state.current_value,
            self.rx.state.current_value
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_matches_wire_data_and_checks_row_gaps() {
        let f = Fixture::new([3, 64, 257], [3, 7, 11]);
        let [lda, ldb, ldc] = f.pitch.map(|v| v as usize);
        let read = |bytes: &[u8], i| f32::from_le_bytes([0, 0, bytes[2 * i], bytes[2 * i + 1]]);
        for row in 0..3 {
            for col in 0..257 {
                let sum = (0..64)
                    .map(|p| read(&f.a, row * lda + p) * read(&f.b, p * ldb + col))
                    .sum::<f32>();
                if col % 127 == 23 {
                    assert_eq!(sum, 0.0);
                }
                let rounded = (sum.to_bits() + 32767 + ((sum.to_bits() >> 16) & 1)) & 0xffff0000;
                assert_eq!(
                    read(&f.guarded[GUARD as usize..], row * ldc + col).to_bits(),
                    rounded
                );
            }
        }
        f.check(&f.guarded).unwrap();
        for i in [
            0,
            GUARD as usize,
            GUARD as usize + 2 * 257,
            f.guarded.len() - 1,
        ] {
            let mut broken = f.guarded.clone();
            broken[i] ^= 1;
            assert!(f.check(&broken).is_err());
        }
        let h = f
            .place(
                Arena::hbm(0x1001_6000_4000_0000, 32 << 20)
                    .unwrap()
                    .backing(),
            )
            .unwrap();
        let s = f.place(Arena::sram(SRAM_BYTES).unwrap().backing()).unwrap();
        assert_eq!(f.plan(&h, s.b).unwrap().tile_count(), 1);
        assert!(f.place(s.a).is_err());
    }
}
