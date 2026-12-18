// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

// Execute the packed fields directly, independently of the SSA and physical
// instruction enums. Model one group of full rows with distinct tensor data.
type Row = [u32; 64];
fn execute(image: &Image, tensors: &mut [Vec<Row>]) {
    let mut v = [[0u32; 64]; 40];
    let mut idx = [0usize; 8];
    let mut body = false;
    let mut issue = |alu: u128, mem: u128, imm: u32, in_loop: bool| {
        let load = (mem >> 18) & 31;
        let coord = ((mem >> 2) & 255) as usize;
        if in_loop && load == 4 {
            idx[0] = 0;
        }
        if in_loop && (alu >> 2) & 63 == 2 {
            let r = ((alu >> 8) & 127) as usize - 112;
            idx[r] = idx[0] + r;
        }
        if in_loop && load == 17 {
            v[((mem >> 10) & 255) as usize] =
                tensors[((mem >> 23) & 511) as usize][idx[coord - 130]];
        }
        if in_loop && (mem >> 61) & 31 == 11 {
            tensors[((mem >> 53) & 255) as usize][idx[((mem >> 45) & 255) as usize - 130]] =
                v[((mem >> 66) & 255) as usize];
        }
        let op = (alu >> 45) & 63;
        if op == 63 {
            return;
        }
        let a = ((alu >> 51) & 255) as usize;
        let b = ((alu >> 59) & 255) as usize;
        let d = ((alu >> 67) & 255) as usize;
        let ty = (alu >> 75) & 15;
        if (op, ty) == (22, 1) {
            assert_eq!(d % 2, 0);
            let src = v[a];
            v[d] = src.map(|x| x << 16);
            v[d + 1] = src.map(|x| x & 0xffff0000);
            return;
        }
        v[d] = std::array::from_fn(|i| {
            let x = || v[a][i];
            let y = || v[b][i];
            let f = || f32::from_bits(x());
            let g = || f32::from_bits(y());
            match (op, ty) {
                (8, 0) if a == 127 => imm,
                (8, 0) if a == 42 => i as u32,
                (8, 0) => x(),
                (0, 0) => f().mul_add(g(), f32::from_bits(v[d][i])).to_bits(),
                (2, 0) => (f() + g()).to_bits(),
                (3, 0) => (f() - g()).to_bits(),
                (1, 0) => (f() * g()).to_bits(),
                (2, 2) => x().wrapping_add(y()),
                (15, 2) => x() | y(),
                (16, 2) => x() & y(),
                (17, 2) => x() ^ y(),
                (16, 3) => x() & (b as u32 - 112),
                (20, 3) => x() << (b - 112),
                (17, 3) => x() ^ (b as u32 - 112),
                (15, 3) => x() | imm,
                (49, 0) => v[a][((b >> (2 * (i / 16))) & 3) * 16 + i % 16],
                (50, 0) => v[a][i ^ 8],
                (44, 0) => v[a][(i & !15) + ((y() >> 2) & 8) as usize + (y() & 7) as usize],
                (17, 1) => x() ^ (imm | imm << 16),
                (1 | 2, 1) => {
                    let half = |shift: u32| {
                        let p = f32::from_bits((x() >> shift) << 16);
                        let q = f32::from_bits((y() >> shift) << 16);
                        let bits = if op == 1 { p * q } else { p + q }.to_bits();
                        (bits + 32767 + ((bits >> 16) & 1)) >> 16
                    };
                    half(0) | (half(16) << 16)
                }
                _ => panic!("unknown vector {op} type {ty}"),
            }
        });
    };
    for word in image.text.chunks_exact(32) {
        let lo = u128::from_le_bytes(word[..16].try_into().unwrap());
        let hi = u128::from_le_bytes(word[16..].try_into().unwrap());
        if lo & 255 == 0x88 {
            body = true;
            continue;
        }
        if lo & 1 == 0 {
            if (lo >> 2) & 63 == 32 {
                break;
            }
            issue(lo, hi, (lo >> 96) as u32, body);
        } else {
            for half in [lo, hi] {
                let imm = (half >> 96) as u32;
                if half & 3 == 1 {
                    issue(half, 31 << 18 | 31 << 61, imm, body);
                } else {
                    issue(63 << 45, half, imm, body);
                }
            }
        }
    }
}

#[test]
fn fork_join_and_row_reduction() {
    let p=Program::parse("input a f32\ninput b f32\nc = const f32 0.5\nx = sub a b\ny = mul x x\nz = sum y\nw = mul z c\nr = add w x\noutput r\noutput y").unwrap();
    for n in [1, 2, 4, 8] {
        let image = p.compile(n).unwrap();
        let mut t = vec![vec![[0; 64]; n as usize]; 4];
        for r in 0..n as usize {
            t[0][r] = std::array::from_fn(|i| ((i + r) as f32).to_bits());
            t[1][r] = [2f32.to_bits(); 64];
        }
        execute(&image, &mut t);
        for r in 0..n as usize {
            let x = |i: usize| (i + r) as f32 - 2.;
            let sum: f32 = (0..64).map(|i| x(i) * x(i)).sum();
            for i in 0..64 {
                assert_eq!(f32::from_bits(t[2][r][i]), sum * 0.5 + x(i));
                assert_eq!(f32::from_bits(t[3][r][i]), x(i) * x(i));
            }
        }
    }
}

#[test]
fn mixed_types_and_multiple_outputs() {
    let p=Program::parse("input x bf16\ninput a u32\ninput b u32\nc = const bf16 2\ny = neg x\nz = mul y c\nr = add z x\nd = and a b\ne = xor a b\nf = or d e\ng = add f a\noutput g\noutput r").unwrap();
    let mut t = vec![vec![[0; 64]; 8]; 5];
    t[0].fill([0x3f804000; 64]);
    t[1].fill([0xf0000005; 64]);
    t[2].fill([0x8000000f; 64]);
    execute(&p.compile(8).unwrap(), &mut t);
    assert_eq!(t[3], vec![[0xe0000014; 64]; 8]);
    assert_eq!(t[4], vec![[0xbf80c000; 64]; 8]);
}

#[test]
fn optimization_and_integrity() {
    let p = Program::parse(
        "input x f32\na = mul x x\nb = mul x x\ndead = sum a\ny = add a b\noutput y",
    )
    .unwrap();
    let q = Program::parse("input x f32\na = mul x x\ny = add a a\noutput y").unwrap();
    let mut text = p.compile(2).unwrap().text;
    assert_eq!(text, q.compile(2).unwrap().text);
    assert!(p.verify(1, &text).is_err());
    text[0] ^= 1;
    assert!(p.verify(2, &text).is_err());
    assert!(p.compile(3).is_err());
}

#[test]
fn reuse_and_limits() {
    let mut s = String::from("input x0 u32\nc = const u32 1\n");
    for i in 1..=96 {
        s.push_str(&format!("x{i} = add x{} c\n", i - 1));
    }
    s.push_str("output x96");
    let mut t = vec![vec![[0; 64]]; 2];
    execute(&Program::parse(&s).unwrap().compile(1).unwrap(), &mut t);
    assert_eq!(t[1][0], [96; 64]);
    assert!(Program::parse(&s).unwrap().compile(8).is_err());
    let mut s = String::from("input x0 f32\n");
    for i in 1..=41 {
        s.push_str(&format!(
            "c{i} = const f32 {i}\nx{i} = add x{} c{i}\n",
            i - 1
        ));
    }
    s.push_str("output x41");
    assert!(
        Program::parse(&s)
            .unwrap()
            .compile(1)
            .unwrap_err()
            .contains("pressure")
    );
}

#[test]
fn malformed_source() {
    for s in [
        "",
        "input x f32",
        "input x u32\noutput z",
        "input x f32\nx = mul x x\noutput x",
        "input x bf16\ninput y f32\nz = add x y\noutput z",
        "input x u32\ny = sum x\noutput y",
        "input x f32\ny = const f32 NaN\noutput y",
        "input x f32\noutput x\ninput y f32",
    ] {
        assert!(Program::parse(s).is_err(), "{s}");
    }
}

#[test]
fn bf16_to_fp32_and_fused_rounding() {
    let p=Program::parse("input x bf16\ninput a f32\ninput b f32\ns = sum x\nc = const f32 -1\ny = fma a b c\nr = bitcast u32 y\noutput r\noutput s").unwrap();
    let mut t = vec![vec![[0; 64]; 4]; 5];
    t[0].fill([0x3f804000; 64]);
    let a = 1. + f32::EPSILON;
    let b = 1. - f32::EPSILON;
    t[1].fill([a.to_bits(); 64]);
    t[2].fill([b.to_bits(); 64]);
    execute(&p.compile(4).unwrap(), &mut t);
    assert_ne!(a.mul_add(b, -1.), a * b - 1.);
    assert_eq!(t[3], vec![[a.mul_add(b, -1.).to_bits(); 64]; 4]);
    assert_eq!(t[4], vec![[192f32.to_bits(); 64]; 4]);
}
