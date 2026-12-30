// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare the validator's declared rows with byte ranges calculated from
//! descriptor inputs. A buffer span includes the gaps between its rows.
use super::*;
use std::ops::Range;
use validate::{Access, accesses};

// Base, width and pitch are in bytes. Each range excludes its end.
fn rows(base: u64, count: u64, width: u64, pitch: u64) -> impl Iterator<Item = Range<u64>> {
    (0..count).map(move |i| {
        let start = base + i * pitch;
        start..start + width
    })
}

// Expand the actual element axes, including any merged dimensions. There
// is a gap after each expected row except the last in these fixtures.
fn check(view: &Access, kind: Element, write: bool, expected: impl Iterator<Item = Range<u64>>) {
    assert_eq!(view.kind, kind);
    assert_eq!(view.write, write);
    assert!(!view.raw_bytes);
    let bytes = view.kind.bytes();
    let (&(width, step), outer) = view.axes.split_first().unwrap();
    assert_eq!(step, 1);
    let mut starts = vec![view.span.address()];
    for &(count, stride) in outer {
        starts = (0..count)
            .flat_map(|i| {
                starts
                    .iter()
                    .map(move |&s| s + u64::from(i) * u64::from(stride) * bytes)
            })
            .collect();
    }
    let mut actual = starts
        .into_iter()
        .map(|start| start..start + u64::from(width) * bytes);
    let mut end = view.span.address();
    let mut count = 0;
    for row in expected {
        if count == 0 {
            assert_eq!(row.start, view.span.address());
        } else {
            assert!(end < row.start);
        }
        end = row.end;
        assert_eq!(actual.next(), Some(row));
        count += 1;
    }
    assert_eq!(actual.next(), None);
    assert_eq!(view.dense, count == 1);
    assert_eq!(view.span.address() + view.span.bytes(), end);
}

#[test]
fn copy_pitches_are_bytes_on_both_sides() {
    for kind in [Element::U32, Element::Bf16, Element::Fp8_143] {
        for n in [1, 2, 7, 31] {
            let op = Operation::Edma(
                EdmaTransfer::pitched(matrix(0), matrix(1), n, 256, [384, 512], kind).unwrap(),
            );
            let exact = [384, 512].map(|pitch| u64::from(n - 1) * pitch + 256);
            let owned = [0, 1].map(|i| matrix(i).subspan(0, exact[i]).unwrap());
            let views = accesses(&op, &owned).unwrap();
            assert_eq!(views.len(), 2);
            for (i, pitch) in [384, 512].into_iter().enumerate() {
                check(
                    &views[i],
                    kind,
                    i == 1,
                    rows(matrix(i).address(), n.into(), 256, pitch),
                );
                let mut short = owned;
                short[i] = owned[i].subspan(0, exact[i] - 1).unwrap();
                assert_eq!(accesses(&op, &short).err(), Some(PacketError::Address));
            }
        }
    }
}

#[test]
fn tensor_rows_have_separate_input_and_output_pitches() {
    let text = [0; 32];
    let spec = crate::tpc::KernelSpec {
        text_sha384: sha384(&text),
        ..halves::FOLD
    };
    let auth = spec.authenticate(Kernel::binary(&text).unwrap()).unwrap();
    let space = IndexSpace {
        base: [0; 5],
        grid: [1; 5],
        box_size: [1; 5],
        first_tpc: 0,
    };
    let tensors = [0, 1].map(|i| Tensor {
        buffer: matrix(i),
        size: [32, 3, 2, 1, 1],
        stride: [1, [48, 64][i], [192, 256][i], 0, 0],
    });
    let launch = auth
        .launch(
            &[data(), code()],
            code(),
            &tensors,
            &[],
            space,
            Cache::Prefetch,
        )
        .unwrap();
    let views = accesses(&Operation::Tpc(launch), &[data()]).unwrap();
    assert_eq!(views.len(), 2);
    for (i, pitch) in [192, 256].into_iter().enumerate() {
        let base = matrix(i).address();
        let expected = [base, base + 4 * pitch]
            .into_iter()
            .flat_map(|start| rows(start, 3, 128, pitch));
        check(&views[i], Element::F32, i == 1, expected);
    }
}

#[test]
fn matrix_pitches_and_diagonal_writes() {
    use halves::{B_AT, C_AT, buffers, product};
    let [a, b, c] = [0, 1, 2].map(|i| span((64 + i) << 20, 1 << 20));
    let bf = |s: Span, pitch| Bf16Matrix::new(s.address(), s.bytes(), pitch);
    let kn = Gemm::bf16(32, 128, 256, bf(a, 192), bf(b, 320), bf(c, 384)).unwrap();
    let views = accesses(&Operation::Gemm(kn), &[a, b, c]).unwrap();
    assert_eq!(views.len(), 3);
    check(
        &views[0],
        Element::Bf16,
        false,
        rows(a.address(), 32, 256, 384),
    );
    check(
        &views[1],
        Element::Bf16,
        false,
        rows(b.address(), 128, 512, 640),
    );
    check(
        &views[2],
        Element::Bf16,
        true,
        rows(c.address(), 32, 512, 768),
    );

    for (fp8, kind, bytes) in [(false, Element::Bf16, 2), (true, Element::Fp8_143, 1)] {
        for fp32 in [false, true] {
            let nk = product([16, 512, 4096], BLayout::Nk, fp8, fp32, 2048);
            let views = accesses(&nk, &buffers()).unwrap();
            assert_eq!(views.len(), 3);
            check(
                &views[1],
                kind,
                false,
                rows(B_AT, 4096, 512 * bytes, 2048 * bytes),
            );
        }
        let kn = halves::halves(product([32, 1024, 512], BLayout::Kn, fp8, true, 1024));
        let views = accesses(&kn, &buffers()).unwrap();
        assert_eq!(views.len(), 4);
        check(
            &views[1],
            kind,
            false,
            rows(B_AT, 1024, 512 * bytes, 1024 * bytes),
        );
        for (i, start) in [C_AT, C_AT + (16 * 512 + 256) * 4].into_iter().enumerate() {
            check(
                &views[i + 2],
                Element::F32,
                true,
                rows(start, 16, 1024, 2048),
            );
        }
    }
}

#[test]
fn compact_bank_and_row_gaps_are_separate() {
    let fp8 = Input::Fp8_143 {
        bias_a: 7,
        bias_b: 7,
    };
    for (layout, input, kind, bytes) in [
        (BLayout::Kn, Input::Bf16, Element::Bf16, 2),
        (BLayout::Kn, fp8, Element::Fp8_143, 1),
        (BLayout::Nk, fp8, Element::Fp8_143, 1),
    ] {
        let a = span(64 << 20, (3 * 256 + 128) * bytes);
        let b = span(65 << 20, 1 << 20);
        let c = span(66 << 20, (3 * 512 + 256) * 2);
        let routes = span(67 << 20, 8);
        let stride = 256 * 1024;
        let t = CompactTrain::with_layout(
            128,
            256,
            2,
            2,
            &[(2, input)],
            a,
            b,
            3,
            stride,
            c,
            routes,
            layout,
            [256, 384, 512],
        )
        .unwrap();
        let views = accesses(&Operation::CompactMme(t), &[a, b, c, routes]).unwrap();
        assert_eq!(views.len(), 4);
        check(
            &views[0],
            kind,
            false,
            rows(a.address(), 4, 128 * bytes, 256 * bytes),
        );
        let (height, width) = match layout {
            BLayout::Kn => (128, 256),
            BLayout::Nk => (256, 128),
        };
        let matrices = (0..3).flat_map(|i| {
            rows(
                b.address() + i * u64::from(stride),
                height,
                width * bytes,
                384 * bytes,
            )
        });
        check(&views[1], kind, false, matrices);
        check(
            &views[3],
            Element::Bf16,
            true,
            rows(c.address(), 4, 512, 1024),
        );
    }
}
