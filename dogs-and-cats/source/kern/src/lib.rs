// Geometry and texture kernels for the animal builder. Plain std only; called from Python through ctypes.
use std::slice::{from_raw_parts as rd, from_raw_parts_mut as wr};
/// worker threads: PETS_THREADS (default 7). Batches that run several builds side by side use fewer each
fn threads() -> usize { static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *N.get_or_init(|| std::env::var("PETS_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(7).max(1)) }
type V3 = [f32; 3];
#[inline(always)] fn sub(a: V3, b: V3) -> V3 { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
#[inline(always)] fn add(a: V3, b: V3) -> V3 { [a[0]+b[0], a[1]+b[1], a[2]+b[2]] }
#[inline(always)] fn mul(a: V3, s: f32) -> V3 { [a[0]*s, a[1]*s, a[2]*s] }
#[inline(always)] fn dot(a: V3, b: V3) -> f32 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
#[inline(always)] fn cross(a: V3, b: V3) -> V3 { [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }
#[inline(always)] fn len(a: V3) -> f32 { dot(a,a).sqrt() }
#[inline(always)] fn norm(a: V3) -> V3 { let l = len(a); if l > 1e-20 { mul(a, 1.0/l) } else { [0.0,0.0,1.0] } }
#[inline(always)] fn g3(p: &[f32], i: usize) -> V3 { [p[3*i], p[3*i+1], p[3*i+2]] }

/// run f(start, chunk) over equal chunks of `out` (stride values per item) on several threads
fn par<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], stride: usize, f: F) {
    let n = out.len()/stride; if n == 0 { return } if threads() == 1 { f(0, out); return } if n < 1500 && stride < 64 { f(0, out); return }
    let c = ((n + threads()*8 - 1)/(threads()*8)).max(1);
    let q = std::sync::Mutex::new(out.chunks_mut(c*stride).enumerate());
    std::thread::scope(|s| { for _ in 0..threads() { s.spawn(|| loop {
        let j = { q.lock().unwrap().next() };
        match j { Some((i, ch)) => f(i*c, ch), None => break }
    }); } });
}
/// the same for loops with very little work per item: starting threads costs more than it saves unless the array is large
fn light<T: Send, F: Fn(usize, &mut [T]) + Sync>(out: &mut [T], stride: usize, f: F) { if out.len() < 400_000 { if !out.is_empty() { f(0, out) } } else { par(out, stride, f) } }

// ---------------------------------------------------------------- signed distance field
#[inline(always)] fn smin(a: f32, b: f32, k: f32) -> f32 { if k <= 0.0 { return a.min(b) } let h = (k-(a-b).abs()).max(0.0)/k; a.min(b)-h*h*k*0.25 }
#[inline(always)] fn pw(x: f32, n: f32) -> f32 { if n == 2.0 { x*x } else if x <= 1e-9 { 0.0 } else { x.powf(n) } }
fn ell(p: V3, d: &[f32]) -> f32 {
    let q = sub(p, [d[0],d[1],d[2]]);
    let l = [dot(q,[d[3],d[4],d[5]]), dot(q,[d[6],d[7],d[8]]), dot(q,[d[9],d[10],d[11]])];
    let a = [l[0]/d[12], l[1]/d[13], l[2]/d[14]]; let b = [a[0]/d[12], a[1]/d[13], a[2]/d[14]];
    let k0 = len(a); let k1 = len(b); if k1 < 1e-9 { return -d[12].min(d[13]).min(d[14]) }
    k0*(k0-1.0)/k1
}
const TS: usize = 16;
fn tube(p: V3, ns: usize, d: &[f32]) -> f32 {
    let (cap0, cap1) = (d[0], d[1]); let s = &d[2..];
    let (mut best, mut bi, mut bt) = (f32::MAX, 0usize, 0f32);
    for i in 0..ns-1 {
        let a = g3(&s[i*TS..], 0); let b = g3(&s[(i+1)*TS..], 0); let ab = sub(b,a);
        let t = (dot(sub(p,a),ab)/dot(ab,ab).max(1e-12)).clamp(0.0,1.0);
        let e = sub(p, add(a, mul(ab,t))); let dd = dot(e,e);
        if dd < best { best = dd; bi = i; bt = t }
    }
    let (u, w) = (&s[bi*TS..(bi+1)*TS], &s[(bi+1)*TS..(bi+2)*TS]);
    let l = |k: usize| u[k]*(1.0-bt)+w[k]*bt;
    let q = sub(p, [l(0),l(1),l(2)]);
    let a = norm([l(3),l(4),l(5)]); let b = norm([l(6),l(7),l(8)]);
    let (x, y) = (dot(q,a), dot(q,b));
    let ax = norm(sub(g3(w,0), g3(u,0))); let z = dot(q,ax);
    let (ry, n) = if y > 0.0 { (l(10), l(12)) } else { (l(11), l(13)) };
    let rx = l(9);
    let mut zz = 0.0; 
    if bi == 0 && bt <= 0.0 && z < 0.0 { zz = -z/cap0.max(1e-4) } else if bi == ns-2 && bt >= 1.0 && z > 0.0 { zz = z/cap1.max(1e-4) }
    let k = (pw(x.abs()/rx, n)+pw(y.abs()/ry, n)+pw(zz, n)).powf(1.0/n);
    if k < 1e-4 { return -rx.min(ry) }
    let r = (x*x+y*y+if zz>0.0 {z*z} else {0.0}).sqrt();
    // radial distance, softened by the smaller radius so flat sections stay well behaved
    let rad = r*(1.0-1.0/k); rad*0.7 + (k-1.0)*rx.min(ry)*0.3
}
/// body loft along y: a = y0, y1, cap0, cap1, then ns rows of (zm, w, up, down, nu, nd), evenly spaced, cubic in between
fn loft(p: V3, ns: usize, a: &[f32]) -> f32 {
    let (y0,y1,c0,c1) = (a[0],a[1],a[2],a[3]); let s = &a[4..]; let t = (p[1]-y0)/(y1-y0)*(ns-1) as f32; let tc = t.clamp(0.0,(ns-1) as f32); let i = (tc as usize).min(ns-2); let f = tc-i as f32;
    let g = |k: usize| { let v = |j: i32| s[(j.clamp(0,ns as i32-1) as usize)*6+k]; let (q0,q1,q2,q3) = (v(i as i32-1),v(i as i32),v(i as i32+1),v(i as i32+2)); q1+0.5*f*(q2-q0+f*(2.0*q0-5.0*q1+4.0*q2-q3+f*(3.0*(q1-q2)+q3-q0))) };
    let y = p[2]-g(0); let x = p[0]; let rx = g(1); let (ry,n) = if y>0.0 { (g(2),g(4)) } else { (g(3),g(5)) };
    let zz = if t<0.0 { (y0-p[1]).abs()/c0 } else if t>(ns-1) as f32 { (p[1]-y1).abs()/c1 } else { 0.0 };
    let k = (pw(x.abs()/rx,n)+pw(y.abs()/ry,n)+pw(zz,n)).powf(1.0/n); if k<1e-4 { return -rx.min(ry) }
    let e = (p[1]-p[1].clamp(y0.min(y1),y0.max(y1))).abs(); let r = (x*x+y*y+e*e).sqrt(); r*(1.0-1.0/k)*0.75+(k-1.0)*rx.min(ry)*0.25
}
fn line_d(p: V3, ns: usize, s: &[f32], st: usize) -> (f32, f32) {
    let (mut best, mut at) = (f32::MAX, 0f32);
    for i in 0..ns-1 { let a = g3(&s[i*st..],0); let b = g3(&s[(i+1)*st..],0); let ab = sub(b,a);
        let t = (dot(sub(p,a),ab)/dot(ab,ab).max(1e-12)).clamp(0.0,1.0); let e = sub(p, add(a,mul(ab,t))); let dd = dot(e,e);
        if dd < best { best = dd; at = i as f32 + t } }
    (best.sqrt(), at/(ns-1) as f32)
}
/// a box round the axis of every tube and line, and how far around the axis the part can reach: parts that are too far away to matter are skipped
fn boxes(pr: &[f32], off: &[i32]) -> Vec<[f32;7]> {
    off.windows(2).map(|w| { let q = &pr[w[0] as usize..w[1] as usize]; let (ty,ns) = (q[0] as i32,q[4] as usize); let a = &q[5..]; let mut b = [0f32;7];
        if ty == 1 || ty == 3 { let (s,st) = if ty == 1 {(&a[2..],TS)} else {(&a[2..],3)}; for k in 0..3 { b[k] = f32::MAX; b[3+k] = f32::MIN }
            for i in 0..ns { for k in 0..3 { b[k] = b[k].min(s[i*st+k]); b[3+k] = b[3+k].max(s[i*st+k]) } if ty == 1 { for k in 9..12 { b[6] = b[6].max(s[i*st+k]) } } }
            b[6] = if ty == 1 { b[6].max(a[0]).max(a[1])*1.45 } else { 3.0*a[0] } }
        b }).collect()
}
#[inline(always)] fn away(p: V3, b: &[f32;7]) -> f32 { let e = [(b[0]-p[0]).max(p[0]-b[3]).max(0.0),(b[1]-p[1]).max(p[1]-b[4]).max(0.0),(b[2]-p[2]).max(p[2]-b[5]).max(0.0)]; len(e)-b[6] }
fn sdf1(p0: V3, pr: &[f32], off: &[i32], bx: &[[f32;7]]) -> f32 {
    let mut d = 1e3f32;
    for (w,b) in off.windows(2).zip(bx) {
        let q = &pr[w[0] as usize..w[1] as usize];
        let (ty, op, k, mir, ns) = (q[0] as i32, q[1] as i32, q[2], q[3] > 0.5, q[4] as usize); let a = &q[5..];
        for m in 0..(if mir {2} else {1}) {
            let p = if m == 1 { [-p0[0], p0[1], p0[2]] } else { p0 };
            match ty {
                0 | 1 => { 
                    if ty == 0 { let c = [a[0],a[1],a[2]]; let r = a[12].max(a[13]).max(a[14]); let far = len(sub(p,c))-r; if op == 0 && far > d+k+0.3 { continue } if op == 1 && -far < d-k { continue } }
                    if ty == 1 { let e = away(p,b)*0.7; if e > 0.0 && e > (if op == 0 {d} else {-d})+k { continue } }
                    let e = if ty == 0 { ell(p,a) } else { tube(p,ns,a) };
                    d = if op == 0 { smin(d,e,k) } else { -smin(-d, e, k) } }
                4 => { let e = loft(p,ns,a); d = if op == 0 { smin(d,e,k) } else { -smin(-d,e,k) } }
                2 => { let c = sub(p,[a[0],a[1],a[2]]);
                    let l = [dot(c,[a[3],a[4],a[5]])/a[12], dot(c,[a[6],a[7],a[8]])/a[13], dot(c,[a[9],a[10],a[11]])/a[14]];
                    let e = dot(l,l); if e < 9.0 { d -= a[15]*(-e).exp() } }
                3 => { if away(p,b) > 0.0 { continue } let (r,t) = line_d(p,ns,&a[2..],3); let x = r/a[0]; if x < 3.0 { let end = (4.0*t*(1.0-t)).clamp(0.0,1.0).sqrt(); d += a[1]*end*(-x*x).exp() } }
                _ => {}
            }
        }
    }
    d
}
#[no_mangle] pub unsafe extern "C" fn sdf(pts: *const f32, n: usize, pr: *const f32, npr: usize, off: *const i32, noff: usize, out: *mut f32) {
    let (p, pr, off, out) = (rd(pts,3*n), rd(pr,npr), rd(off,noff), wr(out,n));
    let bx = boxes(pr,off); par(out, 1, |s, c| for (i,o) in c.iter_mut().enumerate() { *o = sdf1(g3(p,s+i), pr, off, &bx) });
}
#[inline] fn grad(p: V3, pr: &[f32], off: &[i32], bx: &[[f32;7]], e: f32) -> V3 {
    let k = [[1.0,-1.0,-1.0],[-1.0,-1.0,1.0],[-1.0,1.0,-1.0],[1.0,1.0,1.0f32]]; let mut g = [0f32;3];
    for q in k { let v = sdf1(add(p,mul(q,e)), pr, off, bx); g = add(g, mul(q,v)) }
    mul(g, 1.0/(4.0*e))
}
/// move points onto the surface; w = 0..1 per point strength
#[no_mangle] pub unsafe extern "C" fn project(pts: *mut f32, n: usize, w: *const f32, pr: *const f32, npr: usize, off: *const i32, noff: usize, it: i32, maxstep: f32, nrm: *mut f32) {
    let (p, w, pr, off) = (wr(pts,3*n), rd(w,n), rd(pr,npr), rd(off,noff)); let bx = boxes(pr,off); let bx = &bx[..];
    par(p, 3, |s, c| for i in 0..c.len()/3 { let ww = w[s+i]; if ww <= 0.0 { continue }
        let p0 = [c[3*i],c[3*i+1],c[3*i+2]]; let mut q = p0;
        for _ in 0..it { let d = sdf1(q,pr,off,bx); if d.abs() < 1e-5 { break } let g = grad(q,pr,off,bx,0.003); let l2 = dot(g,g).max(0.05); q = sub(q, mul(g, (d/l2).clamp(-maxstep,maxstep))) }
        for k in 0..3 { c[3*i+k] = p0[k]+(q[k]-p0[k])*ww } });
    if !nrm.is_null() { let p = rd(pts,3*n); let o = wr(nrm,3*n); par(o,3,|s,c| for i in 0..c.len()/3 { let g = norm(grad(g3(p,s+i),pr,off,bx,0.002)); c[3*i..3*i+3].copy_from_slice(&g) }) }
}

// ---------------------------------------------------------------- noise
#[inline(always)] fn hsh(x: i32, y: i32, z: i32, s: u32) -> u32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343) ^ (y as u32).wrapping_mul(0xd8163841) ^ (z as u32).wrapping_mul(0xcb1ab31f) ^ s.wrapping_mul(0x9e3779b9);
    h ^= h>>15; h = h.wrapping_mul(0x2c1b3c6d); h ^= h>>12; h = h.wrapping_mul(0x297a2d39); h ^ (h>>15)
}
#[inline(always)] fn u01(h: u32) -> f32 { (h>>8) as f32/16777216.0 }
fn perlin(p: V3, s: u32) -> f32 {
    let f = [p[0].floor(),p[1].floor(),p[2].floor()]; let i = [f[0] as i32,f[1] as i32,f[2] as i32]; let r = sub(p,f);
    let q = |t: f32| t*t*t*(t*(t*6.0-15.0)+10.0); let (u,v,w) = (q(r[0]),q(r[1]),q(r[2]));
    let g = |a: i32, b: i32, c: i32| { let h = hsh(i[0]+a,i[1]+b,i[2]+c,s)&15; let (x,y,z) = (r[0]-a as f32,r[1]-b as f32,r[2]-c as f32);
        let uu = if h<8 {x} else {y}; let vv = if h<4 {y} else if h==12||h==14 {x} else {z}; (if h&1==0 {uu} else {-uu})+(if h&2==0 {vv} else {-vv}) };
    let l = |a: f32,b: f32,t: f32| a+(b-a)*t;
    l(l(l(g(0,0,0),g(1,0,0),u),l(g(0,1,0),g(1,1,0),u),v),l(l(g(0,0,1),g(1,0,1),u),l(g(0,1,1),g(1,1,1),u),v),w)
}
#[no_mangle] pub unsafe extern "C" fn fbm(pts: *const f32, n: usize, fr: f32, oct: i32, gain: f32, seed: u32, out: *mut f32) {
    let (p, out) = (rd(pts,3*n), wr(out,n));
    par(out,1,|s,c| for (i,o) in c.iter_mut().enumerate() { let q = g3(p,s+i); let (mut f,mut a,mut v,mut t) = (fr,1.0f32,0f32,0f32);
        for k in 0..oct { v += a*perlin(mul(q,f),seed+k as u32*17); t += a*a; f *= 2.03; a *= gain } *o = v/t.sqrt()*1.4 });
}
/// out: F1, F2, random id per cell; frame (9 floats per point, optional) stretches the lookup
#[no_mangle] pub unsafe extern "C" fn worley(pts: *const f32, n: usize, fr: f32, seed: u32, jit: f32, out: *mut f32) {
    let (p, out) = (rd(pts,3*n), wr(out,3*n));
    par(out,3,|s,c| for i in 0..c.len()/3 { let q = mul(g3(p,s+i),fr); let f = [q[0].floor(),q[1].floor(),q[2].floor()]; let (mut a,mut b,mut id) = (9f32,9f32,0f32);
        for x in -1..2 { for y in -1..2 { for z in -1..2 { let k = [f[0] as i32+x,f[1] as i32+y,f[2] as i32+z];
            let h = hsh(k[0],k[1],k[2],seed); let h2 = hsh(k[1],k[2],k[0],seed^77); let h3 = hsh(k[2],k[0],k[1],seed^991);
            let c = [k[0] as f32+0.5+(u01(h)-0.5)*jit,k[1] as f32+0.5+(u01(h2)-0.5)*jit,k[2] as f32+0.5+(u01(h3)-0.5)*jit];
            let e = sub(q,c); let d = dot(e,e); if d < a { b = a; a = d; id = u01(h.rotate_left(13)^h2) } else if d < b { b = d } } } }
        c[3*i] = a.sqrt(); c[3*i+1] = b.sqrt(); c[3*i+2] = id });
}

/// network of creases: borders of cells stretched along a direction. dir: unit vector per point; gap: seed spacing (m); asp: how many times longer than wide.
/// out per point: distance to the nearest border along the surface (m), strength of that border 0..1, number of the cell 0..1, distance to the next border
#[no_mangle] pub unsafe extern "C" fn cracks(pts: *const f32, dir: *const f32, nrm: *const f32, asp: *const f32, n: usize, gap: f32, seed: u32, jit: f32, out: *mut f32) {
    let (p, d, nn, asp, out) = (rd(pts,3*n), rd(dir,3*n), rd(nrm,3*n), rd(asp,n), wr(out,4*n)); let fr = 1.0/gap;
    par(out,4,|s,c| { let mut near: Vec<([f32;3],u32,f32)> = Vec::with_capacity(96); for i in 0..c.len()/4 {
        let q = mul(g3(p,s+i),fr); let t = g3(d,s+i); let m = g3(nn,s+i); let a = asp[s+i].max(1.0); let k = 1.0-1.0/(a*a); let len = 1.45*a.powf(0.6667)+0.35; near.clear();
        let f = [q[0].floor() as i32,q[1].floor() as i32,q[2].floor() as i32]; let e = [(t[0].abs()*len+1.4) as i32,(t[1].abs()*len+1.4) as i32,(t[2].abs()*len+1.4) as i32];
        let mut best = (1e9f32,0usize);
        for x in -e[0]..=e[0] { for y in -e[1]..=e[1] { for z in -e[2]..=e[2] { let w = [f[0]+x,f[1]+y,f[2]+z];
            let o = [w[0] as f32+0.5-q[0],w[1] as f32+0.5-q[1],w[2] as f32+0.5-q[2]]; let al = dot(o,t); if al.abs() > len+0.9 || dot(o,o)-al*al > 3.4 { continue }
            let h = hsh(w[0],w[1],w[2],seed); let h2 = hsh(w[1],w[2],w[0],seed^77); let h3 = hsh(w[2],w[0],w[1],seed^991);
            let v = [o[0]+(u01(h)-0.5)*jit,o[1]+(u01(h2)-0.5)*jit,o[2]+(u01(h3)-0.5)*jit]; let al = dot(v,t); let dd = dot(v,v)-k*al*al;
            if dd < best.0 { best = (dd,near.len()) } near.push((v,h.rotate_left(13)^h2,dd)) } } }
        let (v0,h0,d0) = near[best.1]; let (mut b1,mut b2,mut st) = (9f32,9f32,0f32);
        for (j,&(v,h,dd)) in near.iter().enumerate() { if j == best.1 || dd > d0+3.0 { continue } let u = sub(v,v0); let al = dot(u,t); let mut g = [u[0]-k*al*t[0],u[1]-k*al*t[1],u[2]-k*al*t[2]]; let gm = dot(g,m); for r in 0..3 { g[r] -= gm*m[r] }
            let l = dot(g,g).sqrt(); if l < 0.05 { continue } let x = 0.5*(dd-d0)/l; if x < b1 { b2 = b1; b1 = x; let y = h0^h; st = u01(y.wrapping_mul(0x9E3779B1)^(y>>15)) } else if x < b2 { b2 = x } }
        c[4*i] = b1*gap; c[4*i+1] = st; c[4*i+2] = u01(h0); c[4*i+3] = b2*gap } });
}

// ---------------------------------------------------------------- quad mesh
/// one Catmull-Clark step. q: nq*4, out quads: 4*nq*4 with children of face f at 4f..4f+3 (child k keeps corner k at its corner 0... see order below)
/// new vertices: old | edges | faces. returns number of edges. epair (2*ne), eface(2*ne, -1 if border) must be sized 4*nq*2
#[no_mangle] pub unsafe extern "C" fn edges(q: *const i32, nq: usize, ep: *mut i32, fe: *mut i32) -> usize {
    let q = rd(q,4*nq); let ep = wr(ep,8*nq); let fe = wr(fe,4*nq);
    let mut k: Vec<(u64,u32)> = Vec::with_capacity(4*nq);
    for f in 0..nq { for c in 0..4 { let a = q[4*f+c] as u64; let b = q[4*f+(c+1)%4] as u64; k.push(((a.min(b)<<32)|a.max(b),(4*f+c) as u32)) } }
    k.sort_unstable(); let mut n = 0usize; let mut last = u64::MAX;
    for (e,h) in k { if e != last { ep[2*n] = (e>>32) as i32; ep[2*n+1] = (e&0xffffffff) as i32; n += 1; last = e } fe[h as usize] = (n-1) as i32 }
    n
}
/// attributes (nc per vertex) through one Catmull-Clark step; smooth = 0 gives plain linear
#[no_mangle] pub unsafe extern "C" fn cc(q: *const i32, nq: usize, nv: usize, ep: *const i32, ne: usize, fe: *const i32, a: *const f32, nc: usize, smooth: i32, out: *mut f32, oq: *mut i32) {
    let q = rd(q,4*nq); let ep = rd(ep,2*ne); let fe = rd(fe,4*nq); let a = rd(a,nv*nc); let o = wr(out,(nv+ne+nq)*nc);
    let (ov, r) = o.split_at_mut(nv*nc); let (oe, of) = r.split_at_mut(ne*nc);
    light(of,nc,|s,c| for i in 0..c.len()/nc { for k in 0..nc { c[i*nc+k] = 0.25*(0..4).map(|j| a[q[4*(s+i)+j] as usize*nc+k]).sum::<f32>() } });
    let mut cnt = vec![0u8;ne]; let mut fs = vec![0f32;ne*nc];
    for f in 0..nq { for c in 0..4 { let e = fe[4*f+c] as usize; cnt[e] += 1; for k in 0..nc { fs[e*nc+k] += of[f*nc+k] } } }
    for e in 0..ne { let (u,v) = (ep[2*e] as usize,ep[2*e+1] as usize); for k in 0..nc { let m = 0.5*(a[u*nc+k]+a[v*nc+k]); oe[e*nc+k] = if smooth!=0 && cnt[e]==2 { 0.5*m+0.25*fs[e*nc+k] } else { m } } }
    if smooth == 0 { ov.copy_from_slice(a) } else {
        let mut val = vec![0f32;nv]; let mut bnd = vec![0u8;nv]; let mut es = vec![0f32;nv*nc]; let mut bs = vec![0f32;nv*nc]; let mut fv = vec![0f32;nv*nc]; let mut nf = vec![0f32;nv];
        for e in 0..ne { let (u,v) = (ep[2*e] as usize,ep[2*e+1] as usize); val[u]+=1.0; val[v]+=1.0;
            for k in 0..nc { let m = 0.5*(a[u*nc+k]+a[v*nc+k]); es[u*nc+k]+=m; es[v*nc+k]+=m; if cnt[e]==1 { bs[u*nc+k]+=m; bs[v*nc+k]+=m } }
            if cnt[e]==1 { bnd[u]+=1; bnd[v]+=1 } }
        for f in 0..nq { for c in 0..4 { let v = q[4*f+c] as usize; nf[v]+=1.0; for k in 0..nc { fv[v*nc+k]+=of[f*nc+k] } } }
        for v in 0..nv { let n = val[v].max(1.0); for k in 0..nc { let p = a[v*nc+k]; let i = v*nc+k;
            ov[i] = if bnd[v]==2 { 0.5*p+0.25*bs[i] } else if bnd[v]>0 { p } else { (fv[i]/nf[v].max(1.0)+2.0*es[i]/n+(n-3.0)*p)/n } } }
    }
    if !oq.is_null() { let oq = wr(oq,16*nq); for f in 0..nq { let fc = (nv+ne+f) as i32; for c in 0..4 { let e0 = nv as i32+fe[4*f+c]; let e1 = nv as i32+fe[4*f+(c+3)%4];
        // keep the parent's (u,v) orientation: child c has parent corner c at its own corner c
        let mut t = [0i32;4]; t[c] = q[4*f+c]; t[(c+1)%4] = e0; t[(c+2)%4] = fc; t[(c+3)%4] = e1; oq[16*f+4*c..16*f+4*c+4].copy_from_slice(&t) } } }
}
/// vertex neighbours: CSR of edge neighbours and face-diagonal neighbours; returns length used
#[no_mangle] pub unsafe extern "C" fn adjacency(q: *const i32, nq: usize, nv: usize, start: *mut i32, nb: *mut i32) -> usize {
    let q = rd(q,4*nq); let st = wr(start,nv+1); st.fill(0);
    for f in 0..nq { for c in 0..4 { st[q[4*f+c] as usize+1] += 2 } }
    for i in 0..nv { st[i+1] += st[i] }
    let tot = st[nv] as usize; let nb = wr(nb,tot); let mut cur: Vec<i32> = st[..nv].to_vec();
    // each corner contributes the next vertex and the diagonal; on a closed mesh that covers every edge once per vertex
    for f in 0..nq { for c in 0..4 { let v = q[4*f+c] as usize; let i = cur[v] as usize; nb[i] = q[4*f+(c+1)%4]; nb[i+1] = q[4*f+(c+2)%4]; cur[v] += 2 } }
    tot
}
#[no_mangle] pub unsafe extern "C" fn vnormals(p: *const f32, nv: usize, q: *const i32, nq: usize, out: *mut f32) {
    let p = rd(p,3*nv); let q = rd(q,4*nq); let o = wr(out,3*nv); o.fill(0.0);
    for f in 0..nq { let v = [q[4*f] as usize,q[4*f+1] as usize,q[4*f+2] as usize,q[4*f+3] as usize]; let n = cross(sub(g3(p,v[2]),g3(p,v[0])),sub(g3(p,v[3]),g3(p,v[1]))); for i in v { for k in 0..3 { o[3*i+k]+=n[k] } } }
    light(o,3,|_,c| for i in 0..c.len()/3 { let n = norm([c[3*i],c[3*i+1],c[3*i+2]]); c[3*i..3*i+3].copy_from_slice(&n) });
}
/// generic neighbour smoothing of nc channels; w per vertex strength
#[no_mangle] pub unsafe extern "C" fn smooth(st: *const i32, nb: *const i32, nv: usize, a: *mut f32, nc: usize, w: *const f32, it: i32) {
    let st = rd(st,nv+1); let nb = rd(nb,st[nv] as usize); let w = rd(w,nv); let mut src = rd(a,nv*nc).to_vec(); let a = wr(a,nv*nc);
    for _ in 0..it { { let s0 = &src; light(a,nc,|s,c| for i in 0..c.len()/nc { let v = s+i; let ww = w[v]; let r = &nb[st[v] as usize..st[v+1] as usize]; if ww<=0.0||r.is_empty() { c[i*nc..i*nc+nc].copy_from_slice(&s0[v*nc..v*nc+nc]); continue }
            for k in 0..nc { let (mut m,mut t) = (0f32,0f32); for (j,&u) in r.iter().enumerate() { let g = if j&1==0 {1.0} else {0.5}; m += g*s0[u as usize*nc+k]; t += g } c[i*nc+k] = s0[v*nc+k]*(1.0-ww)+ww*m/t } }); }
        src.copy_from_slice(a) }
}
/// Swift-Hohenberg stripes on the mesh. dir: unit tangent the stripes run along, lam: wavelength (m), ani: 0..1 alignment
#[no_mangle] pub unsafe extern "C" fn stripes(p: *const f32, nv: usize, st: *const i32, nb: *const i32, dir: *const f32, lam: *const f32, ani: *const f32, h: *mut f32, r: f32, g: f32, it: i32, dt: f32) {
    let p = rd(p,3*nv); let st = rd(st,nv+1); let nb = rd(nb,st[nv] as usize); let dir = rd(dir,3*nv); let lam = rd(lam,nv); let ani = rd(ani,nv); let h = wr(h,nv);
    // precompute per-neighbour weights: isotropic Laplacian and along-stripe diffusion, both in units of the wavelength
    let m = st[nv] as usize; let mut w = vec![0f32;2*m]; 
    { let mut parts: Vec<(usize,&mut [f32])> = vec![]; let mut rest = &mut w[..]; let ch = nv/(threads()*4)+1; let mut v = 0; while v < nv { let e = (v+ch).min(nv); let l = 2*(st[e]-st[v]) as usize; let (a,b) = rest.split_at_mut(l); parts.push((v,a)); rest = b; v = e }
      let q = std::sync::Mutex::new(parts.into_iter());
      std::thread::scope(|s| { for _ in 0..threads() { s.spawn(|| loop { let j = { q.lock().unwrap().next() }; let Some((v0,a)) = j else { break }; let base = st[v0] as usize; let mut v = v0;
        while v < nv && ((st[v] as usize-base)*2) < a.len() { let (s0,s1) = (st[v] as usize,st[v+1] as usize); let k0 = 6.2831853/lam[v]; let x = g3(p,v); let d = g3(dir,v); let n = (s1-s0) as f32; let mut mean = 0f32;
            for i in s0..s1 { let e = sub(g3(p,nb[i] as usize),x); mean += dot(e,e) } mean = (mean/n).max(1e-12);
            // Laplacian ~ 4/mean * average difference (2-D); limit so that very coarse spots stay stable
            let c = (4.0/(mean*k0*k0)).min(1.1);
            for i in s0..s1 { let e = sub(g3(p,nb[i] as usize),x); let l2 = dot(e,e).max(1e-14); let t = dot(e,d); let al = t*t/l2; let j = 2*(i-base); a[j] = c/n; a[j+1] = 2.0*c/n*al*al*ani[v] }
            v += 1 } }); } }); }
    let mut l1 = vec![0f32;2*nv]; let mut h2 = vec![0f32;nv];
    for _ in 0..it {
        { let hh = &*h; let w = &w; light(&mut l1,2,|s,c| for i in 0..c.len()/2 { let v = s+i; let x = hh[v]; let (mut a,mut b) = (0f32,0f32); for j in st[v] as usize..st[v+1] as usize { let e = hh[nb[j] as usize]-x; a += w[2*j]*e; b += w[2*j+1]*e } c[2*i] = x+a; c[2*i+1] = b }); }
        { let hh = &*h; let w = &w; let l1 = &l1; light(&mut h2,1,|s,c| for (i,o) in c.iter_mut().enumerate() { let v = s+i; let x = hh[v]; let y = l1[2*v]; let mut a = 0f32; for j in st[v] as usize..st[v+1] as usize { a += w[2*j]*(l1[2*nb[j] as usize]-y) }
            let sh = y+a; *o = (x+dt*(r*x-sh+g*x*x-x*x*x+l1[2*v+1])).clamp(-2.0,2.0) }); }
        h.copy_from_slice(&h2);
    }
}
/// smear values along dir (line integral convolution by repeated weighted averaging)
#[no_mangle] pub unsafe extern "C" fn smear(p: *const f32, nv: usize, st: *const i32, nb: *const i32, dir: *const f32, h: *mut f32, pow: f32, it: i32) {
    let p = rd(p,3*nv); let st = rd(st,nv+1); let nb = rd(nb,st[nv] as usize); let dir = rd(dir,3*nv); let h = wr(h,nv); let mut t = h.to_vec();
    for _ in 0..it { light(h,1,|s,c| for (i,o) in c.iter_mut().enumerate() { let v = s+i; let x = g3(p,v); let d = g3(dir,v); let (mut a,mut b) = (t[v]*0.6,0.6f32);
        for j in st[v] as usize..st[v+1] as usize { let u = nb[j] as usize; let e = sub(g3(p,u),x); let q = dot(e,d); let w = (q*q/dot(e,e).max(1e-14)).powf(pow); a += w*t[u]; b += w } *o = a/b }); t.copy_from_slice(h) }
}

// ---------------------------------------------------------------- texture raster
/// base-face uv (4 corners each) + subdivision level -> writes nc channels of vertex attributes into a size*size image
#[no_mangle] pub unsafe extern "C" fn raster(q: *const i32, nq: usize, lev: i32, buv: *const f32, bmask: *const u8, a: *const f32, nv: usize, nc: usize, size: usize, img: *mut f32, cov: *mut u8) {
    let q = rd(q,4*nq); let nb = nq>>(2*lev); let buv = rd(buv,nb*8); let bmask = rd(bmask,nb); let a = rd(a,nv*nc); let img = wr(img,size*size*nc); let cov = wr(cov,size*size);
    let rows = size/(threads()*4)+1; let sz = size as f32;
    // uv of every sub-quad corner follows from the child path
    let uvq = |f: usize| -> [[f32;2];4] { let b = f>>(2*lev); let mut c = [[0.0f32,0.0],[1.0,0.0],[1.0,1.0],[0.0,1.0]];
        for l in (0..lev).rev() { let k = (f>>(2*l))&3; let m = |x: [f32;2],y: [f32;2]| [(x[0]+y[0])*0.5,(x[1]+y[1])*0.5]; let ctr = m(c[0],c[2]); let mut n = [[0f32;2];4]; n[k] = c[k]; n[(k+1)%4] = m(c[k],c[(k+1)%4]); n[(k+2)%4] = ctr; n[(k+3)%4] = m(c[k],c[(k+3)%4]); c = n }
        let u = &buv[8*b..8*b+8]; let mut r = [[0f32;2];4]; for i in 0..4 { let (s,t) = (c[i][0],c[i][1]); let w = [(1.0-s)*(1.0-t),s*(1.0-t),s*t,(1.0-s)*t]; for k in 0..2 { r[i][k] = (w[0]*u[k]+w[1]*u[2+k]+w[2]*u[4+k]+w[3]*u[6+k])*sz } } r };
    // bin by rows so threads never share pixels
    let nbin = size.div_ceil(rows); let mut bins: Vec<Vec<u32>> = vec![vec![];nbin];
    for b in 0..nb { if bmask[b]==0 { continue } let ys = [buv[8*b+1],buv[8*b+3],buv[8*b+5],buv[8*b+7]]; let lo = (ys.iter().cloned().fold(9f32,f32::min)*sz-1.0).max(0.0) as usize/rows; let hi = ((ys.iter().cloned().fold(-9f32,f32::max)*sz+1.0).max(0.0) as usize/rows).min(nbin-1); for k in lo..=hi { bins[k].push(b as u32) } }
    let jobs = std::sync::Mutex::new(img.chunks_mut(rows*size*nc).zip(cov.chunks_mut(rows*size)).enumerate());
    std::thread::scope(|s| { for _ in 0..threads() { s.spawn(|| loop { let j = { jobs.lock().unwrap().next() }; let Some((bi,(im,cv))) = j else { break }; let y0 = bi*rows; let y1 = (y0+rows).min(size);
        for &b in &bins[bi] { for f in (b as usize)<<(2*lev)..((b as usize)+1)<<(2*lev) { let uv = uvq(f); let vi = [q[4*f] as usize,q[4*f+1] as usize,q[4*f+2] as usize,q[4*f+3] as usize];
            for t in [[0usize,1,2],[0,2,3]] { let (p0,p1,p2) = (uv[t[0]],uv[t[1]],uv[t[2]]); let ar = (p1[0]-p0[0])*(p2[1]-p0[1])-(p2[0]-p0[0])*(p1[1]-p0[1]); if ar.abs()<1e-9 { continue }
                let ya = ((p0[1].min(p1[1]).min(p2[1])-0.51).ceil().max(y0 as f32)) as usize; let yb = (p0[1].max(p1[1]).max(p2[1])-0.49).floor(); if yb < y0 as f32 { continue } let yb = (yb as usize).min(y1-1);
                let xa = ((p0[0].min(p1[0]).min(p2[0])-0.51).ceil().max(0.0)) as usize; let xb = (p0[0].max(p1[0]).max(p2[0])-0.49).floor(); if xb < 0.0 { continue } let xb = (xb as usize).min(size-1);
                for y in ya..=yb { if y>=y1 { break } for x in xa..=xb { let (px,py) = (x as f32+0.5,y as f32+0.5);
                    let w1 = ((px-p0[0])*(p2[1]-p0[1])-(p2[0]-p0[0])*(py-p0[1]))/ar; let w2 = ((p1[0]-p0[0])*(py-p0[1])-(px-p0[0])*(p1[1]-p0[1]))/ar; let w0 = 1.0-w1-w2;
                    if w0 < -1e-3||w1 < -1e-3||w2 < -1e-3 { continue } let o = (y-y0)*size+x; cv[o] = 1; for k in 0..nc { im[o*nc+k] = w0*a[vi[t[0]]*nc+k]+w1*a[vi[t[1]]*nc+k]+w2*a[vi[t[2]]*nc+k] } } } } } } }); } });
}
/// plain triangle raster with per-corner attributes (for the low mesh tangent frame)
#[no_mangle] pub unsafe extern "C" fn raster_tri(uv: *const f32, a: *const f32, nt: usize, nc: usize, size: usize, img: *mut f32, cov: *mut u8) {
    let uv = rd(uv,nt*6); let a = rd(a,nt*3*nc); let img = wr(img,size*size*nc); let cov = wr(cov,size*size); let sz = size as f32; let rows = size/(threads()*4)+1;
    let jobs = std::sync::Mutex::new(img.chunks_mut(rows*size*nc).zip(cov.chunks_mut(rows*size)).enumerate());
    std::thread::scope(|s| { for _ in 0..threads() { s.spawn(|| loop { let j = { jobs.lock().unwrap().next() }; let Some((bi,(im,cv))) = j else { break }; let y0 = bi*rows; let y1 = (y0+rows).min(size);
        for t in 0..nt { let p = [[uv[6*t]*sz,uv[6*t+1]*sz],[uv[6*t+2]*sz,uv[6*t+3]*sz],[uv[6*t+4]*sz,uv[6*t+5]*sz]]; let lo = p[0][1].min(p[1][1]).min(p[2][1]); let hi = p[0][1].max(p[1][1]).max(p[2][1]); if hi < y0 as f32 || lo > y1 as f32 { continue }
            let ar = (p[1][0]-p[0][0])*(p[2][1]-p[0][1])-(p[2][0]-p[0][0])*(p[1][1]-p[0][1]); if ar.abs()<1e-9 { continue }
            let xa = (p[0][0].min(p[1][0]).min(p[2][0])-0.5).floor().max(0.0) as usize; let xb = (p[0][0].max(p[1][0]).max(p[2][0]).ceil().max(0.0) as usize).min(size-1);
            for y in (lo-0.5).floor().max(y0 as f32) as usize..=((hi.ceil() as usize).min(y1-1)) { for x in xa..=xb { let (px,py) = (x as f32+0.5,y as f32+0.5);
                let w1 = ((px-p[0][0])*(p[2][1]-p[0][1])-(p[2][0]-p[0][0])*(py-p[0][1]))/ar; let w2 = ((p[1][0]-p[0][0])*(py-p[0][1])-(px-p[0][0])*(p[1][1]-p[0][1]))/ar; let w0 = 1.0-w1-w2; let e = -2e-3;
                if w0<e||w1<e||w2<e { continue } let o = (y-y0)*size+x; cv[o] = 1; for k in 0..nc { im[o*nc+k] = w0*a[(3*t)*nc+k]+w1*a[(3*t+1)*nc+k]+w2*a[(3*t+2)*nc+k] } } } } }); } });
}
/// grow filled pixels outwards by `it` pixels
#[no_mangle] pub unsafe extern "C" fn dilate(img: *mut f32, cov: *mut u8, size: usize, nc: usize, it: i32) {
    let im = wr(img,size*size*nc); let cv = wr(cov,size*size);
    let mut front: Vec<u32> = (0..size*size).filter(|&i| cv[i]==0 && { let (x,y) = (i%size,i/size); (x>0&&cv[i-1]>0)||(x+1<size&&cv[i+1]>0)||(y>0&&cv[i-size]>0)||(y+1<size&&cv[i+size]>0) }).map(|i| i as u32).collect();
    for _ in 0..it { let mut upd: Vec<(u32,Vec<f32>)> = Vec::with_capacity(front.len()); 
        for &i in &front { let i = i as usize; if cv[i]>0 { continue } let (x,y) = ((i%size) as i32,(i/size) as i32); let mut s = vec![0f32;nc]; let mut t = 0f32; for dy in -1..2 { for dx in -1..2 { let (u,v) = (x+dx,y+dy); if u<0||v<0||u>=size as i32||v>=size as i32 { continue } let j = v as usize*size+u as usize; if cv[j]>0 { for k in 0..nc { s[k]+=im[j*nc+k] } t+=1.0 } } } if t>0.0 { for k in 0..nc { s[k]/=t } upd.push((i as u32,s)) } }
        let mut nf = vec![]; for (i,s) in &upd { let i = *i as usize; cv[i]=1; im[i*nc..i*nc+nc].copy_from_slice(s) }
        for (i,_) in &upd { let i = *i as usize; let (x,y) = (i%size,i/size); if x>0&&cv[i-1]==0 { nf.push((i-1) as u32) } if x+1<size&&cv[i+1]==0 { nf.push((i+1) as u32) } if y>0&&cv[i-size]==0 { nf.push((i-size) as u32) } if y+1<size&&cv[i+size]==0 { nf.push((i+size) as u32) } }
        nf.sort_unstable(); nf.dedup(); front = nf; if front.is_empty() { break } }   // a texel is reached from several sides: without this the list multiplies at every step
}

// ---------------------------------------------------------------- ray casting (occlusion, thickness)
struct Bvh { nodes: Vec<([f32;6],u32,u32)>, tri: Vec<[V3;3]> }
fn build(p: &[f32], t: &[i32]) -> Bvh {
    let n = t.len()/3; let mut tri: Vec<[V3;3]> = (0..n).map(|i| [g3(p,t[3*i] as usize),g3(p,t[3*i+1] as usize),g3(p,t[3*i+2] as usize)]).collect(); let mut nodes = vec![([0f32;6],0u32,0u32)]; let mut stack = vec![(0usize,0usize,n)];
    while let Some((ni,a,b)) = stack.pop() { let mut bx = [f32::MAX,f32::MAX,f32::MAX,f32::MIN,f32::MIN,f32::MIN]; for q in &tri[a..b] { for v in q { for k in 0..3 { bx[k]=bx[k].min(v[k]); bx[3+k]=bx[3+k].max(v[k]) } } }
        if b-a <= 4 { nodes[ni] = (bx,a as u32,(b-a) as u32); continue }
        let k = (0..3).max_by(|&i,&j| (bx[3+i]-bx[i]).total_cmp(&(bx[3+j]-bx[j]))).unwrap(); let m = (a+b)/2; tri[a..b].select_nth_unstable_by(m-a,|x,y| (x[0][k]+x[1][k]+x[2][k]).total_cmp(&(y[0][k]+y[1][k]+y[2][k])));
        let c = nodes.len(); nodes.push(([0f32;6],0,0)); nodes.push(([0f32;6],0,0)); nodes[ni] = (bx,c as u32,0); stack.push((c,a,m)); stack.push((c+1,m,b)) }
    Bvh{nodes,tri}
}
impl Bvh { fn hit(&self,o: V3,d: V3,tmax: f32) -> f32 { let inv = [1.0/d[0],1.0/d[1],1.0/d[2]]; let mut best = tmax; let mut st = [0u32;64]; let mut sp = 1; 
    while sp>0 { sp-=1; let (bx,a,c) = &self.nodes[st[sp] as usize]; let (mut t0,mut t1) = (0f32,best); for k in 0..3 { let (x,y) = ((bx[k]-o[k])*inv[k],(bx[3+k]-o[k])*inv[k]); t0=t0.max(x.min(y)); t1=t1.min(x.max(y)) } if t0>t1 { continue }
        if *c==0 { st[sp]=*a; st[sp+1]=*a+1; sp+=2; continue }
        for q in &self.tri[*a as usize..(*a+*c) as usize] { let (e1,e2) = (sub(q[1],q[0]),sub(q[2],q[0])); let h = cross(d,e2); let det = dot(e1,h); if det.abs()<1e-12 { continue } let f = 1.0/det; let s = sub(o,q[0]); let u = f*dot(s,h); if !(0.0..=1.0).contains(&u) { continue } let qq = cross(s,e1); let v = f*dot(d,qq); if v<0.0||u+v>1.0 { continue } let t = f*dot(e2,qq); if t>1e-5&&t<best { best=t } } } best } }
/// ambient occlusion at points: 1 = open. ground: also count the plane z = 0 as a soft blocker with this strength. inside = 1 gives thickness instead
#[no_mangle] pub unsafe extern "C" fn occl(tp: *const f32, ntp: usize, tr: *const i32, nt: usize, p: *const f32, nr: *const f32, n: usize, rays: i32, dist: f32, ground: f32, inside: i32, out: *mut f32) {
    let b = build(rd(tp,3*ntp),rd(tr,3*nt)); let (p,nr,out) = (rd(p,3*n),rd(nr,3*n),wr(out,n));
    par(out,1,|s,c| for (i,o) in c.iter_mut().enumerate() { let q = g3(p,s+i); let mut nn = norm(g3(nr,s+i)); if inside!=0 { nn = mul(nn,-1.0) } let t = norm(cross(nn,if nn[0].abs()<0.7 {[1.0,0.0,0.0]} else {[0.0,1.0,0.0]})); let bt = cross(nn,t); let o0 = add(q,mul(nn,2e-3)); let rot = u01(hsh((s+i) as i32,7,3,1)); let mut acc = 0f32;
        for r in 0..rays { let u = (r as f32+0.5)/rays as f32; let ph = 6.2831853*((r as f32*0.61803399+rot)%1.0); let rr = u.sqrt(); let z = (1.0-u).sqrt(); let d = add(add(mul(t,rr*ph.cos()),mul(bt,rr*ph.sin())),mul(nn,z));
            let h = b.hit(o0,d,dist); if inside!=0 { acc += h } else { let mut v = if h>=dist {1.0} else { (h/dist).powf(0.7) }; if ground>0.0&&d[2]<0.0 { let tg = -o0[2]/d[2]; if tg<h { v = v.min(1.0-ground*(1.0-(tg/dist).min(1.0))) } } acc += v } } *o = acc/rays as f32 });
}
/// clay picture of a mesh. cam: origin, right, up, forward, scale (ortho half height or tan(fov/2)), ortho flag. col: per-vertex rgb (or null). out rgba float, top row first
#[no_mangle] pub unsafe extern "C" fn shot(tp: *const f32, ntp: usize, tr: *const i32, nt: usize, nr: *const f32, col: *const f32, cam: *const f32, w: usize, h: usize, aa: i32, rays: i32, sun: *const f32, gloss: f32, out: *mut f32) {
    struct B2 { nodes: Vec<([f32;6],u32,u32)>, id: Vec<u32> }
    let p = rd(tp,3*ntp); let t = rd(tr,3*nt); let nr = rd(nr,3*ntp); let cam = rd(cam,14); let sun = norm(g3(rd(sun,3),0)); let colr = if col.is_null() { None } else { Some(rd(col,3*ntp)) };
    // indexed tree
    let cen: Vec<V3> = (0..nt).map(|i| mul(add(add(g3(p,t[3*i] as usize),g3(p,t[3*i+1] as usize)),g3(p,t[3*i+2] as usize)),1.0/3.0)).collect();
    let mut b = B2{nodes: vec![([0f32;6],0,0)], id: (0..nt as u32).collect()}; let mut st = vec![(0usize,0usize,nt)];
    while let Some((ni,a,e)) = st.pop() { let mut bx = [f32::MAX,f32::MAX,f32::MAX,f32::MIN,f32::MIN,f32::MIN]; for &i in &b.id[a..e] { for c in 0..3 { let v = g3(p,t[3*i as usize+c] as usize); for k in 0..3 { bx[k]=bx[k].min(v[k]); bx[3+k]=bx[3+k].max(v[k]) } } }
        if e-a<=4 { b.nodes[ni]=(bx,a as u32,(e-a) as u32); continue } let k = (0..3).max_by(|&i,&j| (bx[3+i]-bx[i]).total_cmp(&(bx[3+j]-bx[j]))).unwrap(); let m = (a+e)/2; b.id[a..e].select_nth_unstable_by(m-a,|&x,&y| cen[x as usize][k].total_cmp(&cen[y as usize][k]));
        let c = b.nodes.len(); b.nodes.push(([0f32;6],0,0)); b.nodes.push(([0f32;6],0,0)); b.nodes[ni]=(bx,c as u32,0); st.push((c,a,m)); st.push((c+1,m,e)) }
    let hit = |o: V3,d: V3,tmax: f32,any: bool| -> (f32,u32,f32,f32) { let inv = [1.0/d[0],1.0/d[1],1.0/d[2]]; let mut r = (tmax,u32::MAX,0f32,0f32); let mut s = [0u32;64]; let mut sp = 1;
        while sp>0 { sp-=1; let (bx,a,c) = &b.nodes[s[sp] as usize]; let (mut t0,mut t1) = (0f32,r.0); for k in 0..3 { let (x,y) = ((bx[k]-o[k])*inv[k],(bx[3+k]-o[k])*inv[k]); t0=t0.max(x.min(y)); t1=t1.min(x.max(y)) } if t0>t1 { continue } if *c==0 { s[sp]=*a; s[sp+1]=*a+1; sp+=2; continue }
            for &i in &b.id[*a as usize..(*a+*c) as usize] { let i = i as usize; let q0 = g3(p,t[3*i] as usize); let (e1,e2) = (sub(g3(p,t[3*i+1] as usize),q0),sub(g3(p,t[3*i+2] as usize),q0)); let hh = cross(d,e2); let det = dot(e1,hh); if det.abs()<1e-14 { continue } let f = 1.0/det; let q = sub(o,q0); let u = f*dot(q,hh); if !(0.0..=1.0).contains(&u) { continue } let qq = cross(q,e1); let v = f*dot(d,qq); if v<0.0||u+v>1.0 { continue } let tt = f*dot(e2,qq); if tt>1e-4&&tt<r.0 { r=(tt,i as u32,u,v); if any { return r } } } } r };
    let (co,cr,cu,cf) = (g3(cam,0),g3(cam,1),g3(cam,2),g3(cam,3)); let (sc,ortho) = (cam[12],cam[13]>0.5); let out = wr(out,4*w*h); let asp = w as f32/h as f32;
    par(out,4*w,|y0,c| for r in 0..c.len()/(4*w) { for x in 0..w { let y = y0+r; let mut acc = [0f32;4];
        for s in 0..aa*aa { let (sx,sy) = (((s%aa) as f32+0.5)/aa as f32,((s/aa) as f32+0.5)/aa as f32); let u = ((x as f32+sx)/w as f32*2.0-1.0)*sc*asp; let v = (1.0-(y as f32+sy)/h as f32*2.0)*sc;
            let (o,d) = if ortho { (add(co,add(mul(cr,u),mul(cu,v))),cf) } else { (co,norm(add(cf,add(mul(cr,u),mul(cu,v))))) };
            let (tt,i,bu,bv) = hit(o,d,100.0,false); let mut pos; let mut n; let mut al = [0.36f32,0.34,0.32]; let mut gl = gloss; let tg = if d[2]<0.0 { -o[2]/d[2] } else { 1e9 };
            if i==u32::MAX || tg<tt { if tg>1e8 { let k = 0.30+0.1*d[2]; acc = [acc[0]+k,acc[1]+k*1.02,acc[2]+k*1.06,acc[3]+1.0]; continue } pos = add(o,mul(d,tg)); n = [0.0,0.0,1.0]; al = [0.22,0.215,0.21]; gl = 0.0 }
            else { let i = i as usize; pos = add(o,mul(d,tt)); let ix = [t[3*i] as usize,t[3*i+1] as usize,t[3*i+2] as usize]; let w0 = 1.0-bu-bv; n = norm(add(add(mul(g3(nr,ix[0]),w0),mul(g3(nr,ix[1]),bu)),mul(g3(nr,ix[2]),bv))); if let Some(c) = colr { al = add(add(mul(g3(c,ix[0]),w0),mul(g3(c,ix[1]),bu)),mul(g3(c,ix[2]),bv)) } }
            if dot(n,d)>0.0 { n = sub(n,mul(d,1.02*dot(n,d))) } pos = add(pos,mul(n,2e-3));
            let nl = dot(n,sun).max(0.0); let sh = if nl>0.0 { if hit(pos,sun,20.0,true).1==u32::MAX {1.0} else {0.0} } else {0.0};
            let tx = norm(cross(n,if n[0].abs()<0.7 {[1.0,0.0,0.0]} else {[0.0,1.0,0.0]})); let ty = cross(n,tx); let rr = u01(hsh((x*8+s as usize) as i32,y as i32,5,9)); let mut amb = [0f32;3];
            for r in 0..rays { let uu = (r as f32+0.5)/rays as f32; let ph = 6.2831853*((r as f32*0.61803399+rr)%1.0); let q = uu.sqrt(); let dd = add(add(mul(tx,q*ph.cos()),mul(ty,q*ph.sin())),mul(n,(1.0-uu).sqrt())); let blocked = hit(pos,dd,3.0,true).1!=u32::MAX; let k = if blocked { 0.05 } else if dd[2]>0.0 { 0.35+0.35*dd[2] } else { 0.17 }; amb = add(amb,[k*0.92,k*0.98,k*1.08]) }
            let hv = norm(sub(sun,d)); let sp = gl*dot(n,hv).max(0.0).powf(30.0)*sh; let fr = gl*0.4*(1.0+dot(n,d)).clamp(0.0,1.0).powi(4);
            for k in 0..3 { let sc = [2.3,2.15,1.9][k]; acc[k] += al[k]*(nl*sh*sc+amb[k]/rays as f32*1.1)+sp+fr*0.3 } acc[3]+=1.0 }
        let q = 1.0/(aa*aa) as f32; for k in 0..3 { let v = acc[k]*q; let v = v*(1.0+v*0.12)/(1.0+v*0.75); c[4*(r*w+x)+k] = v.max(0.0).powf(1.0/2.2) } c[4*(r*w+x)+3] = 1.0 } });
}
// ---------------------------------------------------------------- uv packing
/// uv: quads (8 floats), isl: island per quad (0..ni). res: cells per side. Finds the largest common scale. out per island: rot (0..3), x, y (cells); returns scale (cells per uv unit)
#[no_mangle] pub unsafe extern "C" fn pack(uv: *const f32, isl: *const i32, nq: usize, ni: usize, res: usize, out: *mut f32) -> f32 {
    let uv = rd(uv,8*nq); let isl = rd(isl,nq); let out = wr(out,3*ni); let mut by: Vec<Vec<usize>> = vec![vec![];ni]; let mut bb = vec![[f32::MAX,f32::MAX,f32::MIN,f32::MIN];ni]; let mut ar = vec![0f32;ni];
    for q in 0..nq { let i = isl[q] as usize; by[i].push(q); for c in 0..4 { let (x,y) = (uv[8*q+2*c],uv[8*q+2*c+1]); let b = &mut bb[i]; b[0]=b[0].min(x); b[1]=b[1].min(y); b[2]=b[2].max(x); b[3]=b[3].max(y) } let g = |c: usize| (uv[8*q+2*c],uv[8*q+2*c+1]); let (a,b,c,d) = (g(0),g(1),g(2),g(3)); ar[i] += 0.5*((c.0-a.0)*(d.1-b.1)-(c.1-a.1)*(d.0-b.0)).abs() }
    let mut ord: Vec<usize> = (0..ni).collect(); ord.sort_by(|&a,&b| { let f = |i: usize| (bb[i][2]-bb[i][0]).max(bb[i][3]-bb[i][1]); f(b).total_cmp(&f(a)) });
    let wd = res.div_ceil(64); let tot: f32 = ar.iter().sum(); let hi0 = res as f32/tot.sqrt();
    let attempt = |s: f32, out: &mut [f32]| -> bool { let mut occ = vec![0u64;wd*res]; let mut extent = 0usize;
        for &i in &ord { let b = bb[i]; let (w0,h0) = (((b[2]-b[0])*s).ceil() as usize+3,((b[3]-b[1])*s).ceil() as usize+3); let mut bm = vec![false;w0*h0];
            for &q in &by[i] { let p = |c: usize| ((uv[8*q+2*c]-b[0])*s+1.0,(uv[8*q+2*c+1]-b[1])*s+1.0); let (a,bq,c,d) = (p(0),p(1),p(2),p(3)); let l = |u: (f32,f32),v: (f32,f32)| ((u.0-v.0).powi(2)+(u.1-v.1).powi(2)).sqrt(); let n = ((l(a,bq).max(l(c,d)).max(l(bq,c)).max(l(a,d))/0.45).ceil() as usize).max(1);
                for x in 0..=n { for y in 0..=n { let (f,g) = (x as f32/n as f32,y as f32/n as f32); let px = (a.0*(1.0-f)+bq.0*f)*(1.0-g)+(d.0*(1.0-f)+c.0*f)*g; let py = (a.1*(1.0-f)+bq.1*f)*(1.0-g)+(d.1*(1.0-f)+c.1*f)*g; bm[(py as usize).min(h0-1)*w0+(px as usize).min(w0-1)] = true } } }
            let best = std::sync::Mutex::new((usize::MAX,0usize,0usize,0usize)); let occr = &occ; let bmr = &bm;
            std::thread::scope(|sc| { for r in 0..4usize { let best = &best; sc.spawn(move || { let (w,h) = if r%2==0 {(w0,h0)} else {(h0,w0)}; if w>res||h>res { return }
                let at = |x: usize,y: usize| match r { 0 => bmr[y*w0+x], 1 => bmr[(h0-1-x)*w0+y], 2 => bmr[(h0-1-y)*w0+w0-1-x], _ => bmr[x*w0+w0-1-y] };
                let ww = w.div_ceil(64)+1; let mut m = vec![0u64;ww*h]; for y in 0..h { for x in 0..w { if at(x,y) { m[y*ww+x/64] |= 1<<(x%64) } } }
                // rows with most bits first make misses cheap
                let mut ro: Vec<usize> = (0..h).collect(); ro.sort_by_key(|&y| std::cmp::Reverse(m[y*ww..y*ww+ww].iter().map(|v| v.count_ones()).sum::<u32>()));
                let mut lb = usize::MAX; for y0 in 0..=res-h { if y0+h > lb { break } for x0 in 0..=res-w { let sc = (x0+w).max(y0+h)*4096+(x0+y0); if sc/4096 > lb { break } let (o,sh) = (x0/64,x0%64); let mut hit = false;
                    'o: for &y in &ro { for k in 0..ww { let v = m[y*ww+k]; if v==0 { continue } let b = (y0+y)*wd+o+k; if occr[b]&(v<<sh)!=0 { hit = true; break 'o } if sh>0&&(v>>(64-sh))!=0&&occr[b+1]&(v>>(64-sh))!=0 { hit = true; break 'o } } }
                    if !hit { let mut b = best.lock().unwrap(); if sc < b.0 { *b = (sc,r,x0,y0) } lb = lb.min(sc/4096); break } } if y0%8==0 { lb = lb.min(best.lock().unwrap().0/4096) } } }); } });
            let (sc,r,x0,y0) = *best.lock().unwrap(); if sc==usize::MAX { return false } extent = extent.max(sc/4096); let (w,h) = if r%2==0 {(w0,h0)} else {(h0,w0)}; let at = |x: usize,y: usize| match r { 0 => bm[y*w0+x], 1 => bm[(h0-1-x)*w0+y], 2 => bm[(h0-1-y)*w0+w0-1-x], _ => bm[x*w0+w0-1-y] };
            for y in 0..h { for x in 0..w { if at(x,y) { for dy in 0..3usize { for dx in 0..3usize { let (u,v) = ((x0+x+dx).wrapping_sub(1),(y0+y+dy).wrapping_sub(1)); if u<res&&v<res { occ[v*wd+u/64] |= 1<<(u%64) } } } } } }
            out[3*i]=r as f32; out[3*i+1]=x0 as f32; out[3*i+2]=y0 as f32 }
        extent <= res };
    let (mut lo,mut hi) = (hi0*0.45,hi0); let mut tmp = vec![0f32;3*ni]; let mut ok = 0f32; if attempt(lo,&mut tmp) { ok = lo; out.copy_from_slice(&tmp) }
    for _ in 0..8 { let m = 0.5*(lo+hi); if attempt(m,&mut tmp) { ok = m; lo = m; out.copy_from_slice(&tmp) } else { hi = m } } ok
}
/// dominant direction of symmetric tensors (xx,yy,zz,xy,xz,yz), projected into the tangent plane, optionally turned by angle a (radians)
#[no_mangle] pub unsafe extern "C" fn tdir(t: *const f32, nr: *const f32, a: *const f32, n: usize, out: *mut f32) {
    let (t,nr,a,o) = (rd(t,6*n),rd(nr,3*n),rd(a,n),wr(out,3*n));
    par(o,3,|s,c| for i in 0..c.len()/3 { let v = s+i; let m = &t[6*v..6*v+6]; let nn = g3(nr,v); let mut d = if m[0]>=m[1]&&m[0]>=m[2] {[1.0,0.1,0.1]} else if m[1]>=m[2] {[0.1,1.0,0.1]} else {[0.1,0.1,1.0f32]};
        for _ in 0..12 { d = norm([m[0]*d[0]+m[3]*d[1]+m[4]*d[2],m[3]*d[0]+m[1]*d[1]+m[5]*d[2],m[4]*d[0]+m[5]*d[1]+m[2]*d[2]]) }
        d = norm(sub(d,mul(nn,dot(d,nn)))); let b = cross(nn,d); let r = add(mul(d,a[v].cos()),mul(b,a[v].sin())); c[3*i..3*i+3].copy_from_slice(&r) });
}
/// shading normals from a position image plus a height image: im = (px,py,pz,nx,ny,nz) per texel, h per texel; writes the bent normals back
#[no_mangle] pub unsafe extern "C" fn bend(im: *mut f32, h: *const f32, cov: *const u8, size: usize, k: f32) {
    let h = rd(h,size*size); let cv = rd(cov,size*size); let src = rd(im,size*size*6); let mut nn = vec![0f32;size*size*3];
    par(&mut nn,3*size,|y0,c| for r in 0..c.len()/(3*size) { let y = y0+r; for x in 0..size { let i = y*size+x; if cv[i]==0 { continue } let p = |j: usize| [src[6*j],src[6*j+1],src[6*j+2]]; let n = [src[6*i+3],src[6*i+4],src[6*i+5]];
        let ok = |j: usize| cv[j]>0; let d = |a: usize,b: usize,s: f32| (mul(sub(p(b),p(a)),s),(h[b]-h[a])*s);
        let (l,rr) = (x>0&&ok(i-1),x+1<size&&ok(i+1)); let (u,w) = (y>0&&ok(i-size),y+1<size&&ok(i+size));
        let (pu,hu) = if l&&rr {d(i-1,i+1,0.5)} else if rr {d(i,i+1,1.0)} else if l {d(i-1,i,1.0)} else {([0.0;3],0.0)}; let (pv,hv) = if u&&w {d(i-size,i+size,0.5)} else if w {d(i,i+size,1.0)} else if u {d(i-size,i,1.0)} else {([0.0;3],0.0)};
        let j = dot(n,cross(pu,pv)); let m = len(pu)*len(pv); let g = if j.abs() > 0.05*m && m > 1e-12 { mul(add(mul(cross(n,pv),hu),mul(cross(pu,n),hv)),k/j) } else { [0.0;3] }; let gl = len(g); let g = if gl > 1.6 { mul(g,1.6/gl) } else { g };
        let q = norm(add(n,g)); let o = 3*(r*size+x); c[o]=q[0]; c[o+1]=q[1]; c[o+2]=q[2] } });
    let im = wr(im,size*size*6); for i in 0..size*size { im[6*i+3]=nn[3*i]; im[6*i+4]=nn[3*i+1]; im[6*i+5]=nn[3*i+2] }
}
/// gaussian-like blur of one channel inside the covered area (separable box, three passes)
#[no_mangle] pub unsafe extern "C" fn blur(a: *mut f32, cov: *const u8, size: usize, r: usize) {
    let a = wr(a,size*size); let cv = rd(cov,size*size); let mut b = vec![0f32;size*size];
    let line = |src: &dyn Fn(usize)->(f32,f32),dst: &mut [f32]| { let n = dst.len(); let (mut s,mut w) = (0f64,0f64); for i in 0..r.min(n) { let (v,c) = src(i); s += (v*c) as f64; w += c as f64 } for i in 0..n { if i+r<n { let (v,c) = src(i+r); s += (v*c) as f64; w += c as f64 } if i>r { let (v,c) = src(i-r-1); s -= (v*c) as f64; w -= c as f64 } dst[i] = if w>0.5 {(s/w) as f32} else {0.0} } };
    for _ in 0..3 { { let aa = &*a; par(&mut b,size,|y0,c| for q in 0..c.len()/size { let y = y0+q; line(&|x| (aa[x*size+y],cv[x*size+y] as f32),&mut c[q*size..q*size+size]) }); } // b = transposed, blurred along y
        { let bb = &b; par(a,size,|y0,c| for q in 0..c.len()/size { let y = y0+q; line(&|x| (bb[x*size+y],cv[y*size+x] as f32),&mut c[q*size..q*size+size]) }); } }
}
/// screen-space frame of the surface: how the position (metres) changes per texel along u and v
#[inline] fn frame(src: &[f32], cv: &[u8], size: usize, x: usize, y: usize) -> (V3, V3) {
    let i = y*size+x; let p = |j: usize| [src[6*j],src[6*j+1],src[6*j+2]]; let ok = |j: usize| cv[j]>0; let near = |v: V3| if len(v) < 0.02 { v } else { [0.0;3] };
    let (l,r) = (x>0&&ok(i-1),x+1<size&&ok(i+1)); let (u,w) = (y>0&&ok(i-size),y+1<size&&ok(i+size));
    let a = if l&&r { mul(sub(p(i+1),p(i-1)),0.5) } else if r { sub(p(i+1),p(i)) } else if l { sub(p(i),p(i-1)) } else { [0.0;3] };
    let b = if u&&w { mul(sub(p(i+size),p(i-size)),0.5) } else if w { sub(p(i+size),p(i)) } else if u { sub(p(i),p(i-size)) } else { [0.0;3] };
    (near(a),near(b))
}
/// distance in metres from every texel to the nearest line where the field a changes sign (first order: |a| / |grad a|)
#[no_mangle] pub unsafe extern "C" fn zdist(im: *const f32, a: *const f32, cov: *const u8, size: usize, out: *mut f32) {
    let src = rd(im,size*size*6); let a = rd(a,size*size); let cv = rd(cov,size*size); let out = wr(out,size*size);
    par(out,size,|y0,c| for r in 0..c.len()/size { let y = y0+r; for x in 0..size { let i = y*size+x; let o = &mut c[r*size+x]; *o = 1.0; if cv[i]==0 { continue }
        let (pu,pv) = frame(src,cv,size,x,y); let ok = |j: usize| cv[j]>0; let (l,rr) = (x>0&&ok(i-1),x+1<size&&ok(i+1)); let (u,w) = (y>0&&ok(i-size),y+1<size&&ok(i+size));
        let gu = if l&&rr { 0.5*(a[i+1]-a[i-1]) } else if rr { a[i+1]-a[i] } else if l { a[i]-a[i-1] } else { 0.0 }; let gv = if u&&w { 0.5*(a[i+size]-a[i-size]) } else if w { a[i+size]-a[i] } else if u { a[i]-a[i-size] } else { 0.0 };
        let (e,f,g) = (dot(pu,pu),dot(pu,pv),dot(pv,pv)); let det = e*g-f*f; if det < 1e-16 { continue }
        let g2 = ((g*gu*gu-2.0*f*gu*gv+e*gv*gv)/det).max(0.0); *o = if g2 > 1e-6 { (a[i].abs()/g2.sqrt()).min(1.0) } else { 1.0 } } });
}
/// line integral of noise along a tangent direction (metres, 3 per texel): strands of hair
#[no_mangle] pub unsafe extern "C" fn lic(im: *const f32, dir: *const f32, noise: *const f32, cov: *const u8, size: usize, half: usize, out: *mut f32) {
    let src = rd(im,size*size*6); let d = rd(dir,size*size*3); let nz = rd(noise,size*size); let cv = rd(cov,size*size); let out = wr(out,size*size); let mut s2 = vec![0f32;size*size*2];
    par(&mut s2,2*size,|y0,c| for r in 0..c.len()/(2*size) { let y = y0+r; for x in 0..size { let i = y*size+x; if cv[i]==0 { continue } let (pu,pv) = frame(src,cv,size,x,y); let t = [d[3*i],d[3*i+1],d[3*i+2]];
        let (e,f,g) = (dot(pu,pu),dot(pu,pv),dot(pv,pv)); let det = e*g-f*f; if det < 1e-16 { continue } let (a,b) = (dot(t,pu),dot(t,pv)); let (u,v) = ((g*a-f*b)/det,(e*b-f*a)/det); let l = (u*u+v*v).sqrt(); if l > 0.0 { c[2*(r*size+x)] = u/l; c[2*(r*size+x)+1] = v/l } } });
    let s2 = &s2; let n = half as f32+1.0; let win: Vec<f32> = (0..=half).map(|k| { let q = (std::f32::consts::PI*0.5*k as f32/n).cos(); q*q }).collect();
    par(out,size,|y0,c| for r in 0..c.len()/size { let y = y0+r; for x in 0..size { let i = y*size+x; if cv[i]==0 { c[r*size+x]=0.0; continue } let mut s = nz[i]*win[0]; let mut w = win[0]*win[0];
        for sg in [1.0f32,-1.0] { let (mut px,mut py) = (x as f32+0.5,y as f32+0.5); let (mut lx,mut ly) = (s2[2*i]*sg,s2[2*i+1]*sg); for k in 1..=half { px += lx; py += ly; if px < 0.0 || py < 0.0 { break } let (qx,qy) = (px as usize,py as usize); if qx >= size || qy >= size { break } let j = qy*size+qx; if cv[j]==0 { break } s += nz[j]*win[k]; w += win[k]*win[k]; let (ax,ay) = (s2[2*j],s2[2*j+1]); let q = if ax*lx+ay*ly < 0.0 { -1.0 } else { 1.0 }; lx = ax*q; ly = ay*q } }
        c[r*size+x] = s/w.sqrt() } });
}
