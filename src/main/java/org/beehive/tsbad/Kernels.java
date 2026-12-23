/*
 * Copyright (c) 2026 Beehive lab
 * SPDX-License-Identifier: MIT
 */
package org.beehive.tsbad;

import uk.ac.manchester.tornado.api.KernelContext;
import uk.ac.manchester.tornado.api.math.TornadoMath;
import uk.ac.manchester.tornado.api.types.arrays.FloatArray;
import uk.ac.manchester.tornado.api.types.arrays.IntArray;

/**
 * Device kernels. Every subsequence detector reads its windows straight from the series: window {@code i}
 * of length {@code m} is {@code x[i .. i + m - 1]}, so no window matrix is ever stored.
 */
public final class Kernels {

    /** Tile edge of the VUS accumulation. */
    public static final int VUS_TILE = 16;
    /** Diagonals (threads) and rows per matrix-profile workgroup. */
    public static final int MP_T = 64;
    /** Matrix profile with each pair computed once: a workgroup's rows, in MPP_R stages of MPP_Q rows. */
    public static final int MPP_Q = 32;
    public static final int MPP_R = 4;
    public static final int MPP_H = MPP_R * MPP_Q;
    /** Diagonals each thread walks at once, and the diagonals of a band. */
    public static final int MPP_K = 4;
    public static final int MPP_BAND = MPP_K * MP_T;
    /** Diagonals of one launch. The columns of a workgroup then span MPP_W + MPP_H subsequences. */
    public static final int MPP_W = 8 * MPP_BAND;
    /** Columns a stage touches per thread, and the columns a workgroup keeps in local memory. */
    static final int MPP_C = MPP_Q + MPP_K - 1;
    static final int MPP_L = MPP_BAND + MPP_H;
    /** Query rows (threads) and candidate columns per k-NN tile. */
    public static final int KNN_T = 32;
    /** float32 unit roundoff, and the largest accumulated recurrence error (in correlation) before a reseed. */
    public static final float MP_EPS = 6.0e-8f;
    public static final float MP_TOL = 1.0e-5f;
    /** Largest window the k-NN kernel's local buffers hold. */
    public static final int KNN_MAX_M = 320;
    /** Largest k of the k-NN kernel. */
    public static final int KNN_MAX_K = 100;

    private Kernels() {
    }

    // ---------------------------------------------------------------- VUS

    /**
     * Extended labels of the normal points near anomalies, for every buffer window w = 0 .. W-1:
     * ext[w, r] = min(1, sum over anomaly runs of sqrt(1 - d / w)) for the distance d <= w / 2 of point
     * rIdx[r] past the end or before the start of the run; 0 for anomalous points.
     */
    public static void vusExt(KernelContext ctx, IntArray segS, IntArray segE, IntArray rIdx, IntArray normal, IntArray segLo, FloatArray ext, int nSeg, int W, int R, int hMax) {
        int id = ctx.globalIdx;
        if (id < W * R) {
            int w = id / R;
            int r = id - w * R;
            float v = 0.0f;
            if (normal.get(r) == 1 && w > 1) {
                int t = rIdx.get(r);
                int hw = w / 2;
                float fw = (float) w;
                float sum = 0.0f;
                int k = segLo.get(r);
                while (k < nSeg && segS.get(k) <= t + hMax) {
                    int e = segE.get(k);
                    int s = segS.get(k);
                    if (e < t && t - e <= hw) {
                        sum += TornadoMath.sqrt(1.0f - (float) (t - e) / fw);
                    }
                    if (s > t && s - t <= hw) {
                        sum += TornadoMath.sqrt(1.0f - (float) (s - t) / fw);
                    }
                    k++;
                }
                v = TornadoMath.min(sum, 1.0f);
            }
            ext.set(id, v);
        }
    }

    /**
     * acc[w, j] = sum_r ext[w, r] * [score(r) >= thr(j)], tiled over r in local memory. Thresholds descend
     * with j, so the prediction is j >= firstJ[r], the first threshold at or below the point's score
     * (found on the host in double precision).
     */
    public static void vusAccumulate(KernelContext ctx, FloatArray ext, IntArray firstJ, FloatArray acc, int W, int R, int J) {
        float[] eTile = ctx.allocateFloatLocalArray(VUS_TILE * VUS_TILE);
        int[] jTile = ctx.allocateIntLocalArray(VUS_TILE);
        int lj = ctx.localIdx;
        int lw = ctx.localIdy;
        int j = ctx.globalIdx;
        int w = ctx.globalIdy;
        float sum = 0.0f;
        for (int r0 = 0; r0 < R; r0 += VUS_TILE) {
            int r = r0 + lj;
            float e = 0.0f;
            if (w < W && r < R) {
                e = ext.get(w * R + r);
            }
            eTile[lw * VUS_TILE + lj] = e;
            if (lw == 0) {
                int f = J;
                if (r < R) {
                    f = firstJ.get(r);
                }
                jTile[lj] = f;
            }
            ctx.localBarrier();
            for (int u = 0; u < VUS_TILE; u++) {
                if (j >= jTile[u]) {
                    sum += eTile[lw * VUS_TILE + u];
                }
            }
            ctx.localBarrier();
        }
        if (w < W && j < J) {
            acc.set(w * J + j, sum);
        }
    }

    // ---------------------------------------------------------------- matrix profile

    /**
     * Largest Pearson correlation of each subsequence with any subsequence outside its exclusion zone.
     * A workgroup owns MP_T consecutive rows and sweeps all diagonals in bands of MP_T: thread t walks
     * diagonal d down the rows of the block, seeding the centred dot product directly and updating it with
     * the SCAMP recurrence cov[i+1, j+1] = cov[i, j] + df[i+1] dg[j+1] + df[j+1] dg[i+1]. A running bound
     * on the recurrence's rounding error triggers a fresh seed where float32 would lose the correlation
     * (flat subsequences after large jumps). The correlations
     * of a band go to local memory, where each thread then reduces one row and keeps the best column.
     *
     * @param xc series minus its mean, as float; xlo the remainder (x - xc), so that subsequences with a
     *     spread far below the series' magnitude keep their precision
     * @param mu subsequence means (of xc), with remainders mulo
     * @param inv 1 / ||subsequence - mean||, 0 for constant subsequences
     */
    public static void mpRowMax(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray mu, FloatArray mulo, FloatArray inv, FloatArray df, FloatArray dg, FloatArray best, IntArray bestIdx, int N, int m, int excl) {
        float[] tile = ctx.allocateFloatLocalArray(MP_T * (MP_T + 1));
        int t = ctx.localIdx;
        int i0 = ctx.groupIdx * MP_T;
        int rows = TornadoMath.min(MP_T, N - i0);
        float rowBest = -2.0f;
        int rowArg = -1;
        // diagonals that meet a row of this block: d in [-(i0 + rows - 1), N - 1 - i0]
        int dFirst = -(i0 + rows - 1);
        int dLast = N - 1 - i0;
        for (int dBand = dFirst; dBand <= dLast; dBand += MP_T) {
            int d = dBand + t;
            // rows s of the block where column i0 + s + d is inside the series
            int sLo = TornadoMath.max(0, -d - i0);
            int sHi = TornadoMath.min(rows, N - i0 - d);
            boolean live = d <= dLast && (d > excl || d < -excl) && sLo < sHi;
            float cov = 0.0f;
            float err = 0.0f;
            for (int s = 0; s < MP_T; s++) {
                float c = -2.0f;
                if (live && s >= sLo && s < sHi) {
                    int i = i0 + s;
                    int j = i + d;
                    float ii = inv.get(i);
                    float ij = inv.get(j);
                    float inc = 0.0f;
                    if (s > sLo) {
                        inc = df.get(i) * dg.get(j) + df.get(j) * dg.get(i);
                    }
                    // rounding error of the recurrence so far, in correlation units; reseed when too large
                    float e = err + MP_EPS * (TornadoMath.abs(cov) + TornadoMath.abs(inc));
                    if (s == sLo || e * ii * ij > MP_TOL) {
                        float mi = mu.get(i);
                        float mj = mu.get(j);
                        float li = mulo.get(i);
                        float lj = mulo.get(j);
                        float acc = 0.0f;
                        for (int a = 0; a < m; a++) {
                            float ci = (xc.get(i + a) - mi) + (xlo.get(i + a) - li);
                            float cj = (xc.get(j + a) - mj) + (xlo.get(j + a) - lj);
                            acc += ci * cj;
                        }
                        cov = acc;
                        err = 0.0f;
                    } else {
                        cov += inc;
                        err = e;
                    }
                    c = cov * ii * ij;
                }
                tile[s * (MP_T + 1) + t] = c;
            }
            ctx.localBarrier();
            for (int u = 0; u < MP_T; u++) {
                float c = tile[t * (MP_T + 1) + u];
                if (c > rowBest) {
                    rowBest = c;
                    rowArg = i0 + t + dBand + u;
                }
            }
            ctx.localBarrier();
        }
        if (t < rows) {
            best.set(i0 + t, rowBest);
            bestIdx.set(i0 + t, rowArg);
        }
    }

    /** Clears the profiles for {@link #mpPairs} and takes the covariance of every subsequence with the first one. */
    public static void mpInit(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray mu, FloatArray mulo, FloatArray first, FloatArray rowBest, FloatArray colBest, int N, int m, int cols) {
        int id = ctx.globalIdx;
        if (id < N) {
            float cov = 0.0f;
            for (int a = 0; a < m; a++) {
                cov += ((xc.get(id + a) - mu.get(id)) + (xlo.get(id + a) - mulo.get(id))) * ((xc.get(a) - mu.get(0)) + (xlo.get(a) - mulo.get(0)));
            }
            first.set(id, cov);
            rowBest.set(id, -2.0f);
        }
        if (id < cols) {
            colBest.set(id, -2.0f);
        }
    }

    /**
     * The matrix profile of {@link #mpRowMax} with each pair of subsequences computed once. Row i meets the
     * columns j = (i + d) mod N for d up to N / 2, so every row has the same work, and the correlation of a
     * pair counts for both i and j. One launch covers the diagonals range[0] .. range[1] - 1.
     *
     * <p>
     * A workgroup owns MPP_H rows. Each thread walks four neighbouring diagonals, which share most of their
     * columns, down one stage of MPP_Q rows at a time. It leaves the best of its four correlations per row and
     * per column in local memory, with the diagonal in the two lowest bits, and the threads then reduce these.
     * The rows belong to the workgroup alone. The columns do not, so workgroups whose columns can overlap
     * within a launch write to different copies of the column profile: the first range[2] workgroups share
     * range[3] copies in turn, and each of the others has its own. A diagonal that passes the last column goes
     * on from column 0 with first, the covariances of {@link #mpInit}.
     */
    public static void mpPairs(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray mu, FloatArray mulo, FloatArray inv, FloatArray df, FloatArray dg,
            FloatArray first, FloatArray rowBest, IntArray rowIdx, FloatArray colBest, IntArray colIdx, IntArray range, int N, int m) {
        float[] rowT = ctx.allocateFloatLocalArray(MPP_Q * MP_T);
        float[] colT = ctx.allocateFloatLocalArray(MP_T * MPP_C);
        float[] cv = ctx.allocateFloatLocalArray(MPP_L);
        int[] ci = ctx.allocateIntLocalArray(MPP_L);
        float[] rv = ctx.allocateFloatLocalArray(MPP_R * MP_T);
        int[] ri = ctx.allocateIntLocalArray(MPP_R * MP_T);
        int t = ctx.localIdx;
        int g = ctx.groupIdx;
        int i0 = g * MPP_H;
        int dStart = range.get(0);
        int dEnd = range.get(1);
        int shared = range.get(2);
        int copies = range.get(3);
        int copy = g < shared ? g % copies : copies + g - shared;
        int colBase = copy * N;
        int row = t % MPP_Q;
        int part = t / MPP_Q * MPP_Q;
        for (int r = 0; r < MPP_R; r++) {
            rv[r * MP_T + t] = -2.0f;
            ri[r * MP_T + t] = -1;
        }
        for (int w = t; w < MPP_L; w += MP_T) {
            cv[w] = -2.0f;
            ci[w] = -1;
        }
        for (int dBand = dStart; dBand < dEnd; dBand += MPP_BAND) {
            int d0 = dBand + MPP_K * t;
            float cov0 = 0.0f;
            float cov1 = 0.0f;
            float cov2 = 0.0f;
            float cov3 = 0.0f;
            float err0 = 0.0f;
            float err1 = 0.0f;
            float err2 = 0.0f;
            float err3 = 0.0f;
            for (int r = 0; r < MPP_R; r++) {
                int iStage = i0 + r * MPP_Q;
                // the columns of the four diagonals at the current row, kept from one row to the next
                int j0 = (iStage + d0) % N;
                int j1 = (j0 + 1) % N;
                int j2 = (j0 + 2) % N;
                float f0 = df.get(j0);
                float f1 = df.get(j1);
                float f2 = df.get(j2);
                float g0 = dg.get(j0);
                float g1 = dg.get(j1);
                float g2 = dg.get(j2);
                float n0 = inv.get(j0);
                float n1 = inv.get(j1);
                float n2 = inv.get(j2);
                // the best correlations of those columns so far in this stage
                float a0 = -2.0f;
                float a1 = -2.0f;
                float a2 = -2.0f;
                int j3 = j2;
                for (int s = 0; s < MPP_Q; s++) {
                    int i = iStage + s;
                    j3 = j3 + 1 == N ? 0 : j3 + 1;
                    float rowMax = -2.0f;
                    float a3 = -2.0f;
                    if (i < N) {
                        float fi = df.get(i);
                        float gi = dg.get(i);
                        float ni = inv.get(i);
                        float f3 = df.get(j3);
                        float g3 = dg.get(j3);
                        float n3 = inv.get(j3);
                        float inc0 = fi * g0 + f0 * gi;
                        float inc1 = fi * g1 + f1 * gi;
                        float inc2 = fi * g2 + f2 * gi;
                        float inc3 = fi * g3 + f3 * gi;
                        err0 += MP_EPS * (TornadoMath.abs(cov0) + TornadoMath.abs(inc0));
                        err1 += MP_EPS * (TornadoMath.abs(cov1) + TornadoMath.abs(inc1));
                        err2 += MP_EPS * (TornadoMath.abs(cov2) + TornadoMath.abs(inc2));
                        err3 += MP_EPS * (TornadoMath.abs(cov3) + TornadoMath.abs(inc3));
                        float e = TornadoMath.max(TornadoMath.max(err0 * n0, err1 * n1), TornadoMath.max(err2 * n2, err3 * n3));
                        // the threads of a stage preferably start again together, before the bound is reached
                        if (r + s == 0 || e * ni > (s == 0 ? 0.7f * MP_TOL : MP_TOL)) {
                            int k0 = j3 - 3 < 0 ? j3 - 3 + N : j3 - 3;
                            int k1 = j3 - 2 < 0 ? j3 - 2 + N : j3 - 2;
                            int k2 = j3 - 1 < 0 ? j3 - 1 + N : j3 - 1;
                            float mi = mu.get(i);
                            float li = mulo.get(i);
                            float m0 = mu.get(k0);
                            float m1 = mu.get(k1);
                            float m2 = mu.get(k2);
                            float m3 = mu.get(j3);
                            float l0 = mulo.get(k0);
                            float l1 = mulo.get(k1);
                            float l2 = mulo.get(k2);
                            float l3 = mulo.get(j3);
                            cov0 = 0.0f;
                            cov1 = 0.0f;
                            cov2 = 0.0f;
                            cov3 = 0.0f;
                            for (int a = 0; a < m; a++) {
                                float c = (xc.get(i + a) - mi) + (xlo.get(i + a) - li);
                                cov0 += c * ((xc.get(k0 + a) - m0) + (xlo.get(k0 + a) - l0));
                                cov1 += c * ((xc.get(k1 + a) - m1) + (xlo.get(k1 + a) - l1));
                                cov2 += c * ((xc.get(k2 + a) - m2) + (xlo.get(k2 + a) - l2));
                                cov3 += c * ((xc.get(j3 + a) - m3) + (xlo.get(j3 + a) - l3));
                            }
                            err0 = 0.0f;
                            err1 = 0.0f;
                            err2 = 0.0f;
                            err3 = 0.0f;
                        } else {
                            cov0 += inc0;
                            cov1 += inc1;
                            cov2 += inc2;
                            cov3 += inc3;
                            // a diagonal that passes the end of the series goes on from column 0
                            if (j3 < MPP_K) {
                                float c = first.get(i);
                                cov0 = j3 == 3 ? c : cov0;
                                cov1 = j3 == 2 ? c : cov1;
                                cov2 = j3 == 1 ? c : cov2;
                                cov3 = j3 == 0 ? c : cov3;
                            }
                        }
                        float c0 = Float.intBitsToFloat(Float.floatToRawIntBits(cov0 * ni * n0) & -4);
                        float c1 = Float.intBitsToFloat(Float.floatToRawIntBits(cov1 * ni * n1) & -4 | 1);
                        float c2 = Float.intBitsToFloat(Float.floatToRawIntBits(cov2 * ni * n2) & -4 | 2);
                        float c3 = Float.intBitsToFloat(Float.floatToRawIntBits(cov3 * ni * n3) & -4 | 3);
                        rowMax = TornadoMath.max(TornadoMath.max(c0, c1), TornadoMath.max(c2, c3));
                        a0 = TornadoMath.max(a0, c0);
                        a1 = TornadoMath.max(a1, c1);
                        a2 = TornadoMath.max(a2, c2);
                        a3 = c3;
                        f0 = f1;
                        f1 = f2;
                        f2 = f3;
                        g0 = g1;
                        g1 = g2;
                        g2 = g3;
                        n0 = n1;
                        n1 = n2;
                        n2 = n3;
                    }
                    rowT[s * MP_T + t] = rowMax;
                    colT[s * MP_T + t] = a0;
                    a0 = a1;
                    a1 = a2;
                    a2 = a3;
                }
                colT[MPP_Q * MP_T + t] = a0;
                colT[(MPP_Q + 1) * MP_T + t] = a1;
                colT[(MPP_Q + 2) * MP_T + t] = a2;
                ctx.localBarrier();
                // a row of the stage, shared by the threads t, t + MPP_Q, ...
                float rb = rv[r * MP_T + t];
                int ra = -1;
                for (int u = part; u < part + MPP_Q; u++) {
                    float c = rowT[row * MP_T + u];
                    if (c > rb) {
                        rb = c;
                        ra = dBand + MPP_K * u + (Float.floatToRawIntBits(c) & 3);
                    }
                }
                if (ra >= 0) {
                    rv[r * MP_T + t] = rb;
                    ri[r * MP_T + t] = ra;
                }
                // column c of the stage: thread u holds it at c - 4 u, for the row c - 4 u - diagonal
                for (int c = t; c < MPP_BAND + MPP_Q - 1; c += MP_T) {
                    int uLo = c < MPP_C ? 0 : (c - MPP_C + MPP_K) / MPP_K;
                    int uHi = TornadoMath.min(MP_T - 1, c / MPP_K);
                    float cb = cv[r * MPP_Q + c];
                    int ca = -1;
                    for (int u = uLo; u <= uHi; u++) {
                        int v = c - MPP_K * u;
                        float x = colT[v * MP_T + u];
                        if (x > cb) {
                            cb = x;
                            ca = iStage + v - (Float.floatToRawIntBits(x) & 3);
                        }
                    }
                    if (ca >= 0) {
                        cv[r * MPP_Q + c] = cb;
                        ci[r * MPP_Q + c] = ca;
                    }
                }
                ctx.localBarrier();
            }
            // the first MPP_BAND columns are complete; the rest continue in the next band
            int flush = dBand + MPP_BAND < dEnd ? MPP_BAND : MPP_L;
            for (int w = t; w < flush; w += MP_T) {
                if (cv[w] > -2.0f) {
                    int at = colBase + (i0 + dBand + w) % N;
                    if (cv[w] > colBest.get(at)) {
                        colBest.set(at, cv[w]);
                        colIdx.set(at, ci[w]);
                    }
                }
            }
            for (int w = t; w < MPP_L; w += MP_T) {
                boolean keep = w + MPP_BAND < MPP_L;
                cv[w] = keep ? cv[TornadoMath.min(w + MPP_BAND, MPP_L - 1)] : -2.0f;
                ci[w] = keep ? ci[TornadoMath.min(w + MPP_BAND, MPP_L - 1)] : -1;
            }
        }
        ctx.localBarrier();
        for (int r = 0; r < MPP_R; r++) {
            int i = i0 + r * MPP_Q + t;
            if (t < MPP_Q && i < N) {
                int at = r * MP_T + t;
                for (int u = at + MPP_Q; u < (r + 1) * MP_T; u += MPP_Q) {
                    at = rv[u] > rv[at] ? u : at;
                }
                if (rv[at] > rowBest.get(i)) {
                    rowBest.set(i, rv[at]);
                    rowIdx.set(i, (i + ri[at]) % N);
                }
            }
        }
    }

    /** The best match of each subsequence over the row profile and the copies of the column profile. */
    public static void mpMerge(KernelContext ctx, FloatArray rowBest, IntArray rowIdx, FloatArray colBest, IntArray colIdx, FloatArray best, IntArray bestIdx, int N, int copies) {
        int id = ctx.globalIdx;
        if (id < N) {
            float b = rowBest.get(id);
            int arg = b > -2.0f ? rowIdx.get(id) : -1;
            for (int c = 0; c < copies; c++) {
                float v = colBest.get(c * N + id);
                if (v > b) {
                    b = v;
                    arg = colIdx.get(c * N + id);
                }
            }
            best.set(id, b);
            bestIdx.set(id, arg);
        }
    }

    // ---------------------------------------------------------------- Sub-PCA

    /**
     * Sub-PCA score of window i: sum_c invW[c] * ||z_i - v_c|| with z_i the column-standardised window
     * (colInv = 0 drops a column) and v_c the unit principal directions.
     */
    public static void pcaScore(KernelContext ctx, FloatArray xc, FloatArray colMu, FloatArray colInv, FloatArray v, FloatArray invW, FloatArray out, int N, int m, int k) {
        int i = ctx.globalIdx;
        if (i < N) {
            float nrm = 0.0f;
            for (int a = 0; a < m; a++) {
                float z = (xc.get(i + a) - colMu.get(a)) * colInv.get(a);
                nrm += z * z;
            }
            float score = 0.0f;
            for (int c = 0; c < k; c++) {
                float dot = 0.0f;
                for (int a = 0; a < m; a++) {
                    float z = (xc.get(i + a) - colMu.get(a)) * colInv.get(a);
                    dot += z * v.get(c * m + a);
                }
                score += invW.get(c) * TornadoMath.sqrt(TornadoMath.max(nrm + 1.0f - 2.0f * dot, 0.0f));
            }
            out.set(i, score);
        }
    }

    // ---------------------------------------------------------------- KMeansAD

    /**
     * Squared distance of every row-standardised window to each of nc centres: out[c * N + i]. Series and
     * window means come as float pairs (value, remainder), see {@link #mpRowMax}.
     */
    public static void kmDist(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray rowMu, FloatArray rowMuLo, FloatArray rowInv, FloatArray centres, FloatArray out, int N, int m, int nc) {
        int i = ctx.globalIdx;
        if (i < N) {
            float mi = rowMu.get(i);
            float li = rowMuLo.get(i);
            float si = rowInv.get(i);
            for (int c = 0; c < nc; c++) {
                float d = 0.0f;
                for (int a = 0; a < m; a++) {
                    float diff = ((xc.get(i + a) - mi) + (xlo.get(i + a) - li)) * si - centres.get(c * m + a);
                    d += diff * diff;
                }
                out.set(c * N + i, d);
            }
        }
    }

    /** Index and squared distance of the closest of k centres for every window. */
    public static void kmAssign(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray rowMu, FloatArray rowMuLo, FloatArray rowInv, FloatArray centres, IntArray labels, FloatArray dist, int N, int m, int k) {
        int i = ctx.globalIdx;
        if (i < N) {
            float mi = rowMu.get(i);
            float li = rowMuLo.get(i);
            float si = rowInv.get(i);
            float bd = Float.POSITIVE_INFINITY;
            int bc = 0;
            for (int c = 0; c < k; c++) {
                float d = 0.0f;
                for (int a = 0; a < m; a++) {
                    float diff = ((xc.get(i + a) - mi) + (xlo.get(i + a) - li)) * si - centres.get(c * m + a);
                    d += diff * diff;
                }
                if (d < bd) {
                    bd = d;
                    bc = c;
                }
            }
            labels.set(i, bc);
            dist.set(i, bd);
        }
    }

    /** Per-chunk sums of the windows of each cluster: partial[(p * k + c) * m + a]. */
    public static void kmSums(KernelContext ctx, FloatArray xc, FloatArray xlo, FloatArray rowMu, FloatArray rowMuLo, FloatArray rowInv, IntArray labels, FloatArray partial, int N, int m, int k, int chunks) {
        int id = ctx.globalIdx;
        if (id < chunks * k * m) {
            int p = id / (k * m);
            int rem = id - p * k * m;
            int c = rem / m;
            int a = rem - c * m;
            int len = (N + chunks - 1) / chunks;
            int lo = p * len;
            int hi = TornadoMath.min(N, lo + len);
            float s = 0.0f;
            for (int i = lo; i < hi; i++) {
                if (labels.get(i) == c) {
                    s += ((xc.get(i + a) - rowMu.get(i)) + (xlo.get(i + a) - rowMuLo.get(i))) * rowInv.get(i);
                }
            }
            partial.set(id, s);
        }
    }

    // ---------------------------------------------------------------- Sub-KNN

    /**
     * Squared distances of each window to its k nearest other windows (ascending), in the column-
     * standardised space: d^2(q, j) = sum_a inv2[a] (x[q + a] - x[j + a])^2. A workgroup owns KNN_T
     * consecutive query windows; candidate windows come in tiles of KNN_T, whose series stretch (KNN_T +
     * m - 1 points) sits in local memory together with the stretch of the queries. Each thread keeps its
     * sorted k best (distance and index) in local memory and abandons a candidate once its partial sum
 * passes the current k-th.
     */
    public static void knnTopK(KernelContext ctx, FloatArray xc, FloatArray inv2, FloatArray out, IntArray outIdx, int N, int m, int k) {
        float[] qs = ctx.allocateFloatLocalArray(KNN_T + KNN_MAX_M);
        float[] cs = ctx.allocateFloatLocalArray(KNN_T + KNN_MAX_M);
        float[] w2 = ctx.allocateFloatLocalArray(KNN_MAX_M);
        float[] top = ctx.allocateFloatLocalArray(KNN_T * KNN_MAX_K);
        int[] topIdx = ctx.allocateIntLocalArray(KNN_T * KNN_MAX_K);
        int t = ctx.localIdx;
        int q0 = ctx.groupIdx * KNN_T;
        int q = q0 + t;
        int span = KNN_T + m - 1;
        int len = N + m - 1;
        for (int u = t; u < span; u += KNN_T) {
            float v = 0.0f;
            if (q0 + u < len) {
                v = xc.get(q0 + u);
            }
            qs[u] = v;
        }
        for (int u = t; u < m; u += KNN_T) {
            w2[u] = inv2.get(u);
        }
        for (int u = 0; u < k; u++) {
            top[t * KNN_MAX_K + u] = Float.POSITIVE_INFINITY;
            topIdx[t * KNN_MAX_K + u] = -1;
        }
        float kth = Float.POSITIVE_INFINITY;
        for (int j0 = 0; j0 < N; j0 += KNN_T) {
            ctx.localBarrier();
            for (int u = t; u < span; u += KNN_T) {
                float v = 0.0f;
                if (j0 + u < len) {
                    v = xc.get(j0 + u);
                }
                cs[u] = v;
            }
            ctx.localBarrier();
            if (q < N) {
                int cols = TornadoMath.min(KNN_T, N - j0);
                for (int jj = 0; jj < cols; jj++) {
                    if (j0 + jj != q) {
                        float d = 0.0f;
                        int a = 0;
                        while (a < m) {
                            int stop = TornadoMath.min(m, a + 16);
                            for (int b = a; b < stop; b++) {
                                float diff = qs[t + b] - cs[jj + b];
                                d += w2[b] * diff * diff;
                            }
                            a = stop;
                            if (d >= kth) {
                                a = m + 1;
                            }
                        }
                        if (a == m && d < kth) {
                            // insert into the sorted list, dropping the old k-th
                            int pos = k - 1;
                            while (pos > 0 && top[t * KNN_MAX_K + pos - 1] > d) {
                                top[t * KNN_MAX_K + pos] = top[t * KNN_MAX_K + pos - 1];
                                topIdx[t * KNN_MAX_K + pos] = topIdx[t * KNN_MAX_K + pos - 1];
                                pos--;
                            }
                            top[t * KNN_MAX_K + pos] = d;
                            topIdx[t * KNN_MAX_K + pos] = j0 + jj;
                            kth = top[t * KNN_MAX_K + k - 1];
                        }
                    }
                }
            }
        }
        if (q < N) {
            for (int u = 0; u < k; u++) {
                out.set(q * k + u, top[t * KNN_MAX_K + u]);
                outIdx.set(q * k + u, topIdx[t * KNN_MAX_K + u]);
            }
        }
    }
}
