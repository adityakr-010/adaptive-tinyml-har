#include <stdint.h>
#include <math.h>
#include <string.h>
#include "params.h"
#include "trig.h"

/* Cheap column lookup (first 64 columns per site: 0..14 and 56..63 are cheap) */
static const uint8_t cheap_lut[64] = {
 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,0,
 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
 0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1
};

/* Incremental half-window cache (2 halves of 100 samples each) */
static struct {
 const float *x;
 int last_start;
 int valid[2];
 float hr_sum[2];
 float temp_sum[2][3];
 float acc_sum[2][3][3];
 float acc_norm[2][3][100];
 float gyr_norm[2][3][100];
 /* Current window cached state shared between cheap and deferred passes */
 float g[3][3];
 float hr_mean;
 float temp_mean[3];
 float m[3][9];
 float var[3][9];
 uint8_t mv_valid[3][9];
} fcache;

/* Static scratch buffers to keep stack usage minimal (< 256 bytes) */
static float sc_w[200];
static float sc_wc[200];
static float sc_sort[200];
static float sc_zr[100], sc_zi[100], sc_tr[100], sc_ti[100];
static float sc_wr[20], sc_wi[20];
static float sc_power[26];

static void shell_sort_200(float *a) {
 static const int gaps[] = {132, 57, 23, 10, 4, 1};
 for (int g = 0; g < 6; g++) {
  int gap = gaps[g];
  for (int i = gap; i < 200; i++) {
   float tmp = a[i];
   int j = i;
   while (j >= gap && a[j - gap] > tmp) {
    a[j] = a[j - gap];
    j -= gap;
   }
   a[j] = tmp;
  }
 }
}

static inline void cfft5(const float *re_in, const float *im_in, int stride,
                         float *re_out, float *im_out) {
 const float c1 = 0.309016994375f, s1 = 0.951056516295f;
 const float c2 = -0.809016994375f, s2 = 0.587785252292f;
 float r0 = re_in[0], i0 = im_in[0];
 float r1 = re_in[stride], i1 = im_in[stride];
 float r2 = re_in[2*stride], i2 = im_in[2*stride];
 float r3 = re_in[3*stride], i3 = im_in[3*stride];
 float r4 = re_in[4*stride], i4 = im_in[4*stride];

 float t1r = r1 + r4, t1i = i1 + i4;
 float t2r = r2 + r3, t2i = i2 + i3;
 float d1r = r1 - r4, d1i = i1 - i4;
 float d2r = r2 - r3, d2i = i2 - i3;

 re_out[0] = r0 + t1r + t2r;
 im_out[0] = i0 + t1i + t2i;

 float a1r = r0 + c1*t1r + c2*t2r, a1i = i0 + c1*t1i + c2*t2i;
 float a2r = r0 + c2*t1r + c1*t2r, a2i = i0 + c2*t1i + c1*t2i;
 float b1r = s1*d1r + s2*d2r, b1i = s1*d1i + s2*d2i;
 float b2r = s2*d1r - s1*d2r, b2i = s2*d1i - s1*d2i;

 re_out[1] = a1r + b1i; im_out[1] = a1i - b1r;
 re_out[4] = a1r - b1i; im_out[4] = a1i + b1r;
 re_out[2] = a2r + b2i; im_out[2] = a2i - b2r;
 re_out[3] = a2r - b2i; im_out[3] = a2i + b2r;
}

static void rfft200_power(const float *wc, float *power26) {
 for (int n = 0; n < 100; n++) {
  sc_zr[n] = wc[2*n];
  sc_zi[n] = wc[2*n + 1];
 }
 for (int n0 = 0; n0 < 20; n0++) {
  float or_[5], oi_[5];
  cfft5(sc_zr + n0, sc_zi + n0, 20, or_, oi_);
  for (int k1 = 0; k1 < 5; k1++) {
   int idx = (n0 * k1 * 2) % 200;
   float cw = cos200[idx], sw = sin200[idx];
   float r = or_[k1], im = oi_[k1];
   sc_tr[k1*20 + n0] = r * cw + im * sw;
   sc_ti[k1*20 + n0] = im * cw - r * sw;
  }
 }
 for (int k1 = 0; k1 < 5; k1++) {
  float *xr = sc_tr + k1*20, *xi = sc_ti + k1*20;
  for (int m0 = 0; m0 < 4; m0++) {
   float or_[5], oi_[5];
   cfft5(xr + m0, xi + m0, 4, or_, oi_);
   for (int j1 = 0; j1 < 5; j1++) {
    int idx = (m0 * j1 * 10) % 200;
    float cw = cos200[idx], sw = sin200[idx];
    float r = or_[j1], im = oi_[j1];
    sc_wr[j1*4 + m0] = r * cw + im * sw;
    sc_wi[j1*4 + m0] = im * cw - r * sw;
   }
  }
  for (int j1 = 0; j1 < 5; j1++) {
   float *p = sc_wr + j1*4, *q = sc_wi + j1*4;
   float a0r = p[0] + p[2], a0i = q[0] + q[2];
   float a1r = p[0] - p[2], a1i = q[0] - q[2];
   float b0r = p[1] + p[3], b0i = q[1] + q[3];
   float b1r = p[1] - p[3], b1i = q[1] - q[3];
   int base = 5*j1 + k1;
   sc_zr[base + 0]  = a0r + b0r; sc_zi[base + 0]  = a0i + b0i;
   sc_zr[base + 25] = a1r + b1i; sc_zi[base + 25] = a1i - b1r;
   sc_zr[base + 50] = a0r - b0r; sc_zi[base + 50] = a0i - b0i;
   sc_zr[base + 75] = a1r - b1i; sc_zi[base + 75] = a1i + b1r;
  }
 }
 const float inv40000 = 1.0f / 40000.0f;
 for (int k = 1; k <= 25; k++) {
  float zk_r = sc_zr[k], zk_i = sc_zi[k];
  float zn_r = sc_zr[100 - k], zn_i = -sc_zi[100 - k];
  float er = 0.5f * (zk_r + zn_r), ei = 0.5f * (zk_i + zn_i);
  float dr = zk_r - zn_r, di = zk_i - zn_i;
  float or_ = 0.5f * di, oi_ = -0.5f * dr;
  float cw = cos200[k], sw = sin200[k];
  float Xr = er + or_ * cw + oi_ * sw;
  float Xi = ei + oi_ * cw - or_ * sw;
  power26[k] = (Xr * Xr + Xi * Xi) * inv40000;
 }
}

static void compute_half(const float *x, int h) {
 const float *p = x + h * 100 * 40;
 float hr = 0.0f;
 float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
 float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f;
 float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f;
 float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;
 float *an0 = fcache.acc_norm[h][0], *an1 = fcache.acc_norm[h][1], *an2 = fcache.acc_norm[h][2];
 float *gn0 = fcache.gyr_norm[h][0], *gn1 = fcache.gyr_norm[h][1], *gn2 = fcache.gyr_norm[h][2];

 for (int i = 0; i < 100; i++, p += 40) {
  hr += p[0];
  t0 += p[1]; t1 += p[14]; t2 += p[27];

  float ax0 = p[2], ay0 = p[3], az0 = p[4];
  a00 += ax0; a01 += ay0; a02 += az0;
  an0[i] = sqrtf(ax0*ax0 + ay0*ay0 + az0*az0);
  float gx0 = p[8], gy0 = p[9], gz0 = p[10];
  gn0[i] = sqrtf(gx0*gx0 + gy0*gy0 + gz0*gz0);

  float ax1 = p[15], ay1 = p[16], az1 = p[17];
  a10 += ax1; a11 += ay1; a12 += az1;
  an1[i] = sqrtf(ax1*ax1 + ay1*ay1 + az1*az1);
  float gx1 = p[21], gy1 = p[22], gz1 = p[23];
  gn1[i] = sqrtf(gx1*gx1 + gy1*gy1 + gz1*gz1);

  float ax2 = p[28], ay2 = p[29], az2 = p[30];
  a20 += ax2; a21 += ay2; a22 += az2;
  an2[i] = sqrtf(ax2*ax2 + ay2*ay2 + az2*az2);
  float gx2 = p[34], gy2 = p[35], gz2 = p[36];
  gn2[i] = sqrtf(gx2*gx2 + gy2*gy2 + gz2*gz2);
 }

 fcache.hr_sum[h] = hr;
 fcache.temp_sum[h][0] = t0; fcache.temp_sum[h][1] = t1; fcache.temp_sum[h][2] = t2;
 fcache.acc_sum[h][0][0] = a00; fcache.acc_sum[h][0][1] = a01; fcache.acc_sum[h][0][2] = a02;
 fcache.acc_sum[h][1][0] = a10; fcache.acc_sum[h][1][1] = a11; fcache.acc_sum[h][1][2] = a12;
 fcache.acc_sum[h][2][0] = a20; fcache.acc_sum[h][2][1] = a21; fcache.acc_sum[h][2][2] = a22;
 fcache.valid[h] = 1;
}

static void build_wave_two_span(const float *x, int start, int site, int j,
                                const float *g, float *w) {
 int off = 1 + 13 * site;
 int sensor = j % 3;
 int ch_off = off + ((sensor == 0) ? 1 : (sensor == 1) ? 7 : 10);
 float g0 = g[0], g1 = g[1], g2 = g[2];
 int use_halves = (start == 0 || start == 100) && fcache.valid[0] && fcache.valid[1];

 if (j == 0 && use_halves) {
  int h0 = (start == 0) ? 0 : 1;
  memcpy(w, fcache.acc_norm[h0][site], 100 * sizeof(float));
  memcpy(w + 100, fcache.acc_norm[1 - h0][site], 100 * sizeof(float));
  return;
 }
 if (j == 1 && use_halves) {
  int h0 = (start == 0) ? 0 : 1;
  memcpy(w, fcache.gyr_norm[h0][site], 100 * sizeof(float));
  memcpy(w + 100, fcache.gyr_norm[1 - h0][site], 100 * sizeof(float));
  return;
 }

 const float *spans[2], *nptrs[2] = { NULL, NULL };
 int lens[2];
 if (use_halves) {
  int h0 = (start == 0) ? 0 : 1, h1 = 1 - h0;
  spans[0] = x + h0 * 100 * 40 + ch_off; lens[0] = 100;
  spans[1] = x + h1 * 100 * 40 + ch_off; lens[1] = 100;
  if (sensor == 0) { nptrs[0] = fcache.acc_norm[h0][site]; nptrs[1] = fcache.acc_norm[h1][site]; }
  else if (sensor == 1) { nptrs[0] = fcache.gyr_norm[h0][site]; nptrs[1] = fcache.gyr_norm[h1][site]; }
 } else {
  spans[0] = x + start * 40 + ch_off; lens[0] = 200 - start;
  spans[1] = x + ch_off;              lens[1] = start;
 }
 int idx = 0;

 for (int sp = 0; sp < 2; sp++) {
  const float *p = spans[sp];
  int len = lens[sp];
  const float *np = nptrs[sp];
  if (j < 3) {
   for (int i = 0; i < len; i++, p += 40)
    w[idx++] = sqrtf(p[0]*p[0] + p[1]*p[1] + p[2]*p[2]);
  } else if (j < 6) {
   for (int i = 0; i < len; i++, p += 40)
    w[idx++] = p[0]*g0 + p[1]*g1 + p[2]*g2;
  } else if (np) {
   for (int i = 0; i < len; i++, p += 40) {
    float l = np[i];
    float v = p[0]*g0 + p[1]*g1 + p[2]*g2;
    w[idx++] = sqrtf(fmaxf(0.0f, l*l - v*v));
   }
  } else {
   for (int i = 0; i < len; i++, p += 40) {
    float l2 = p[0]*p[0] + p[1]*p[1] + p[2]*p[2];
    float v = p[0]*g0 + p[1]*g1 + p[2]*g2;
    w[idx++] = sqrtf(fmaxf(0.0f, l2 - v*v));
   }
  }
 }
}

/* expensive: 0 = cheap only, 1 = deferred only, 2 = all 64 */
void features_ring_cached(const float *x, int start, int reset, int expensive, float *out) {
 int can_half = (start == 0 || start == 100);
 if (expensive != 1) {
  memset(fcache.mv_valid, 0, sizeof fcache.mv_valid);
  if (can_half) {
   int is_hop = (!reset && fcache.x == x && fcache.valid[0] && fcache.valid[1] &&
                 ((fcache.last_start == 0 && start == 100) || (fcache.last_start == 100 && start == 0)));
   if (!is_hop) {
    fcache.x = x;
    compute_half(x, 0);
    compute_half(x, 1);
   } else {
    int new_h = (start == 0) ? 1 : 0;
    compute_half(x, new_h);
   }
   fcache.last_start = start;
   fcache.hr_mean = (fcache.hr_sum[0] + fcache.hr_sum[1]) * 0.005f;
   for (int s = 0; s < 3; s++) {
    fcache.temp_mean[s] = (fcache.temp_sum[0][s] + fcache.temp_sum[1][s]) * 0.005f;
    float gx = fcache.acc_sum[0][s][0] + fcache.acc_sum[1][s][0];
    float gy = fcache.acc_sum[0][s][1] + fcache.acc_sum[1][s][1];
    float gz = fcache.acc_sum[0][s][2] + fcache.acc_sum[1][s][2];
    float inv_n = 1.0f / (sqrtf(gx*gx + gy*gy + gz*gz) + 2e-5f);
    fcache.g[s][0] = gx * inv_n;
    fcache.g[s][1] = gy * inv_n;
    fcache.g[s][2] = gz * inv_n;
   }
  } else {
   float hr = 0.0f;
   int n0 = 200 - start;
   for (int s = 0; s < 3; s++) {
    int off = 1 + 13 * s;
    float gx = 0, gy = 0, gz = 0, tm = 0;
    const float *p0 = x + start * 40, *p1 = x;
    for (int i = 0; i < n0; i++, p0 += 40) {
     if (s == 0) hr += p0[0];
     tm += p0[off]; gx += p0[off+1]; gy += p0[off+2]; gz += p0[off+3];
    }
    for (int i = 0; i < start; i++, p1 += 40) {
     if (s == 0) hr += p1[0];
     tm += p1[off]; gx += p1[off+1]; gy += p1[off+2]; gz += p1[off+3];
    }
    fcache.temp_mean[s] = tm * 0.005f;
    float inv_n = 1.0f / (sqrtf(gx*gx + gy*gy + gz*gz) + 2e-5f);
    fcache.g[s][0] = gx * inv_n; fcache.g[s][1] = gy * inv_n; fcache.g[s][2] = gz * inv_n;
   }
   fcache.hr_mean = hr * 0.005f;
  }
 }

 for (int site = 0; site < 3; site++) {
  const float *g = fcache.g[site];
  for (int j = 0; j < 9; j++) {
   int used = 0, need_sort = 0, need_wc = 0, need_fft = 0, need_var = 0;
   for (int k = 0; k < 64; k++) {
    int c = columns[k];
    if (c >= 135 || c % 9 != j) continue;
    if (expensive != 2 && cheap_lut[k] == expensive) continue;
    used = 1;
    int op = c / 9;
    if (op == 1) need_var = 1;
    else if (op >= 3 && op <= 5) need_sort = 1;
    else if (op >= 6 && op <= 10) { need_var = 1; need_wc = 1; }
    else if (op >= 11) { need_wc = 1; need_fft = 1; }
   }
   if (!used) continue;

   build_wave_two_span(x, start, site, j, g, sc_w);

   float m, var;
   if (fcache.mv_valid[site][j]) {
    m = fcache.m[site][j];
    var = fcache.var[site][j];
    if (need_wc) {
     for (int i = 0; i < 200; i++) sc_wc[i] = sc_w[i] - m;
    }
   } else {
    float sum = 0.0f;
    for (int i = 0; i < 200; i++) sum += sc_w[i];
    m = sum * 0.005f;
    var = 1e-7f;
    if (need_var || need_wc) {
     float vs = 0.0f;
     for (int i = 0; i < 200; i++) {
      float d = sc_w[i] - m;
      sc_wc[i] = d;
      vs += d * d;
     }
     var += vs * 0.005f;
    }
    fcache.m[site][j] = m;
    fcache.var[site][j] = var;
    fcache.mv_valid[site][j] = 1;
   }

   if (need_sort) {
    memcpy(sc_sort, sc_w, sizeof sc_w);
    shell_sort_200(sc_sort);
   }
   if (need_fft) {
    rfft200_power(sc_wc, sc_power);
   }

   for (int k = 0; k < 64; k++) {
    int c = columns[k];
    if (c >= 135 || c % 9 != j) continue;
    if (expensive != 2 && cheap_lut[k] == expensive) continue;
    int op = c / 9;
    float v = 0.0f;
    if (op == 0) {
     v = m;
    } else if (op == 1) {
     v = sqrtf(var);
    } else if (op == 2) {
     float acc = 0.0f;
     for (int i = 1; i < 200; i++) acc += fabsf(sc_w[i] - sc_w[i - 1]);
     v = acc * (1.0f / 199.0f);
    } else if (op <= 5) {
     static const float qf[3] = {0.1f * 199.0f, 0.5f * 199.0f, 0.9f * 199.0f};
     float q = qf[op - 3];
     int z = (int)q;
     v = sc_sort[z] + (q - z) * (sc_sort[z + 1] - sc_sort[z]);
    } else if (op == 6) {
     float acc = 0.0f;
     for (int i = 0; i < 200; i++) { float d = sc_wc[i]; acc += d * d * d; }
     v = fmaxf(-8.0f, fminf(8.0f, acc / (200.0f * var * sqrtf(var))));
    } else if (op <= 10) {
     static const int lags[4] = {8, 20, 40, 64};
     int l = lags[op - 7];
     float acc = 0.0f;
     for (int i = l; i < 200; i++) acc += sc_wc[i] * sc_wc[i - l];
     v = acc / ((200 - l) * var);
    } else {
     static const int bounds[5] = {1, 4, 8, 16, 26};
     int a = bounds[op - 11], b = bounds[op - 10];
     for (int f = a; f < b; f++) v += sc_power[f];
    }
    out[64 * site + k] = v;
   }
  }

  for (int k = 0; k < 64; k++) {
   if (expensive != 2 && cheap_lut[k] == expensive) continue;
   int c = columns[k], ix = 64 * site + k;
   float v = out[ix];
   if (c >= 135 && c < 141) v = (c < 138) ? g[c - 135] : fabsf(g[c - 138]);
   else if (c == 141) v = fcache.hr_mean;
   else if (c > 141) v = fcache.temp_mean[site];
   out[ix] = fminf(6.0f, fmaxf(-6.0f, (copysignf(log1pf(fabsf(v)), v) - mean[ix]) / sd[ix]));
  }
 }
}

void features_ring(const float *x, int start, int expensive, float *out) {
 int reset = (expensive == 0) ? 1 : 0;
 features_ring_cached(x, start, reset, expensive, out);
}

void features(const float *x, int expensive, float *out) {
 features_ring(x, 0, expensive, out);
}

int route(const float *x, int reset, float *state, float *prob) {
 int8_t input[69];
 const float inv_2scale = 1.0f / (2.0f * scale[0]);
 for (int j = 0; j < 69; j++) {
  int p = cheap_positions[j];
  float xp = x[p];
  if (reset) {
   state[p] = state[192 + p] = state[384 + p] = state[576 + p] = xp;
  } else {
   state[p]       = xp; /* ema[0] == 0.0f */
   state[192 + p] = ema[1] * state[192 + p] + (1.0f - ema[1]) * xp;
   state[384 + p] = ema[2] * state[384 + p] + (1.0f - ema[2]) * xp;
   state[576 + p] = ema[3] * state[576 + p] + (1.0f - ema[3]) * xp;
  }
  input[j] = (int8_t)fminf(127.0f, fmaxf(-127.0f, nearbyintf((state[p] + state[192 + p]) * inv_2scale)));
 }

 float s[12];
 for (int c = 0; c < 12; c++) s[c] = bias[c];
 const float inv_bw = -1.0f / bw[0];
 const float w_scale = ws[0];

 for (int k = 0; k < 36; k++) {
  int d = 0;
  const int8_t *ctr = centers + k * 69;
  for (int j = 0; j < 69; j++) {
   int a = (int)input[j] - (int)ctr[j];
   d += a * a;
  }
  float b = expf((float)d * inv_bw) * w_scale;
  const int16_t *wt = weights + k * 12;
  for (int c = 0; c < 12; c++) s[c] += b * (float)wt[c];
 }

 int best = -129, second = -129;
 float total = 0.0f;
 for (int c = 0; c < 12; c++) {
  int q = (int)fminf(127.0f, fmaxf(-128.0f, nearbyintf(s[c] * 128.0f)));
  if (q > best) { second = best; best = q; }
  else if (q > second) second = q;
  float ep = expf((float)q * (1.0f / 16.0f));
  prob[c] = ep;
  total += ep;
 }
 float inv_total = 1.0f / total;
 for (int c = 0; c < 12; c++) prob[c] *= inv_total;
 return best - second;
}

void fallback_input(const float *x, float *state) {
 for (int site = 0; site < 3; site++) {
  int base = site * 64;
  for (int k = 15; k < 56; k++) {
   int ix = base + k;
   float v = x[ix];
   state[ix] = state[192 + ix] = state[384 + ix] = state[576 + ix] = v;
  }
 }
}

void update_full(const float *v, int reset, float *s) {
 if (reset) {
  for (int h = 0; h < 4; h++) memcpy(s + h * 192, v, 192 * sizeof(float));
 } else {
  memcpy(s, v, 192 * sizeof(float)); /* ema[0] == 0.0f */
  for (int h = 1; h < 4; h++) {
   float e = ema[h], om = 1.0f - e;
   float *sh = s + h * 192;
   for (int j = 0; j < 192; j++) sh[j] = e * sh[j] + om * v[j];
  }
 }
}
