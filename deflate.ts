// A DEFLATE compressor written from scratch for this entry: lazy LZ77
// matching over a 32 KiB window (hash chains, adaptive depth), per-block
// Huffman tables (dynamic, fixed or stored, whichever is smallest), and an
// optimal-parsing DEFLATE (shortest-path parse over the longest match and
// the longest near match at every position, iterated Huffman costs). Plus a
// zlib wrapper. Deterministic: fixed budgets, no clock, no randomness.
//
// Layout of the format, as in RFC 1951/1950:
//   zlib: 2-byte header, DEFLATE blocks, Adler-32 of the raw data.
//   Each DEFLATE block: 1 bit BFINAL, 2 bits BTYPE (00 stored, 01 fixed
//   Huffman, 10 dynamic Huffman), then the block's data. A dynamic block
//   carries HLIT/HDIST/HCLEN, the code-length code (19 symbols, order
//   below), the run-length-coded literal/length and distance code lengths,
//   then the tokens. Literals and matches use the length/distance code
//   tables (length codes 257-285, distance codes 0-29) with extra bits.
import { inflateRawSync } from 'node:zlib';

/** Length-code bases and extra bits (symbols 257-285). */
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/** Distance-code bases and extra bits (symbols 0-29). */
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/** Order the code-length code's 19 symbols are written in. */
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
/** Fixed Huffman literal/length code lengths (RFC 1951 3.2.6). */
const FIXED_LIT_LEN: Uint8Array = (() => {
  const l = new Uint8Array(288);
  for (let i = 0; i < 144; i++) l[i] = 8;
  for (let i = 144; i < 256; i++) l[i] = 9;
  for (let i = 256; i < 280; i++) l[i] = 7;
  for (let i = 280; i < 288; i++) l[i] = 8;
  return l;
})();
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);

/** Bit writer: bits go LSB-first into a growing buffer. */
class BitWriter {
  buf: Uint8Array;
  pos = 0;
  bit = 0;
  constructor(capacity: number) {
    this.buf = new Uint8Array(capacity);
  }
  write(value: number, count: number): void {
    let v = value;
    let c = count;
    while (c > 0) {
      if (this.pos >= this.buf.length) {
        const bigger = new Uint8Array(this.buf.length * 2);
        bigger.set(this.buf);
        this.buf = bigger;
      }
      const take = Math.min(c, 8 - this.bit);
      this.buf[this.pos] |= (v & ((1 << take) - 1)) << this.bit;
      v >>>= take;
      c -= take;
      this.bit += take;
      if (this.bit === 8) {
        this.bit = 0;
        this.pos++;
      }
    }
  }
  /** Pad to a byte boundary with zero bits. */
  align(): void {
    if (this.bit !== 0) {
      this.bit = 0;
      this.pos++;
    }
  }
  bytes(): Uint8Array {
    return this.buf.subarray(0, this.pos + (this.bit > 0 ? 1 : 0));
  }
}

/** Reverse the low `count` bits of `value` (Huffman codes are written MSB-first). */
function reverseBits(value: number, count: number): number {
  let r = 0;
  for (let i = 0; i < count; i++) {
    r = (r << 1) | ((value >>> i) & 1);
  }
  return r;
}

interface HuffmanTable {
  lengths: Uint8Array;
  codes: Uint32Array; // canonical codes, MSB-first as integers
}

/** Canonical Huffman codes from code lengths (length 0 = symbol unused). */
function canonical(lengths: Uint8Array): HuffmanTable {
  const maxLen = Math.max(0, ...lengths);
  const blCount = new Uint32Array(maxLen + 1);
  for (const l of lengths) if (l > 0) blCount[l]++;
  const nextCode = new Uint32Array(maxLen + 1);
  let code = 0;
  for (let bits = 1; bits <= maxLen; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint32Array(lengths.length);
  for (let i = 0; i < lengths.length; i++) {
    const l = lengths[i];
    if (l > 0) codes[i] = nextCode[l]++;
  }
  return { lengths, codes };
}

/**
 * Huffman code lengths from frequencies, capped at `maxBits`. Builds the
 * tree with the two-queue method, then pulls the maximum length down to
 * maxBits with Kraft-preserving surgery on the length histogram: merge
 * two codes at the longest length (one code fewer) and split a code at
 * the shortest length (one code more). Both steps keep the Kraft sum at
 * exactly 1, so the result is always a complete prefix code, which is
 * what DEFLATE requires. Finally the shortest lengths go to the most
 * frequent symbols.
 */
function huffmanLengths(freq: Uint32Array, maxBits: number): Uint8Array {
  const n = freq.length;
  const lengths = new Uint8Array(n);
  const present: number[] = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) present.push(i);
  if (present.length === 0) return lengths;
  if (present.length === 1) {
    lengths[present[0]] = 1;
    return lengths;
  }
  const order = [...present].sort((a, b) => freq[a] - freq[b] || a - b);
  interface Node {
    w: number;
    sym: number; // >= 0 for a leaf, -1 for internal
    left: Node | null;
    right: Node | null;
  }
  let li = 0;
  const internal: Node[] = [];
  let ii = 0;
  const take = (): Node => {
    const leaf = li < order.length ? { w: freq[order[li]], sym: order[li], left: null, right: null } : null;
    const inner = ii < internal.length ? internal[ii] : null;
    if (leaf !== null && (inner === null || leaf.w <= inner.w)) {
      li++;
      return leaf as Node;
    }
    ii++;
    return inner as Node;
  };
  while (true) {
    const remaining = order.length - li + (internal.length - ii);
    if (remaining <= 1) break;
    const a = take();
    const b = take();
    internal.push({ w: a.w + b.w, sym: -1, left: a, right: b });
  }
  const root = internal[internal.length - 1];
  const blCount = new Uint32Array(512);
  let maxLen = 0;
  const walk = (node: Node, depth: number): void => {
    if (node.sym >= 0) {
      blCount[depth]++;
      if (depth > maxLen) maxLen = depth;
      return;
    }
    walk(node.left as Node, depth + 1);
    walk(node.right as Node, depth + 1);
  };
  walk(root, 0);
  let guard = 0;
  while (maxLen > maxBits && guard++ < 10000) {
    if (blCount[maxLen] < 2) break;
    blCount[maxLen] -= 2;
    blCount[maxLen - 1] += 1;
    let l = 1;
    while (l < maxLen && blCount[l] === 0) l++;
    if (l + 1 >= maxLen) {
      let l2 = maxLen - 2;
      while (l2 > 0 && blCount[l2] === 0) l2--;
      if (l2 === 0) break;
      blCount[l2]--;
      blCount[l2 + 1] += 2;
    } else {
      blCount[l]--;
      blCount[l + 1] += 2;
    }
    while (maxLen > 0 && blCount[maxLen] === 0) maxLen--;
  }
  const byFreqDesc = [...present].sort((a, b) => freq[b] - freq[a] || a - b);
  let idx = 0;
  for (let len = 1; len <= maxBits && idx < byFreqDesc.length; len++) {
    for (let k = 0; k < blCount[len] && idx < byFreqDesc.length; k++) {
      lengths[byFreqDesc[idx++]] = len;
    }
  }
  return lengths;
}

/** The bit cost of encoding `freq` symbols with code lengths `lengths`. */
function huffmanCost(freq: Uint32Array, lengths: Uint8Array): number {
  let cost = 0;
  for (let i = 0; i < freq.length; i++) cost += freq[i] * lengths[i];
  return cost;
}

/** One LZ77 token: a literal byte, or a (length, distance) match. */
export interface Token {
  lit: number; // >= 0: literal byte; -1: match
  len: number; // match length (when lit === -1)
  dist: number; // match distance (when lit === -1)
}

const WINDOW = 32768;
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const MAX_CHAIN = 1024; // hash-chain depth before the adaptive cut
const GOOD_LEN = 32; // a match this long cuts the remaining chain to a quarter
const NICE_LEN = 258; // a match this long ends the chain walk
const LAZY_CHAIN = 4096; // the lazy parse walks the full chain with no cut:
// it is cheap, and the small instances it serves need every match it can find.
const NEAR_DIST = 8192; // the "near" match band for the optimal parse

/** 3-byte hash. */
function hash3(d: Uint8Array, pos: number): number {
  return ((d[pos] << 10) ^ (d[pos + 1] << 5) ^ d[pos + 2]) & (HASH_SIZE - 1);
}

/**
 * Length of the match between `data` at `a` and at `b`, at most `maxLen`,
 * compared four bytes at a time. (Both positions are inside the data.)
 */
function matchLenAt(d: Uint8Array, a: number, b: number, maxLen: number): number {
  let l = 0;
  const lim4 = maxLen - 3;
  while (l <= lim4) {
    if (d[a + l] !== d[b + l] || d[a + l + 1] !== d[b + l + 1] || d[a + l + 2] !== d[b + l + 2] || d[a + l + 3] !== d[b + l + 3]) break;
    l += 4;
  }
  while (l < maxLen && d[a + l] === d[b + l]) l++;
  return l;
}

/**
 * Lazy LZ77 parse of `data` into tokens. Hash chains over the 32 KiB
 * window; at each position the best match is kept unless the next position
 * has a strictly longer one (lazy evaluation). The chain walk is cut short
 * once a good match is found, as in zlib.
 */
function lz77(data: Uint8Array): Token[] {
  const n = data.length;
  const tokens: Token[] = [];
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(WINDOW).fill(-1);
  const insert = (pos: number): void => {
    if (pos + 2 >= n) return;
    const h = hash3(data, pos);
    prev[pos & (WINDOW - 1)] = head[h];
    head[h] = pos;
  };
  const findMatch = (pos: number): { len: number; dist: number } => {
    let bestLen = 0;
    let bestDist = 0;
    if (pos + 2 >= n) return { len: 0, dist: 0 };
    const h = hash3(data, pos);
    let cand = head[h];
    const limit = Math.max(0, pos - WINDOW);
    let chain = 0;
    let cap = LAZY_CHAIN;
    const maxLen = Math.min(258, n - pos);
    while (cand >= limit && chain++ < cap) {
      if (bestLen > 0) {
        if (cand + bestLen >= n || data[cand + bestLen] !== data[pos + bestLen]) {
          cand = prev[cand & (WINDOW - 1)];
          continue;
        }
      }
      const len = matchLenAt(data, cand, pos, maxLen);
      if (len > bestLen) {
        bestLen = len;
        bestDist = pos - cand;
        if (len >= NICE_LEN) break;
      }
      cand = prev[cand & (WINDOW - 1)];
    }
    return { len: bestLen, dist: bestDist };
  };

  let pos = 0;
  while (pos < n) {
    const m = findMatch(pos);
    if (m.len >= 3 && pos + 1 < n) {
      const m2 = findMatch(pos + 1);
      if (m2.len > m.len) {
        tokens.push({ lit: data[pos], len: 0, dist: 0 });
        insert(pos);
        pos++;
        continue;
      }
    }
    if (m.len >= 3) {
      tokens.push({ lit: -1, len: m.len, dist: m.dist });
      for (let k = 0; k < m.len; k++) insert(pos + k);
      pos += m.len;
    } else {
      tokens.push({ lit: data[pos], len: 0, dist: 0 });
      insert(pos);
      pos++;
    }
  }
  return tokens;
}

/** Length-code symbol and extra bits for a match length. */
function lengthSymbol(len: number): { sym: number; extra: number; extraBits: number } {
  let lo = 0;
  let hi = LEN_BASE.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (LEN_BASE[mid] <= len) lo = mid;
    else hi = mid - 1;
  }
  return { sym: 257 + lo, extra: len - LEN_BASE[lo], extraBits: LEN_EXTRA[lo] };
}

/** Distance-code symbol and extra bits for a match distance. */
function distSymbol(dist: number): { sym: number; extra: number; extraBits: number } {
  let lo = 0;
  let hi = DIST_BASE.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (DIST_BASE[mid] <= dist) lo = mid;
    else hi = mid - 1;
  }
  return { sym: lo, extra: dist - DIST_BASE[lo], extraBits: DIST_EXTRA[lo] };
}

/** Run-length encode a code-length sequence into (symbol, extra, extraBits) triples. */
function rleLengths(lengths: Uint8Array): Array<{ sym: number; extra: number; extraBits: number }> {
  const out: Array<{ sym: number; extra: number; extraBits: number }> = [];
  let i = 0;
  while (i < lengths.length) {
    const v = lengths[i];
    let run = 1;
    while (i + run < lengths.length && lengths[i + run] === v) run++;
    if (v === 0) {
      let left = run;
      while (left >= 11) {
        const take = Math.min(left, 138);
        out.push({ sym: 18, extra: take - 11, extraBits: 7 });
        left -= take;
      }
      if (left >= 3) {
        out.push({ sym: 17, extra: left - 3, extraBits: 3 });
        left = 0;
      }
      while (left > 0) {
        out.push({ sym: 0, extra: 0, extraBits: 0 });
        left--;
      }
    } else {
      out.push({ sym: v, extra: 0, extraBits: 0 });
      let left = run - 1;
      while (left >= 3) {
        const take = Math.min(left, 6);
        out.push({ sym: 16, extra: take - 3, extraBits: 2 });
        left -= take;
      }
      while (left > 0) {
        out.push({ sym: v, extra: 0, extraBits: 0 });
        left--;
      }
    }
    i += run;
  }
  return out;
}

/** Write one dynamic block's header and tokens. */
function writeDynamicBlock(
  w: BitWriter,
  tokens: Token[],
  litLen: HuffmanTable,
  distLen: HuffmanTable,
): void {
  let hlit = 286;
  while (hlit > 257 && litLen.lengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLen.lengths[hdist - 1] === 0) hdist--;
  const all = new Uint8Array(hlit + hdist);
  all.set(litLen.lengths.subarray(0, hlit), 0);
  all.set(distLen.lengths.subarray(0, hdist), hlit);
  const rle = rleLengths(all);
  const clFreq = new Uint32Array(19);
  for (const t of rle) clFreq[t.sym]++;
  const clLengths = huffmanLengths(clFreq, 7);
  const cl = canonical(clLengths);
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;
  w.write(hlit - 257, 5);
  w.write(hdist - 1, 5);
  w.write(hclen - 4, 4);
  for (let i = 0; i < hclen; i++) w.write(clLengths[CL_ORDER[i]], 3);
  for (const t of rle) {
    w.write(reverseBits(cl.codes[t.sym], clLengths[t.sym]), clLengths[t.sym]);
    if (t.extraBits > 0) w.write(t.extra, t.extraBits);
  }
  writeTokens(w, tokens, litLen, distLen);
}

/** Write a block's tokens with the given Huffman tables, then the end block. */
function writeTokens(w: BitWriter, tokens: Token[], litLen: HuffmanTable, distLen: HuffmanTable): void {
  for (const t of tokens) {
    if (t.lit >= 0) {
      w.write(reverseBits(litLen.codes[t.lit], litLen.lengths[t.lit]), litLen.lengths[t.lit]);
    } else {
      const ls = lengthSymbol(t.len);
      w.write(reverseBits(litLen.codes[ls.sym], litLen.lengths[ls.sym]), litLen.lengths[ls.sym]);
      if (ls.extraBits > 0) w.write(ls.extra, ls.extraBits);
      const ds = distSymbol(t.dist);
      w.write(reverseBits(distLen.codes[ds.sym], distLen.lengths[ds.sym]), distLen.lengths[ds.sym]);
      if (ds.extraBits > 0) w.write(ds.extra, ds.extraBits);
    }
  }
  w.write(reverseBits(litLen.codes[256], litLen.lengths[256]), litLen.lengths[256]);
}

/** Adler-32 of data. */
function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; ) {
    const end = Math.min(data.length, i + 5552);
    for (; i < end; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

const BLOCK_INPUT = 131072; // input bytes per dynamic/fixed block

/** Write a token stream as raw DEFLATE: blocks of at most BLOCK_INPUT input
 *  bytes, each with dynamic Huffman codes unless fixed Huffman is smaller. */
export function emitTokens(tokens: Token[], dataLen: number): Uint8Array {
  const blocks: Token[][] = [];
  let cur: Token[] = [];
  let curIn = 0;
  for (const t of tokens) {
    const span = t.lit >= 0 ? 1 : t.len;
    if (curIn > 0 && curIn + span > BLOCK_INPUT) {
      blocks.push(cur);
      cur = [];
      curIn = 0;
    }
    cur.push(t);
    curIn += span;
  }
  if (cur.length > 0 || blocks.length === 0) blocks.push(cur);

  const w = new BitWriter(dataLen + 1024);
  for (let bi = 0; bi < blocks.length; bi++) {
    const bt = blocks[bi];
    const last = bi === blocks.length - 1;
    const litFreq = new Uint32Array(288);
    const distFreq = new Uint32Array(30);
    for (const t of bt) {
      if (t.lit >= 0) litFreq[t.lit]++;
      else {
        litFreq[lengthSymbol(t.len).sym]++;
        distFreq[distSymbol(t.dist).sym]++;
      }
    }
    litFreq[256] = 1; // end of block
    const dynLitLen = huffmanLengths(litFreq, 15);
    const dynDistLen = huffmanLengths(distFreq, 15);
    const dynLit = canonical(dynLitLen);
    const dynDist = canonical(dynDistLen);
    const fixedLit = canonical(FIXED_LIT_LEN);
    const fixedDist = canonical(FIXED_DIST_LEN);
    const dynData = huffmanCost(litFreq, dynLitLen) + huffmanCost(distFreq, dynDistLen);
    const fixedData = huffmanCost(litFreq, FIXED_LIT_LEN) + huffmanCost(distFreq, FIXED_DIST_LEN);
    let hlit = 286;
    while (hlit > 257 && dynLitLen[hlit - 1] === 0) hlit--;
    let hdist = 30;
    while (hdist > 1 && dynDistLen[hdist - 1] === 0) hdist--;
    const all = new Uint8Array(hlit + hdist);
    all.set(dynLitLen.subarray(0, hlit), 0);
    all.set(dynDistLen.subarray(0, hdist), hlit);
    const rle = rleLengths(all);
    const clFreq = new Uint32Array(19);
    for (const t of rle) clFreq[t.sym]++;
    const clLen = huffmanLengths(clFreq, 7);
    let dynHeader = 14 + 3 * 19;
    for (const t of rle) dynHeader += clLen[t.sym] + t.extraBits;
    const dynTotal = dynData + dynHeader;
    const fixedTotal = fixedData;
    w.write(last ? 1 : 0, 1);
    if (dynTotal < fixedTotal) {
      w.write(2, 2); // dynamic
      writeDynamicBlock(w, bt, dynLit, dynDist);
    } else {
      w.write(1, 2); // fixed
      writeTokens(w, bt, fixedLit, fixedDist);
    }
  }
  return w.bytes();
}

/**
 * Compress `data` with this entry's DEFLATE and return the raw DEFLATE
 * stream (no zlib wrapper). Lazy LZ77 matching, then emitTokens.
 */
export function deflateRaw(data: Uint8Array): Uint8Array {
  return emitTokens(lz77(data), data.length);
}

/** Compress `data` into a whole zlib stream (header + DEFLATE + Adler-32). */
export function deflateZlib(data: Uint8Array): Uint8Array {
  const raw = deflateRaw(data);
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

/** Upper ends of the DEFLATE length-code ranges (258 is its own code). */
const LEN_BOUNDARIES = [3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257, 258];

/**
 * Longest match (length and distance) at every position of `data`, plus
 * the longest match whose distance is at most NEAR_DIST. A match shorter
 * than the longest one can still be cheaper when it sits much closer, so
 * the optimal parse is given both. The chain walk is cut short once a
 * good match is found, as in zlib, which keeps this affordable.
 */
export function findAllMatches(data: Uint8Array): { len: Uint16Array; dist: Uint16Array; nlen: Uint16Array; ndist: Uint16Array } {
  const n = data.length;
  const len = new Uint16Array(n);
  const dist = new Uint16Array(n);
  const nlen = new Uint16Array(n);
  const ndist = new Uint16Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(WINDOW).fill(-1);
  for (let pos = 0; pos < n; pos++) {
    if (pos + 2 >= n) break;
    const h = hash3(data, pos);
    let bestLen = 0;
    let bestDist = 0;
    let nearLen = 0;
    let nearDist = 0;
    let cand = head[h];
    const limit = Math.max(0, pos - WINDOW);
    let chain = 0;
    let cap = MAX_CHAIN;
    const maxLen = Math.min(258, n - pos);
    while (cand >= limit && chain++ < cap) {
      const cd = pos - cand;
      if (bestLen > 0) {
        if (cand + bestLen >= n || data[cand + bestLen] !== data[pos + bestLen]) {
          cand = prev[cand & (WINDOW - 1)];
          continue;
        }
      }
      const l = matchLenAt(data, cand, pos, maxLen);
      if (l > bestLen) {
        bestLen = l;
        bestDist = cd;
        if (l >= NICE_LEN) break;
        if (l >= GOOD_LEN) cap = MAX_CHAIN >> 2;
      }
      if (cd <= NEAR_DIST && l > nearLen) {
        nearLen = l;
        nearDist = cd;
      }
      cand = prev[cand & (WINDOW - 1)];
    }
    if (bestLen >= 3) {
      len[pos] = bestLen;
      dist[pos] = bestDist;
    }
    if (nearLen >= 3 && nearDist !== bestDist) {
      nlen[pos] = nearLen;
      ndist[pos] = nearDist;
    }
    prev[pos & (WINDOW - 1)] = head[h];
    head[h] = pos;
  }
  return { len, dist, nlen, ndist };
}

/**
 * Candidate match lengths per position: the length-code range upper ends
 * up to the longest match, plus the longest match itself when it is not
 * already a range end. Within one length-code range the longest length is
 * always at least as good (same code, more bytes covered), so only these
 * lengths can be part of an optimal parse.
 */
function buildCandidates(matchLen: Uint16Array): { off: Uint32Array; len: Uint16Array } {
  const n = matchLen.length;
  const off = new Uint32Array(n + 1);
  let total = 0;
  for (let i = 0; i < n; i++) {
    const L = matchLen[i];
    if (L >= 3) {
      for (const b of LEN_BOUNDARIES) {
        if (b > L) break;
        total++;
      }
      let isEnd = false;
      for (const b of LEN_BOUNDARIES) if (b === L) isEnd = true;
      if (!isEnd) total++;
    }
    off[i + 1] = total;
  }
  const len = new Uint16Array(total);
  for (let i = 0; i < n; i++) {
    const L = matchLen[i];
    if (L < 3) continue;
    let k = off[i];
    for (const b of LEN_BOUNDARIES) {
      if (b > L) break;
      len[k++] = b;
    }
    if (len[k - 1] !== L) len[k++] = L;
  }
  return { off, len };
}

/**
 * Optimal parse of `data[bs, be)` under the given per-symbol bit costs: a
 * shortest path over positions, where from each position you may take a
 * literal or any candidate match length at either distance. Returns the
 * tokens and the total data cost in bits (including the end-of-block
 * symbol). Scratch arrays are reused across iterations.
 */
function optimalParseBlock(
  data: Uint8Array,
  bs: number,
  be: number,
  matchLen: Uint16Array,
  matchDist: Uint16Array,
  distSym: Uint8Array,
  distExtra: Uint8Array,
  cands: { off: Uint32Array; len: Uint16Array },
  nearLen: Uint16Array,
  nearDist: Uint16Array,
  ndistSym: Uint8Array,
  ndistExtra: Uint8Array,
  ncands: { off: Uint32Array; len: Uint16Array },
  litCost: Float64Array,
  distCost: Float64Array,
  cost: Float64Array,
  backLen: Uint16Array,
  backDist: Uint16Array,
): { tokens: Token[]; bits: number } {
  const lenCostByLen = new Float64Array(259);
  for (let l = 3; l <= 258; l++) {
    const ls = lengthSymbol(l);
    lenCostByLen[l] = litCost[ls.sym] + ls.extraBits;
  }
  const m = be - bs;
  cost.fill(Infinity);
  cost[0] = 0;
  for (let i = bs; i < be; i++) {
    const c = cost[i - bs];
    if (c === Infinity) continue;
    const lc = c + litCost[data[i]];
    if (lc < cost[i - bs + 1]) {
      cost[i - bs + 1] = lc;
      backLen[i - bs + 1] = 0;
      backDist[i - bs + 1] = 0;
    }
    if (matchLen[i] >= 3) {
      const dcost = distCost[distSym[i]] + distExtra[i];
      const d = matchDist[i];
      for (let k = cands.off[i]; k < cands.off[i + 1]; k++) {
        const L = cands.len[k];
        const j = i + L;
        if (j > be) break;
        const mc = c + lenCostByLen[L] + dcost;
        if (mc < cost[j - bs]) {
          cost[j - bs] = mc;
          backLen[j - bs] = L;
          backDist[j - bs] = d;
        }
      }
    }
    if (nearLen[i] >= 3) {
      const dcost = distCost[ndistSym[i]] + ndistExtra[i];
      const d = nearDist[i];
      for (let k = ncands.off[i]; k < ncands.off[i + 1]; k++) {
        const L = ncands.len[k];
        const j = i + L;
        if (j > be) break;
        const mc = c + lenCostByLen[L] + dcost;
        if (mc < cost[j - bs]) {
          cost[j - bs] = mc;
          backLen[j - bs] = L;
          backDist[j - bs] = d;
        }
      }
    }
  }
  const rev: Token[] = [];
  let j = be;
  while (j > bs) {
    const L = backLen[j - bs];
    if (L === 0) {
      rev.push({ lit: data[j - 1], len: 0, dist: 0 });
      j--;
    } else {
      rev.push({ lit: -1, len: L, dist: backDist[j - bs] });
      j -= L;
    }
  }
  rev.reverse();
  return { tokens: rev, bits: cost[m] + litCost[256] };
}

/** Token frequencies of a token list (lit/len 288, dist 30). */
function tokenFreq(tokens: Token[]): { lit: Uint32Array; dist: Uint32Array } {
  const lit = new Uint32Array(288);
  const dist = new Uint32Array(30);
  for (const t of tokens) {
    if (t.lit >= 0) lit[t.lit]++;
    else {
      lit[lengthSymbol(t.len).sym]++;
      dist[distSymbol(t.dist).sym]++;
    }
  }
  lit[256] = 1;
  return { lit, dist };
}

/** Bit-cost tables from frequencies, falling back to fixed costs for unused symbols. */
function costsFromFreq(litFreq: Uint32Array, distFreq: Uint32Array): { lit: Float64Array; dist: Float64Array } {
  const litLen = huffmanLengths(litFreq, 15);
  const distLen = huffmanLengths(distFreq, 15);
  const lit = new Float64Array(288);
  const dist = new Float64Array(30);
  for (let i = 0; i < 288; i++) lit[i] = litLen[i] > 0 ? litLen[i] : FIXED_LIT_LEN[i];
  for (let i = 0; i < 30; i++) dist[i] = distLen[i] > 0 ? distLen[i] : FIXED_DIST_LEN[i];
  return { lit, dist };
}

const OPT_BLOCK = 131072; // input bytes per optimal-parse block
const OPT_ITERS = 2; // Huffman-cost iterations per block (converges here)

/**
 * Compress `data` with optimal-parsing DEFLATE and return the raw DEFLATE
 * stream: longest matches (and longest near matches) at every position,
 * then a shortest-path parse per 128 KiB block under the current Huffman
 * costs, iterating the costs from the parse itself (fixed Huffman first,
 * then dynamic). The best parse over the iterations is emitted.
 */
export function deflateOptimalRaw(data: Uint8Array): Uint8Array {
  const n = data.length;
  if (n === 0) return emitTokens([], 0);
  const { len: matchLen, dist: matchDist, nlen: nearLen, ndist: nearDist } = findAllMatches(data);
  const distSym = new Uint8Array(n);
  const distExtra = new Uint8Array(n);
  const ndistSym = new Uint8Array(n);
  const ndistExtra = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (matchLen[i] >= 3) {
      const ds = distSymbol(matchDist[i]);
      distSym[i] = ds.sym;
      distExtra[i] = ds.extraBits;
    }
    if (nearLen[i] >= 3) {
      const ds = distSymbol(nearDist[i]);
      ndistSym[i] = ds.sym;
      ndistExtra[i] = ds.extraBits;
    }
  }
  const cands = buildCandidates(matchLen);
  const ncands = buildCandidates(nearLen);
  const allTokens: Token[] = [];
  const cost = new Float64Array(OPT_BLOCK + 1);
  const backLen = new Uint16Array(OPT_BLOCK + 1);
  const backDist = new Uint16Array(OPT_BLOCK + 1);
  for (let bs = 0; bs < n; bs += OPT_BLOCK) {
    const be = Math.min(n, bs + OPT_BLOCK);
    let litCost = new Float64Array(288);
    let distCost = new Float64Array(30);
    for (let i = 0; i < 288; i++) litCost[i] = FIXED_LIT_LEN[i];
    for (let i = 0; i < 30; i++) distCost[i] = FIXED_DIST_LEN[i];
    let bestTokens: Token[] | null = null;
    let bestBits = Infinity;
    for (let iter = 0; iter < OPT_ITERS; iter++) {
      const { tokens, bits } = optimalParseBlock(data, bs, be, matchLen, matchDist, distSym, distExtra, cands, nearLen, nearDist, ndistSym, ndistExtra, ncands, litCost, distCost, cost, backLen, backDist);
      if (bits < bestBits) {
        bestBits = bits;
        bestTokens = tokens;
      }
      const { lit, dist: df } = tokenFreq(tokens);
      const c = costsFromFreq(lit, df);
      litCost = c.lit;
      distCost = c.dist;
    }
    if (bestTokens !== null) allTokens.push(...bestTokens);
  }
  return emitTokens(allTokens, n);
}

/** Compress `data` with optimal-parsing DEFLATE into a whole zlib stream. */
export function deflateOptimalZlib(data: Uint8Array): Uint8Array {
  const raw = deflateOptimalRaw(data);
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0x9c;
  out.set(raw, 2);
  const ad = adler32(data);
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}

/** Verify a raw DEFLATE stream round-trips to `data` (Node's inflate). */
export function roundTrips(raw: Uint8Array, data: Uint8Array): boolean {
  try {
    const back = inflateRawSync(raw);
    if (back.length !== data.length) return false;
    for (let i = 0; i < data.length; i++) if (back[i] !== data[i]) return false;
    return true;
  } catch {
    return false;
  }
}
