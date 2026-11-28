// Lossless PNG encoder: colour-type reduction, palette ordering, per-row
// filter search (fixed / minimum-sum / fewest-pairs / brute force), and a
// DEFLATE finish that takes the smaller of this entry's own DEFLATE
// (lazy LZ77, or optimal-parse per 128 KiB block with iterated Huffman
// costs and near matches, see deflate.ts) and the best of four tuned zlib
// level-9 runs. Written fresh for this entry.
//
// Strategy, per image:
//  - analyse: opaque? grey? at most 256 colours (with counts)?
//  - forms: palette (by count, by luminance) when <=256 colours; grey/RGB
//    with a tRNS key when one fully transparent value covers all alpha;
//    grey+alpha / RGBA otherwise. A palette image that is not grey is only
//    tried as a palette; a grey image tries both.
//  - filters per form: fixed 0/1/2/4, minsum, pairs, brute (each row's five
//    filters weighed by a small zlib run over the 32 KiB written before it).
//    Every candidate is weighed by one zlib level-6 run; the winner is
//    re-compressed at level 9 (default and filtered strategies) and the
//    smaller kept. First on a tie, everywhere, so output is deterministic.
import { constants, deflateSync } from 'node:zlib';
import { decodePng, filterRow, ihdrOf, pngOf, signedSum } from './png.ts';
import { deflateOptimalZlib, deflateZlib, roundTrips } from './deflate.ts';

export interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

export interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: Colour[] | null;
}

/** What the image holds: opacity, greyness, and its colours when at most 256. */
export function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const u32 = rgba.byteOffset % 4 === 0
    ? new Uint32Array(rgba.buffer, rgba.byteOffset, n)
    : new Uint32Array(rgba.slice().buffer);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  const colours: Colour[] | null = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c) as number };
      });
  return { opaque, grey, colours };
}

/**
 * The one fully transparent value (grey or RGB) the image may key by tRNS
 * instead of an alpha channel: every pixel opaque or that exact value at
 * alpha 0, and no opaque pixel of the same value. Null when there is none.
 */
export function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

/** The image's samples in colour type `ct` (0, 2, 4 or 6) from its RGBA. */
export function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

type PaletteOrder = 'count' | 'luminance';

/** A palette's entries: transparent ones first (by alpha), then by `order`. */
function paletteOrder(colours: Colour[], order: PaletteOrder): Colour[] {
  const lum = (c: Colour): number => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

interface PaletteForm {
  plte: Uint8Array;
  trns: Uint8Array | null;
  indices: Uint8Array;
}

/** The palette form: PLTE, tRNS (trimmed to the last transparent entry), indices. */
function paletteForm(rgba: Uint8Array, colours: Colour[], order: PaletteOrder): PaletteForm {
  const entries = paletteOrder(colours, order);
  const index = new Map<number, number>(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = rgba.byteOffset % 4 === 0
    ? new Uint32Array(rgba.buffer, rgba.byteOffset, n)
    : new Uint32Array(rgba.slice().buffer);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i]) as number;
  return { plte, trns, indices };
}

export interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: Array<number | 'minsum' | 'pairs' | 'brute'>;
}

const FILTERS_PALETTE = [0] as const;
const FILTERS_PALETTE_LUM = [0, 'minsum', 'brute'] as const;
const FILTERS_CHANNELS = [0, 1, 2, 4, 'minsum', 'pairs', 'brute'] as const;

/** The forms an image can be written in, each with the filters it is tried with. */
export function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', FILTERS_PALETTE],
      ['luminance', FILTERS_PALETTE_LUM],
    ] as Array<[PaletteOrder, ReadonlyArray<number | 'minsum' | 'pairs' | 'brute'>]>) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters: [...filters] });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct] as number;
  forms.push({ colourType: ct, bpp, samples: samplesOf(rgba, ct), plte: null, trns, filters: [...FILTERS_CHANNELS] });
  return forms;
}

/** The zlib setting every candidate is screened by. */
const SCREEN = Object.freeze({ level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY });
/** How many bytes written before a row brute force compresses its trials after. */
const BRUTE_CONTEXT = 32768;
/** The zlib level brute force weighs a row's trials at. */
const BRUTE_LEVEL = 4;

/** Fewest-distinct-pairs heuristic cost: distinct pairs of neighbouring bytes. */
function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

type FilterChoice = number | 'minsum' | 'pairs' | 'brute';

/**
 * The raw data of an image of `samples` (height rows of width x bpp samples),
 * each row behind its filter byte, by `choice`: a filter type for every row,
 * or 'minsum' / 'pairs' / 'brute' per-row search. Written into `raw` when given.
 */
export function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
  raw: Uint8Array = new Uint8Array(height * (width * bpp + 1)),
): Uint8Array {
  const stride = width * bpp;
  const trial: Uint8Array[] = Array.from({ length: 5 }, (_, t) => {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    return row;
  });
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else {
        cost = deflateSync(
          trial[t],
          before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 9 }
            : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

/** The bytes a form's PLTE and tRNS chunks take in its file. */
const chunkBytes = (form: Form): number =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

export interface Screened {
  form: Form;
  choice: FilterChoice;
  data: Uint8Array;
  bytes: number;
}

/** The screen's winner for an image: its form, filter choice, filtered data and screened size. */
export function screen(rgba: Uint8Array, width: number, height: number): Screened {
  let best: Screened | null = null;
  let spare: Uint8Array | null = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(form.samples, width, height, form.bpp, choice, spare !== null && spare.length === size ? spare : new Uint8Array(size));
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, choice, data, bytes };
      } else {
        spare = data;
      }
    }
  }
  return best as Screened;
}

/** The PNG of an image of `form` whose IDAT holds the zlib stream `idat`. */
export function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

const FINISH_CONFIGS = [
  Object.freeze({ level: 9, memLevel: 9, strategy: constants.Z_DEFAULT_STRATEGY }),
  Object.freeze({ level: 9, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY }),
  Object.freeze({ level: 9, memLevel: 9, strategy: constants.Z_FILTERED }),
  Object.freeze({ level: 9, memLevel: 8, strategy: constants.Z_FILTERED }),
];

/** Encode one RGBA image losslessly as a PNG. Deterministic: no clock, no randomness. */
export function encodeImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  const { form, data } = screen(rgba, width, height);
  let best: Buffer | null = null;
  for (const cfg of FINISH_CONFIGS) {
    const z = deflateSync(data, cfg);
    if (best === null || z.length < best.length) best = z;
  }
  const zlibIdat = best as Buffer;
  let idat: Uint8Array = new Uint8Array(zlibIdat.buffer, zlibIdat.byteOffset, zlibIdat.length);
  // This entry's own DEFLATE. The large filtered data (rich, alpha, large
  // grey) goes to the optimal parse, which always beats the lazy parse there
  // by a wide margin; the small ones (flat palettes, small greys) get the
  // lazy parse instead, whose gain the optimal parse cannot beat there. The
  // split is on the compressed size, a property of the data, so the run
  // stays deterministic and inside the wall budget.
  if (zlibIdat.length > 40000) {
    try {
      const opt = deflateOptimalZlib(data);
      if (opt.length < idat.length) {
        // The optimal stream is only trusted after a round-trip check.
        const raw = opt.subarray(2, opt.length - 4);
        if (roundTrips(raw, data)) idat = opt;
      }
    } catch {
      // Fall through with the zlib stream.
    }
  } else {
    try {
      const mine = deflateZlib(data);
      if (mine.length < idat.length) idat = mine;
    } catch {
      // Fall through with the zlib stream.
    }
  }
  const png = pngOfForm(width, height, form, idat);
  // Safety net: the output must decode back to exactly the input pixels.
  // If this entry's DEFLATE ever produced a bad stream, fall back to zlib.
  const zlibPng = (): Uint8Array =>
    pngOfForm(width, height, form, new Uint8Array(zlibIdat.buffer, zlibIdat.byteOffset, zlibIdat.length));
  const back = decodePng(png);
  if (!back.ok) return zlibPng();
  let same = back.width === width && back.height === height && back.rgba.length === rgba.length;
  if (same) {
    for (let i = 0; i < rgba.length; i++) {
      if (back.rgba[i] !== rgba[i]) {
        same = false;
        break;
      }
    }
  }
  if (!same) return zlibPng();
  return png;
}
