// fastText 한국어 벡터(cc.ko.300.vec.gz)에서 한글 단어만 골라 서버용 파일로 줄인다.
// 사용: node scripts/build-vectors.mjs <cc.ko.300.vec.gz 경로> [읽을 줄 수=500000]
// 결과: data/ko.vocab.txt (한 줄에 한 단어), data/ko.i8.bin (단위 벡터 × 127, int8, 300차원)
import { createReadStream, mkdirSync, writeFileSync } from 'node:fs';
import { createGunzip } from 'node:zlib';
import { createInterface } from 'node:readline';
import { join } from 'node:path';

const src = process.argv[2];
const LIMIT = Number(process.argv[3] || 500000);
if (!src) {
  console.error('사용: node scripts/build-vectors.mjs <cc.ko.300.vec.gz> [줄 수]');
  process.exit(1);
}
const HANGUL = /^[가-힣]+$/;
const DIM = 300;
const outDir = join(import.meta.dirname, '..', 'data');
mkdirSync(outDir, { recursive: true });

const vocab = [];
const chunks = [];
let n = 0;
const rl = createInterface({ input: createReadStream(src).pipe(createGunzip()) });
for await (const line of rl) {
  if (n++ === 0) continue; // 헤더
  if (n > LIMIT + 1) break;
  const sp = line.indexOf(' ');
  const word = line.slice(0, sp);
  if (!HANGUL.test(word)) continue;
  const v = line.slice(sp + 1).trim().split(' ').map(Number);
  if (v.length !== DIM) continue;
  const norm = Math.hypot(...v) || 1;
  const q = new Int8Array(DIM);
  for (let i = 0; i < DIM; i++) q[i] = Math.max(-127, Math.min(127, Math.round((v[i] / norm) * 127)));
  vocab.push(word);
  chunks.push(q);
  if (vocab.length % 50000 === 0) console.log(`${vocab.length} 단어`);
}
rl.close();

const buf = new Int8Array(vocab.length * DIM);
chunks.forEach((q, i) => buf.set(q, i * DIM));
writeFileSync(join(outDir, 'ko.vocab.txt'), vocab.join('\n'));
writeFileSync(join(outDir, 'ko.i8.bin'), buf);
console.log(`완료: ${vocab.length} 단어, ${(buf.byteLength / 1e6).toFixed(0)}MB`);
