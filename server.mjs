// 히든워드 유사도 서버: 정적 화면 + 임베딩 유사도 API (외부 패키지 없음)
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { readFileSync, existsSync } from 'node:fs';
import { extname, join } from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const PROVIDER = process.env.EMBED_PROVIDER || 'fasttext'; // fasttext | ollama | openai
const OLLAMA_URL = process.env.OLLAMA_URL || 'http://localhost:11434';
const OLLAMA_MODEL = process.env.OLLAMA_MODEL || 'bge-m3';
const OPENAI_MODEL = process.env.OPENAI_MODEL || 'text-embedding-3-large';

// 점수 환산: 히든 워드와 "평범한 명사들"의 유사도 하위 분위수(ZERO_PCT)를 0점, FULL_AT 을 100점으로 둔다.
// 모델마다 코사인 분포가 달라서(bge-m3 는 무관한 단어도 0.4~0.5) 원값을 그대로 보이면 감이 안 온다.
const FULL_AT = Number(process.env.FULL_AT || { fasttext: 0.6, ollama: 0.92, openai: 0.8 }[PROVIDER]);
// 0점 기준선: 흔한 명사들과의 유사도 중 몇 번째 분위수를 0점으로 둘지 (낮을수록 약한 관련도 점수가 붙는다)
const ZERO_PCT = Number(process.env.ZERO_PCT || 0.25);

// 0점 기준선을 잡을 때 쓰는 흔한 명사들
const ANCHORS = `책상 구름 연필 기차 우유 시계 가방 고양이 의자 우산 바람 신발 편지 거울 시장 병원 계단 모자 비누 지도
축구 냉장고 피아노 달력 창문 소금 공원 열쇠 버스 양말 학교 전화 숲 눈사람 커피 사진 침대 노래 도서관 거미`.split(/\s+/);

const vecCache = new Map(); // 단어 -> 벡터 (같은 단어 쌍은 늘 같은 점수)
const baseCache = new Map(); // 히든 워드 -> 0점 기준선

// fastText 한국어 단어 벡터 (scripts/build-vectors.mjs 로 만든 파일). 사전에 없는 단어는 점수를 못 매긴다.
const FT = (() => {
  if (PROVIDER !== 'fasttext') return null;
  const dir = join(import.meta.dirname, 'data');
  if (!existsSync(join(dir, 'ko.i8.bin'))) {
    console.error('data/ko.i8.bin 이 없습니다. README 의 "단어 벡터 준비"를 먼저 하세요.');
    process.exit(1);
  }
  const vocab = readFileSync(join(dir, 'ko.vocab.txt'), 'utf8').split('\n');
  const buf = readFileSync(join(dir, 'ko.i8.bin'));
  const vecs = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const index = new Map(vocab.map((w, i) => [w, i]));
  console.log(`fastText 단어 ${vocab.length}개 로드`);
  return { index, vecs, dim: 300 };
})();

async function embedRaw(words) {
  if (PROVIDER === 'fasttext') {
    const unknown = words.filter((w) => !FT.index.has(w));
    if (unknown.length) throw Object.assign(new Error(`사전에 없는 단어: ${unknown.join(', ')}`), { status: 422, unknown });
    return words.map((w) => {
      const i = FT.index.get(w) * FT.dim;
      return Array.from(FT.vecs.subarray(i, i + FT.dim));
    });
  }
  if (PROVIDER === 'openai') {
    const r = await fetch('https://api.openai.com/v1/embeddings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${process.env.OPENAI_API_KEY}` },
      body: JSON.stringify({ model: OPENAI_MODEL, input: words }),
    });
    if (!r.ok) throw new Error(`OpenAI ${r.status}: ${await r.text()}`);
    return (await r.json()).data.map((d) => d.embedding);
  }
  const r = await fetch(`${OLLAMA_URL}/api/embed`, {
    method: 'POST',
    body: JSON.stringify({ model: OLLAMA_MODEL, input: words }),
  });
  if (!r.ok) throw new Error(`Ollama ${r.status}: ${await r.text()}`);
  return (await r.json()).embeddings;
}

async function embed(words) {
  const missing = [...new Set(words.filter((w) => !vecCache.has(w)))];
  if (missing.length) {
    const vecs = await embedRaw(missing);
    missing.forEach((w, i) => vecCache.set(w, normalize(vecs[i])));
  }
  return words.map((w) => vecCache.get(w));
}

function normalize(v) {
  const n = Math.hypot(...v);
  return v.map((x) => x / n);
}
const cos = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

async function baseline(target) {
  if (baseCache.has(target)) return baseCache.get(target);
  const anchors = ANCHORS.filter((w) => w !== target && (!FT || FT.index.has(w)));
  const [t, ...vs] = await embed([target, ...anchors]);
  const sims = vs.map((v) => cos(t, v)).sort((a, b) => a - b);
  const base = sims[Math.floor((sims.length - 1) * ZERO_PCT)];
  baseCache.set(target, base);
  return base;
}

function toScore(c, base) {
  if (c >= 0.9999) return 100;
  const s = ((c - base) / (FULL_AT - base)) * 100;
  return Math.max(0, Math.min(99.9, s));
}

const clean = (w) => String(w ?? '').trim().replace(/\s+/g, ' ');

const known = (w) => !FT || FT.index.has(w);

async function score({ target, words }) {
  target = clean(target);
  words = (words || []).map(clean).filter(Boolean);
  if (!target || !words.length) throw Object.assign(new Error('target 과 words 가 필요합니다'), { status: 400 });
  if (!known(target)) throw Object.assign(new Error(`히든 워드가 사전에 없습니다: ${target}`), { status: 422, unknown: [target] });
  const base = await baseline(target);
  const ok = words.filter((w) => w !== target && known(w));
  const [t, ...vs] = await embed([target, ...ok]);
  const sims = new Map(ok.map((w, i) => [w, cos(t, vs[i])]));
  return {
    base,
    results: words.map((word) => {
      if (word === target) return { word, cosine: 1, score: 100 };
      if (!sims.has(word)) return { word, cosine: null, score: null, unknown: true };
      const c = sims.get(word);
      return { word, cosine: c, score: Math.round(toScore(c, base) * 10) / 10 };
    }),
  };
}

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css' };

http
  .createServer(async (req, res) => {
    try {
      if (req.method === 'POST' && req.url === '/api/score') {
        let body = '';
        for await (const chunk of req) body += chunk;
        const out = await score(JSON.parse(body || '{}'));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify(out));
      }
      if (req.method === 'POST' && req.url === '/api/known') {
        let body = '';
        for await (const chunk of req) body += chunk;
        const words = (JSON.parse(body || '{}').words || []).map(clean);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ unknown: words.filter((w) => !known(w)) }));
      }
      if (req.url === '/api/info') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        const model = { openai: OPENAI_MODEL, ollama: OLLAMA_MODEL, fasttext: 'cc.ko.300' }[PROVIDER];
        return res.end(JSON.stringify({ provider: PROVIDER, model, fullAt: FULL_AT, zeroPct: ZERO_PCT }));
      }
      const path = req.url === '/' ? '/index.html' : req.url.split('?')[0];
      if (path.includes('..')) throw Object.assign(new Error('bad path'), { status: 400 });
      const file = await readFile(join(import.meta.dirname, 'public', path));
      res.writeHead(200, { 'Content-Type': TYPES[extname(path)] || 'application/octet-stream' });
      res.end(file);
    } catch (e) {
      const status = e.status || (e.code === 'ENOENT' ? 404 : 500);
      if (status === 500) console.error(e);
      res.writeHead(status, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: e.message, unknown: e.unknown }));
    }
  })
  .listen(PORT, () => console.log(`히든워드: http://localhost:${PORT}  (${PROVIDER})`));
