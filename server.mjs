// 히든워드 서버: 정적 화면 + 유사도 점수 API (외부 패키지 없음)
// 점수 = fastText 단어 벡터(임베딩)에서 히든 워드와 몇 번째로 가까운지(순위)를 0~100점으로 바꾼 값. 외부 API 는 쓰지 않는다.
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { readFileSync, existsSync } from 'node:fs';
import { extname, join } from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const DATA = join(import.meta.dirname, 'data');

/* ---------------- 순위 점수 (fastText, 꼬맨틀과 같은 벡터) ---------------- */

// 히든 워드와 사전 단어 전체의 코사인 유사도를 구해, 힌트가 몇 위인지로 점수를 낸다.
// 코사인 값 자체는 단어마다 분포가 달라 감이 안 오지만, 순위는 "몇 번째로 가까운가"라 사람 감각과 잘 맞는다.
const RANK_LINES = Number(process.env.RANK_LINES || 100000); // 빈도 상위 몇 줄을 순위 매기는 사전으로 쓸지

// 조사·어미: 순위 사전에서 "사과를" 같은 형태를 빼고, 합성어 보정에서 "바다가" 같은 형태를 막는 데 쓴다
const JOSA = new Set('을 를 이 가 은 는 의 에 에서 에게 로 으로 와 과 도 만 까지 부터 처럼 보다 이다 이나 나 랑 이랑 들 들이 들을 들의 들은 에는 에도 으로는 로는 과의 와의 이라 라 이라는 라는 인 한 하다 했다 하는 해 했 된 되는'.split(' '));

const FT = (() => {
  if (!existsSync(join(DATA, 'ko.i8.bin'))) {
    console.error('data/ko.i8.bin 이 없습니다. README 의 "단어 벡터 준비"를 먼저 하세요.');
    process.exit(1);
  }
  const vocab = readFileSync(join(DATA, 'ko.vocab.txt'), 'utf8').split('\n');
  const buf = readFileSync(join(DATA, 'ko.i8.bin'));
  const vecs = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const index = new Map(vocab.map((w, i) => [w, i]));
  // "사과를", "겨울에" 처럼 조사가 붙은 형태는 순위 사전에서 뺀다 (앞부분이 더 흔한 단어로 사전에 있을 때만)
  const keep = [];
  for (let i = 0; i < Math.min(RANK_LINES, vocab.length); i++) {
    const w = vocab[i];
    const inflected = [...JOSA].some((j) => w.length > j.length && w.endsWith(j) && index.get(w.slice(0, -j.length)) < i);
    if (!inflected) keep.push(i);
  }
  console.log(`fastText 단어 ${vocab.length}개 로드, 순위 사전 ${keep.length}개`);
  return { index, vecs, dim: 300, keep: Int32Array.from(keep), vocab };
})();

const VOCAB = FT.vocab;
const norms = new Float32Array(FT.index.size);
function dot(a, b) {
  const v = FT.vecs, oa = a * FT.dim, ob = b * FT.dim;
  let s = 0;
  for (let k = 0; k < FT.dim; k++) s += v[oa + k] * v[ob + k];
  return s;
}
const norm = (i) => norms[i] || (norms[i] = Math.sqrt(dot(i, i)));
// 정렬해 둔 값(Float32Array)과 자릿수를 맞춘다. 안 맞추면 자기 자신을 '더 가까운 단어'로 세어 순위가 하나 밀린다
const cosIdx = (a, b) => Math.fround(dot(a, b) / (norm(a) * norm(b)));

// 히든 워드별로 사전 전체와의 유사도를 정렬해 둔다 (한 번에 약 20~30ms)
const sortedCache = new Map();
function sortedSims(t) {
  if (!sortedCache.has(t)) {
    const sims = new Float32Array(FT.keep.length);
    FT.keep.forEach((i, k) => (sims[k] = i === t ? -2 : cosIdx(t, i))); // 히든 워드 자신은 순위에서 뺀다
    sortedCache.set(t, sims.sort());
  }
  return sortedCache.get(t);
}

// 힌트 10개 안에 기준을 넘는 힌트가 없으면, 히든 워드와 가장 가까운 단어를 대신 공개한다.
// 히든 워드를 품은 말(영화관)이나 히든 워드의 일부(영)는 답을 알려 주는 셈이라 빼고, 이미 낸 힌트도 뺀다.
// TV 에 자동으로 뜨면 민망한 단어도 뺀다(웹 글로 배운 벡터라 광고 글의 약 이름 등이 섞인다). 사람이 직접 낸 힌트는 막지 않는다.
const AWKWARD = /섹스|섹시|성관계|성생활|성매매|성매수|성폭|성추행|성희롱|성범죄|성기능|성병|성욕|성인용품|강간|매춘|창녀|윤락|콘돔|피임|낙태|임신중절|미프진|비아그라|시알리스|조루|음부|음경|음란|페니스|포르노|야동|에로|누드|알몸|나체|유방|항문|팬티|브래지어|정액|오르가즘|똥|소변|설사/;
const AWKWARD_EXACT = new Set(['자지', '보지', '자위', '발기', '대변', '야한', '몰카', '불륜', '변태']); // 자위대, 발기인, 대변인처럼 멀쩡한 말이 있어 똑같을 때만 뺀다
const awkward = (w) => AWKWARD.test(w) || AWKWARD_EXACT.has(w);

function nearest(target, exclude = [], n = 1) {
  const t = FT.index.get(target);
  if (t === undefined) return [];
  const skip = new Set(exclude);
  const sims = sortedSims(t), out = [];
  const cand = [];
  for (const i of FT.keep) if (i !== t) cand.push([cosIdx(t, i), i]);
  cand.sort((a, b) => b[0] - a[0]);
  for (const [s, i] of cand) {
    const w = VOCAB[i];
    if (!/^[가-힣]{2,}$/.test(w) || skip.has(w) || awkward(w) || w.includes(target) || target.includes(w)) continue;
    let lo = 0, hi = sims.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (sims[m] <= s) lo = m + 1; else hi = m; }
    const rank = sims.length - lo + 1;
    out.push({ word: w, rank, score: rankToScore(rank) });
    if (out.length >= n) break;
  }
  return out;
}

// 벡터 이웃에는 "꾸는", "분다", "친한" 같은 활용형이 섞인다. 명사는 조사를 붙인 형태(커피를, 커피가)가 글에 많이 나오므로,
// 그런 형태가 사전에 NOUN_FORMS 개 이상 있는 단어만 명사로 보고 그중 가장 가까운 것을 공개한다.
const NOUN_JOSA = ['을', '를', '이', '가', '은', '는', '의', '에', '와', '과', '도', '로', '으로'], NOUN_FORMS = 4;
const looksNoun = (w) => NOUN_JOSA.filter((j) => FT.index.has(w + j)).length >= NOUN_FORMS;
function nearestNoun(target, exclude) {
  const cand = nearest(target, exclude, 30);
  return cand.find((c) => looksNoun(c.word)) || cand[0] || null;
}

// 순위 → 점수: 1위 99, 10위 96, 100위 90, 1000위 65, 10000위 30, 약 6만 위 0. 그 사이는 log10(순위)로 잇는다
const KNOTS = [[0, 99], [1, 96], [2, 90], [3, 65], [4, 30], [4.8, 0]];
function rankToScore(rank) {
  const x = Math.log10(rank);
  for (let k = 1; k < KNOTS.length; k++) {
    const [x0, y0] = KNOTS[k - 1], [x1, y1] = KNOTS[k];
    if (x <= x1) return Math.round((y0 + ((x - x0) / (x1 - x0)) * (y1 - y0)) * 10) / 10;
  }
  return 0;
}

// "역"(지하철), "공"(축구)처럼 짧고 뜻이 여럿인 단어는 벡터가 여러 문맥으로 흩어져 순위가 낮게 나온다.
// 히든 워드와 붙인 합성어(지하철역, 축구공)가 사전에 있으면 그 합성어의 점수까지 올려 준다.
// 이 보정만으로 힌트가 자동 종료되지는 않게, 기본 종료 기준(90점)보다 낮은 상한을 둔다.
const COMPOUND_CAP = 89;
function hintScore(target, word) {
  const own = rankScore(target, word);
  if (!own) return null;
  let best = own;
  for (const c of JOSA.has(word) ? [] : [target + word, word + target]) {
    if (c === word || !FT.index.has(c)) continue;
    const r = rankScore(target, c);
    const boosted = r && Math.min(r.score, COMPOUND_CAP);
    if (boosted > best.score) best = { rank: own.rank, score: boosted, compound: c };
  }
  return best;
}

// 사전에 없는 단어면 null
function rankScore(target, word) {
  const t = FT.index.get(target), w = FT.index.get(word);
  if (t === undefined || w === undefined) return null;
  const sims = sortedSims(t), s = cosIdx(t, w);
  let lo = 0, hi = sims.length; // s 보다 큰 값의 개수 + 1 = 순위
  while (lo < hi) { const m = (lo + hi) >> 1; if (sims[m] <= s) lo = m + 1; else hi = m; }
  const rank = sims.length - lo + 1;
  return { rank, score: rankToScore(rank) };
}

/* ---------------- 채점 ---------------- */

const clean = (w) => String(w ?? '').trim().replace(/\s+/g, '');

function score({ target, words }) {
  target = clean(target);
  words = [...new Set((words || []).map(clean).filter(Boolean))];
  if (!target || !words.length) throw Object.assign(new Error('target 과 words 가 필요합니다'), { status: 400 });
  return {
    results: words.map((word) => {
      if (word === target) return { word, score: 100, rank: 0, source: 'exact' };
      const r = hintScore(target, word);
      return r ? { word, ...r, source: 'rank' } : { word, score: null, source: 'unknown' }; // 벡터가 없는 단어는 힌트로 쓸 수 없다
    }),
  };
}

/* ---------------- HTTP ---------------- */

const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.css': 'text/css' };

http
  .createServer(async (req, res) => {
    try {
      if (req.method === 'POST' && req.url === '/api/score') {
        let body = '';
        for await (const chunk of req) body += chunk;
        const out = score(JSON.parse(body || '{}'));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify(out));
      }
      if (req.method === 'POST' && req.url === '/api/nearest') {
        let body = '';
        for await (const c of req) body += c;
        const { target, exclude } = JSON.parse(body || '{}');
        res.setHeader('Content-Type', 'application/json; charset=utf-8');
        return res.end(JSON.stringify({ result: nearestNoun(clean(target || ''), (exclude || []).map(clean)) }));
      }
      if (req.url === '/api/info') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ embed: 'fastText cc.ko.300', words: FT.index.size }));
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
      res.end(JSON.stringify({ error: e.message }));
    }
  })
  .listen(PORT, () => console.log(`히든워드: http://localhost:${PORT}  (채점: fastText 임베딩 순위)`));
