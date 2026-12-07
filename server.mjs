// 히든워드 서버: 정적 화면 + 유사도 점수 API (외부 패키지 없음)
// 점수 = fastText 사전에서 히든 워드와 몇 번째로 가까운지(순위)를 0~100점으로 바꾼 값. SCORER=gpt 면 그 점수를 참고해 GPT 가 매긴다.
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { readFileSync, existsSync, writeFileSync } from 'node:fs';
import { extname, join } from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const SCORER = process.env.SCORER || 'rank'; // rank: fastText 순위 (즉시) | gpt: 순위 점수를 참고해 GPT 가 채점 (약 1초)
const CHAT_MODEL = process.env.OPENAI_CHAT_MODEL || 'gpt-5-mini';
const REASONING = process.env.OPENAI_REASONING || 'minimal'; // 힌트당 약 1.1초. low 는 1.8초에 정확도 차이 없음 (README 참고)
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
  return { index, vecs, dim: 300, keep: Int32Array.from(keep) };
})();

const norms = new Float32Array(FT.index.size);
function dot(a, b) {
  const v = FT.vecs, oa = a * FT.dim, ob = b * FT.dim;
  let s = 0;
  for (let k = 0; k < FT.dim; k++) s += v[oa + k] * v[ob + k];
  return s;
}
const norm = (i) => norms[i] || (norms[i] = Math.sqrt(dot(i, i)));
const cosIdx = (a, b) => dot(a, b) / (norm(a) * norm(b));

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
// 이 보정만으로 힌트가 자동 종료되지는 않게 상한을 둔다.
const COMPOUND_CAP = 94;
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

/* ---------------- GPT 채점 ---------------- */

const SYSTEM = `너는 한국어 단어 연상 게임 '히든 워드'의 채점자다.
출제자는 히든 워드를 숨긴 채 힌트 단어를 내고, 다른 사람들은 힌트 점수만 보고 히든 워드를 추리한다.
각 힌트가 히든 워드를 얼마나 가깝게 떠올리게 하는지 0~100 정수로 매겨라. 점수가 높을수록 추리에 도움이 되는 힌트다.

눈금:
- 100: 히든 워드와 같은 단어
- 90~99: 거의 같은 뜻이라 사실상 답을 알려 주는 힌트
- 70~89: 듣자마자 히든 워드가 떠오르는 강한 연상
- 40~69: 관련은 있지만 히든 워드가 바로 떠오르지는 않음
- 10~39: 약한 관련
- 0~9: 무관

히든 워드에 뜻이 여럿이면 그 힌트와 가장 잘 이어지는 뜻을 기준으로 한다.
'임베딩'은 한국어 단어 벡터(fastText)에서 히든 워드와 가까운 순위로 낸 참고 점수다. 글에서 함께 쓰이는 정도를 반영하지만 이야기, 인물, 브랜드 같은 상식적 연상은 낮게 나오므로 참고만 하고, 최종 판단은 사람들이 실제로 떠올리는 정도로 한다.`;

const SCHEMA = {
  name: 'scores',
  strict: true,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['scores'],
    properties: {
      scores: {
        type: 'array',
        items: {
          type: 'object',
          additionalProperties: false,
          required: ['word', 'score'],
          properties: { word: { type: 'string' }, score: { type: 'integer' } },
        },
      },
    },
  },
};

async function llmScores(target, items) {
  const lines = items.map(({ word, embed }) => `- ${word} (임베딩 ${embed ?? '사전에 없음'})`).join('\n');
  const r = await fetch('https://api.openai.com/v1/chat/completions', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${process.env.OPENAI_API_KEY}` },
    body: JSON.stringify({
      model: CHAT_MODEL,
      reasoning_effort: REASONING,
      response_format: { type: 'json_schema', json_schema: SCHEMA },
      messages: [
        { role: 'system', content: SYSTEM },
        { role: 'user', content: `히든 워드: ${target}\n힌트:\n${lines}` },
      ],
    }),
  });
  if (!r.ok) throw new Error(`OpenAI ${r.status}: ${(await r.text()).slice(0, 300)}`);
  const { scores } = JSON.parse((await r.json()).choices[0].message.content);
  return new Map(scores.map((s) => [s.word.trim(), Math.max(0, Math.min(99, s.score))]));
}

/* ---------------- 점수 캐시 (재시작해도 같은 쌍은 같은 점수) ---------------- */

const CACHE_FILE = join(DATA, 'score-cache.json');
const cache = new Map(existsSync(CACHE_FILE) ? Object.entries(JSON.parse(readFileSync(CACHE_FILE, 'utf8'))) : []);
const inflight = new Map();
const key = (t, w) => `${t}\t${w}`;
let saveTimer;
function persist() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => writeFileSync(CACHE_FILE, JSON.stringify(Object.fromEntries(cache))), 500);
}

const clean = (w) => String(w ?? '').trim().replace(/\s+/g, '');

async function score({ target, words }) {
  target = clean(target);
  words = [...new Set((words || []).map(clean).filter(Boolean))];
  if (!target || !words.length) throw Object.assign(new Error('target 과 words 가 필요합니다'), { status: 400 });
  if (SCORER === 'rank') {
    return {
      results: words.map((word) => {
        if (word === target) return { word, score: 100, rank: 0, source: 'exact' };
        const r = hintScore(target, word);
        return r ? { word, ...r, source: 'rank' } : { word, score: null, source: 'unknown' };
      }),
    };
  }

  // 같은 쌍을 동시에 두 번 요청해도 GPT 는 한 번만 부른다
  const todo = words.filter((w) => w !== target && !cache.has(key(target, w)) && !inflight.has(key(target, w)));
  if (todo.length) {
    const job = (async () => {
      const items = todo.map((word) => ({ word, embed: rankScore(target, word)?.score ?? null }));
      try {
        const m = await llmScores(target, items);
        for (const it of items) {
          if (m.has(it.word)) cache.set(key(target, it.word), { score: m.get(it.word), embed: it.embed, source: 'llm' });
        }
        persist();
      } catch (e) {
        console.error('GPT 채점 실패, 임베딩 점수로 대신함:', e.message);
      }
      // GPT 가 빠뜨렸거나 실패한 단어는 임베딩 점수로 (캐시하지 않아 다음에 다시 GPT 에 묻는다)
      return Object.fromEntries(items.filter((it) => !cache.has(key(target, it.word))).map((it) => [it.word, it]));
    })();
    todo.forEach((w) => inflight.set(key(target, w), job));
    job.finally(() => todo.forEach((w) => inflight.delete(key(target, w))));
  }

  const jobs = new Map(words.map((w) => [w, inflight.get(key(target, w))])); // 기다리는 동안 inflight 에서 빠지므로 먼저 잡아 둔다
  const results = [];
  for (const word of words) {
    if (word === target) { results.push({ word, score: 100, embed: 100, source: 'exact' }); continue; }
    const k = key(target, word);
    const fallback = jobs.get(word) ? (await jobs.get(word))[word] : null;
    if (cache.has(k)) results.push({ word, ...cache.get(k) });
    else if (fallback?.embed != null) results.push({ word, score: fallback.embed, embed: fallback.embed, source: 'embed' });
    else results.push({ word, score: null, embed: null, source: 'none' });
  }
  return { results };
}

/* ---------------- HTTP ---------------- */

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
      if (req.url === '/api/info') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        return res.end(JSON.stringify({ scorer: SCORER, model: SCORER === 'gpt' ? CHAT_MODEL : null, embed: 'fastText cc.ko.300' }));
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
  .listen(PORT, () => console.log(`히든워드: http://localhost:${PORT}  (채점 ${SCORER === 'gpt' ? CHAT_MODEL + ' + fastText 참고' : 'fastText 순위'})`));
