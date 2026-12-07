// 히든워드 서버: 정적 화면 + 유사도 점수 API (외부 패키지 없음)
// 점수 = fastText 임베딩 점수를 참고값으로 넣어 GPT 가 매긴 0~100점. 같은 단어 쌍은 처음 매긴 점수를 계속 쓴다.
import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { readFileSync, existsSync, writeFileSync } from 'node:fs';
import { extname, join } from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const CHAT_MODEL = process.env.OPENAI_CHAT_MODEL || 'gpt-5-mini';
const REASONING = process.env.OPENAI_REASONING || 'minimal'; // 힌트당 약 1.1초. low 는 1.8초에 정확도 차이 없음 (README 참고)
const DATA = join(import.meta.dirname, 'data');

/* ---------------- 임베딩 참고 점수 (fastText) ---------------- */

// 환산: 히든 워드와 흔한 명사들의 유사도 하위 ZERO_PCT 지점을 0점, 코사인 FULL_AT 을 100점으로 둔다.
const FULL_AT = Number(process.env.FULL_AT || 0.6);
const ZERO_PCT = Number(process.env.ZERO_PCT || 0.25);
const ANCHORS = `책상 구름 연필 기차 우유 시계 가방 고양이 의자 우산 바람 신발 편지 거울 시장 병원 계단 모자 비누 지도
축구 냉장고 피아노 달력 창문 소금 공원 열쇠 버스 양말 학교 전화 숲 눈사람 커피 사진 침대 노래 도서관 거미`.split(/\s+/);

const FT = (() => {
  if (!existsSync(join(DATA, 'ko.i8.bin'))) {
    console.error('data/ko.i8.bin 이 없습니다. README 의 "단어 벡터 준비"를 먼저 하세요.');
    process.exit(1);
  }
  const vocab = readFileSync(join(DATA, 'ko.vocab.txt'), 'utf8').split('\n');
  const buf = readFileSync(join(DATA, 'ko.i8.bin'));
  const vecs = new Int8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  console.log(`fastText 단어 ${vocab.length}개 로드`);
  return { index: new Map(vocab.map((w, i) => [w, i])), vecs, dim: 300 };
})();

function vec(w) {
  const i = FT.index.get(w);
  if (i === undefined) return null;
  const v = FT.vecs.subarray(i * FT.dim, (i + 1) * FT.dim);
  const n = Math.hypot(...v);
  return Array.from(v, (x) => x / n);
}
const cos = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

const baseCache = new Map();
function baseline(target, t) {
  if (!baseCache.has(target)) {
    const sims = ANCHORS.filter((w) => w !== target).map(vec).filter(Boolean).map((v) => cos(t, v)).sort((a, b) => a - b);
    baseCache.set(target, sims[Math.floor((sims.length - 1) * ZERO_PCT)]);
  }
  return baseCache.get(target);
}

// 사전에 없는 단어면 null
function embedScore(target, word) {
  const t = vec(target), w = vec(word);
  if (!t || !w) return null;
  const base = baseline(target, t);
  const s = ((cos(t, w) - base) / (FULL_AT - base)) * 100;
  return Math.round(Math.max(0, Math.min(99.9, s)) * 10) / 10;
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
'임베딩'은 한국어 단어 벡터(fastText)로 잰 참고 점수다. 글에서 함께 쓰이는 정도를 반영하지만 이야기, 인물, 브랜드 같은 상식적 연상은 낮게 나오므로 참고만 하고, 최종 판단은 사람들이 실제로 떠올리는 정도로 한다.`;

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

  // 같은 쌍을 동시에 두 번 요청해도 GPT 는 한 번만 부른다
  const todo = words.filter((w) => w !== target && !cache.has(key(target, w)) && !inflight.has(key(target, w)));
  if (todo.length) {
    const job = (async () => {
      const items = todo.map((word) => ({ word, embed: embedScore(target, word) }));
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
        return res.end(JSON.stringify({ model: CHAT_MODEL, embed: 'fastText cc.ko.300' }));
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
  .listen(PORT, () => console.log(`히든워드: http://localhost:${PORT}  (채점 ${CHAT_MODEL}, 참고 fastText)`));
