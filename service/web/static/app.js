// Shared by every page: API calls (team-password cookie, the author's name), the header, small formatters.
'use strict';

const AUTHOR_KEY = 'futsal_author';

async function api(method, url, body) {
  const headers = {};
  const author = localStorage.getItem(AUTHOR_KEY);
  if (author) headers['X-Author'] = encodeURIComponent(author);
  const opt = { method, headers };
  if (body !== undefined) { headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  if (r.status === 401) { toLogin(); throw new Error('팀 암호로 들어오십시오'); }
  const text = await r.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (e) { data = text; }
  if (!r.ok) {
    let msg = data && data.detail !== undefined ? data.detail : text;
    if (Array.isArray(msg)) msg = msg.map(d => `${(d.loc || []).slice(1).join('.')}: ${d.msg}`).join(', ');
    throw new Error(msg || `${r.status}`);
  }
  return data;
}
const GET = url => api('GET', url);
const POST = (url, body) => api('POST', url, body === undefined ? {} : body);
const PATCH = (url, body) => api('PATCH', url, body);
const PUT = (url, body) => api('PUT', url, body);
const DEL = url => api('DELETE', url);

function toLogin() {
  if (location.pathname.endsWith('/login.html')) return;
  location.href = '/login.html?next=' + encodeURIComponent(location.pathname + location.search);
}

function esc(s) {
  return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function $(sel, root) { return (root || document).querySelector(sel); }
function qs(name) { return new URLSearchParams(location.search).get(name); }

function toast(msg, bad) {
  let box = $('#toast');
  if (!box) { box = document.createElement('div'); box.id = 'toast'; document.body.appendChild(box); }
  const d = document.createElement('div');
  if (bad) d.className = 'bad';
  d.textContent = msg;
  box.appendChild(d);
  setTimeout(() => d.remove(), bad ? 8000 : 3500);
}
async function attempt(fn, okMsg) {
  try { const r = await fn(); if (okMsg) toast(okMsg); return r; } catch (e) { toast(e.message, true); return undefined; }
}

// ---- formatting ----
function fmtDate(d) {
  if (!d) return '날짜 없음';
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(d);
  return m ? `${+m[1]}년 ${+m[2]}월 ${+m[3]}일` : d;
}
function fmtDur(s) {
  if (s === null || s === undefined || isNaN(s)) return '–';
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  if (h) return `${h}시간 ${m}분`;
  if (m) return x && m < 10 ? `${m}분 ${x}초` : `${m}분`;
  return `${x}초`;
}
function fmtClock(s) {
  if (s === null || s === undefined || isNaN(s)) return '';
  s = Math.round(s);
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return `${h}:${String(m).padStart(2, '0')}:${String(x).padStart(2, '0')}`;
}
function parseClock(t) {
  t = String(t).trim();
  if (/^\d+(\.\d+)?$/.test(t)) return parseFloat(t);
  const p = t.split(':').map(Number);
  if (p.some(isNaN)) return NaN;
  return p.reduce((a, b) => a * 60 + b, 0);
}
function fmtBytes(b) {
  if (!b) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(Math.floor(Math.log(b) / Math.log(1024)), 4);
  return `${(b / Math.pow(1024, i)).toFixed(i >= 3 ? 1 : 0)} ${u[i]}`;
}
function ago(t) {
  if (!t) return '';
  const s = Date.now() / 1000 - t;
  if (s < 90) return '방금';
  if (s < 3600) return `${Math.round(s / 60)}분 전`;
  if (s < 86400) return `${Math.round(s / 3600)}시간 전`;
  return `${Math.round(s / 86400)}일 전`;
}

const STATUS = {
  done: ['끝', '#17603D'], running: ['도는 중', '#1E3F8F'], queued: ['차례 기다림', '#56605A'],
  waiting: ['확인 대기', '#9A3A0B'], failed: ['실패', '#B42318'], stale: ['다시 필요', '#9A3A0B'],
  todo: ['아직', '#56605A'], skipped: ['건너뜀', '#56605A'],
};
const BAR = { done: '#17603D', running: '#5B8DEF', waiting: '#E8833A', failed: '#D64545', stale: '#E8C33A', queued: '#A9C4F5', todo: '#D5DBD6', skipped: '#D5DBD6' };
const STATE_COLOR = { upload: '#56605A', new: '#56605A', failed: '#B42318', mapping_wait: '#9A3A0B', games_wait: '#9A3A0B',
  running: '#1E3F8F', results: '#17603D', reviewed: '#17603D', stopped: '#56605A' };
const USE = { normal: ['일반', ''], train: ['학습에 씀', 'train'], score: ['채점용', 'score'] };
const GROUP_SHORT = { '매핑': '매핑', '공': '공', '경기 구간': '구간', '사람': '사람', '지표': '지표' };

function usePill(u) { const x = USE[u] || [u, '']; return `<span class="pill ${x[1]}">${esc(x[0])}</span>`; }
function bars(groups) {
  return `<div class="bars">${groups.map(g => {
    const p = g.status === 'running' && g.progress !== null ? `<i style="width:${Math.round(g.progress * 100)}%"></i>` : '';
    const bg = g.status === 'running' ? '#C9D8FA' : BAR[g.status];
    return `<div class="b" style="background:${bg}" title="${esc(g.group)}: ${esc((STATUS[g.status] || [g.status])[0])} (${g.done}/${g.all})">${p}</div>`;
  }).join('')}</div><div class="bars labels">${groups.map(g => `<span>${esc(GROUP_SHORT[g.group] || g.group)}</span>`).join('')}</div>`;
}
function courtIcon() {
  return '<svg aria-hidden="true" width="84" height="48" viewBox="0 0 84 48" fill="none" stroke="#17603D" stroke-width="1.5"><rect x="1" y="1" width="82" height="46" rx="2"></rect><line x1="42" y1="1" x2="42" y2="47"></line><circle cx="42" cy="24" r="7"></circle><path d="M1 12 a12 12 0 0 1 0 24"></path><path d="M83 12 a12 12 0 0 0 0 24"></path></svg>';
}

// ---- the header ----
const NAV = [['recordings', '촬영', '/recordings.html'], ['players', '선수', null], ['stats', '분석', null],
  ['training', '학습', null], ['venues', '구장', '/venues.html'], ['system', '시스템', '/system.html']];

function header(active) {
  const h = document.createElement('header');
  h.className = 'top';
  h.innerHTML = `<a class="brand" href="/recordings.html">풋살 분석</a><nav>${NAV.map(([k, label, href]) => href
    ? `<a class="nav${k === active ? ' on' : ''}" href="${href}">${label}</a>`
    : `<span class="nav off" title="다음 단계에서 만듭니다">${label}</span>`).join('')}</nav>
    <div class="side"><span id="jobcount"></span><button type="button" id="who"></button></div>`;
  document.body.prepend(h);
  const who = $('#who');
  const show = () => { who.textContent = localStorage.getItem(AUTHOR_KEY) ? `이름: ${localStorage.getItem(AUTHOR_KEY)}` : '이름 정하기'; };
  show();
  who.onclick = () => {
    const v = prompt('고친 것과 승인에 붙일 이름 (이 브라우저에만 저장됩니다)', localStorage.getItem(AUTHOR_KEY) || '');
    if (v !== null) { v.trim() ? localStorage.setItem(AUTHOR_KEY, v.trim().slice(0, 40)) : localStorage.removeItem(AUTHOR_KEY); show(); }
  };
  const count = async () => {
    try {
      const jobs = await GET('/api/jobs');
      const n = s => jobs.filter(j => j.status === s).length;
      $('#jobcount').textContent = `도는 작업 ${n('running')} · 기다리는 작업 ${n('queued')}` + (n('waiting') ? ` · 확인 대기 ${n('waiting')}` : '');
    } catch (e) { /* the page shows its own error */ }
  };
  count();
  setInterval(count, 10000);
}

// ---- the log window ----
function showLog(job, title) {
  let d = $('#logdlg');
  if (!d) {
    d = document.createElement('dialog');
    d.id = 'logdlg';
    d.innerHTML = '<div class="dh"><b id="logtitle"></b><span class="muted small" id="logstate"></span><a class="btn mini push" id="logfull" target="_blank">전체 기록</a><button class="btn mini" id="logclose">닫기</button></div><pre id="logtext"></pre>';
    document.body.appendChild(d);
    $('#logclose').onclick = () => d.close();
    d.addEventListener('close', () => clearInterval(d._timer));
  }
  $('#logtitle').textContent = title || job;
  $('#logfull').href = `/api/jobs/${encodeURIComponent(job)}/log`;
  const load = async () => {
    try {
      const j = await GET(`/api/jobs/${encodeURIComponent(job)}?tail=300`);
      $('#logstate').textContent = `${(STATUS[j.status] || [j.status])[0]} · ${j.attempt}번째` + (j.error ? ` · ${j.error}` : '');
      const pre = $('#logtext');
      const atEnd = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 20;
      pre.textContent = j.log.join('\n') || '(기록 없음)';
      if (atEnd) pre.scrollTop = pre.scrollHeight;
      if (j.status !== 'running') clearInterval(d._timer);
    } catch (e) { $('#logtext').textContent = e.message; }
  };
  clearInterval(d._timer);
  load();
  d._timer = setInterval(load, 3000);
  d.showModal();
}
