'use strict';

// 実行: node --test tests/ingest_resume_ui.test.cjs
// 画面のスクリプトは本物を読み込み、DOM・HTTP・確認ダイアログと、読み込まない画面部品の入口だけを模擬する。
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const WEB = path.join(__dirname, '..', 'web');
const read = (name) => fs.readFileSync(path.join(WEB, name), 'utf8');
const SCRIPTS = ['ingest-ocr.js', 'ingest.js', 'ingest-summary.js', 'ingest-actions.js', 'ingest-resume.js'];
const GIB = 1024 ** 3;
const PLAN_URL = '/worlds/w1/resume-plan';
const STOPPED = { ingest_active: false, last_run_status: 'failed', last_completed_at: null };

class FakeElement {
  constructor() {
    Object.assign(this, { value: '', innerHTML: '', textContent: '', className: '', title: '',
      hidden: false, disabled: false, checked: false, inert: false, dataset: {}, handlers: {} });
  }
  addEventListener(type, fn) { (this.handlers[type] ||= []).push(fn); }
  fire(type, target = this) { (this.handlers[type] || []).forEach((fn) => fn({ target })); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  closest() { return null; }
  append() {}
  focus() {}
}

const settle = async () => { for (let i = 0; i < 5; i += 1) await new Promise((r) => setImmediate(r)); };
const httpError = (status, message) => Object.assign(new Error(message), status ? { status } : {});

function deferred() {
  const d = {};
  d.promise = new Promise((resolve, reject) => { d.resolve = resolve; d.reject = reject; });
  return d;
}

function option(rows, dim, extra = {}) {
  return { rows, dim, inputs: 100, reused: 40, recompute: 60, peak_bytes: 3 * GIB, final_bytes: 2 * GIB,
    free_bytes: 20 * GIB, margin_bytes: 5 * GIB, allowed: true, warnings: [], ...extra };
}

function makePlan(extra = {}) {
  return { eligible: true, reason: '空き容量が足りません', stage: 'es_index', processed: 40, remaining: 60,
    rows: 20, dim: 256, token: 't1',
    options: [option(20, 256, { margin_bytes: -2 * GIB, allowed: false }), option(50, 256), option(20, 128), option(50, 128)],
    ...extra };
}

function setup({ status = () => STOPPED, plan = () => makePlan(), post = () => ({ note: '受け付けました' }), ok = true } = {}) {
  const elements = new Map(), calls = [], confirms = [], documentHandlers = {}, reloads = [];
  const $ = (id) => {
    if (!elements.has(id)) elements.set(id, new FakeElement());
    return elements.get(id);
  };
  const stat = new FakeElement();
  const env = { status, plan, post, ok, accessLost: 0, now: 1_000_000 };
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const api = async (method, url, body, opts) => {
    calls.push({ method, url, body: body && JSON.parse(JSON.stringify(body)), timeoutMs: opts?.timeoutMs });
    if (url.endsWith('/status')) return env.status();
    if (method === 'GET' && url.includes('/resume-plan')) return env.plan(url);
    if (method === 'POST' && url === PLAN_URL) return env.post();
    return { note: '通常の受付', state: 'ready', status: 'ok', lines: [], files: 1 };
  };
  const context = vm.createContext({
    console, clearTimeout() {}, setTimeout() { return 0; }, embeddedFolders: false,
    Sherpa: { $, esc, api, getJSON: (url) => api('GET', url), analyzerLabel: String,
      progressHTML: ({ label }) => esc(label), fmtDateTime: String },
    document: {
      addEventListener: (type, fn) => { documentHandlers[type] = fn; },
      createElement: () => new FakeElement(),
      querySelector: (selector) => (selector === '[data-stat="w1"]' ? stat : null),
    },
    CSS: { escape: String },
    confirm: (text) => { confirms.push(text); return env.ok; },
    isAccessError: (e) => e.status === 401 || e.status === 403,
    loseAccess: () => { env.accessLost += 1; documentHandlers['publication-folder']({ detail: undefined }); },
    loadWorkerBanner() {}, load: async () => {},
  });
  context.reloadAll = (wid) => { reloads.push(wid); context.loadStat(wid); };
  $('resume-plan').hidden = true;
  $('resume-error').hidden = true;
  for (const name of SCRIPTS) vm.runInContext(read(name), context, { filename: name });
  vm.runInContext('Date', context).now = () => env.now;

  const r = (id) => $('resume-' + id);
  return {
    env, $, r, calls, confirms, reloads, context,
    posts: () => calls.filter((c) => c.method === 'POST' && c.url === PLAN_URL),
    plans: () => calls.filter((c) => c.method === 'GET' && c.url.startsWith(PLAN_URL)),
    folder: (detail) => documentHandlers['publication-folder']({ detail }),
    async open() { context.loadStat('w1'); await settle(); },
    async click(id) { if (!r(id).disabled) r(id).fire('click'); await settle(); },
    async pick(index) {
      r('options').fire('click', { closest: () => ({ dataset: { resumePick: String(index) } }) });
      await settle();
    },
    mode(value) { r('modes').fire('input', { name: 'resume-mode', value }); },
    type(id, value) { r(id).value = value; r('modes').fire('input', r(id)); },
  };
}

test('画面の HTML に必要な要素があり、初期化より先に読み込む', () => {
  const html = read('ingest.html'), js = read('ingest-resume.js');
  const ids = [...js.matchAll(/el\('([a-z]+)'\)/g)].map((m) => m[1]);
  for (const id of [...ids, 'mode-current', 'mode-rows', 'mode-dim', 'mode-both']) {
    assert.equal(html.split(`id="resume-${id}"`).length, 2, id);
  }
  const at = (name) => html.indexOf(`<script src="${name}"></script>`);
  assert.ok(at('ingest-actions.js') > 0 && at('ingest-actions.js') < at('ingest-resume.js'));
  assert.ok(at('ingest-resume.js') < at('ingest-init.js'));
});

const factValues = (ui) => [...ui.r('facts').innerHTML.matchAll(/<dd>(.*?)<\/dd>/g)].map((m) => m[1]);

test('停止工程・残件・再利用・不足と次の操作を出す', async () => {
  const ui = setup();
  await ui.open();
  assert.equal(ui.r('plan').hidden, false);
  assert.equal(ui.r('body').hidden, false);
  assert.match(ui.r('message').textContent, /空き容量が足りません/);
  assert.match(ui.r('facts').innerHTML, /検索できるように登録/);
  assert.deepEqual(factValues(ui).slice(1, 3), ['40 件', '60 件']);
  assert.match(ui.r('options').innerHTML, /不足 2 GiB/);
  assert.match(ui.r('next').textContent, /再利用 40 件・再計算 60 件・不足 2 GiB/);
  assert.equal(ui.r('start').disabled, true);
});

test('取れない数値は 0 ではなく未確認と出し、本当の 0 と区別する', async () => {
  const unknown = option(20, 256, { inputs: null, reused: 0, recompute: null, peak_bytes: null, final_bytes: null,
    free_bytes: null, margin_bytes: null, allowed: false, warnings: ['<b>空き不明</b>'] });
  const ui = setup({ plan: () => makePlan({ stage: '', processed: null, remaining: null, options: [unknown] }) });
  await ui.open();
  assert.equal(ui.r('facts').innerHTML.match(/未確認/g).length, 3);
  assert.equal(ui.r('options').innerHTML.match(/<td[^>]*>未確認<\/td>/g).length, 6);
  assert.match(ui.r('options').innerHTML, /<td>0 件<\/td>/);
  assert.match(ui.r('options').innerHTML, /未確認のため再開できません/);
  assert.ok(!ui.r('options').innerHTML.includes('<b>空き不明'));
  assert.equal(ui.r('start').disabled, true);
});

test('ES 段は停止記録の件数を使わず、現在の設定の照合結果を出し、条件を選んでも変えない', async () => {
  const options = [option(20, 256, { reused: 7, recompute: 93 }), option(50, 256)];
  const ui = setup({ plan: () => makePlan({ processed: 100, remaining: 0, options }) });
  await ui.open();
  const expected = ['検索できるように登録', '7 件', '93 件', '行数 20・次元 256'];
  assert.deepEqual(factValues(ui), expected);
  assert.match(ui.r('facts').innerHTML, /現在の設定で再利用できる入力/);
  assert.match(ui.r('facts').innerHTML, /再計算が必要な入力/);
  assert.equal(ui.r('factnote').hidden, false);
  assert.equal((read('ingest.html') + ui.r('facts').innerHTML).split('停止時の確定数ではありません').length, 2);
  assert.doesNotMatch(ui.r('facts').innerHTML, /処理済み|残り/);
  await ui.pick(1);
  assert.deepEqual(factValues(ui), expected);
});

test('ES 段の照合結果は 0 と未確認を区別し、完全一致しない条件の値を使わない', async () => {
  const zero = setup({ plan: () => makePlan({ options: [option(20, 256, { reused: 0, recompute: null })] }) });
  await zero.open();
  assert.deepEqual(factValues(zero).slice(1, 3), ['0 件', '未確認']);
  const missing = setup({ plan: () => makePlan({ options: [option(20, 128), option(50, 256)] }) });
  await missing.open();
  assert.deepEqual(factValues(missing).slice(1, 3), ['未確認', '未確認']);
});

test('ES 段以外は停止記録の処理済みと残りを出す', async () => {
  const ui = setup({ plan: () => makePlan({ stage: 'other_stage', processed: 11, remaining: 0 }) });
  await ui.open();
  assert.deepEqual(factValues(ui).slice(1, 3), ['11 件', '0 件']);
  assert.match(ui.r('facts').innerHTML, /処理済み<\/dt>.*残り<\/dt>/);
  assert.equal(ui.r('factnote').hidden, true);
});

const times = (html, text) => html.split(text).length - 1;

test('全条件で完全に一致する注意は表の外に 1 回だけ出し、条件ごとの注意は表に残す', async () => {
  const shared = '共通の注意 <b>推定</b>', escaped = '共通の注意 &#60;b&#62;推定&#60;/b&#62;';
  const warnings = [[shared, '固有の注意 <i>甲</i>'], [shared], ['一部だけの注意', shared], [shared + '。', shared, '一部だけの注意']];
  const base = makePlan().options;
  const ui = setup({ plan: () => makePlan({ options: base.map((o, i) => ({ ...o, warnings: warnings[i] })) }) });
  await ui.open();
  const outside = ui.r('cautions').innerHTML, rows = ui.r('options').innerHTML.split('</tr>');
  assert.equal(ui.r('cautions').hidden, false);
  assert.equal(times(outside, escaped), 1);
  assert.match(outside, /すべての条件に共通の注意/);
  assert.match(outside, /条件ごとの注意があります/);
  assert.doesNotMatch(outside, /固有の注意|一部だけの注意/);
  assert.deepEqual(rows.slice(0, 4).map((row) => times(row, 'class="resume-warning"')), [1, 0, 1, 2]);
  assert.match(rows[0], /固有の注意 &#60;i&#62;甲/);
  assert.match(rows[2], /一部だけの注意/);
  assert.ok(rows[3].includes(escaped + '。'));   // 1 文字でも違えば、共通の注意にまとめない
  assert.ok(!(outside + rows.join('')).includes('<b>推定'));
  assert.equal(ui.r('start').disabled, true);
  await ui.pick(1);
  assert.equal(ui.r('start').disabled, false);
  assert.equal(times(ui.r('cautions').innerHTML, escaped), 1);
});

test('注意の無い条件が 1 つでもあれば共通にせず、条件が 1 件だけの注意も表に残す', async () => {
  const base = makePlan().options;
  for (const options of [
    [...base.slice(0, 3).map((o) => ({ ...o, warnings: ['注意甲'] })), { ...base[3], warnings: null }],
    [{ ...base[0], warnings: ['注意甲'] }],
  ]) {
    const ui = setup({ plan: () => makePlan({ options }) });
    await ui.open();
    assert.equal(times(ui.r('options').innerHTML, '注意甲'), Math.min(options.length, 3));
    assert.equal(times(ui.r('cautions').innerHTML, '注意甲'), 0);
    assert.match(ui.r('cautions').innerHTML, /条件ごとの注意があります/);
  }
  const none = setup();
  await none.open();
  assert.equal(none.r('cautions').hidden, true);
});

test('現在のまま・行数だけ・次元だけ・両方を切り替えられる', async () => {
  const ui = setup();
  await ui.open();
  ui.mode('rows');
  assert.deepEqual([ui.r('rows').disabled, ui.r('dim').disabled], [false, true]);
  ui.type('rows', '50');
  assert.match(ui.r('next').textContent, /行数 50・次元 256/);
  ui.mode('dim');
  assert.equal(ui.r('rows').value, '20');
  ui.type('dim', '128');
  assert.match(ui.r('next').textContent, /行数 20・次元 128/);
  ui.mode('both');
  ui.type('rows', '50');
  assert.match(ui.r('next').textContent, /行数 50・次元 128/);
  assert.equal(ui.r('start').disabled, false);
  ui.mode('current');
  assert.deepEqual([ui.r('rows').value, ui.r('dim').value], ['20', '256']);
  assert.equal(ui.r('start').disabled, true);
  await ui.pick(2);
  assert.equal(ui.r('mode-dim').checked, true);
});

test('手入力の条件は見積もるまで再開できず、不正な値は送らない', async () => {
  const ui = setup();
  await ui.open();
  ui.mode('both');
  for (const bad of ['', '0', '-1', '1.5']) {
    ui.type('rows', bad);
    assert.equal(ui.r('estimate').disabled, true, bad);
    assert.equal(ui.r('start').disabled, true, bad);
  }
  ui.type('rows', '80');
  ui.type('dim', '64');
  assert.equal(ui.r('start').disabled, true);
  ui.env.plan = () => makePlan({ rows: 80, dim: 64, token: 't2', options: [option(20, 256), option(80, 64)] });
  await ui.click('estimate');
  assert.equal(ui.plans().at(-1).url, PLAN_URL + '?rows=80&dim=64');
  assert.match(ui.r('facts').innerHTML, /行数 20・次元 256/);
  await ui.click('start');
  assert.deepEqual(ui.posts()[0].body, { rows: 80, dim: 64, token: 't2', confirm_cost: true });
});

test('見積もれない条件は理由を出し、元の比較表を残す', async () => {
  const ui = setup();
  await ui.open();
  ui.mode('dim');
  ui.type('dim', '9999');
  ui.env.plan = () => { throw httpError(422, '次元が範囲外です'); };
  await ui.click('estimate');
  assert.match(ui.r('error').textContent, /次元が範囲外です/);
  assert.equal(ui.r('error').hidden, false);
  assert.equal(ui.r('body').hidden, false);
  assert.equal(ui.r('start').disabled, true);
});

test('確認で取り消したら送らず、確認文に条件と費用を書く', async () => {
  const ui = setup({ ok: false });
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  assert.equal(ui.posts().length, 0);
  assert.match(ui.confirms[0], /行数 50・次元 256/);
  assert.match(ui.confirms[0], /料金/);
  assert.match(ui.confirms[0], /品質/);
});

test('連打しても送信は 1 回で、受付後の古い計画でも再送できない', async () => {
  const reply = deferred();
  const ui = setup({ post: () => reply.promise });
  await ui.open();
  await ui.pick(1);
  ui.r('start').fire('click');
  ui.r('start').fire('click');
  await settle();
  assert.equal(ui.posts().length, 1);
  assert.equal(ui.confirms.length, 1);
  assert.equal(ui.$('list').inert, true);
  reply.resolve({ note: '受け付けました' });
  await settle();
  assert.deepEqual(ui.reloads, ['w1']);
  assert.equal(ui.$('list').inert, false);
  assert.match(ui.$('listmsg').textContent, /受け付けました/);
  ui.r('start').fire('click');
  await settle();
  assert.equal(ui.posts().length, 1);
  assert.match(ui.r('next').textContent, /受け付けました/);
});

test('実行中は案内を隠し、再び容量不足で止まれば出し直す', async () => {
  const ui = setup();
  await ui.open();
  await ui.pick(1);
  ui.env.status = () => ({ ingest_active: true });
  await ui.click('start');
  assert.equal(ui.r('plan').hidden, true);
  ui.env.status = () => STOPPED;
  await ui.open();
  assert.equal(ui.r('plan').hidden, false);
  assert.equal(ui.r('start').disabled, false);
});

test('受付結果が不明なら成功と扱わず、しばらく再送を止める', async () => {
  const ui = setup({ post: () => { throw httpError(0, '時間切れ'); } });
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  assert.match(ui.r('error').textContent, /受付結果を確認できません: 時間切れ/);
  assert.equal(ui.r('start').disabled, true);
  assert.deepEqual(ui.reloads, []);
  ui.env.now += 31_000;
  await ui.click('reload');
  assert.equal(ui.r('start').disabled, false);
});

test('拒否されたら理由を残し、新しい計画を取り直す', async () => {
  const ui = setup({ post: () => { throw httpError(409, '状態が変わりました'); } });
  await ui.open();
  await ui.pick(1);
  ui.env.plan = () => makePlan({ token: 't9' });
  await ui.click('start');
  assert.match(ui.r('error').textContent, /状態が変わりました/);
  assert.equal(ui.plans().length, 2);
  ui.env.post = () => ({ note: '受け付けました' });
  await ui.click('start');
  assert.equal(ui.posts().at(-1).body.token, 't9');
});

test('追い越された古い応答と、フォルダが変わった後の応答を捨てる', async () => {
  const slow = deferred(), left = deferred();
  const ui = setup({ plan: () => slow.promise });
  await ui.open();
  ui.env.plan = () => makePlan({ token: 'new' });
  await ui.click('reload');
  assert.equal(ui.plans().length, 2);
  slow.resolve(makePlan({ token: 'old', reason: '古い応答' }));
  await settle();
  assert.ok(!ui.r('message').textContent.includes('古い応答'));
  await ui.pick(1);
  await ui.click('start');
  assert.equal(ui.posts()[0].body.token, 'new');

  const before = ui.plans().length;
  ui.env.plan = () => left.promise;
  await ui.click('reload');
  assert.equal(ui.plans().length, before + 1);
  ui.folder(undefined);
  left.resolve(makePlan());
  await settle();
  assert.equal(ui.r('plan').hidden, true);
  assert.equal(ui.r('body').hidden, true);
});

test('取得の失敗と壊れた応答を隠さず、古い計画では再開させない', async () => {
  const ui = setup();
  await ui.open();
  ui.env.plan = () => { throw httpError(503, 'DB に接続できません'); };
  await ui.click('reload');
  assert.equal(ui.r('plan').hidden, false);
  assert.equal(ui.r('body').hidden, true);
  assert.match(ui.r('message').textContent, /DB に接続できません/);
  ui.env.plan = () => makePlan({ token: '' });
  await ui.click('reload');
  assert.match(ui.r('message').textContent, /応答の内容を確認できません/);
  assert.equal(ui.r('body').hidden, true);
});

test('対象外は理由だけを出し、取り込み済みのフォルダでは問い合わせない', async () => {
  const ui = setup({ plan: () => ({ eligible: false, reason: '公開済みです', options: [] }) });
  await ui.open();
  assert.match(ui.r('message').textContent, /行えません。理由: 公開済みです/);
  assert.equal(ui.r('body').hidden, true);
  const done = setup({ status: () => ({ ingest_active: false, last_run_status: 'done', last_completed_at: '2026-12-01' }) });
  await done.open();
  assert.equal(done.plans().length, 0);
  assert.equal(done.r('plan').hidden, true);
});

test('権限を失ったら計画を消す', async () => {
  const ui = setup({ post: () => { throw httpError(403, '権限がありません'); } });
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  assert.equal(ui.env.accessLost, 1);
  assert.equal(ui.r('plan').hidden, true);
  assert.equal(ui.$('list').inert, false);
});

test('計画の取得と再開の依頼は、30 分まで応答を待つ', async () => {
  const ui = setup();
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  assert.equal(ui.plans()[0].timeoutMs, 30 * 60 * 1000);
  assert.equal(ui.posts()[0].timeoutMs, 30 * 60 * 1000);
});

test('同じ状態の通知が続いても、問い合わせを重ねず、応答と入力を残す', async () => {
  const slow = deferred();
  const ui = setup({ plan: () => slow.promise });
  await ui.open();
  await ui.open();
  await ui.open();
  assert.equal(ui.plans().length, 1);
  assert.match(ui.r('message').textContent, /確認しています.*数分以上/);
  slow.resolve(makePlan());
  await settle();
  assert.equal(ui.r('body').hidden, false);

  ui.mode('both');
  ui.type('rows', '80');
  ui.type('dim', '64');
  await ui.open();
  assert.deepEqual([ui.r('rows').value, ui.r('dim').value, ui.r('mode-both').checked], ['80', '64', true]);
  await ui.pick(1);
  await ui.open();
  assert.equal(ui.r('start').disabled, false);
  assert.equal(ui.plans().length, 1);
});

test('取得に失敗しても、同じ状態の通知では自動で問い合わせ直さない', async () => {
  const ui = setup({ plan: () => { throw httpError(503, 'DB に接続できません'); } });
  await ui.open();
  await ui.open();
  assert.equal(ui.plans().length, 1);
  assert.match(ui.r('message').textContent, /DB に接続できません/);
  ui.env.plan = () => makePlan();
  await ui.click('reload');
  assert.equal(ui.plans().length, 2);
  assert.equal(ui.r('body').hidden, false);
});

test('状態が変わったら応答待ちの計画を捨てて取り直し、選んだ条件は残す', async () => {
  const slow = deferred();
  const ui = setup();
  await ui.open();
  await ui.pick(1);
  ui.env.plan = () => slow.promise;
  await ui.click('reload');
  ui.env.status = () => ({ ...STOPPED, last_failure_message: '別の理由' });
  const reusing = (token, reused) => makePlan({ token, options: [option(20, 256, { reused }), option(50, 256)] });
  ui.env.plan = () => reusing('new', 70);
  await ui.open();
  assert.equal(ui.plans().length, 3);
  slow.resolve(reusing('old', 11));
  await settle();
  assert.equal(factValues(ui)[1], '70 件');
  assert.equal(ui.r('rows').value, '50');
  await ui.click('start');
  assert.equal(ui.posts()[0].body.token, 'new');
});

test('実行中に変わった後や、フォルダが変わった後に届いた応答では案内を出さない', async () => {
  const slow = deferred();
  const ui = setup({ plan: () => slow.promise });
  await ui.open();
  ui.env.status = () => ({ ingest_active: true });
  await ui.open();
  slow.resolve(makePlan());
  await settle();
  assert.equal(ui.r('plan').hidden, true);
  assert.equal(ui.r('body').hidden, true);

  const moved = setup();
  await moved.open();
  moved.folder('w2');
  await moved.open();   // 前のフォルダの状態が遅れて届く
  assert.equal(moved.plans().length, 1);
  assert.equal(moved.r('plan').hidden, true);
  moved.context.IngestResume.status('w2', STOPPED);
  await settle();
  assert.equal(moved.calls.at(-1).url, '/worlds/w2/resume-plan');
  assert.equal(moved.r('plan').hidden, false);

  moved.folder(undefined);   // 権限を失ったときも同じ通知が届く
  const count = moved.calls.length;
  moved.context.IngestResume.status('w2', STOPPED);
  await settle();
  assert.equal(moved.calls.length, count);
  assert.equal(moved.r('plan').hidden, true);
});

test('見積もり中と送信中を示し、見積もり中も条件を変えられる', async () => {
  const slow = deferred(), reply = deferred();
  const ui = setup({ post: () => reply.promise });
  await ui.open();
  ui.mode('both');
  ui.type('rows', '80');
  ui.type('dim', '64');
  ui.env.plan = () => slow.promise;
  await ui.click('estimate');
  assert.match(ui.r('next').textContent, /行数 80・次元 64 を見積もっています.*数分以上/);
  assert.deepEqual([ui.r('rows').disabled, ui.r('reload').disabled], [false, false]);
  assert.deepEqual([ui.r('estimate').disabled, ui.r('start').disabled], [true, true]);
  ui.type('rows', '90');
  slow.resolve(makePlan({ token: 't2', options: [option(20, 256), option(80, 64)] }));
  await settle();
  assert.equal(ui.r('rows').value, '90');
  assert.match(ui.r('next').textContent, /まだ見積もっていません/);
  assert.equal(ui.r('start').disabled, true);

  ui.type('rows', '80');
  await ui.click('start');
  assert.match(ui.r('next').textContent, /再開を依頼しています.*数分以上/);
  assert.deepEqual([ui.r('rows').disabled, ui.r('reload').disabled], [true, true]);
  reply.resolve({});
  await settle();
  assert.equal(ui.r('reload').disabled, false);
});

for (const [name, post, doubted] of [
  ['受付済み', () => ({ note: '受け付けました' }), false],
  ['受付結果が不明', () => { throw httpError(0, '時間切れ'); }, true],
]) {
  test(`${name}なら token が変わっても、時間が過ぎて利用者が更新するまで再送できない`, async () => {
    let n = 0;
    const ui = setup({ post, plan: () => makePlan({ token: `t${(n += 1)}` }) });
    await ui.open();
    await ui.pick(1);
    await ui.click('start');
    assert.equal(ui.plans().length, 2);
    await ui.click('reload');
    assert.equal(ui.plans().length, 3);
    assert.equal(ui.r('start').disabled, true);
    ui.r('start').fire('click');
    ui.env.now += 31_000;
    await ui.open();
    await ui.pick(3);
    assert.equal(ui.r('start').disabled, true);
    assert.equal(ui.posts().length, 1);
    await ui.click('reload');
    assert.equal(ui.r('start').disabled, false);
    await ui.click('start');
    assert.equal(ui.posts().length, 2);
    assert.equal(ui.confirms[1].includes('前回の依頼の結果を確認できていません'), doubted);
  });
}

test('送信中にフォルダを切り替えて戻っても、受付直後の再送を止める', async () => {
  const reply = deferred();
  const ui = setup({ post: () => reply.promise });
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  ui.folder('w2');
  reply.resolve({ note: '受け付けました' });
  await settle();
  assert.equal(ui.$('listmsg').textContent, '');
  assert.equal(ui.$('list').inert, false);
  ui.folder('w1');
  await ui.open();
  await ui.pick(1);
  assert.match(ui.r('next').textContent, /受け付けました/);
  assert.equal(ui.r('start').disabled, true);
});

test('受付を断られた理由は、通知・条件の変更・実行中への移行でも消えない', async () => {
  const post = () => { throw httpError(409, '状態が変わりました'); };
  const ui = setup({ post });
  await ui.open();
  await ui.pick(1);
  await ui.click('start');
  await ui.open();
  await ui.pick(3);
  ui.mode('rows');
  assert.equal(ui.r('error').hidden, false);
  assert.match(ui.r('error').textContent, /状態が変わりました/);

  const running = setup({ post });
  await running.open();
  await running.pick(1);
  running.env.status = () => ({ ingest_active: true });
  await running.click('start');
  assert.equal(running.r('plan').hidden, true);
  assert.match(running.$('listmsg').textContent, /再開できません: 状態が変わりました/);
});

test('状態を確認できないときは古い計画で再開させず、もう一度更新できる', async () => {
  const ui = setup();
  await ui.open();
  await ui.pick(1);
  ui.env.status = () => { throw httpError(503, '状態なし'); };
  await ui.click('reload');
  assert.equal(ui.plans().length, 1);
  assert.equal(ui.r('plan').hidden, false);
  assert.equal(ui.r('body').hidden, true);
  assert.match(ui.r('message').textContent, /現在の状況を確認できない/);
  ui.env.status = () => STOPPED;
  await ui.click('reload');
  assert.equal(ui.r('rows').value, '50');
  assert.equal(ui.r('start').disabled, false);
});

test('通常の取り込みは従来の入口へ送り、再開の入口を使わない', async () => {
  const ui = setup();
  await ui.context.refresh('w1');
  await settle();
  assert.deepEqual(ui.calls.filter((c) => c.method === 'POST').map((c) => c.url),
    ['/worlds/disk-estimate', '/worlds/w1/refresh?confirm_cost=true']);
  assert.equal(ui.posts().length, 0);
});
