'use strict';

// 容量不足で止まった初回取り込みの再開案内（`/worlds/{wid}/resume-plan`）。
// 再開できるか・どの条件なら足りるかはサーバーが決める。取れない数値は 0 で埋めず「未確認」と出す。
globalThis.IngestResume = (() => {
  // 受付の直後は、まだ実行中と見えない古い状態が届くことがある。token は見積もる条件でも変わるため、施錠の判定には使わない。
  // 実行中と分かるか、この時間が過ぎた後に利用者が情報を更新するまで、再開を押せなくする。
  const LOCK_MS = 30000;
  // サーバーは GET でも POST でも中間ファイルを全量集計するため、応答まで長くかかる。
  const REQUEST = { timeoutMs: 30 * 60 * 1000 };
  const SLOW_NOTE = '中間ファイルをすべて集計するため、数分以上かかることがあります。';
  const RETRY_NOTE = '30 秒ほど待ってから「再開の情報を更新」を押してください。';
  const MODES = ['current', 'rows', 'dim', 'both'];
  const el = (id) => $('resume-' + id);

  let world, plan = null, current = null, mode = 'current';   // world の undefined は、フォルダの通知がまだ無いことを表す
  let seq = 0, expected = false, lock = null;
  let loading = null;      // 応答待ちの計画（asked は見積もり中の条件）
  let checking = null;     // 計画を取り直す前の、状態の確認待ち
  let sending = null;      // 再開を依頼中の world
  let stateKey = '';       // 計画を問い合わせた時点の状態。同じ状態の通知では問い合わせ直さない
  let startError = '';     // 受付の失敗（refused・unknown）。条件の操作や自動の取り直しでは消さない
  let optionsHtml = '';

  const known = (v) => typeof v === 'number' && Number.isFinite(v);
  const positive = (v) => Number.isSafeInteger(v) && v > 0;
  const countText = (v) => (known(v) ? v.toLocaleString('ja-JP') + ' 件' : '未確認');

  function bytesText(v) {
    if (!known(v)) return '未確認';
    const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
    let n = Math.abs(v), i = 0;
    while (n >= 1024 && i < units.length - 1) { n /= 1024; i += 1; }
    return (v < 0 ? '−' : '') + n.toLocaleString('ja-JP', { maximumFractionDigits: i ? 1 : 0 }) + ' ' + units[i];
  }

  function marginText(v) {
    if (!known(v)) return '未確認';
    return v < 0 ? '不足 ' + bytesText(-v) : '余裕 ' + bytesText(v);
  }

  function stageText(stage) {
    if (!stage) return '未確認';
    const step = INGEST_STAGE_STEPS.find(([key]) => key === stage);
    return step ? step[1].replace(/中$/, '') : String(stage);
  }

  function checkedPlan(d) {
    const valid = typeof d?.eligible === 'boolean' && (!d.eligible || (
      typeof d.token === 'string' && d.token && positive(d.rows) && positive(d.dim)
      && Array.isArray(d.options) && d.options.every((o) => positive(o?.rows) && positive(o?.dim))));
    if (!valid) throw new Error('応答の内容を確認できません。');
    return d;
  }

  const usesRows = () => mode === 'rows' || mode === 'both';
  const usesDim = () => mode === 'dim' || mode === 'both';

  function condition() {
    const read = (id) => (/^\d+$/.test(el(id).value.trim()) ? Number(el(id).value) : NaN);
    return { rows: usesRows() ? read('rows') : current.rows, dim: usesDim() ? read('dim') : current.dim };
  }

  const isValid = (c) => positive(c.rows) && positive(c.dim);
  const same = (a, b) => a.rows === b.rows && a.dim === b.dim;
  const findOption = (c) => plan.options.find((o) => same(o, c));
  const isLocked = () => lock?.world === world && !lock.released;
  const isBusy = () => !!(sending || loading || checking) || isLocked();

  function setMessage(text, danger = false) {
    el('message').textContent = text;
    el('message').className = danger ? 'danger' : '';
  }

  function setError(text, failure = '') {
    startError = failure;
    el('error').textContent = text;
    el('error').hidden = !text;
  }

  function clearConditionError() {
    if (!startError) setError('');
  }

  function verdictText(o) {
    if (o.allowed === true) return '再開できます';
    if (!known(o.margin_bytes)) return '未確認のため再開できません';
    return o.margin_bytes < 0 ? '容量が足りません' : '再開できません';
  }

  const warningsOf = (o) => (Array.isArray(o.warnings) ? o.warnings : []).map((w) => String(w ?? ''));

  // 全条件に同じ文面がある注意だけを共通とする。条件が 1 件なら、その条件の注意として表に残す。
  function commonWarnings() {
    const [first, ...others] = plan.options.map(warningsOf);
    return others.length ? [...new Set(first)].filter((w) => others.every((list) => list.includes(w))) : [];
  }

  // 狭い画面では「判定・注意」の列が横スクロールの外に出るため、条件ごとの注意があることも表の外で知らせる。
  function cautionsHtml(common) {
    const own = plan.options.some((o) => warningsOf(o).some((w) => !common.includes(w)));
    const shared = common.map((w) => `<li>${esc(w)}</li>`).join('');
    return (shared && `<b>すべての条件に共通の注意</b><ul>${shared}</ul>`)
      + (own ? '<p>条件ごとの注意があります。表の「判定・注意」を確認してください。</p>' : '');
  }

  function optionRow(o, i, chosen, busy, common) {
    const picked = same(o, chosen);
    const warnings = warningsOf(o).filter((w) => !common.includes(w))
      .map((w) => `<div class="resume-warning">${esc(w)}</div>`).join('');
    return `<tr class="${picked ? 'resume-picked' : ''}"><th scope="row" class="resume-cond"><span>行数 ${o.rows}・</span><span>次元 ${o.dim}</span>`
      + `${same(o, current) ? '<div class="muted">現在の設定</div>' : ''}</th>`
      + `<td>${countText(o.inputs)}</td><td>${countText(o.reused)}</td><td>${countText(o.recompute)}</td>`
      + `<td>${bytesText(o.peak_bytes)}</td><td>${bytesText(o.final_bytes)}</td><td>${bytesText(o.free_bytes)}</td>`
      + `<td class="${known(o.margin_bytes) && o.margin_bytes < 0 ? 'danger' : ''}">${marginText(o.margin_bytes)}</td>`
      + `<td class="resume-verdict">${verdictText(o)}${warnings}</td>`
      + `<td><button class="mini" type="button" data-resume-pick="${i}" aria-pressed="${picked}"${busy ? ' disabled' : ''}>`
      + `${picked ? '選択中' : '選ぶ'}</button></td></tr>`;
  }

  function waitingText() {
    if (loading?.asked) {
      return `行数 ${loading.asked.rows}・次元 ${loading.asked.dim} を見積もっています…${SLOW_NOTE}`;
    }
    if (loading) return `再開できるかと必要な容量を確認しています…${SLOW_NOTE}`;
    return checking ? '現在の状況を確認しています…' : '';
  }

  function nextText(c, option) {
    if (sending) return `再開を依頼しています…${SLOW_NOTE}この画面を閉じずにお待ちください。`;
    if (isLocked()) return lock.text + waitingText();
    if (loading || checking) return waitingText();
    if (!isValid(c)) return '行数と次元は 1 以上の整数で入力してください。';
    if (!option) return 'この条件はまだ見積もっていません。「この条件を見積もる」を押してください。';
    const head = `行数 ${c.rows}・次元 ${c.dim}: 再利用 ${countText(option.reused)}・再計算 ${countText(option.recompute)}・${
      known(option.margin_bytes) ? marginText(option.margin_bytes) : '空きの余裕は未確認'}。`;
    if (option.allowed === true) return head + '「この条件で再開」を押すと、確認の後に始めます。';
    if (!known(option.margin_bytes)) {
      return head + '必要な容量を確認できないため、再開できません。共通の注意と表の注意を確認し、「再開の情報を更新」を押してください。';
    }
    if (option.margin_bytes < 0) {
      return head + 'ディスクの空きを増やして「再開の情報を更新」を押すか、「再開できます」と表示された条件を選んでください。';
    }
    return head + 'この条件では再開できません。共通の注意と表の注意を確認してください。';
  }

  function countFacts() {
    if (plan.stage !== 'es_index') return [['処理済み', countText(plan.processed)], ['残り', countText(plan.remaining)]];
    // ES 段の停止記録の件数は保存済みベクトル数と一致しないため、現在の設定と完全一致する条件の照合結果を出す。
    const option = findOption(current);
    return [['現在の設定で再利用できる入力', countText(option?.reused)],
      ['再計算が必要な入力', countText(option?.recompute)]];
  }

  function update() {
    // 計画の応答は長く待つことがあるため、その間も更新と条件の変更は受け付ける。
    el('reload').disabled = !!(sending || checking);
    el('body').hidden = !plan;
    if (!plan) return;
    const busy = isBusy(), fixed = !!sending;
    if (!usesRows()) el('rows').value = String(current.rows);
    if (!usesDim()) el('dim').value = String(current.dim);
    const c = condition(), option = isValid(c) ? findOption(c) : undefined;
    for (const m of MODES) {
      el('mode-' + m).checked = m === mode;
      el('mode-' + m).disabled = fixed;
    }
    el('rows').disabled = fixed || !usesRows();
    el('dim').disabled = fixed || !usesDim();
    el('estimate').disabled = busy || !isValid(c) || !!option;
    el('start').disabled = busy || option?.allowed !== true;
    el('facts').innerHTML = [
      ['停止した工程', stageText(plan.stage)], ...countFacts(),
      ['現在の設定', `行数 ${current.rows}・次元 ${current.dim}`],
    ].map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join('');
    el('factnote').hidden = plan.stage !== 'es_index';
    const common = commonWarnings(), cautions = cautionsHtml(common);
    el('cautions').innerHTML = cautions;
    el('cautions').hidden = !cautions;
    const html = plan.options.map((o, i) => optionRow(o, i, c, fixed, common)).join('')
      || '<tr><td colspan="10">比較できる条件がありません。</td></tr>';
    // 同じ内容で書き直すと、応答が届いたときに「選ぶ」のフォーカスが外れる。
    if (html !== optionsHtml) el('options').innerHTML = optionsHtml = html;
    el('next').textContent = nextText(c, option);
  }

  // 応答待ちの計画も捨てる。
  function dropPlan() {
    seq += 1;
    plan = loading = checking = null;
    stateKey = '';
  }

  function hide() {
    dropPlan();
    el('plan').hidden = true;
    setMessage('');
    setError('');
    update();
  }

  function selectWorld(wid) {
    if (world === wid) return;
    world = wid;
    current = null;
    mode = 'current';
    expected = false;
    hide();
  }

  function applyPlan(d, asked) {
    if (!d.eligible) {
      plan = null;
      el('plan').hidden = !expected && !startError;
      setMessage('容量不足からの再開は行えません。理由: ' + (d.reason || '未確認'));
      return;
    }
    plan = d;
    // 条件を付けた応答では、上位の rows・dim が指定値でも「現在の設定」を取り違えないようにする。
    if (!asked) current = { rows: d.rows, dim: d.dim };
    el('plan').hidden = false;
    setMessage(d.reason || '初回の取り込みが、容量不足で止まりました。');
    if (asked && !findOption(asked)) setError('指定した条件の見積もりが応答にありませんでした。');
  }

  async function loadPlan({ asked, manual = false } = {}) {
    const target = world, request = ++seq, startedAt = Date.now();
    loading = { asked };
    if (expected || plan) el('plan').hidden = false;
    if (!plan) setMessage('容量不足から再開できるか確認しています…' + SLOW_NOTE);
    update();
    const query = asked ? `?rows=${asked.rows}&dim=${asked.dim}` : '';
    try {
      const d = checkedPlan(await api('GET', `/worlds/${encodeURIComponent(target)}/resume-plan${query}`, undefined, REQUEST));
      if (request !== seq) return;
      if (manual && d.eligible && isLocked() && startedAt - lock.at >= LOCK_MS) lock.released = true;
      applyPlan(d, asked);
    } catch (e) {
      if (request !== seq) return;
      if (isAccessError(e)) { loseAccess(); return; }
      el('plan').hidden = false;
      if (asked && (e.status === 400 || e.status === 422)) {
        setError(`この条件は見積もれません: ${e.message}（行数 ${asked.rows}・次元 ${asked.dim}）`);
      } else {
        // 今も有効か分からない計画で始めさせない。
        plan = null;
        setMessage('再開の情報を取得できません: ' + e.message, true);
      }
    }
    loading = null;
    update();
  }

  // 案内ごと隠すときも、受付を断られた理由は一覧側に残す。
  function hideForStatus() {
    const refused = startError === 'refused' ? el('error').textContent : '';
    hide();
    if (refused) $('listmsg').textContent = refused;
  }

  function onStatus(wid, s) {
    if (world === undefined) selectWorld(wid);
    if (wid !== world) return;      // 前のフォルダや、権限を失う前に始まった状態の応答
    if (s.ingest_active === true) {
      if (lock?.world === wid) lock = null;
      hideForStatus();
      return;
    }
    if (sending === wid) return;
    expected = s.last_run_status === 'failed' || !!s.last_failure_message;
    if (!expected && s.last_completed_at) { hideForStatus(); return; }
    const key = JSON.stringify([s.last_run_status, s.last_failure_message, s.last_completed_at]);
    if (key === stateKey) return;
    const manual = !!checking?.manual;
    checking = null;
    stateKey = key;
    loadPlan({ manual });
  }

  // 状態を確かめてから計画を取り直す。状態が届けば onStatus が checking を片付ける。
  async function recheck(manual) {
    const request = checking = { manual };
    stateKey = '';
    update();
    await loadStat(world);
    if (checking !== request) return;
    dropPlan();
    el('plan').hidden = false;
    setMessage('現在の状況を確認できないため、再開の情報を取得できません。「再開の情報を更新」を押してください。', true);
    update();
  }

  function estimate() {
    if (!plan || isBusy()) return;
    const c = condition();
    if (!isValid(c)) return;
    setError('');
    loadPlan({ asked: c });
  }

  function pick(index) {
    const o = plan?.options[index];
    if (!o || sending) return;
    const rowsChanged = o.rows !== current.rows, dimChanged = o.dim !== current.dim;
    mode = rowsChanged ? (dimChanged ? 'both' : 'rows') : dimChanged ? 'dim' : 'current';
    el('rows').value = String(o.rows);
    el('dim').value = String(o.dim);
    clearConditionError();
    update();
    el('options').querySelector(`[data-resume-pick="${index}"]`)?.focus();
  }

  function confirmText(o) {
    const quality = same(o, current) ? ''
      : '現在の設定と条件が違うため、検索の品質が変わることがあります。\n';
    const doubt = lock?.world === world && lock.unknown
      ? '前回の依頼の結果を確認できていません。すでに受け付けられている場合は、重ねて依頼することになります。\n\n' : '';
    return `${doubt}行数 ${o.rows}・次元 ${o.dim} で、止まった取り込みを再開します。\n\n`
      + `再利用 ${countText(o.reused)} ／ 再計算 ${countText(o.recompute)}\n`
      + `安全のための余裕を引いた空き: ${marginText(o.margin_bytes)}\n\n${quality}`
      + '再計算する分は埋め込みの接続先へ送ります。接続先によっては料金がかかります。\n再開しますか？';
  }

  function startFailed(e, target) {
    const refused = e.status >= 400 && e.status < 500;
    if (!refused) {
      lock = { world: target, at: Date.now(), unknown: true, text: '再開が始まっている可能性があります。' + RETRY_NOTE };
    }
    if (world !== target) return;
    if (refused) setError('再開できません: ' + e.message, 'refused');
    else setError('再開の受付結果を確認できません: ' + e.message, 'unknown');
  }

  async function start() {
    if (!plan || isBusy()) return;
    const c = condition(), option = isValid(c) ? findOption(c) : undefined;
    if (option?.allowed !== true) return;
    if (_diskBusy || _fileStateBusy) { setError('ほかの操作の確認が終わってから、もう一度押してください。'); return; }
    if (!confirm(confirmText(option))) return;
    const target = world, token = plan.token;
    let accepted = false;
    sending = target;
    $('list').inert = true;      // 送信中に通常の取り込みや登録解除を重ねない
    setError('');
    update();
    try {
      const res = await api('POST', `/worlds/${encodeURIComponent(target)}/resume-plan`,
        { rows: option.rows, dim: option.dim, token, confirm_cost: true }, REQUEST);
      accepted = true;
      lock = { world: target, at: Date.now(), text: '再開を受け付けました。始まらないときは、' + RETRY_NOTE };
      if (world === target) $('listmsg').textContent = '✓ ' + (res?.note || '再開を受け付けました。');
    } catch (e) {
      if (isAccessError(e)) { loseAccess(); return; }
      startFailed(e, target);
    } finally {
      sending = null;
      $('list').inert = false;
      update();
    }
    if (world !== target) return;
    if (accepted) {
      stateKey = '';
      reloadAll(target);
    } else {
      recheck(false);
    }
  }

  el('modes').addEventListener('input', (e) => {
    if (e.target.name === 'resume-mode' && MODES.includes(e.target.value)) mode = e.target.value;
    clearConditionError();
    update();
  });
  el('options').addEventListener('click', (e) => {
    const button = e.target.closest('[data-resume-pick]');
    if (button) pick(Number(button.dataset.resumePick));
  });
  el('estimate').addEventListener('click', estimate);
  el('start').addEventListener('click', start);
  el('reload').addEventListener('click', () => {
    if (!world || sending || checking) return;
    setError('');
    recheck(true);
  });
  // 登録解除・フォルダの切り替え・権限を失ったときに届く。前のフォルダの計画を残さない。
  document.addEventListener('publication-folder', (e) => selectWorld(e.detail || null));

  return { status: onStatus };
})();
