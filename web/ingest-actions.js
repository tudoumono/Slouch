'use strict';

function setIngestActions(world_id, actions) {
  const row = document.querySelector(`[data-wid="${world_id}"]`);
  if (!row || !actions) return;
  const selectors = {
    recount: `[data-recount="${world_id}"]`, file_state: `[data-file-state="${world_id}"]`, refresh: `[data-refresh="${world_id}"], [data-choice][data-world="${world_id}"]`,
    delete: `[data-del="${world_id}"]`,
    reconvert: `[data-reconvert-wid="${world_id}"]`,
  };
  let reason = '';
  for (const [action, selector] of Object.entries(selectors)) {
    const state = actions[action];
    if (!state) continue;
    row.querySelectorAll(selector).forEach((button) => {
      button.disabled = !state.allowed;
      if (!state.allowed && state.reason) button.title = state.reason;
    });
    if (!state.allowed && state.reason && !reason) reason = state.reason;
  }
  let note = row.querySelector('.action-lock-note');
  if (reason && !note) {
    note = document.createElement('div'); note.className = 'action-lock-note';
    row.querySelector('.rowmain').insertAdjacentElement('afterend', note);
  }
  if (note) { note.textContent = reason; note.hidden = !reason; }
}

// 登録ボタン（`pickbtn`）は行ボタンと違い world_id に紐付かない（登録前は資料フォルダがまだ無い）ため、`loadStat` が集計した「実行中の world_id 集合」で管理する。
// 登録処理は長時間かかりうる（グローバル advisory lock の下で実行される）ため、実行中に別の登録を投げると完了までブロックされる。
const _runningWorldIds = new Set();
const _statusAlerts = new Map();
let _workerAlerts = [];
function renderNoticeCenter() {
  const el = $('workerbanner');
  if (!el) return;
  const messages = [..._workerAlerts, ...[..._statusAlerts.values()].flat()];
  const unique = [...new Set(messages.filter(Boolean))];
  el.innerHTML = unique.length
    ? `<b>注意</b><ul style="margin:4px 0 0;padding-left:20px">${unique.map((m) => `<li>${esc(m)}</li>`).join('')}</ul>`
    : '';
  if (unique.length) {
    const history = document.createElement('a');
    history.href = 'admin.html#jobs';
    history.target = '_top';
    history.textContent = '処理状況を確認';
    el.append(history);
  }
  el.hidden = unique.length === 0;
}
function _updatePickbtnState() {
  const b = $('pickbtn');
  if (!b) return;
  const busy = _runningWorldIds.size > 0;
  b.disabled = busy;
  b.title = busy ? '取り込みの実行中は登録できません' : '';
}

// 応答待ちの `/status`（world_id → Promise）。`loadInfinityStatus` が相乗りし、同じ状態を二重に取りに行かない。
// `loadStat` 自身は相乗りしない: 操作の受付後に呼ばれるため、受付前に始まった古い応答を掴むと「実行中でない」と誤ってポーリングが始まらない。
const _statusInFlight = new Map();
function requestStatus(world_id) {
  const request = api('GET', `/worlds/${encodeURIComponent(world_id)}/status`, undefined, {timeoutMs: 15000})
    .finally(() => { if (_statusInFlight.get(world_id) === request) _statusInFlight.delete(world_id); });
  _statusInFlight.set(world_id, request);
  return request;
}

// 行ごとの追跡（world_id → {seq, timer, failures}）。次の確認の予約は資料フォルダごとに 1 つだけ持つ。
const _statFollows = new Map();
function followStat(world_id, delay) {
  const follow = _statFollows.get(world_id);
  if (!follow) return;
  loadWorkerBanner();
  clearTimeout(follow.timer);
  follow.timer = setTimeout(() => { follow.timer = null; loadStat(world_id); }, delay);
}

// 受け付けた run（world_id → {runId, left}）。受付直後の `/status` にはまだ現れないことがあるため、現れるまで有限回だけ追う。
// 使い切っても記録は残し、`loadStat` が再確認のボタンを出す。
const _acceptedRuns = new Map(), _ACCEPTED_POLLS = 20;
function expectIngestRun(world_id, runId) {
  if (runId == null) return;
  _acceptedRuns.set(world_id, { runId, left: _ACCEPTED_POLLS });
  _runningWorldIds.add(world_id);
}
function rearmAcceptedRuns() { for (const accepted of _acceptedRuns.values()) accepted.left = _ACCEPTED_POLLS; }
function awaitingIngestRun(world_id, s) {
  const accepted = _acceptedRuns.get(world_id);
  if (!accepted) return false;
  const finished = s.last_run_id >= accepted.runId && !['queued', 'extracting'].includes(s.last_run_status);
  if (s.ingest_active === true || finished) { _acceptedRuns.delete(world_id); return false; }
  return accepted.left-- > 0;
}

// `/status` が 404 で一覧を同期し直した資料フォルダ。`/worlds` に残り続けても同期が繰り返されないよう、1 回で止める。
const _missingResynced = new Set();

function forgetIngestWorld(world_id) {
  clearTimeout(_statFollows.get(world_id)?.timer);
  _statFollows.delete(world_id);
  _acceptedRuns.delete(world_id);
  _runningWorldIds.delete(world_id);
  _statusAlerts.delete(world_id);
}

async function refreshPreviewAfterIngest() {
  await loadPreviewInOrder();
  if (embeddedFolders && !$('tab-setup').hidden) $('chk-btn').click();
}

async function loadStat(world_id) {                   // 各行の状況を非同期で表示（実行中は自己ポーリング）
  const el = document.querySelector(`[data-stat="${world_id}"]`);
  if (!el || _accessLost) return;
  if (!_statFollows.has(world_id)) _statFollows.set(world_id, { seq: 0, timer: null, failures: 0 });
  const follow = _statFollows.get(world_id), seq = ++follow.seq;
  clearTimeout(follow.timer);
  // 後から始めた確認がある・行が作り直された場合は捨てる（続きは新しい確認の側が受け持つ）。
  const stale = () => _accessLost || seq !== follow.seq || !el.isConnected;
  try {
    const s = await requestStatus(world_id);
    if (stale()) return;
    _missingResynced.delete(world_id);
    const detailOpen = el.dataset.reopen === '1' || !!el.querySelector('details.adv[open]');   // 読み直しで詳細（失敗の一覧）を閉じない
    delete el.dataset.reopen;
    const asOf = s.counts_as_of || s.last_synced_at;
    const offline = s.source_reachable !== false ? ''
      : s.ingest_active === true
        ? `<p class="muted">${INGEST_SOURCE_UNCONFIRMED}。${asOf ? '集計済みの件数は ' + esc(asOf) + ' の記録です。' : ''}</p>`
        : `<p class="danger">参照元フォルダに接続できません。${asOf ? esc(asOf) + ' の記録を表示しています。' : '現在の件数は確認できません。'}</p>`;
    el.innerHTML = offline + summaryNote(s, world_id);
    if (detailOpen) { const d = el.querySelector('details.adv'); if (d) d.open = true; }
    const normal = el.closest('[data-wid]')?.querySelector('[data-refresh]');
    if (normal) normal.dataset.missing = String((s.ingest_notices || []).some(n => n.code === 'es_vectors_missing'));
    setIngestActions(world_id, s.actions);
    globalThis.IngestResume?.status(world_id, s);
    _statusAlerts.set(world_id, statusAlertMessages(s));
    renderNoticeCenter();
    const running = s.ingest_active === true;
    const row = el.closest('[data-wid]');
    if (row) {
      if (running) row.dataset.updating = '1';
      else delete row.dataset.updating;
      // graph 側の取得が後から終わっても判定できるよう、到達不可を行に残す。
      if (s.source_reachable === false) row.dataset.sourceUnreachable = '1';
      else delete row.dataset.sourceUnreachable;
      const graph = row.querySelector('[data-graph-rebuild]');
      if (graph && !graph.dataset.retry && !graph.tracking && graph.graphReady) {
        graph.disabled = running || s.source_reachable === false || !!row.querySelector('[data-source-recheck]');
      }
    }
    const following = awaitingIngestRun(world_id, s) || running;
    if (!following && _acceptedRuns.has(world_id)) {
      el.insertAdjacentHTML('beforeend', `<p class="danger">受け付けた処理の状況を確認できません。${_INGEST_RECHECK_HTML}</p>`);
    }
    if (following) _runningWorldIds.add(world_id);
    else if (_runningWorldIds.delete(world_id) && $('version').value === world_id) refreshPreviewAfterIngest();   // 下段の件数も完了後のものにする
    _updatePickbtnState();
    follow.failures = 0;
    if (following) followStat(world_id, _INGEST_POLL_MS);   // 実行中の間だけ数秒間隔で追跡
  } catch (e) {
    if (stale()) return;
    if (isAccessError(e)) { loseAccess(); return; }
    if (e && e.status === 404) {          // 削除完了＝world 行自体が消えた（一覧側の表示を戻す）
      forgetIngestWorld(world_id);
      renderNoticeCenter();
      _updatePickbtnState();
      if (_missingResynced.has(world_id)) {
        el.innerHTML = `<span class="danger">一覧にある資料フォルダの状況が見つかりません: ${esc(e.message)}</span>${_INGEST_RECHECK_HTML}`;
        return;
      }
      _missingResynced.add(world_id);
      reloadAll();
      return;
    }
    // 初回の失敗では実行中かどうかも分からない。ここで止めると画面を開き直すまで件数が動かないため、実行中と分かっているかによらず取り直す。
    const retry = ++follow.failures <= _INGEST_READ_RETRIES;
    el.innerHTML = `<span class="muted">状況を取得できません: ${esc(e.message)}</span>${retry ? '' : _INGEST_RECHECK_HTML}`;
    if (retry) followStat(world_id, ingestRetryDelay(follow.failures));
  }
}


// ---- 削除 ----
async function removeWorld(world_id) {
  const w = (await fetchWorldsShared()).find((x) => x.world_id === world_id) || {};
  if (!confirm(`「${(w.label || world_id)}」の登録を解除します。\n\n`
    + `削除されるのは Slouch の検索用データと資料どうしの関係だけです。\n`
    + `元の Windows フォルダとファイルは一切消えません。\n\n`
    + `削除すると、別のフォルダを登録できるようになります。よろしいですか？`)) return;
  $('listmsg').innerHTML = Sherpa.progressHTML({label:'削除を受け付けています...'});
  try {
    // 削除も即受付・派生物wipeは背景で継続する。行の「削除中」表示は loadStat のポーリングが示し、完了（world 行が消えて status が 404 になる）を検知すると一覧を自動で再同期する。
    const res = await api('DELETE', `/worlds/${encodeURIComponent(world_id)}`);
    $('listmsg').textContent = res.note;
    expectIngestRun(world_id, res.run_id);
    loadStat(world_id);
  } catch (e) {
    $('listmsg').innerHTML = `<span class="danger">削除できません: ${esc(e.message)}</span>`;
  }
}

// ---- 今すぐ更新（変更検知して再取り込み）----
async function refresh(world_id, choice) {
  const costPrompt = '埋め込みの不足分も含めて取り込みます。クラウドでは料金がかかる場合があります。続けますか？';
  const ask = !choice && document.querySelector(`[data-refresh="${CSS.escape(world_id)}"]`)?.dataset.missing !== 'false';
  if (ask && !confirm(costPrompt)) return;
  const fill = choice === 'fill';
  if (fill && !confirm('公開中の索引の不足分を埋め込み先に送信します。クラウドでは料金がかかる場合があります。作成しますか？')) return;
  if (choice === 'defer' && !confirm('今回は埋め込みを作りません。保存済みの埋め込みを再利用できない部分は、不足分を作成するまで意味で検索できません。次の通常取り込みでは埋め込みを作成し、費用がかかる場合があります。続けますか？')) return;
  const suffix = fill ? '?embedding=fill&confirm_cost=true' : choice === 'defer' ? '?embedding=defer'
    : ask || choice === 'confirmed' ? '?confirm_cost=true' : '';
  $('listmsg').innerHTML = '';
  if (!await confirmDiskSpace($('listdisk'), fill ? { world_id, fill_only: true } : { world_id })) return;
  $('listmsg').innerHTML = Sherpa.progressHTML({label:'取り込みを受け付けています...'});
  try {
    // 更新は即受付・再取り込みは背景で継続する。進捗・完了は行のポーリング（loadStat）が示す。
    const res = await api('POST', `/worlds/${encodeURIComponent(world_id)}/refresh${suffix}`);
    $('listmsg').innerHTML = `✓ ${esc(res.note)}`;
    // 更新受付後は下段も再同期し、対象の資料フォルダの状況を表示する。
    expectIngestRun(world_id, res.run_id);
    reloadAll(world_id);
  } catch (e) {
    if (!choice && !ask && e.message.includes('埋め込みの費用を確認') && confirm(costPrompt)) {
      return refresh(world_id, 'confirmed');
    }
    $('listmsg').innerHTML = `<span class="danger">取り込みを開始できません: ${esc(e.message)}</span>`;
  }
}

// ---- ファイルの状態を更新（フォルダを歩いて増減だけを一覧に反映・検索の準備はしない）----
// 歩くのは背景で行うので、同じ依頼を繰り返して結果を取りに来る。最初の依頼だけ start を付けて前の結果を捨てる。
const _FILE_STATE_POLL_MS = 1500;
const _FILE_STATE_MAX_WAIT_MS = 12 * 60 * 1000;   // サーバーの歩く期限（10 分）と猶予（1 分）より少し長い
let _fileStateBusy = false;
async function fileState(world_id) {
  if (_fileStateBusy) return;
  _fileStateBusy = true;
  const row = document.querySelector(`[data-wid="${world_id}"]`);
  const controls = row?.querySelector('.folder-individual');
  if (controls) controls.inert = true;
  const out = $('rowdiff'), url = `/worlds/${encodeURIComponent(world_id)}/file-state`;
  $('listmsg').innerHTML = '';
  const started = Date.now();
  out.innerHTML = Sherpa.progressHTML({label:'フォルダを確認中…'});
  try {
    let d = await api('POST', url, { start: true }, { timeoutMs: 10000 });
    const giveUpAt = Date.now() + _FILE_STATE_MAX_WAIT_MS;
    while (d.state === 'scanning') {
      if (Date.now() > giveUpAt) { out.innerHTML = '<span class="danger">確認が終わりませんでした。時間をおいてやり直してください</span>'; return; }
      out.innerHTML = Sherpa.progressHTML({
        label:'フォルダを確認中',
        detail:d.scanned != null ? `${d.scanned} 件確認済み` : '',
        elapsed:spanText(Date.now() - started),
      });
      await new Promise((r) => setTimeout(r, _FILE_STATE_POLL_MS));
      d = await api('POST', url, {}, { timeoutMs: 10000 });
    }
    if (d.state !== 'ready') { out.innerHTML = `<span class="danger">${esc(d.message || '確認できませんでした')}</span>`; return; }
    renderDiff(out, { ...d, registered: true, indexed: d.total - (d.added_total || 0) });
    if (d.skipped_new_total && !d.added_total && !d.changed_total && !d.removed_total) {
      out.innerHTML = `<div class="diffsum">一覧に載せていない新しいファイルが ${esc(d.skipped_new_total)} 件あります。「資料を取り込む」で取り込みます</div>`;
      return;
    }
    out.insertAdjacentHTML('beforeend', '<div class="muted" style="margin-top:6px">一覧に反映しました。意味での検索と影響の分析に使うには「資料を取り込む」を押してください。'
      + (d.changed_total ? '内容が変わったファイルは一覧の行には出していません。' : '') + `${d.note ? esc(d.note) : ''}</div>`);
    if (d.added_total || d.removed_total) loadPreviewInOrder();
  } catch (e) {
    out.innerHTML = `<span class="danger">ファイル一覧を更新できません: ${esc(e.message)}</span>`;
  } finally {
    _fileStateBusy = false;
    if (controls) controls.inert = false;
  }
}

// ---- 件数の数え直し（`corpus_docs.scan_report` を明示的にやり直す唯一の実走査）----
async function recount(world_id) {
  const el = document.querySelector(`[data-stat="${world_id}"]`);
  if (el) el.dataset.reopen = '1';
  if (el) el.innerHTML = Sherpa.progressHTML({label:'件数を数え直しています...'});
  try {
    await api('POST', `/worlds/${encodeURIComponent(world_id)}/recount`);
  } catch (e) {
    if (el) el.innerHTML = `<span class="danger">件数を数え直せません: ${esc(e.message)}</span>`;
    return;
  }
  loadStat(world_id);
}

// ---- 読み取り直し（失敗一覧の1件だけ・即受付で背景実行）----
async function reconvertFile(world_id, rel, btn) {
  if (!confirm(`「${rel}」を読み取り直します。\n\nこの資料だけを読み取り直し、検索と資料どうしの関係へ反映します（ほかの資料は読み取り直しません）。続けますか？`)) return;
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'やり直し中…';
  }
  try {
    // 即受付・読み取り直しは背景で続く。進み具合と終わったあとの一覧（直ったものは消える）は loadStat のポーリングが示す。
    const res = await api('POST', `/worlds/${encodeURIComponent(world_id)}/reconvert`, { rel });
    expectIngestRun(world_id, res.run_id);
  } catch (e) {
    $('listmsg').innerHTML = `<span class="danger">読み取り直せません: ${esc(e.message)}</span>`;
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'やり直す';
    }
    return;
  }
  loadStat(world_id);
}
