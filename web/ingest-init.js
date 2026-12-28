'use strict';

// ===== admin ガード =====
// 資料フォルダ登録/更新/削除・取り込み状況（/ingest/preview）・全文検索（/admin/es/search）は全て admin 限定 API。
// この画面は丸ごと admin 専用＝admin-settings.js / audit.js と同じ自前 checkAdmin() パターン。判定失敗時は非表示のまま。
let _adminErr = '';
// 戻り値は 'admin'／'denied'（401・403・管理者でない）／'unreachable'（判定できなかった。理由は _adminErr）。
async function checkAdmin() {
  try {
    const u = await getJSON('/auth/me');
    return u && u.role === 'admin' ? 'admin' : 'denied';
  } catch (e) {
    if (e && (e.status === 401 || e.status === 403)) return 'denied';
    _adminErr = (e && e.message) || '';
    return 'unreachable';
  }
}

function showUnreachable(denied) {
  const d = denied && denied.querySelectorAll('div');
  if (!d || d.length < 3) return;
  d[1].textContent = '権限を確認できませんでした: ' + _adminErr;
  d[2].textContent = '時間をおいて画面を開き直してください。';
}

// 選択中フォルダの参照先パスを表示（どのフォルダを見ているか明示）。
let _roots = {};   // world_id → root_path（登録済みのみ）
function showCurPath() {
  const p = _roots[$('version').value];
  $('curpath').textContent = p ? `参照中のフォルダ: ${p}` : '';
}
$('version').addEventListener('change', () => { showCurPath(); $('eshits').innerHTML = '<div class="muted">検索語を入力してください</div>'; load(); });

// ---- 下段（取り込み状況）の再同期（登録/削除/更新後に呼び直す） ----
// 資料フォルダは全体で1本のため選択の余地が無い。`#version` は下段の各処理（load()/searchEs()/scope ツリー）が読む値として残し、UI としては常に隠す。
async function reloadStatusSection(_preferredWorldId) {
  if (_accessLost) return;
  let ws = null;
  try {
    ws = await fetchWorldsShared();
    _worldsError = '';
  } catch (e) {
    if (isAccessError(e)) { loseAccess(); return; }
    _worldsError = (e && e.message) || '応答がありません';
  }
  if (_accessLost) return;
  const f = $('version').closest('.field');
  if (f) f.style.display = 'none';
  // 取得の失敗は未登録を意味しない。選択中のフォルダが分かっていれば残し、復旧状態の監視を続ける。
  if (ws || !Object.keys(_roots).length) {
    const known = ws || [];
    _roots = Object.fromEntries(known.map((x) => [x.world_id, x.root_path]));
    $('version').innerHTML = known.length
      ? known.map((x) => `<option value="${esc(x.world_id)}">${esc(x.label || x.world_id)}</option>`).join('')
      : `<option value="">${ws ? '（資料フォルダ未登録）' : '（資料フォルダを確認できません）'}</option>`;
    $('version').value = known[0] ? known[0].world_id : '';
    showCurPath();
  }
  if (embeddedFolders && !$('tab-overview').hidden) {
    _pv = null;
    loadInfinityStatus($('version').value);   // 一覧は読まないが、監視の対象は今のフォルダへ切り替える
    return;
  }
  await loadPreviewInOrder();
}

// `load` は応答の新旧を見分けない。受付直後の読み込みが完了後の読み込みを古い件数で上書きしないよう、前の分が終わってから始める。
let _previewTurn = Promise.resolve();
function loadPreviewInOrder() { return _previewTurn = _previewTurn.then(load, load); }

document.getElementById('tabarea').addEventListener('click', event => {
  const tab = event.target.closest('[data-tab]')?.dataset.tab;
  if (embeddedFolders && ['status', 'rules', 'setup'].includes(tab) && !_pv) load();
});

// ---- 上段一覧＋下段セレクタの同時再同期（fetchWorldsShared() を共有＝/worlds 取得は1回） ----
// 取り込みに関する注意は、状態ごとの結果と合わせて画面上部の1か所へまとめる。
let _workerBannerBusy = false;                 // 応答が遅いとき、定期の呼び出しで要求を重ねない
async function loadWorkerBanner() {
  if (_accessLost || _workerBannerBusy) return;
  _workerBannerBusy = true;
  try {
    const w = await api('GET', '/ingest/workers', undefined, { timeoutMs: 15000 });
    if (_accessLost) return;
    _workerAlerts = [w.message, w.ocr_message].filter(Boolean);
  } catch (e) {
    if (isAccessError(e)) { loseAccess(); return; }
    _workerAlerts = [];
  } finally {
    _workerBannerBusy = false;
  }
  renderNoticeCenter();
}

function reloadAll(preferredWorldId) {
  if (_accessLost) return;
  loadWorkerBanner();
  loadList();                              // 下段より先に呼ぶ: 下段の状態表示が、ここで始まる `/status` の応答待ちに相乗りする
  reloadStatusSection(preferredWorldId);
}

// =====================================================================
// 初期化（admin ガード）: 非 admin には access-denied だけを見せ、資料フォルダ一覧・取り込み状況・全文検索のいずれも取得しない（admin-settings.js と同じ「本体を読まずに弾く」パターン）。
// admin 判明後に上＝一覧／下＝セレクタを読む（取込ディレクトリ確定後に状況を読む。/worlds 取得は1回に共有）。
(async () => {
  const isAdmin = await checkAdmin();
  if (isAdmin !== 'admin') {
    const main = $('main-content'), denied = $('access-denied');
    if (main) main.style.display = 'none';
    if (denied) denied.style.display = 'block';
    if (isAdmin === 'unreachable') showUnreachable(denied);
    return;
  }
  $('detailbtn').hidden = embeddedFolders;
  reloadAll();
  if (location.hash === '#rules') window.IngestTabs.select('rules');
})();
