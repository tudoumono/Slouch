// 資料フォルダごとの状態の欄の「画像の文字の読み取り（OCR）」の段（表示のみ）。済み・残り・読めなかった件数と状態はサーバーの `ocr_remaining`、文言はここで組む。
const OCR_ORDER_NOTE = 'ほかの資料フォルダの分と順番に読みます。スキャンのページから先に読みます。';

function ocrEtaText(sec) {
  const s = Math.max(0, Math.floor(Number(sec) || 0));
  if (s < 60) return '1 分未満';
  if (s < 3600) return `${Math.floor(s / 60)} 分`;
  return `${Math.floor(s / 3600)} 時間 ${Math.floor(s % 3600 / 60)} 分`;
}

function ocrCount(n) {
  return (Number(n) || 0).toLocaleString('ja-JP');
}

// 済みの件数と全体（済み＋残り＋読めなかった）に占める割合。全体が 0 件なら出さない。
function ocrDoneText(r, left) {
  const done = Number(r.done) || 0;
  const total = done + left + (Number(r.failed) || 0);
  if (total === 0) return '';
  return `済み ${ocrCount(done)} 件（全体の ${Math.floor(done * 100 / total)}%）・`;
}

function ocrRemainingHtml(r) {
  if (!r) return '';
  const head = '<b>画像の文字の読み取り（OCR）</b>';
  if (!r.counted) return `<div class="status-section">${head}<span>残りの件数を数えられませんでした。</span></div>`;
  if (!r.shown) return '';
  const left = (Number(r.scan_pages) || 0) + (Number(r.embedded_images) || 0);
  const done = ocrDoneText(r, left);
  const failed = Number(r.failed) > 0 ? `・読めなかった ${ocrCount(r.failed)} 件` : '';
  if (left === 0 && !r.counting) return `<div class="status-section">${head}<span>${done}残りはありません${failed}</span></div>`;
  const counts = `${done}残り スキャンのページ ${ocrCount(r.scan_pages)} 件・貼られた画像 ${ocrCount(r.embedded_images)} 件`
    + (r.counting ? '（まだ数えている途中）' : '') + failed;
  let notes;
  if (!r.enabled) {
    notes = '<div class="muted">OCR は止めています。入れると読み始めます。</div>';
  } else if (!r.workers) {
    notes = '<div>OCR のワーカーが動いていないため、かかる時間は出せません。</div>';
  } else {
    const time = left === 0 ? 'かかる時間は、数え終わった後に出します。'
      : r.eta_seconds != null && r.seconds_per_item != null
        ? `あと約 ${ocrEtaText(r.eta_seconds)}（1 枚 ${Number(r.seconds_per_item).toFixed(1)} 秒・ワーカー ${ocrCount(r.workers)} 本で計算）`
        : 'かかる時間は、この機械で何枚か読んだ後に出します。';
    notes = `<div>${time}</div><div class="muted">${OCR_ORDER_NOTE}</div>`;
  }
  return `<div class="status-section">${head}<span>${counts}</span>${notes}</div>`;
}

const INFINITY_STATE_LABELS = {
  waiting: 'Infinity の復旧を待っています', recovered: 'Infinity が復旧しました',
  manual: '手動での対応が必要です', failed: '復旧できませんでした',
};

const INFINITY_LIMIT_LABELS = {
  resumes: '自動で再開した回数が上限に達しました', consecutive: '続けて確認した回数が上限に達しました',
  total_checks: '確認の合計回数が上限に達しました', wait_seconds: '待ち時間の合計が上限に達しました',
  elapsed_seconds: '最初の障害からの経過時間が上限に達しました',
};

// 記録に無い（空か `unknown`）ときも行を消さず「不明」と書く。
function infinityReasonHtml(label, reason) {
  return `<div>${label}: ${reason && reason !== 'unknown' ? esc(String(reason)) : '不明'}</div>`;
}

// 最新の取り込みの Infinity の復旧待ち（サーバーの `ingest_recovery`）。項目が無い旧サーバーと、記録が無いときは何も出さない。
function infinityRecoveryHtml(r) {
  if (!r) return '';
  const head = '<b>埋め込みの接続先（Infinity）の復旧</b>';
  if (r.available !== true) return `<div class="status-section">${head}<span class="danger">復旧の状態を確認できませんでした。</span></div>`;
  if (!r.state) return '';
  let html = `<span>${esc(INFINITY_STATE_LABELS[r.state] || `状態: ${r.state}`)}</span>`
    + infinityReasonHtml('最初の原因', r.first_reason) + infinityReasonHtml('最後の原因', r.last_reason);
  if (r.state === 'manual') html += infinityReasonHtml('自動の確認を止めた理由', INFINITY_LIMIT_LABELS[r.limit] || r.limit);
  if (r.state === 'waiting') {
    const next = Number(r.next_at);
    html += `<div>次に確認する時刻: ${next > 0 ? esc(new Date(next * 1000).toLocaleString('ja-JP')) : '未定'}</div>`;
  }
  const tries = [Number(r.total_checks) > 0 ? `確認 ${ocrCount(r.total_checks)} 回` : '',
    Number(r.resumes) > 0 ? `再開 ${ocrCount(r.resumes)} 回` : ''].filter(Boolean).join('・');
  if (tries) html += `<div class="muted">${tries}</div>`;
  if (r.state === 'manual' || r.state === 'failed') {
    html += infinityReasonHtml('対応手順', r.guidance);
  }
  return `<div class="status-section">${head}${html}</div>`;
}

const FOLLOWUP_WRITE_NEXT = 'Elasticsearch が動いているか、ディスクの空きがあるか、書き込みが禁止されていないかを確認してください。直した後に「追加埋め込みを再開」を押してください。';
const FOLLOWUP_PUBLISH_NEXT = '取り込みが動いていれば、終わるまで待ってください。動いていなければ「資料を取り込む」を行ってください。公開された後もこの表示が残るときは「追加埋め込みを再開」を押してください。';
const FOLLOWUP_ES_NEXT = 'Elasticsearch が動いているか、負荷が高くなっていないかを確認してください。直した後に「追加埋め込みを再開」を押してください。';
const FOLLOWUP_INFINITY_NEXT = 'Infinity に接続できるか確認し、直した後に「追加埋め込みを再開」を押してください。';
const FOLLOWUP_ES_WAITING = '検索の索引（Elasticsearch）が使えるようになるのを待っています';
const FOLLOWUP_PUBLISH_WAITING = '公開を待っています';

// サーバーの理由の符号（`ocr_followup_outcome.py`・`ocr_index.py`）→ 画面の文言。ここに無い符号はそのまま出す。
// `label` は保留、`waiting` は自動の確かめ直しを待つ間の見出し。同じ符号でも、保留の間は自動で確かめ直さないので分ける。
const FOLLOWUP_REASONS = new Map([
  ['es_unavailable', { waiting: FOLLOWUP_ES_WAITING, cause: '検索の索引（Elasticsearch）を使えませんでした', next: FOLLOWUP_ES_NEXT }],
  ['es_unreachable', { waiting: FOLLOWUP_ES_WAITING, cause: '検索の索引（Elasticsearch）に接続できませんでした', next: FOLLOWUP_ES_NEXT }],
  ['index_unreadable', { waiting: FOLLOWUP_ES_WAITING, cause: '検索の索引（Elasticsearch）を読み取れませんでした', next: FOLLOWUP_ES_NEXT }],
  ['count_failed', { waiting: FOLLOWUP_ES_WAITING, cause: '検索の索引（Elasticsearch）の件数を確認できませんでした', next: FOLLOWUP_ES_NEXT }],
  ['search_failed', { waiting: FOLLOWUP_ES_WAITING, cause: '検索の索引（Elasticsearch）を検索できませんでした', next: FOLLOWUP_ES_NEXT }],
  ['space_unknown', {
    waiting: '空き容量を確認できるようになるのを待っています', cause: '空き容量を確認できませんでした',
    next: 'Elasticsearch が動いているか、ディスクの空き容量を確認できるかを調べてください。直した後に「追加埋め込みを再開」を押してください。',
  }],
  ['publication_busy', {
    waiting: '公開の処理が終わるのを待っています', cause: '公開の処理と重なったため、進められませんでした', next: FOLLOWUP_PUBLISH_NEXT,
  }],
  ['world_busy', {
    waiting: 'この資料フォルダの別の処理が終わるのを待っています', cause: 'この資料フォルダの別の処理と重なったため、進められませんでした',
    next: '取り込みなどの処理が動いていれば、終わるまで待ってください。終わった後に「追加埋め込みを再開」を押してください。',
  }],
  ['wait_limit', { cause: 'Infinity の復旧を待つ間に、自動で確かめ直す回数の上限に達しました', next: FOLLOWUP_INFINITY_NEXT }],
  ['unknown', { cause: '不明' }],
  ['embedding_result_unknown', {
    label: '送信の結果が分からないため止めています',
    cause: '埋め込みの接続先へ送った可能性がありますが、結果を確認できませんでした',
    next: '二重に課金される可能性があるため、自動では送り直しません。接続先の利用履歴を確認し、もう一度送ってよいときだけ「追加埋め込みを再開」を押してください。',
  }],
  ['ocr_not_published', { label: FOLLOWUP_PUBLISH_WAITING, waiting: FOLLOWUP_PUBLISH_WAITING, cause: 'OCR で読めた文字が、まだ公開されていません', next: FOLLOWUP_PUBLISH_NEXT }],
  ['source_not_in_publication', { label: FOLLOWUP_PUBLISH_WAITING, waiting: FOLLOWUP_PUBLISH_WAITING, cause: '公開中の取り込み結果に、この資料が入っていません', next: FOLLOWUP_PUBLISH_NEXT }],
  ['publication_changed', { label: FOLLOWUP_PUBLISH_WAITING, waiting: FOLLOWUP_PUBLISH_WAITING, cause: '確認の途中で、公開中の取り込み結果が変わりました', next: '自動で確認し直すため、操作は要りません。' }],
  ['path_excluded', {
    label: '検索から除外された資料のため止めています', cause: '資料が検索から除外されています',
    next: '除外を維持するなら、操作は要りません。除外の設定を変更したときは、利用者が「原本を再照合」を行ってください。',
    // 除外は失敗ではないので、ほかに失敗した分があるときだけ再開の入口を出す。
    retryOnlyFailed: true,
    failedNext: 'ほかに失敗した分は、サーバーのログで原因を確認し、直した後に「追加埋め込みを再開」を押してください。',
  }],
  ['bulk_failed', { cause:'検索の索引（Elasticsearch）に書き込めませんでした', next: FOLLOWUP_WRITE_NEXT }],
  ['meta_update_failed', { cause: '検索の索引（Elasticsearch）の管理情報を更新できませんでした', next: FOLLOWUP_WRITE_NEXT }],
  ['refresh_failed', { cause: '検索の索引（Elasticsearch）に書き込みを反映できませんでした', next: FOLLOWUP_WRITE_NEXT }],
  ['rollback_incomplete', { cause: '検索の索引（Elasticsearch）への途中の書き込みを取り消しきれませんでした', next: FOLLOWUP_WRITE_NEXT }],
  ['old_delete_failed', { cause: '検索の索引（Elasticsearch）の古い内容を消せませんでした', next: FOLLOWUP_WRITE_NEXT }],
]);
const FOLLOWUP_DEFAULT_NEXT = '原因とサーバーのログを確認し、直した後に「追加埋め込みを再開」を押してください。';

// 通信の符号が Infinity のものと言えるのは、待ちと手動待ちだけ（`decide`）。失敗などでは有料の接続先の符号もありうる。
function followupReason(r) {
  const listed = FOLLOWUP_REASONS.get(r.reason);
  // 操作不要と言えるのは保留の間だけ。手動待ちや失敗では、失敗 0 件でも汎用の案内と再開の入口を残す。
  if (r.reason === 'path_excluded' && r.state !== 'held') return { cause: listed.cause };
  if (listed || (r.state !== 'waiting' && r.state !== 'manual')) return listed;
  const infinity = { waiting: INFINITY_STATE_LABELS.waiting, next: FOLLOWUP_INFINITY_NEXT };
  if (r.reason === 'timeout') return { ...infinity, cause: 'Infinity が時間内に応答しませんでした' };
  if (/^http_\d{3}$/.test(r.reason)) return { ...infinity, cause: 'Infinity がエラーを返しました' };
  return undefined;
}

// OCR で読めた文字の追加埋め込み（サーバーの `ocr_followup`）。件数を取れなかったときは 0 件と書かない。
function ocrFollowupHtml(r, world) {
  if (!r) return '';
  const head = '<b>OCR で読めた文字の追加埋め込み</b>';
  if (r.available !== true) return `<div class="status-section">${head}<span class="danger">残りの件数を確認できませんでした。</span></div>`;
  const pending = Number(r.pending), failed = Number(r.failed), done = Number(r.done);
  const stopped = r.state === 'manual' || r.state === 'failed' || r.state === 'held';
  const waiting = r.state === 'waiting';
  const known = followupReason(r);
  const republishing = r.state === 'pending' && r.reason === 'publication_changed';
  if (!pending && !failed && !done && !stopped && !waiting) return '';
  const result = failed > 0 ? (done > 0 ? '一部だけ追加できました' : '追加できませんでした')
    : pending > 0 ? '残りがあります' : done > 0 ? '追加し終えました' : '';
  const label = waiting ? known?.waiting || '自動での再確認を待っています'
    : r.state === 'manual' ? INFINITY_STATE_LABELS.manual
      : r.state === 'held' || republishing ? known?.label || '保留しています'
        : r.state === 'failed' && !failed ? '失敗しました' : '';
  const next = stopped ? (known?.next || FOLLOWUP_DEFAULT_NEXT) + (failed > 0 && known?.failedNext || '')
    : republishing ? known.next : '';
  const added = Number(r.bytes_added) > 0 ? `・増えた容量 ${(Number(r.bytes_added) / 1048576).toFixed(1)} MiB` : '';
  return `<div class="status-section">${head}<span>${[label, result].filter(Boolean).join('。')}</span>`
    + `<div>済み ${ocrCount(done)} 件・残り ${ocrCount(pending)} 件・失敗 ${ocrCount(failed)} 件${added}</div>`
    + (r.reason || failed > 0 || stopped || waiting ? infinityReasonHtml('原因', known ? `${known.cause}（${r.reason}）` : r.reason) : '')
    + (next ? `<div>次の操作: ${esc(next)}</div>` : '')
    + (failed > 0 || (stopped && !known?.retryOnlyFailed) ? `<button class="btn-secondary mini cost-caution" data-followup-retry="${esc(world)}">追加埋め込みを再開</button>` : '')
    + '</div>';
}
