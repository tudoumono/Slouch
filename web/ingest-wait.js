'use strict';

// 最後の報告からこの時間がたったら、止まったと決めつけずに注意を出す。
const INGEST_STEP_SLOW_MS = 10 * 60 * 1000;
// 取り込み中の `source_reachable=false` は応答が遅いだけのこともあるため、接続できないと断定しない。
const INGEST_SOURCE_UNCONFIRMED = '共有フォルダへの接続を確認できません。応答待ちの可能性があります';
function spanText(ms) {
  const sec = Math.max(0, Math.floor(ms / 1000));
  if (sec < 60) return `${sec}秒`;
  if (sec < 3600) return `${Math.floor(sec / 60)}分`;
  return `${Math.floor(sec / 3600)}時間${Math.floor(sec % 3600 / 60)}分`;
}

// 開始待ちと、総数が分からないフォルダ確認の表示文（登録フォルダと処理状況の画面で共有）。ほかの進捗は null。
// 件数や時刻の報告が無いときは 0 で補わない。原因は可能性としてだけ示す。
function ingestWait(p) {
  const accepted = p?.stage === 'accepted';
  if (!accepted && p?.stage !== 'scanning') return null;
  const stepCounted = p.step_label && p.step_done != null;
  if (p.total > 0 || (stepCounted && p.step_total > 0)) return null;
  const at = Sherpa.fmtDateTime(p.updated_at);
  const age = Date.now() - Date.parse(p.updated_at);
  const slow = age >= INGEST_STEP_SLOW_MS;
  if (accepted) {
    return {
      label: '受付済み・開始待ち',
      count: '開始の報告待ち',
      time: at ? `受付 ${at}（${spanText(age)}経過）` : '受付時刻の記録なし',
      hint: slow ? 'ほかの処理の終了待ちなどの可能性があります。「処理状況の詳細確認」で、実行中の処理と取り込みの稼働状況を確認してください' : '',
    };
  }
  const done = stepCounted ? p.step_done : p.done;
  // 小さな段に件数が無いときは工程の件数を出す。数える単位が違うので「工程全体」と明示する。
  const scope = p.step_label && !stepCounted ? '工程全体 ' : '';
  return {
    label: p.stage_label || 'フォルダを確認中',
    count: Number.isFinite(done) ? `${scope}確認済み ${done.toLocaleString('ja-JP')} 件（総数は未確定）` : '確認済みの件数はまだ報告がありません',
    time: at ? `最終進捗 ${at}（${spanText(age)}前）` : '最終進捗の時刻の記録なし',
    hint: slow ? '共有フォルダの応答待ちなどの可能性があります。「登録フォルダ」の参照元を開けるか、「処理状況の詳細確認」で最終進捗が新しくなるかを確認してください' : '',
  };
}
