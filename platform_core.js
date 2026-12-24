/*
 * 地下影像重建平台：Mock 後端核心邏輯（platform_core.js）
 * 網頁原型（platform/index.html）與測試（tests/run_tests.js）共用同一份程式，
 * 確保測試驗證的就是畫面上使用的規則。
 * 訓練過程為模擬；實際運算在國網中心執行。國網帳號與算力系統以 Stub 模擬。
 * 研究程式透過 Engine Adapter 接上平台：接收設定檔、輸出到各作業自己的資料夾、每輪輸出一行 JSON 紀錄、遇到 NaN 停止。
 * 這是上線前對研究程式的一次最小修改（v1 修訂 r1，只改介面，不改演算法），Mock 依這份介面約定模擬。
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.PlatformCore = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  // ── 基本資料（依研究文件）──────────────────────────────────────────
  const USERS = {
    'u-researcher': { id: 'u-researcher', name: '研究使用者（王研究員）', roles: ['research_user'] },
    'u-expert':     { id: 'u-expert',     name: '地球物理專家（示範帳號）', roles: ['expert'] },
    'u-maintainer': { id: 'u-maintainer', name: '模型維護者（鄭詠琳）',   roles: ['maintainer'] },
    'system':       { id: 'system',       name: '系統',                   roles: [] },
  };

  // 資料集：大型資料只登記路徑，不上傳
  function defaultDatasets() {
    return [
      { id: 'DS-MARMOUSI-CROP', name: 'Marmousi 裁切區域', type: 'synthetic', has_truth: true,
        owner: '公開資料集', path: 'nano5:/home/<user>/pgnn_fwi/data/vp_marmousi.segy', sha256: 'sha256:demo-marmousi',
        conditions: { n_shots: 22, grid: '116x227', geometry: 'full_coverage' } },
      { id: 'DS-LGD2503', name: 'LGD2503 航次 LMCS 測線', type: 'real', has_truth: false,
        owner: '海洋中心', path: 'nano5:/project/<proj>/LGD2503/', sha256: 'sha256:demo-lgd2503',
        conditions: { n_shots: null, grid: null, geometry: 'limited_offset_120ch' } },
    ];
  }

  // 模型版本：判準（收斂門檻等）與頻率為版本預設參數；資料條件為適用條件
  function defaultVersions() {
    return [
      { id: 'PGNN-v1', model_type: 'PGNN', status: 'established', registered_by: 'u-maintainer', revision: 'r1',
        code_sha256: 'sha256:demo-v1-r1', benchmark_dataset: 'DS-MARMOUSI-CROP',
        description: '全深度統一多尺度頻率 [12, 25, 60] Hz',
        defaults: { inv_freqs: [12, 25, 60], ftol: 1e-3, patience: 5, safety_cap: 500, gtol: 1e-5, lr_adam: 1e-3 },
        applicable: { n_shots: 22, grid: '116x227', geometry: 'full_coverage' },
        established_note: '研究階段驗證（Marmousi 六組與補充實驗）；遷移初始狀態，無正式複核紀錄' },
      { id: 'PGNN-v2', model_type: 'PGNN', status: 'validating', registered_by: 'u-maintainer', revision: 'r1',
        code_sha256: 'sha256:demo-v2-r1', benchmark_dataset: 'DS-MARMOUSI-CROP',
        description: '深度分階段：淺層 [20,35,60]、中層 [20,35]、深層 [20] Hz（下限 20 Hz）',
        defaults: { depth_stages: { shallow: [20, 35, 60], mid: [20, 35], deep: [20] },
                    ftol: 1e-3, patience: 5, safety_cap: 500, gtol: 1e-5, lr_adam: 1e-3 },
        applicable: { n_shots: 22, grid: '116x227', geometry: 'full_coverage' },
        established_note: null },
    ];
  }

  const STANDARD = { mode: 'both', adam_iters: 500, lbfgs_stop: 'dynamic', lbfgs_fixed_iters: 50, gpus: 1 };
  // 作業申請時數：平台設定值，Mock 以 6 小時示範；維護者依國網分區上限設定。
  // 研究期間實際曾有 6.01、6.30 小時的作業跑完，代表國網分區上限高於 6 小時；正式值上線前向國網確認。
  const HOURS_LIMIT = 6;
  const MEASURED_1GPU_H = 5.80;   // 報告書表 4-2：Nano5、Adam 500 / L-BFGS 固定 50 輪
  const GPU_TABLE = [ { gpus: 1, hours: 5.80 }, { gpus: 2, hours: 4.96 }, { gpus: 4, hours: 5.28 }, { gpus: 8, hours: 6.30 } ];

  const LBL = { n_shots: '炮點數', grid: '網格', geometry: '接收器幾何' };
  const GEO = { full_coverage: '接收器全覆蓋', limited_offset_120ch: '有限偏移距（120 頻道浮纜）' };
  function fmt(x) { return x == null ? '未知（尚未整理成模型輸入）' : (GEO[x] || String(x)); }
  function hasRole(user, role) { return !!user && user.roles.indexOf(role) >= 0; }

  // ── 平台狀態 ───────────────────────────────────────────────────────
  function createPlatform() {
    const p = { datasets: defaultDatasets(), versions: defaultVersions(), runs: [], reviews: [], audit: [], idem: {}, seq: 0, clock: 0,
      slurm: {},     // Stub：國網排程系統上的作業（作業名稱 → { job_id, state }）
      remote: {} };  // Stub：國網上已跑完、但平台還沒收到的結果（平台中斷時）
    // v1 遷移時補一筆紀錄：研究階段驗證，沿用為已確立，但沒有經過正式複核
    p.reviews.push({ id: 'REV-0', target_type: 'version', target_id: 'PGNN-v1', reviewer: 'system', decision: 'migrated',
      reason: '研究階段驗證（Marmousi 六組與補充實驗），遷移沿用為已確立，未經正式複核', attachments: [] });
    audit(p, 'system', 'migrate_version', 'PGNN-v1', null, 'established');
    return p;
  }
  // 稽核紀錄：每次狀態變更都記下誰、做了什麼、從哪個狀態到哪個狀態（NFR-05）
  function audit(p, actor, action, target, from, to, reason) {
    p.clock += 1;
    p.audit.push({ seq: p.clock, actor: actor, action: action, target: target, from: from, to: to, reason: reason || null });
  }
  function find(list, id) { return list.find(function (x) { return x.id === id; }); }

  // ── 設定驗證 ───────────────────────────────────────────────────────
  function buildConfig(p, input) {
    const v = find(p.versions, input.version_id);
    const adv = input.advanced || {};
    const d = v ? v.defaults : {};
    return {
      dataset_id: input.dataset_id, version_id: input.version_id,
      mode: adv.mode || STANDARD.mode,
      adam_iters: adv.adam_iters != null ? adv.adam_iters : STANDARD.adam_iters,
      lbfgs_stop: adv.lbfgs_stop || STANDARD.lbfgs_stop,
      lbfgs_fixed_iters: adv.lbfgs_fixed_iters != null ? adv.lbfgs_fixed_iters : STANDARD.lbfgs_fixed_iters,
      ftol: adv.ftol != null ? adv.ftol : d.ftol,
      patience: adv.patience != null ? adv.patience : d.patience,
      safety_cap: adv.safety_cap != null ? adv.safety_cap : d.safety_cap,
      gtol: d.gtol != null ? d.gtol : 1e-5,
      gpus: input.gpus || STANDARD.gpus,
      seed: input.seed != null ? input.seed : 42,
      overrides: Object.keys(adv),
      code_sha256: v ? v.code_sha256 : null, engine_entry: 'engine_adapter.py', research_entry: 'run_marmousi_pinn.py',
    };
  }

  function validate(p, userId, input) {
    const errors = [];
    const user = USERS[userId];
    const ds = find(p.datasets, input.dataset_id);
    const v = find(p.versions, input.version_id);
    if (!user || !(hasRole(user, 'research_user') || hasRole(user, 'maintainer'))) errors.push({ code: 'FORBIDDEN', msg: '只有研究使用者與模型維護者可以送出反演' });
    if (!ds) errors.push({ code: 'DATASET_NOT_FOUND', msg: '找不到資料集' });
    if (!v) errors.push({ code: 'VERSION_NOT_FOUND', msg: '找不到模型版本' });
    if (errors.length) return { ok: false, errors: errors };

    // 版本狀態權限：已確立所有研究使用者可用；驗證中只有模型維護者；草稿與停用不可執行
    if (v.status === 'validating' && !hasRole(user, 'maintainer'))
      errors.push({ code: 'VERSION_NOT_AVAILABLE', msg: v.id + ' 仍在驗證中，只有模型維護者能執行基準測試' });
    if (v.status === 'draft' || v.status === 'retired')
      errors.push({ code: 'VERSION_NOT_AVAILABLE', msg: v.id + ' 目前不可執行（' + v.status + '）' });

    // 相容性：資料條件需符合版本適用條件
    const mism = [];
    ['n_shots', 'grid', 'geometry'].forEach(function (k) {
      if (ds.conditions[k] !== v.applicable[k]) mism.push(LBL[k] + '：資料為「' + fmt(ds.conditions[k]) + '」，版本需要「' + fmt(v.applicable[k]) + '」');
    });
    if (mism.length) errors.push({ code: 'INCOMPATIBLE', msg: '資料與模型版本的適用條件不符', details: mism,
      hint: '現有版本只適用研究條件（22 炮、116×227、接收器全覆蓋）；真實採集幾何需等需求變更 CR-F01' });

    const c = buildConfig(p, input);
    if (['adam_only', 'lbfgs_only', 'both'].indexOf(c.mode) < 0) errors.push({ code: 'VALIDATION_FAILED', msg: '訓練模式不合法' });
    if (c.mode !== 'lbfgs_only' && !(Number.isInteger(c.adam_iters) && c.adam_iters > 0)) errors.push({ code: 'VALIDATION_FAILED', msg: 'Adam 輪數必須是正整數' });
    if (!(c.ftol > 0)) errors.push({ code: 'VALIDATION_FAILED', msg: '收斂門檻必須大於 0' });
    if (!(Number.isInteger(c.patience) && c.patience > 0)) errors.push({ code: 'VALIDATION_FAILED', msg: '連續輪數必須是正整數' });
    if (!(c.safety_cap > c.patience)) errors.push({ code: 'VALIDATION_FAILED', msg: '安全上限必須大於連續輪數（目前 ' + c.safety_cap + ' ≤ ' + c.patience + '）' });
    if ([1, 2, 4, 8].indexOf(c.gpus) < 0) errors.push({ code: 'VALIDATION_FAILED', msg: 'GPU 數只能是 1、2、4、8' });
    // 續跑：必須接在同一人、同資料與版本、因逾時中斷且留有 Adam 檢查點的作業後面，而且只跑 L-BFGS
    if (input.parent_run_id) {
      const par = find(p.runs, input.parent_run_id);
      const why = !par ? '找不到原作業' : par.submitted_by !== userId ? '只能續跑自己的作業'
        : par.status !== 'interrupted' ? '只有逾時中斷的作業可以續跑' : !par.checkpoint ? '原作業沒有 Adam 檢查點'
        : par.config.dataset_id !== c.dataset_id || par.config.version_id !== c.version_id ? '資料集或版本與原作業不同'
        : c.mode !== 'lbfgs_only' ? '續跑只能是 lbfgs_only' : null;
      if (why) errors.push({ code: 'RESUME_NOT_ALLOWED', msg: why });
    }
    return { ok: errors.length === 0, errors: errors, config: c, estimate: estimate(c) };
  }

  // ── 時間粗估 ───────────────────────────────────────────────────────
  function estimate(c, hoursOverride) {
    let hours = null, basis;
    const dynamic = c.mode !== 'adam_only' && c.lbfgs_stop === 'dynamic';
    if (hoursOverride != null) { hours = hoursOverride; basis = '指定值（測試用）'; }
    else if (dynamic) basis = 'L-BFGS 動態停止輪數事先未知（實測曾跑 219、356 輪），一律視為可能超過';
    else if (c.mode === 'adam_only' || c.lbfgs_fixed_iters <= 50) {
      const row = GPU_TABLE.find(function (r) { return r.gpus === c.gpus; });
      hours = row ? row.hours : MEASURED_1GPU_H;
      basis = '以實測 Adam 500 / L-BFGS 50 的耗時為基準（Nano5，' + c.gpus + ' 顆 GPU）';
    } else basis = 'L-BFGS 固定輪數超過 50，超出實測範圍，視為可能超過';
    const risk = hours === null || hours >= HOURS_LIMIT;
    return { rough: true, hours: hours, basis: basis, exceeds_limit: risk,
      suggestion: risk ? '建議分成兩個作業：先跑 Adam，再以 lbfgs_only 從 Adam 檢查點跑 L-BFGS' : null };
  }

  // ── Slurm 範例腳本（依 job_multinode.sh 格式）─────────────────────────
  function slurmScript(c, runId) {
    return [
      '#!/bin/bash',
      '# 由地下影像重建平台產生的範例腳本，需依國網實際環境調整',
      '#SBATCH --job-name=pgnn_' + runId,
      '#SBATCH --account=<你的計畫帳號>',
      '#SBATCH --partition=normal',
      '#SBATCH --nodes=1',
      '#SBATCH --ntasks-per-node=1',
      '#SBATCH --cpus-per-task=8',
      '#SBATCH --gres=gpu:' + c.gpus,
      '#SBATCH --time=' + String(HOURS_LIMIT).padStart(2, '0') + ':00:00   # 申請時數，可依國網分區上限調高',
      '#SBATCH --output=pgnn_' + runId + '_%j.log',
      '',
      'module load miniconda3/24.11.1',
      'conda activate pgnn',
      'cd ~/pgnn_fwi',
      'ENGINE=' + c.engine_entry + '; RESEARCH=' + c.research_entry,
      'RUN_DIR=runs/' + runId + '            # 每個作業自己的輸出資料夾，不互相覆寫',
      '# 先比對程式雜湊（介面層與研究程式兩個檔合併計算），和版本登錄的基準不同就不執行',
      'test "$(sha256sum $ENGINE $RESEARCH | sha256sum | cut -d\' \' -f1)" = "' + String(c.code_sha256).replace('sha256:', '') + '" || exit 1',
      '# 設定檔由平台產生（版本、模式、輪數、收斂門檻、連續輪數、安全上限、seed、資料路徑）',
      'python $ENGINE --config $RUN_DIR/run_config.json --out $RUN_DIR',
      '# 每輪一行 JSON 寫到 $RUN_DIR/iterations.jsonl，平台讀這個檔案',
    ].join('\n');
  }

  // ── 送出（防重複、送出失敗與對帳）──────────────────────────────────────
  // scenario（Stub 國網的行為）：
  //   relChanges / losses / grads：L-BFGS 每輪的數值；failAt + failType（engine／oom）；timeoutAt
  //   submitFail: 'rejected'（排程系統明確拒絕）｜'no_response'（逾時沒回應）；actuallySubmitted：沒回應時其實有沒有送上去
  //   remoteCodeSha：國網上程式的實際雜湊；platformDown：執行期間平台中斷，結果留在國網
  // idemKey：必填。同一使用者、同一把 key 重送 → 回傳原作業，不重複建立；內容不同 → 409
  function submit(p, userId, input, scenario, idemKey) {
    if (!idemKey) return { ok: false, status: 400, errors: [{ code: 'IDEMPOTENCY_KEY_REQUIRED', msg: '送出必須帶 Idempotency-Key（每次按下送出產生一把）' }] };
    const ik = userId + '|' + idemKey, body = JSON.stringify(input);
    if (p.idem[ik]) {
      if (p.idem[ik].body !== body) return { ok: false, status: 409, errors: [{ code: 'IDEMPOTENCY_KEY_REUSED', msg: '同一把 key 已用於不同內容的送出' }] };
      return { ok: true, status: 200, replay: true, run: find(p.runs, p.idem[ik].runId) };
    }
    // 送出失敗後重送：原作業必須已對帳確認「國網上沒有這個作業」，否則可能在國網上跑兩份
    if (input.retry_of) {
      const prev = find(p.runs, input.retry_of);
      if (!prev) return { ok: false, status: 404, errors: [{ code: 'RUN_NOT_FOUND', msg: '找不到要重送的作業' }] };
      if (prev.status === 'submit_unknown') return { ok: false, status: 409, errors: [{ code: 'RECONCILE_REQUIRED', msg: prev.id + ' 送出結果不明，要先向國網查詢有沒有同名作業' }] };
      if (prev.status !== 'submit_failed') return { ok: false, status: 409, errors: [{ code: 'BAD_STATE', msg: prev.id + ' 不是送出失敗的作業，不能重送' }] };
    }
    const v = validate(p, userId, input);
    if (!v.ok) {
      const nf = v.errors.some(function (e) { return e.code === 'DATASET_NOT_FOUND' || e.code === 'VERSION_NOT_FOUND'; });
      const forbidden = v.errors.some(function (e) { return e.code === 'FORBIDDEN' || e.code === 'VERSION_NOT_AVAILABLE'; });
      const conflict = v.errors.some(function (e) { return e.code === 'RESUME_NOT_ALLOWED'; });
      return { ok: false, status: nf ? 404 : forbidden ? 403 : conflict ? 409 : 422, errors: v.errors };
    }
    p.seq += 1;
    const id = 'RUN-' + String(p.seq).padStart(3, '0');
    const c = v.config, sc = scenario || {};
    const ds = find(p.datasets, c.dataset_id);
    const run = {
      id: id, submitted_by: userId, config: c, status: 'queued', parent_run_id: input.parent_run_id || null, retry_of: input.retry_of || null,
      slurm_job_name: 'pgnn_' + id, slurm_job_id: null, host: 'Nano5', gpus: c.gpus, seed: c.seed,
      dataset_sha256: ds.sha256, code_sha256: sc.remoteCodeSha || c.code_sha256, packages: { torch: '2.x', deepwave: '未固定' },
      checkpoint: null, iterations: [], errors: [], timing: { adam_s: null, lbfgs_s: null, total_s: null },
      convergence_status: null, result: null, estimate: v.estimate, _sc: sc,
    };
    p.runs.push(run);
    p.idem[ik] = { body: body, runId: id };
    audit(p, userId, 'submit_run', id, null, 'queued');
    if (sc.submitFail === true || sc.submitFail === 'rejected') {   // 排程系統明確拒絕：確定沒有送上去
      run.status = 'submit_failed'; addError(run, 0, 'submit', '國網排程系統拒絕送出，作業未建立');
      audit(p, 'system', 'submit_failed', id, 'queued', 'submit_failed');
      return { ok: true, status: 201, run: run };
    }
    if (sc.submitFail === 'no_response') {   // 沒有回應：不知道有沒有送上去，先標為不明，等對帳
      if (sc.actuallySubmitted) p.slurm[run.slurm_job_name] = { job_id: String(370000 + p.seq), state: 'PENDING' };
      run.status = 'submit_unknown'; addError(run, 0, 'submit', '國網排程系統沒有回應，不確定作業是否已建立');
      audit(p, 'system', 'submit_unknown', id, 'queued', 'submit_unknown');
      return { ok: true, status: 201, run: run };
    }
    run.slurm_job_id = String(370000 + p.seq);
    p.slurm[run.slurm_job_name] = { job_id: run.slurm_job_id, state: 'RUNNING' };
    start(p, run, sc);
    return { ok: true, status: 201, run: run };
  }

  // 對帳：送出結果不明時，用作業名稱向國網查詢（sacct --name）；有就接回，沒有才算送出失敗
  function reconcileSubmit(p, runId) {
    const run = find(p.runs, runId);
    if (!run) return { ok: false, status: 404, code: 'RUN_NOT_FOUND', msg: '找不到作業' };
    if (run.status !== 'submit_unknown') return { ok: false, status: 409, code: 'BAD_STATE', msg: '只有送出結果不明的作業需要對帳' };
    const found = p.slurm[run.slurm_job_name];
    if (found) {
      run.slurm_job_id = found.job_id; run.errors.forEach(function (e) { if (e.type === 'submit') e.message += '（對帳後已接回）'; });
      audit(p, 'system', 'reconcile_found', run.id, 'submit_unknown', 'queued');
      run.status = 'queued'; start(p, run, run._sc);
      return { ok: true, status: 200, found: true, run: run };
    }
    run.status = 'submit_failed';
    audit(p, 'system', 'reconcile_not_found', run.id, 'submit_unknown', 'submit_failed');
    return { ok: true, status: 200, found: false, run: run };
  }

  // 開始執行；平台中斷時，國網照樣跑完，但結果暫存在國網端，等狀態同步
  function start(p, run, sc) {
    if (sc.remoteCodeSha && sc.remoteCodeSha !== run.config.code_sha256) {   // Slurm 腳本比對雜湊失敗，exit 1
      run.status = 'failed'; addError(run, 0, 'integrity', '國網上的程式雜湊和版本登錄的基準不同，作業在訓練前停止');
      audit(p, 'system', 'run_failed', run.id, 'queued', 'failed', 'integrity');
      p.slurm[run.slurm_job_name].state = 'FAILED';
      return;
    }
    if (!sc.platformDown) { execute(p, run, sc); p.slurm[run.slurm_job_name].state = slurmState(run); return; }
    const n = p.audit.length, snap = JSON.parse(JSON.stringify(run));
    execute(p, snap, sc); p.audit.length = n; p.clock = p.audit.length ? p.audit[p.audit.length - 1].seq : 0;
    p.remote[run.slurm_job_id] = snap; p.slurm[run.slurm_job_name].state = slurmState(snap);
    run.status = 'running';   // 平台這邊只知道「執行中」
  }
  function slurmState(r) { return r.status === 'completed' ? 'COMPLETED' : r.status === 'interrupted' ? 'TIMEOUT' : r.status === 'failed' ? 'FAILED' : 'RUNNING'; }

  // 狀態同步（定期執行）：平台恢復後，向國網查詢仍顯示執行中的作業，國網已結束就讀回輸出資料夾的紀錄
  function syncStatus(p) {
    const changed = [];
    p.runs.forEach(function (run) {
      if (run.status !== 'running' || !run.slurm_job_id) return;
      const st = p.slurm[run.slurm_job_name] && p.slurm[run.slurm_job_name].state;
      const snap = p.remote[run.slurm_job_id];
      if (!snap || st === 'RUNNING' || st === 'PENDING') return;
      ['status', 'iterations', 'errors', 'timing', 'convergence_status', 'result', 'checkpoint'].forEach(function (k) { run[k] = snap[k]; });
      delete p.remote[run.slurm_job_id];
      audit(p, 'system', 'sync_status', run.id, 'running', run.status, '國網狀態 ' + st);
      changed.push(run.id);
    });
    return { ok: true, synced: changed };
  }

  function execute(p, run, sc) {
    const c = run.config;
    run.status = 'running';
    let adamDone = 0, t = 0;
    // Adam 階段（只記錄每輪，Mock 以每輪 20 秒計）
    if (c.mode !== 'lbfgs_only') {
      for (let i = 1; i <= c.adam_iters; i++) {
        t += 20; adamDone = i;
        run.iterations.push({ run_id: run.id, phase: 'Adam', iter: i, loss: null, rel_change: null, streak: null, duration_s: 20 });
      }
      run.timing.adam_s = t;
      run.checkpoint = 'runs/' + run.id + '/adam_checkpoint';
    }
    if (c.mode === 'adam_only') { finish(p, run, 'converged_adam_only', t); return; }

    // L-BFGS 階段：逐輪紀錄；出錯那一輪不算已完成輪數，另記錯誤事件（修正 D-W13-01）
    // 與 run_marmousi_pinn.py 相同：rel_change = |L(k-1) - L(k)| / max(|L(k-1)|, 1)，第一輪沒有前一輪可比，記為無限大
    const base = sc.relChanges || defaultRelChanges();
    const rel = sc.losses ? relFromLosses(sc.losses) : [Infinity].concat(base.length > 1 ? base.slice(1) : base);
    const grads = sc.grads || [];
    const cap = c.lbfgs_stop === 'fixed' ? c.lbfgs_fixed_iters : c.safety_cap;
    let streak = 0, lt = 0;
    for (let k = 1; k <= cap; k++) {
      if (sc.timeoutAt === k) { run.status = 'interrupted'; addError(run, k, 'timeout', '超過作業申請時數'); closeTiming(run, t, lt);
        audit(p, 'system', 'run_interrupted', run.id, 'running', 'interrupted', 'timeout'); return; }
      const lossK = sc.losses ? sc.losses[Math.min(k - 1, sc.losses.length - 1)] : null;
      // NaN 檢查：修改後的研究程式在損失出現 NaN 時停止（原程式不會停，會一路跑到安全上限）
      const nanNow = (sc.failAt === k && sc.failType === 'nan') || (sc.losses && (lossK === null || Number.isNaN(lossK)));
      if (sc.failAt === k || nanNow) {
        const ft = nanNow ? 'nan' : sc.failType === 'oom' ? 'oom' : 'engine';
        addError(run, k, ft, ft === 'nan' ? '損失為 NaN，停止執行' : ft === 'oom' ? 'GPU 記憶體不足' : 'deepwave 引擎回傳錯誤');
        run.status = 'failed'; closeTiming(run, t, lt);
        audit(p, 'system', 'run_failed', run.id, 'running', 'failed', ft); return;
      }
      const r = rel[Math.min(k - 1, rel.length - 1)];
      const g = grads.length ? grads[Math.min(k - 1, grads.length - 1)] : 1e4;
      if (c.lbfgs_stop === 'dynamic') streak = r <= c.ftol ? streak + 1 : 0;   // 「低於門檻」包含等於
      lt += 60;
      run.iterations.push({ run_id: run.id, phase: 'L-BFGS', iter: k, loss: lossK,
        rel_change: r, streak: streak, grad_max: g, duration_s: 60 });
      if (c.lbfgs_stop === 'dynamic' && streak >= c.patience) { run.convergence_status = 'converged'; closeTiming(run, t, lt); finish(p, run, 'converged', t + lt); return; }
      if (c.lbfgs_stop === 'dynamic' && g <= c.gtol) { run.convergence_status = 'converged_gtol'; closeTiming(run, t, lt); finish(p, run, 'converged_gtol', t + lt); return; }
    }
    run.convergence_status = c.lbfgs_stop === 'fixed' ? 'fixed_iterations' : 'stopped_at_cap';
    closeTiming(run, t, lt); finish(p, run, run.convergence_status, t + lt);
  }
  function relFromLosses(L) { return L.map(function (x, i) { return i === 0 ? Infinity : x === null || L[i - 1] === null ? NaN : Math.abs(L[i - 1] - x) / Math.max(Math.abs(L[i - 1]), 1); }); }
  // 停止判斷（供與 Python 原程式比對）：回傳停止輪數與原因 ftol／gtol／cap
  function judgeStop(losses, grads, cfg) {
    const p = createPlatform(); cfg = cfg || {};
    const adv = { mode: 'lbfgs_only' };
    if (cfg.patience != null) adv.patience = cfg.patience;
    if (cfg.safety_cap != null) adv.safety_cap = cfg.safety_cap;
    if (cfg.ftol != null) adv.ftol = cfg.ftol;
    const r = submit(p, 'u-maintainer', { dataset_id: 'DS-MARMOUSI-CROP', version_id: 'PGNN-v1', gpus: 1, advanced: adv }, { losses: losses, grads: grads }, 'judge').run;
    const m = { converged: 'ftol', converged_gtol: 'gtol', stopped_at_cap: 'cap' };
    if (r.status === 'failed' && r.errors[0] && r.errors[0].type === 'nan') return { stop_round: r.errors[0].iter, reason: 'nan' };
    return { stop_round: completedRounds(r), reason: m[r.convergence_status] || r.convergence_status };
  }
  // 平台端核對：用逐輪紀錄重算連續達標輪數與停止原因，確認國網回報的結果前後一致
  // 平台端核對：用逐輪紀錄重算相對變化（有 loss 時）、連續達標輪數與停止原因，確認國網回報的結果前後一致
  function verifyRun(run) {
    const lb = run.iterations.filter(function (x) { return x.phase === 'L-BFGS'; });
    const c = run.config; let s = 0, firstHit = null; const issues = [];
    lb.forEach(function (x, i) {
      const rc = x.rel_change == null ? Infinity : x.rel_change;   // JSON 沒有無限大，傳輸後第一輪會變成 null
      if (x.iter !== i + 1) issues.push('第 ' + (i + 1) + ' 筆紀錄的輪數是 ' + x.iter + '，紀錄不連續');
      if (x.loss != null) {
        const prev = i === 0 ? null : lb[i - 1].loss;
        const r = prev == null ? Infinity : Math.abs(prev - x.loss) / Math.max(Math.abs(prev), 1);
        if (!(r === rc || Math.abs(r - rc) <= 1e-12)) issues.push('第 ' + x.iter + ' 輪相對變化和 loss 重算的結果不符');
      }
      if (c.lbfgs_stop === 'dynamic') {
        s = rc <= c.ftol ? s + 1 : 0;
        if (s !== x.streak) issues.push('第 ' + x.iter + ' 輪連續達標輪數不符');
        if (firstHit === null && (s >= c.patience || x.grad_max <= c.gtol)) firstHit = x.iter;
      }
    });
    const last = lb[lb.length - 1];
    if (run.status === 'completed' && c.lbfgs_stop === 'dynamic') {
      const cs = run.convergence_status;
      if (cs === 'converged' && !(last && last.streak >= c.patience)) issues.push('回報已收斂，但最後一輪連續達標輪數不足');
      if (cs === 'converged_gtol' && !(last && last.grad_max <= c.gtol)) issues.push('回報梯度門檻，但最後一輪梯度不符');
      if (cs === 'stopped_at_cap' && lb.length !== c.safety_cap) issues.push('回報達上限，但輪數不等於安全上限');
      if (firstHit !== null && last && last.iter !== firstHit) issues.push('第 ' + firstHit + ' 輪就已達停止條件，卻跑到第 ' + last.iter + ' 輪');
    }
    return { consistent: issues.length === 0, issues: issues, rounds: lb.length };
  }
  function defaultRelChanges() { const a = []; for (let i = 0; i < 30; i++) a.push(i < 12 ? 5e-3 : 8e-4); return a; }
  function addError(run, iter, type, msg) { run.errors.push({ run_id: run.id, iter: iter, type: type, message: msg }); }
  function closeTiming(run, t, lt) { run.timing.lbfgs_s = lt; run.timing.total_s = t + lt; }
  function finish(p, run, conv, total) {
    run.status = 'completed';
    if (!run.convergence_status) run.convergence_status = conv;
    const ds = find(p.datasets, run.config.dataset_id);
    run.result = { run_id: run.id, status: ds.has_truth ? 'benchmark' : 'pending',
      label: ds.has_truth ? '基準測試結果（不進入採用流程）' : '待確認，不得作為定論',
      mae_mps: ds.has_truth ? mockMae(run) : null };   // 有真值才能算 MAE；Mock 的數值為示意
    audit(p, 'system', 'finish_run', run.id, 'running', 'completed');
  }
  function mockMae(run) { return Math.round((118 + (run.seq || 0) + completedRounds(run) * 0.1) * 10) / 10; }
  // BR-09：能當作確立證據的基準測試——版本指定的基準資料集、預設參數、沒有覆寫、正常收斂、程式雜湊等於版本目前的基準
  function isBenchmarkEvidence(p, v, r) {
    return r.config.version_id === v.id && r.status === 'completed' && !!r.result && r.result.status === 'benchmark' &&
      r.config.dataset_id === v.benchmark_dataset && r.config.overrides.length === 0 &&
      (r.convergence_status === 'converged' || r.convergence_status === 'converged_gtol') && r.code_sha256 === v.code_sha256;
  }
  function benchmarkEvidence(p, versionId) {
    const v = find(p.versions, versionId);
    return v ? p.runs.filter(function (r) { return isBenchmarkEvidence(p, v, r); }) : [];
  }
  function completedRounds(run, phase) { phase = phase || 'L-BFGS'; return run.iterations.filter(function (x) { return x.phase === phase; }).length; }

  // ── 複核（版本或真實資料結果）─────────────────────────────────────────
  function review(p, reviewerId, target, decision, reason) {
    const u = USERS[reviewerId];
    if (!hasRole(u, 'expert')) return { ok: false, status: 403, code: 'FORBIDDEN', msg: '只有地球物理專家可以複核' };
    if (!reason || !reason.trim()) return { ok: false, status: 422, code: 'REASON_REQUIRED', msg: '採用或退回都必須寫理由' };
    if (['approve', 'reject'].indexOf(decision) < 0) return { ok: false, status: 422, code: 'BAD_DECISION', msg: '決定只能是採用或退回' };
    if (target.type === 'version') {
      const v = find(p.versions, target.id);
      if (!v) return { ok: false, status: 404, code: 'VERSION_NOT_FOUND', msg: '找不到版本' };
      if (v.registered_by === reviewerId) return { ok: false, status: 403, code: 'SELF_REVIEW', msg: '不能複核自己登錄的版本' };
      if (v.status !== 'validating') return { ok: false, status: 409, code: 'BAD_STATE', msg: '只有驗證中的版本可以複核' };
      const hasBench = benchmarkEvidence(p, v.id).length > 0;
      if (decision === 'approve' && !hasBench) return { ok: false, status: 422, code: 'NO_BENCHMARK', msg: v.id + ' 還沒有用基準資料集、預設參數完成的基準測試結果，不能確立' };
      const from = v.status; v.status = decision === 'approve' ? 'established' : 'draft';
      audit(p, reviewerId, 'review_version', v.id, from, v.status, reason);
    } else {
      const run = find(p.runs, target.id);
      if (!run) return { ok: false, status: 404, code: 'RUN_NOT_FOUND', msg: '找不到作業' };
      if (run.submitted_by === reviewerId) return { ok: false, status: 403, code: 'SELF_REVIEW', msg: '不能複核自己送出的結果' };
      if (!run.result || run.result.status !== 'pending') return { ok: false, status: 409, code: 'BAD_STATE', msg: '只有待確認的結果可以複核' };
      run.result.status = decision === 'approve' ? 'adopted' : 'rejected';
      audit(p, reviewerId, 'review_result', run.id, 'pending', run.result.status, reason);
    }
    const rec = { id: 'REV-' + p.reviews.length, target_type: target.type, target_id: target.id,
      reviewer: reviewerId, decision: decision, reason: reason, attachments: target.attachments || [] };
    p.reviews.push(rec);
    return { ok: true, record: rec };
  }

  // ── 資料集登錄（研究使用者可登錄自己的資料，只登記路徑與雜湊）─────────────
  function registerDataset(p, userId, d) {
    const u = USERS[userId], errs = [];
    if (!hasRole(u, 'research_user')) return { ok: false, status: 403, errors: [{ code: 'FORBIDDEN', msg: '只有研究使用者可以登錄資料集' }] };
    if (!d || !d.id) errs.push({ code: 'VALIDATION_FAILED', msg: '缺少資料集編號' });
    else if (find(p.datasets, d.id)) return { ok: false, status: 409, errors: [{ code: 'DUPLICATE', msg: '資料集編號已存在' }] };
    if (!d || ['synthetic', 'real'].indexOf(d.type) < 0) errs.push({ code: 'VALIDATION_FAILED', msg: '類型只能是合成或真實' });
    if (d && d.type === 'real' && d.has_truth) errs.push({ code: 'VALIDATION_FAILED', msg: '真實資料沒有真值' });
    if (!d || !d.path) errs.push({ code: 'VALIDATION_FAILED', msg: '缺少資料路徑' });
    if (!d || !/^sha256:\S+$/.test(d.sha256 || '')) errs.push({ code: 'VALIDATION_FAILED', msg: '缺少資料檔雜湊（sha256:…）' });
    const cd = (d && d.conditions) || {};
    if (cd.n_shots != null && !(Number.isInteger(cd.n_shots) && cd.n_shots > 0)) errs.push({ code: 'VALIDATION_FAILED', msg: '炮數必須是正整數' });
    if (cd.grid != null && !/^\d+x\d+$/.test(cd.grid)) errs.push({ code: 'VALIDATION_FAILED', msg: '網格格式為「列x行」，例如 116x227' });
    if (!GEO[cd.geometry]) errs.push({ code: 'VALIDATION_FAILED', msg: '接收器幾何不在支援清單' });
    if (errs.length) return { ok: false, status: 422, errors: errs };
    const ds = { id: d.id, name: d.name || d.id, type: d.type, has_truth: !!d.has_truth, owner: userId, path: d.path, sha256: d.sha256,
      conditions: { n_shots: cd.n_shots == null ? null : cd.n_shots, grid: cd.grid == null ? null : cd.grid, geometry: cd.geometry } };
    p.datasets.push(ds); audit(p, userId, 'register_dataset', ds.id, null, 'registered');
    return { ok: true, status: 201, dataset: ds };
  }

  // ── 模型版本登錄與狀態變更（模型維護者）────────────────────────────────
  function registerVersion(p, userId, v) {
    if (!hasRole(USERS[userId], 'maintainer')) return { ok: false, status: 403, errors: [{ code: 'FORBIDDEN', msg: '只有模型維護者可以登錄版本' }] };
    if (!v || !v.id || find(p.versions, v.id)) return { ok: false, status: 409, errors: [{ code: 'DUPLICATE', msg: '版本編號缺少或已存在' }] };
    const d = v.defaults || {}, errs = [];
    if (!(d.ftol > 0)) errs.push({ code: 'VALIDATION_FAILED', msg: '收斂門檻必須大於 0' });
    if (!(Number.isInteger(d.patience) && d.patience > 0)) errs.push({ code: 'VALIDATION_FAILED', msg: '連續輪數必須是正整數' });
    if (!(d.safety_cap > d.patience)) errs.push({ code: 'VALIDATION_FAILED', msg: '安全上限必須大於連續輪數' });
    if (!v.applicable) errs.push({ code: 'VALIDATION_FAILED', msg: '缺少適用條件' });
    if (!/^sha256:\S+$/.test(v.code_sha256 || '')) errs.push({ code: 'VALIDATION_FAILED', msg: '缺少程式雜湊基準（sha256:…）' });
    const bd = find(p.datasets, v.benchmark_dataset || '');
    if (!bd || !bd.has_truth) errs.push({ code: 'VALIDATION_FAILED', msg: '基準資料集必須是已登錄、有真值的資料集' });
    if (errs.length) return { ok: false, status: 422, errors: errs };
    const nv = { id: v.id, model_type: v.model_type || 'PGNN', status: 'draft', registered_by: userId, description: v.description || '',
      defaults: Object.assign({ gtol: 1e-5 }, d), applicable: v.applicable, established_note: null,
      revision: 'r1', code_sha256: v.code_sha256, benchmark_dataset: v.benchmark_dataset };
    p.versions.push(nv); audit(p, userId, 'register_version', nv.id, null, 'draft');
    return { ok: true, status: 201, version: nv };
  }
  function changeVersionStatus(p, userId, id, to, reason) {
    const v = find(p.versions, id);
    if (!hasRole(USERS[userId], 'maintainer')) return { ok: false, status: 403, code: 'FORBIDDEN', msg: '只有模型維護者可以變更版本狀態' };
    if (!v) return { ok: false, status: 404, code: 'VERSION_NOT_FOUND', msg: '找不到版本' };
    const allowed = { validating: ['draft'], retired: ['validating', 'established'] };
    if (!allowed[to] || allowed[to].indexOf(v.status) < 0) return { ok: false, status: 409, code: 'BAD_STATE', msg: v.status + ' 不能轉為 ' + to + '（確立只能經專家複核）' };
    if (to === 'retired' && !(reason && reason.trim())) return { ok: false, status: 422, code: 'REASON_REQUIRED', msg: '停用必須寫理由' };
    const from = v.status; v.status = to; audit(p, userId, 'change_version_status', id, from, to, reason);
    return { ok: true, status: 200, version: v };
  }

  // ── 比較：標出設定差異 ─────────────────────────────────────────────
  function compare(a, b) {
    const fields = ['dataset_id', 'version_id', 'mode', 'adam_iters', 'lbfgs_stop', 'ftol', 'patience', 'safety_cap', 'gpus', 'seed'];
    const diffs = fields.filter(function (f) { return a.config[f] !== b.config[f]; })
      .map(function (f) { return { field: f, a: a.config[f], b: b.config[f] }; });
    ['host', 'code_sha256', 'dataset_sha256'].forEach(function (f) { if (a[f] !== b[f]) diffs.push({ field: f, a: a[f], b: b[f] }); });
    Object.keys(Object.assign({}, a.packages, b.packages)).forEach(function (k) {
      if ((a.packages || {})[k] !== (b.packages || {})[k]) diffs.push({ field: 'packages.' + k, a: (a.packages || {})[k], b: (b.packages || {})[k] }); });
    return { same_conditions: diffs.length === 0, diffs: diffs,
      note: diffs.length === 0 ? '設定相同；差異可能來自非決定性（研究中三組 Adam 300 實驗在 Adam 階段結束時曾差 31 m/s）' : '兩次執行條件不同，不能視為同條件重複' };
  }

  return { USERS: USERS, STANDARD: STANDARD, GPU_TABLE: GPU_TABLE, HOURS_LIMIT: HOURS_LIMIT,
    createPlatform: createPlatform, validate: validate, estimate: estimate, slurmScript: slurmScript,
    submit: submit, review: review, compare: compare, completedRounds: completedRounds, buildConfig: buildConfig,
    registerDataset: registerDataset, registerVersion: registerVersion, changeVersionStatus: changeVersionStatus,
    judgeStop: judgeStop, verifyRun: verifyRun, relFromLosses: relFromLosses,
    reconcileSubmit: reconcileSubmit, syncStatus: syncStatus, benchmarkEvidence: benchmarkEvidence };
});
