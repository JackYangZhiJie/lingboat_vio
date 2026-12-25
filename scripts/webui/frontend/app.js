const TITLES = { dash: "总览与体检", data: "1. 数据与分片", train: "2. 训练管理", check: "3. GT vs 教师校验", infer: "4. 推理与评测", cfg: "参数配置" };
const $ = id => document.getElementById(id), v = id => $(id).value.trim(), ck = id => $(id).checked;
const esc = s => String(s || "").replace(/[&<>"']/g, m => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
let selJobId = null, lastCmd = "", logSince = 0, toastT = null, conH = Math.max(180, Math.min(window.innerHeight * .8, +(localStorage.getItem("vo_con_h") || 360)));

let stageItems = [], stageSel = new Set(), shardRows = [], knownTestSources = [], testSourceGt = {}, frameSources = [];
const PARAM_BUILDERS = {
  stage_extract: () => ({ dataset: v("st-ds"), only: stageSel.size ? [...stageSel] : v("st-only"), overwrite: ck("st-ov"), no_test_sources: ck("st-notest"), dry_run: ck("st-dry") }),
  manage_convert: () => ({ dataset: "all", no_split: ck("mf-nosplit"), dry_run: ck("ct-dry") }),
  convert_tartan: () => ({ seq_dir: v("ct-dir"), seq: v("ct-seq"), frames_per_shard: v("ct-fps"), overwrite: ck("ct-ov"), dry_run: ck("ct-dry") }),
  extract_frames_ds: () => ({ dataset: v("tf-ds"), src: v("tf-src"), seq: v("tf-seq"), overwrite: ck("tf-ow") }),
  prepare_teacher: () => ({ seq: v("tf-seq"), conda_env: v("tf-env"), known_distance: v("tf-kd"), split_over: v("tf-so"), split_part_size: v("tf-sp"), segment_overlap: v("tf-ov"), no_manifest: ck("tf-nomf"), skip_teacher: ck("tf-skipt"), overwrite: ck("tf-ow"), dry_run: ck("tf-dry") }),
  stitch_teacher: () => ({ prefix: v("tf-seq"), overlap: v("tf-ov"), gt_reference: v("tf-gt"), anchor_to_gt: ck("tf-anc"), smooth_window: 0 }),
  manage_rebuild: () => ({ val_ratio: v("mf-val"), no_split: ck("mf-nosplit") }),
  build_manifest: () => ({ val_ratio: v("mf-val"), pattern: v("mf-pat") }),
  train_distill: () => ({ stage: v("tr-stage"), resume: v("tr-resume") }),
  check_train_status: () => ({ stage: v("tr-stage"), eval_val: false }),
  diagnose_bottleneck: () => ({ stage: v("tr-stage") }),
  check_teacher_gt: () => ({ seq: v("ck-seq"), report_name: v("ck-name"), sample: v("ck-sample"), gt_dir: v("ck-gtdir"), prefer: v("ck-prefer") }),
  render_report: () => ({ chart_lang: v("rr-lang") }),
  video_odom: () => ({ video: v("vo-vid"), ckpt: v("vo-ckpt"), source: v("vo-src"), mode: v("vo-mode"), fps: v("vo-fps"), max_segment_frames: v("vo-ms"), t_base_cam: ck("vo-base"), keyframe_gating: ck("vo-kfg"), overwrite: ck("vo-ov"), dry_run: ck("vo-dry") }),
  auto_odom: () => ({ video: v("vo-vid"), ckpt: v("vo-ckpt"), fps: v("vo-fps"), max_segment_frames: v("vo-ms"), t_base_cam: ck("vo-base"), keyframe_gating: ck("vo-kfg"), skip_teacher: ck("vo-skipt"), overwrite: ck("vo-ov"), dry_run: ck("vo-dry"), whole: true }),
  plot_gt: () => ({ source: v("pr-src") }),
  plot_model: () => ({ source: v("pr-src"), ckpt: v("pr-ckpt"), rerun: ck("pr-rerun") }),
  plot_route: () => ({ source: v("pr-src"), ckpt: v("pr-ckpt"), teacher: v("pr-teacher") }),
  eval_se3: () => ({ pred_npz: v("ev-pred"), gt_npz: v("ev-gt") }),
};
function renderFrameSourceOpts() {
  const ds = v("tf-ds") || "tartanground";
  const list = frameSources.filter(x => x.dataset === ds);
  const prevSrc = v("tf-src");
  $("tf-src-pick").innerHTML = `<option value="">-- 请选择已解压的序列（共 ${list.length} 项）--</option>` + list.map((x, idx) => `<option value="${idx}">${esc(x.label)}</option>`).join("");
  const hit = list.findIndex(x => x.src === prevSrc);
  if (hit >= 0) $("tf-src-pick").value = String(hit);
}
function pickFrameSource() {
  const ds = v("tf-ds") || "tartanground";
  const list = frameSources.filter(x => x.dataset === ds);
  const idx = $("tf-src-pick").value;
  const item = idx === "" ? null : list[+idx];
  if (!item) return;
  $("tf-src").value = item.src;
  $("tf-seq").value = item.seq;
  $("tf-test").value = item.test_source || "";
  $("tf-gt").value = item.gt_ref || (item.test_source ? `datasets/test/${item.test_source}/gt/trajectory.npz` : "");
  updateTeacherGtHint();
  toast("已填入序列：" + item.label, "ok");
}
function updateTeacherGtHint() {
  const ts = v("tf-test");
  const box = $("tf-gt-hint");
  if (!ts) { box.innerHTML = ""; return; }
  box.innerHTML = testSourceGt[ts]
    ? ""
    : `<div class="alert a-warn" style="margin:6px 0 0">测试源 <code>${esc(ts)}</code> 尚未生成 <code>gt/trajectory.npz</code>，请先点击上方右侧 <b>「导出 GT」</b>（完成后会自动刷新状态）。</div>`;
}
function runExportTeacherGt() {
  const ts = v("tf-test");
  if (!ts) return toast("请先在「⑤ 对比测试源」里选择一个测试源", "err");
  run("plot_gt", { source: ts });
}
function onPickTeacherTest() {
  const ts = v("tf-test");
  $("tf-gt").value = ts ? `datasets/test/${ts}/gt/trajectory.npz` : "";
  updateTeacherGtHint();
}
async function runTeacherRoute() {
  const src = v("tf-test") || v("pr-src");
  const ckpt = v("pr-ckpt") || v("vo-ckpt");
  const seq = v("tf-seq");
  if (!src) return toast("请先在「C. 对比测试源」里选择一个测试源", "err");
  let teacher = "";
  if (seq) {
    const anchored = `data/processed/${seq}_anchored.npz`;
    const raw = `data/processed/${seq}.npz`;
    try {
      const s = await api("/api/status");
      teacher = (s.shards || []).includes(anchored) ? anchored : raw;
    } catch (_) {
      teacher = raw;
    }
  }
  run("plot_route", { source: src, ckpt, teacher });
}

async function loadStageItems() {
  try {
    const d = await api(`/api/stage/items?dataset=${encodeURIComponent(v("st-ds") || "all")}`);
    stageItems = d.items || [];
    stageSel = new Set([...stageSel].filter(k => stageItems.some(i => i.key === k)));
    renderStageItems();
  } catch (e) { toast("加载未解压列表失败: " + e.message, "err"); }
}
function renderStageItems() {
  const kw = v("st-only").toLowerCase();
  const shown = stageItems.filter(i => !kw || `${i.dataset}/${i.key}`.toLowerCase().includes(kw));
  const pending = stageItems.filter(i => !i.extracted).length;
  $("st-summary").textContent = `共 ${stageItems.length} 项 · 未解压 ${pending} 项 · 已勾选 ${stageSel.size} 项`;
  $("st-items").innerHTML = shown.length ? shown.map(i => { const idx = stageItems.indexOf(i); return `<li><label class="chk" style="flex:1;min-width:0"><input type="checkbox" ${stageSel.has(i.key) ? "checked" : ""} onchange="toggleStage(${idx},this.checked)"><code style="overflow:hidden;text-overflow:ellipsis">${esc(i.dataset)} / ${esc(i.key)}</code></label><span class="badge ${i.extracted ? "st-done" : "st-warn"}">${i.extracted ? "已解压" : "未解压"}</span></li>`; }).join("") : `<li class="empty">无匹配项（可先确认 datasets/download 中已有压缩包）</li>`;
}
function toggleStage(idx, on) { const item = stageItems[idx]; if (!item) return; on ? stageSel.add(item.key) : stageSel.delete(item.key); renderStageItems(); }
function selStage(pendingOnly) {
  stageSel = new Set(pendingOnly ? stageItems.filter(i => !i.extracted).map(i => i.key) : []);
  renderStageItems();
}
function runStageSelected() {
  if (!stageSel.size && !v("st-only")) return toast("请先勾选要解压的序列（或点「解压全部未解压」）", "err");
  run("stage_extract");
}

async function loadShardItems() {
  try {
    const d = await api("/api/shards/items?dataset=all");
    shardRows = d.items || [];
    const badgeCls = { ok: "st-done", missing: "st-failed", broken: "st-failed", stale: "st-warn", holdout: "st-running", manual: "st-stopped" };
    $("ms-items").innerHTML = shardRows.length ? shardRows.map((r, idx) => `<li style="cursor:${r.source ? "pointer" : "default"}" onclick="pickShard(${idx})"><code style="overflow:hidden;text-overflow:ellipsis">${esc(r.dataset)} / ${esc(r.key)}</code><span class="badge ${badgeCls[r.state] || "st-stopped"}">${esc(r.state)}${r.n_parts > 1 ? ` · ${r.n_parts}片` : ""}</span></li>`).join("") : `<li class="empty">暂无可用序列</li>`;
  } catch (e) { toast("加载分片状态失败: " + e.message, "err"); }
}
function pickShard(idx) {
  const r = shardRows[idx];
  if (!r || !r.source) return;
  $("ct-dir").value = r.source;
  $("ct-seq").value = r.shard_name;
  if (r.dataset === "tartanground" || r.dataset === "grandtour") {
    $("tf-ds").value = r.dataset;
    renderFrameSourceOpts();
    const match = frameSources.find(x => x.dataset === r.dataset && x.label === r.key);
    if (match) {
      const list = frameSources.filter(x => x.dataset === r.dataset);
      $("tf-src-pick").value = String(list.indexOf(match));
      pickFrameSource();
      return;
    }
    $("tf-src").value = r.source.replace(/\/$/, "") + (r.dataset === "tartanground" ? "/image_lcam_front" : "/images/hdr_front");
    $("tf-seq").value = r.dataset === "tartanground" ? r.shard_name + "_teacher" : r.shard_name;
  }
  toast("已填入表单：" + r.shard_name, "ok");
}

function toast(msg, k = "") { const el = $("toast"); el.textContent = msg; el.className = "toast show " + k; clearTimeout(toastT); toastT = setTimeout(() => el.className = "toast", 2200); }
function copyText(t) { t ? navigator.clipboard?.writeText(t).then(() => toast("已复制", "ok")).catch(() => toast("复制失败")) : toast("暂无内容"); }
async function loadTrainAcceptance(notify) {
  const stage = v("tr-stage") || "stage1";
  const badgeCls = { SUCCESS: "st-done", USABLE: "st-done", MINIMAL: "st-warn", PENDING: "st-running", FAIL: "st-failed", ROLLBACK: "st-failed" };
  const alertCls = { SUCCESS: "a-ok", USABLE: "a-ok", MINIMAL: "a-warn", PENDING: "a-info", FAIL: "a-warn", ROLLBACK: "a-err" };
  const lbl = { SUCCESS: "训练成功", USABLE: "正常可用", MINIMAL: "最低可用", PENDING: "待评测", FAIL: "未达标", ROLLBACK: "需回滚" };
  try {
    const d = await api(`/api/train/status?stage=${encodeURIComponent(stage)}`);
    $("ta-badge").className = "badge " + (badgeCls[d.level] || "st-stopped");
    $("ta-badge").textContent = `${d.label} (${d.level})`;
    $("ta-action").className = "alert " + (alertCls[d.level] || "a-info");
    $("ta-action").innerHTML = `<strong>建议：</strong>${esc(d.action)}`;
    $("ta-rows").innerHTML = (d.checks || []).map(c => {
      const val = (c.value === null || c.value === undefined) ? "—" : esc(c.value);
      return `<tr style="border-bottom:1px solid #f1f5f9"><td style="padding:7px 8px;font-weight:600">${esc(c.label)}</td><td style="padding:7px 8px;font-family:ui-monospace,Consolas,monospace">${val}</td><td style="padding:7px 8px;color:var(--muted)">${esc(c.target)}</td><td style="padding:7px 8px"><span class="badge ${badgeCls[c.status] || "st-stopped"}">${esc(lbl[c.status] || c.status)}</span></td></tr>`;
    }).join("");
    const mf = d.manifests || {};
    const lg = d.log || {};
    const si = d.step_info || {};
    const m = d.metrics || {};
    const parts = [`阶段：${d.stage}`];
    if (si.current_step !== null && si.current_step !== undefined) {
      parts.push(`当前步数：${Number(si.current_step).toLocaleString()}${si.total_steps ? ` / ${Number(si.total_steps).toLocaleString()}` : ""}`);
    }
    if (si.best_step !== null && si.best_step !== undefined) {
      parts.push(`best.pt：${Number(si.best_step).toLocaleString()}${si.steps_behind_best > 0 ? `（落后 ${Number(si.steps_behind_best).toLocaleString()} 步）` : ""}`);
    }
    if (si.latest_step_file) parts.push(`最新存档：${si.latest_step_file}`);
    parts.push(`清单 train=${mf.train ?? 0} / val=${mf.val ?? 0}`);
    if (m.length_ratio !== null && m.length_ratio !== undefined) parts.push(`length_ratio=${m.length_ratio}`);
    if (d.metric_source) parts.push(`评测源：${d.metric_source}${d.eval_stale ? "（已过期）" : ""}`);
    if (lg.val_count) parts.push(`best_val=${lg.best_val_loss} @ ${lg.best_val_step}（未创新低 ${lg.checks_since_best} 次）`);
    $("ta-meta").textContent = parts.join(" · ");
    $("ta-reasons").innerHTML = (d.reasons || []).length
      ? `<div class="alert a-warn" style="margin:0 0 10px">${d.reasons.map(r => `• ${esc(r)}`).join("<br>")}</div>`
      : "";
    if (notify) toast(`验收判定已更新：${d.label}`, "ok");
  } catch (e) {
    if (notify) toast("验收检查失败: " + e.message, "err");
  }
}
function switchTab(n) { document.querySelectorAll(".nav").forEach(x => x.classList.toggle("active", x.dataset.tab === n)); document.querySelectorAll(".tab").forEach(x => x.classList.toggle("active", x.id === "tab-" + n)); $("page-title").textContent = TITLES[n] || n; if (n === "train") loadTrainAcceptance(); }
document.querySelectorAll(".nav").forEach(b => b.onclick = () => switchTab(b.dataset.tab));

function setConH(h) { conH = Math.max(150, Math.min(Math.round(window.innerHeight * .84), Math.round(h))); $("console").style.height = conH + "px"; localStorage.setItem("vo_con_h", conH); }
function openConsole() { $("console").classList.remove("collapsed"); $("console").style.height = conH + "px"; }
function toggleConsole() { $("console").classList.contains("collapsed") ? openConsole() : $("console").classList.add("collapsed"); }
function toggleMax() { openConsole(); const maxH = Math.round(window.innerHeight * .76); const isMax = conH >= maxH - 20; setConH(isMax ? 360 : maxH); $("btn-max").textContent = isMax ? "大屏" : "还原"; }
// Drag handle for resizing bottom console
(() => {
  const bar = $("con-resizer"); let startY = 0, startH = 0, drag = false;
  bar.onmousedown = e => { drag = true; startY = e.clientY; startH = $("console").getBoundingClientRect().height; bar.classList.add("dragging"); document.body.style.cursor = "ns-resize"; e.preventDefault(); };
  bar.ondblclick = toggleMax;
  window.addEventListener("mousemove", e => { if (!drag) return; setConH(startH + (startY - e.clientY)); });
  window.addEventListener("mouseup", () => { if (!drag) return; drag = false; bar.classList.remove("dragging"); document.body.style.cursor = ""; });
})();

async function api(url, opt) { const r = await fetch(url, opt); const d = await r.json(); if (!r.ok) throw new Error(d.error || ("HTTP " + r.status)); return d; }
const post = (url, body) => api(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
const setDL = (id, arr) => $(id).innerHTML = (arr || []).map(x => `<option value="${esc(x)}">`).join("");
const setTeacherDL = (groups, names) => {
  const items = (groups && groups.length)
    ? groups.map(g => {
      if (g.parts > 0) {
        const extra = g.has_full ? " · 另有整段" : "";
        return `<option value="${esc(g.name)}">${esc(g.name)}（切片组 · ${g.parts} 片${extra}）</option>`;
      }
      return `<option value="${esc(g.name)}">${esc(g.name)}</option>`;
    })
    : (names || []).map(x => `<option value="${esc(x)}">`);
  $("dl-teacher").innerHTML = items.join("");
};

async function loadTrainDiagnosis(notify) {
  const stage = v("tr-stage") || "stage1";
  const bCls = { P0: "st-failed", P1: "st-warn", P2: "st-running" };
  try {
    const d = await api(`/api/train/diagnose?stage=${encodeURIComponent(stage)}`);
    const s = d.summary || {};
    $("dg-badge").className = "badge " + (s.P0 ? "st-failed" : (s.P1 ? "st-warn" : "st-done"));
    $("dg-badge").textContent = `P0=${s.P0 || 0} · P1=${s.P1 || 0} · P2=${s.P2 || 0}`;
    const list = d.findings || [];
    $("dg-list").innerHTML = list.length
      ? list.map(f => `<div class="alert ${f.severity === "P0" ? "a-err" : (f.severity === "P1" ? "a-warn" : "a-info")}" style="margin:0 0 8px"><span class="badge ${bCls[f.severity] || "st-stopped"}" style="margin-right:6px">${esc(f.severity)}</span><strong>${esc(f.title)}</strong><div style="margin-top:3px;font-size:12px">${esc(f.detail)}<br><b>建议：</b>${esc(f.fix)}</div></div>`).join("")
      : `<div class="alert a-ok" style="margin:0">未发现明显配置/代码瓶颈。</div>`;
    if (notify) toast(`诊断完成：P0=${s.P0 || 0} P1=${s.P1 || 0} P2=${s.P2 || 0}`, s.P0 ? "err" : "ok");
  } catch (e) {
    if (notify) toast("诊断失败: " + e.message, "err");
  }
}
async function prev(act, override) {
  try {
    const d = await post("/api/preview", { action: act, params: override || PARAM_BUILDERS[act]?.() || {} });
    lastCmd = d.cmd; $("con-cmd").textContent = d.cmd;
    $("prev-text").textContent = d.cmd; $("prev-box").style.display = "flex";
    if ($("ta-prev-box") && $("tab-train").classList.contains("active")) {
      $("ta-prev-text").textContent = d.cmd; $("ta-prev-box").style.display = "flex";
    }
    toast("命令已生成", "ok");
  }
  catch (e) { toast(e.message, "err"); }
}
async function run(act, override) {
  try { const j = await post("/api/jobs/run", { action: act, params: override || PARAM_BUILDERS[act]?.() || {} }); selJobId = j.id; logSince = 0; lastCmd = j.cmd; $("con-cmd").textContent = j.cmd; $("jlog").textContent = ""; openConsole(); toast("已启动：" + j.label, "ok"); pollJobs(); }
  catch (e) { toast(e.message, "err"); }
}
async function stopSelected() { if (!selJobId) return; try { await post(`/api/jobs/${selJobId}/stop`, {}); toast("已发送停止信号"); pollJobs(); } catch (e) { toast(e.message, "err"); } }

async function refreshStatus(notify) {
  try {
    const s = await api("/api/status"), c = s.counts, port = location.port || "8765";
    $("root-path").textContent = s.root;
    $("ssh-cmd").textContent = `ssh -N -L ${port}:127.0.0.1:${port} user@服务器IP`;
    $("nb-data").textContent = c.shards; $("nb-train").textContent = c.ckpts; $("nb-check").textContent = c.reports; $("nb-infer").textContent = c.videos + c.test_sources;
    $("pipeline-bar").innerHTML = [
      ["data", "STEP 1", "数据与分片", "解压 · 直出 · 清单", `${c.tg_seqs} 序列 / ${c.shards} 分片`],
      ["train", "STEP 2", "训练管理", "stage1 / stage2", `${c.ckpts} 权重 (.pt)`],
      ["check", "STEP 3", "GT vs 教师", "对齐 · 可视化报告", `${c.reports} 份报告`],
      ["infer", "STEP 4", "推理与评测", "里程计 · 路线图", `${c.videos} 视频 / ${c.test_sources} 测试源`],
    ].map(([t, i, n, d, vl]) => `<button class="pstep" onclick="switchTab('${t}')"><span class="pidx">${i}</span><div class="pname">${n}</div><div class="pdesc">${d}</div><div class="pval">${vl}</div></button>`).join("");
    $("kpis").innerHTML = [["压缩包", c.raw_archives, "download"], ["TG 序列", c.tg_seqs, "可直出"], ["Shards", c.shards, "processed"], ["Train/Val", `${c.train_manifest}/${c.val_manifest}`, "成组划分"], ["权重", c.ckpts, ".pt"], ["报告", c.reports, "HTML"]]
      .map(([l, vl, sb]) => `<div class="kpi"><div class="kl">${l}</div><div class="kv">${vl}</div><div class="ks">${sb}</div></div>`).join("");
    $("shard-cnt").textContent = s.shards.length;
    $("shard-list").innerHTML = s.shards.length ? s.shards.map(x => `<li><code>${esc(x)}</code></li>`).join("") : `<li class="empty">暂无 shard</li>`;
    $("ckpt-list").innerHTML = s.ckpts.length ? s.ckpts.map(x => `<li><code>${esc(x.path)}</code><span style="color:var(--muted);font-size:11.6px">${x.size_mb} MB · ${x.mtime}</span></li>`).join("") : `<li class="empty">暂无权重</li>`;
    $("report-list").innerHTML = s.reports.length ? s.reports.map(r => r.html ? `<li><code>${esc(r.title)}</code><button class="btn btn-s btn-sm" onclick="openReport('${esc(r.html)}','${esc(r.title)}')">预览</button></li>` : `<li><code>${esc(r.title)}</code><span class="badge st-stopped">JSON</span></li>`).join("") : `<li class="empty">暂无报告</li>`;
    $("plot-list").innerHTML = s.plots.length ? s.plots.map(p => `<li><code>${esc(p)}</code><button class="btn btn-s btn-sm" onclick="openPlot('${esc(p)}')">查看</button></li>`).join("") : `<li class="empty">暂无图片</li>`;
    if (s.latest_log?.tail) { $("latest-log-file").textContent = s.latest_log.file; $("latest-log").textContent = s.latest_log.tail.join("\n"); }
    if (s.train_defaults?.stage1_steps) { $("train-hint").innerHTML = `读取 <code>configs/train_distill.yaml</code>（stage1=<b>${s.train_defaults.stage1_steps}</b> / stage2=<b>${s.train_defaults.stage2_steps}</b> 步 · 显存上限 <b>${s.train_defaults.max_vram_gb} GiB</b>）。停止将发送 SIGTERM 保存 <code>latest.pt</code>。`; }
    if ($("tab-train").classList.contains("active")) loadTrainAcceptance();
    knownTestSources = s.test_sources || [];
    testSourceGt = s.test_source_gt || {};
    frameSources = s.frame_sources || [];
    const prevTs = v("tf-test");
    $("tf-test").innerHTML = `<option value="">-- 不画三线图可不选 --</option>` + knownTestSources.map(t => `<option value="${esc(t)}">${esc(t)}${testSourceGt[t] ? " (已导 GT)" : " (未导 GT)"}</option>`).join("");
    if (prevTs && knownTestSources.includes(prevTs)) $("tf-test").value = prevTs;
    updateTeacherGtHint();
    renderFrameSourceOpts();
    setDL("dl-tg", s.tg_seqs); setDL("dl-ckpt", s.ckpts.map(x => x.path)); setDL("dl-vid", s.videos); setDL("dl-test", s.test_sources); setTeacherDL(s.teacher_output_groups, s.teacher_outputs); setDL("dl-shard", s.shards);
    if (s.ckpts.length) {
      const defCkpt = (s.ckpts.find(x => /(^|\/)best\.pt$/.test(x.path)) || s.ckpts[0]).path;
      if (!v("vo-ckpt")) $("vo-ckpt").value = defCkpt;
      if (!v("pr-ckpt")) $("pr-ckpt").value = defCkpt;
    }
    if (s.videos.length && !v("vo-vid")) $("vo-vid").value = s.videos[0];
    if (s.reports.length && s.reports[0].html && $("rv-card").style.display === "none") openReport(s.reports[0].html, s.reports[0].title);
    const cb = s.calib;
    // if (cb?.exists) {
    //   const w = cb.is_placeholder ? `<div class="alert a-warn"><strong>提示：</strong><code>camera_calib.yaml</code> 仍是占位参数（fx=${cb.fx}），测自拍视频前请到「参数配置」修改。</div>` : "";
    //   $("calib-warn").innerHTML = w; $("cfg-banner").innerHTML = w || `<div class="alert a-ok">已配置：${cb.width}×${cb.height}，fx=${cb.fx}，scale=${cb.scale_factor}。</div>`;
    //   $("cf-w").value = cb.width; $("cf-h").value = cb.height; $("cf-fx").value = cb.fx; $("cf-fy").value = cb.fy; $("cf-cx").value = cb.cx; $("cf-cy").value = cb.cy; $("cf-prof").value = cb.profile; $("cf-sf").value = cb.scale_factor; $("cf-ms").value = cb.max_segment_frames;
    // }
    if (notify) toast("已刷新", "ok");
  } catch (e) { toast("刷新失败: " + e.message, "err"); }
}

let jobStates = new Map();
async function pollJobs() {
  try {
    const { jobs } = await api("/api/jobs");
    const finished = jobs.filter(j => jobStates.get(j.id) === "running" && j.status !== "running");
    jobStates = new Map(jobs.map(j => [j.id, j.status]));
    const runAny = jobs.some(j => j.status === "running"), gpu = jobs.find(j => j.uses_gpu && j.status === "running");
    $("run-dot").style.display = runAny ? "inline" : "none"; $("gpu-dot").className = gpu ? "dot busy" : "dot"; $("gpu-pill").textContent = gpu ? `GPU: ${gpu.label}` : "GPU 空闲";
    $("jlist").innerHTML = jobs.length ? jobs.map(j => `<div class="jitem ${j.id === selJobId ? 'sel' : ''}" onclick="selectJob('${j.id}')"><div style="display:flex;justify-content:space-between;align-items:center;gap:5px"><strong style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1">${esc(j.label)}</strong><span class="badge st-${j.status}">${j.status}</span><button class="jx" title="关闭此终端" onclick="closeJob(event,'${j.id}')">×</button></div><div style="color:#64748b;font-size:11px">${j.duration_s}s · #${j.id}</div></div>`).join("") : `<div class="empty">暂无任务</div>`;
    if (selJobId && !jobs.some(j => j.id === selJobId)) {
      selJobId = jobs.length ? jobs[0].id : null;
      logSince = 0;
      $("jlog").textContent = selJobId ? "" : "点击任意按钮运行任务，这里实时显示日志。";
      if (!selJobId) { $("con-cmd").textContent = "就绪"; lastCmd = ""; $("btn-stop").style.display = "none"; }
    }
    if (selJobId) {
      const j = await api(`/api/jobs/${selJobId}?since=${logSince}`);
      if (j.logs?.length) { const el = $("jlog"); el.textContent += (el.textContent && logSince > 0 ? "\n" : "") + j.logs.join("\n"); el.scrollTop = el.scrollHeight; logSince = j.log_count; }
      $("con-cmd").textContent = j.cmd; lastCmd = j.cmd; $("btn-stop").style.display = j.status === "running" ? "inline-flex" : "none";
    }
    if (finished.length) {
      refreshStatus();
      if (finished.some(j => j.action_id === "stage_extract")) loadStageItems();
      if (finished.some(j => ["stage_extract", "manage_convert", "convert_tartan", "manage_rebuild", "build_manifest", "prepare_teacher", "stitch_teacher"].includes(j.action_id))) loadShardItems();
      if (finished.some(j => ["check_train_status", "train_distill"].includes(j.action_id))) loadTrainAcceptance();
    }
  } catch (_) { }
}
async function closeJob(ev, id) {
  ev.stopPropagation();
  try {
    await api(`/api/jobs/${id}`, { method: "DELETE" });
    if (selJobId === id) { selJobId = null; logSince = 0; $("jlog").textContent = ""; }
    toast("已关闭终端");
    pollJobs();
  } catch (e) { toast("关闭失败: " + e.message, "err"); }
}
function selectJob(id) { selJobId = id; logSince = 0; $("jlog").textContent = ""; openConsole(); pollJobs(); }
function openReport(rel, title) { $("rv-card").style.display = "block"; $("rv-title").textContent = title; $("rv-frame").src = "/files/" + encodeURI(rel); $("rv-open").href = "/files/" + encodeURI(rel); }
function openPlot(rel) { $("plot-box").style.display = "block"; $("plot-img").src = "/files/" + encodeURI(rel); }
async function saveCalib() {
  try { await post("/api/config/calib", { width: v("cf-w"), height: v("cf-h"), fx: v("cf-fx"), fy: v("cf-fy"), cx: v("cf-cx"), cy: v("cf-cy"), profile: v("cf-prof"), scale_factor: v("cf-sf"), max_segment_frames: v("cf-ms") }); toast("已保存（已备份 .yaml.bak）", "ok"); refreshStatus(); }
  catch (e) { toast("保存失败: " + e.message, "err"); }
}
refreshStatus(); loadStageItems(); loadShardItems(); pollJobs(); setInterval(pollJobs, 1500);
