const $ = (id) => document.getElementById(id);
// Dashboard token: opened as http://127.0.0.1:7860/#token=XYZ (printed by `mcpguard serve`).
let TOKEN = '';
try {
  const m = location.hash.match(/token=([^&]+)/);
  if (m) { TOKEN = decodeURIComponent(m[1]); sessionStorage.setItem('mcpguard_token', TOKEN); history.replaceState(null, '', location.pathname); }
  else TOKEN = sessionStorage.getItem('mcpguard_token') || '';
} catch (_) {}
const api = (path, opts = {}) => fetch(path, { ...opts, headers: { ...(opts.headers || {}), 'X-MCPGuard-Token': TOKEN } });
const escapeHtml = (s) => String(s ?? '').replace(/[&<>"']/g, c => ({ '&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;' }[c]));

function severityBadge(sev) {
  const map = { critical: 'b-red', warning: 'b-amber', info: 'b-blue' };
  return `<span class="badge ${map[sev] || 'b-grey'}">${escapeHtml(sev)}</span>`;
}

function statusBadge(status) {
  if (status === 'blocked') return '<span class="badge b-red">blocked</span>';
  if (status === 'flagged') return '<span class="badge b-amber">flagged</span>';
  return '<span class="badge b-green">ok</span>';
}

function toolStatusBadge(st) {
  const cls = { approved: 'b-green', pending: 'b-grey', quarantined: 'b-amber', blocked: 'b-red' }[st] || 'b-grey';
  return `<span class="badge ${cls}">${escapeHtml(st || 'unknown')}</span>`;
}

function verdictBadge(v) {
  const cls = { malicious: 'v-malicious', suspicious: 'v-suspicious', clean: 'v-clean' }[v] || 'v-pending';
  const label = v && cls !== 'v-pending' ? v : 'pending';
  return `<span class="verdict ${cls}">${label}</span>`;
}

const ICON_BLOCK = '<svg viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><circle cx="6" cy="6" r="4.4"/><path d="M3 9 L9 3"/></svg>';
const ICON_ALLOW = '<svg viewBox="0 0 12 12" width="11" height="11" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2.5 6.3 L5 8.8 L9.5 3.5"/></svg>';

function toolRow(t) {
  const action = t.status !== 'approved'
    ? `<button data-action="approve" data-key="${escapeHtml(t.key)}" class="act act-allow" title="${escapeHtml(t.decision_reason || '')}">${ICON_ALLOW}approve</button>`
    : `<button data-action="block" data-key="${escapeHtml(t.key)}" class="act act-block" title="Block this tool">${ICON_BLOCK}block</button>`;
  return `
    <li class="flex items-center justify-between gap-2 row-hover px-2 py-1 rounded">
      <span class="mono text-xs truncate" title="${escapeHtml(t.description)}">${escapeHtml(t.name)}</span>
      <span class="flex items-center gap-2">${toolStatusBadge(t.status)}${verdictBadge(t.judge_verdict)}${action}</span>
    </li>`;
}

// Servers come from the tools seen in /api/state; /api/servers (configured servers) is for API clients.
function renderServers(state) {
  const tools = state.tools || {};
  const grouped = {};
  for (const key of Object.keys(tools)) {
    const t = tools[key];
    (grouped[t.server_id] ||= []).push({ key, ...t });
  }
  const ids = Object.keys(grouped).sort();
  if (ids.length === 0) {
    $('serversList').innerHTML = '<div class="text-slate-500 text-xs px-3 py-2">No tools observed yet. Connect an MCP client to a configured proxy endpoint.</div>';
    return;
  }
  $('serversList').innerHTML = ids.map(sid => {
    const list = grouped[sid];
    const worst = list.reduce((a, t) => {
      const order = { malicious: 3, suspicious: 2, pending: 1, clean: 0 };
      return (order[t.judge_verdict] ?? 1) > (order[a] ?? 0) ? t.judge_verdict : a;
    }, 'clean');
    const dot = worst === 'malicious' ? 'bg-red-500' : worst === 'suspicious' ? 'bg-amber-400' : 'bg-emerald-400';
    return `
      <details open class="mb-2">
        <summary class="flex items-center justify-between px-2 py-1 row-hover rounded">
          <span class="flex items-center gap-2">
            <span class="w-2 h-2 rounded-full ${dot}"></span>
            <span class="font-medium">${escapeHtml(sid)}</span>
          </span>
          <span class="text-xs text-slate-500">${list.length} tool${list.length===1?'':'s'}</span>
        </summary>
        <ul class="pl-5 mt-1 space-y-1">
          ${list.sort((a,b)=>a.name.localeCompare(b.name)).map(toolRow).join('')}
        </ul>
      </details>`;
  }).join('');
}

function appendTraffic(ev) {
  const feed = $('trafficFeed');
  const arrow = ev.direction === '->' ? '<span class="text-cyan-400">→</span>' : '<span class="text-emerald-400">←</span>';
  const ts = escapeHtml((ev.timestamp || '').slice(11, 19));
  const status = statusBadge(ev.status);
  const extra = ev.extra && ev.extra.reason ? ` <span class="text-red-400">${escapeHtml(ev.extra.reason)}</span>` : '';
  const row = document.createElement('div');
  row.className = 'px-3 py-1 row-hover flex items-center gap-2 whitespace-nowrap';
  row.innerHTML = `<span class="text-slate-500">${ts}</span> ${arrow} <span class="text-slate-200">${escapeHtml(ev.method)}</span> ${status} <span class="text-slate-400">${escapeHtml(ev.server_id)}</span>${extra}`;
  feed.appendChild(row);
  while (feed.childElementCount > 200) feed.removeChild(feed.firstChild);
  feed.scrollTop = feed.scrollHeight;
}

function renderConfirmations(state) {
  const list = Object.values(state.confirmations || {});
  const el = $('confirmList');
  el.classList.toggle('hidden', list.length === 0);
  el.innerHTML = list.map(c => `
    <div class="rounded border border-amber-500/40 bg-amber-500/5 p-2 text-xs space-y-1">
      <div class="flex items-center justify-between"><span class="badge b-amber">confirm</span><span class="mono text-slate-400">${escapeHtml(c.server_id)}:${escapeHtml(c.tool)}</span></div>
      <div class="text-slate-300">${escapeHtml(c.reason)}</div>
      <pre class="mono whitespace-pre-wrap break-words text-slate-400">${escapeHtml(JSON.stringify(c.args, null, 1)).slice(0, 600)}</pre>
      <div class="flex gap-2"><button data-confirm="approve" data-id="${escapeHtml(c.id)}" class="act act-allow">${ICON_ALLOW}approve once</button>
      <button data-confirm="deny" data-id="${escapeHtml(c.id)}" class="act act-block">${ICON_BLOCK}deny</button></div>
    </div>`).join('');
}

function renderAlerts(state) {
  const alerts = (state.alerts || []).slice().reverse();
  if (alerts.length === 0) {
    $('alertsList').innerHTML = '<div class="text-slate-500 text-xs">No alerts. Traffic looks clean.</div>';
    return;
  }
  $('alertsList').innerHTML = alerts.map(a => renderAlertCard(a)).join('');
}

function renderAlertCard(a) {
  const ts = (a.timestamp || '').slice(11, 19);
  const detailHtml = renderAlertDetail(a);
  return `
    <details class="rounded border border-[#1f1f24] bg-[#0e0e12]">
      <summary class="flex items-start justify-between gap-2 px-3 py-2">
        <div class="flex flex-col gap-1 min-w-0">
          <div class="flex items-center gap-2">
            ${severityBadge(a.severity)}
            <span class="text-xs text-slate-500 mono">${ts}</span>
            <span class="text-xs text-slate-500">${escapeHtml(a.detector)}</span>
          </div>
          <div class="text-sm text-slate-100 truncate">${escapeHtml(a.title)}</div>
        </div>
      </summary>
      <div class="px-3 pb-3 text-xs text-slate-300 space-y-2">
        <p>${escapeHtml(a.detail)}</p>
        ${detailHtml}
      </div>
    </details>`;
}

function renderAlertDetail(a) {
  const meta = a.meta || {};
  if (a.detector === 'registry_diff' && meta.old_description !== undefined) {
    return `
      <div class="space-y-1">
        <div class="text-slate-500 uppercase tracking-wider text-[10px]">Old description</div>
        <pre class="mono whitespace-pre-wrap break-words diff-del p-2 rounded">${escapeHtml(meta.old_description)}</pre>
        <div class="text-slate-500 uppercase tracking-wider text-[10px]">New description</div>
        <pre class="mono whitespace-pre-wrap break-words diff-add p-2 rounded">${escapeHtml(meta.new_description)}</pre>
      </div>`;
  }
  if (a.detector === 'gate' && meta.verdict) {
    const det = (meta.findings || []).map(f => `<li><span class="text-amber-400">${escapeHtml(f.rule)}</span> (${escapeHtml(f.severity)}) — <span class="mono">${escapeHtml(f.evidence)}</span></li>`).join('');
    const jf = (meta.verdict.findings || []).map(f => `<li><span class="text-amber-400">${escapeHtml(f.pattern)}</span> — <span class="mono">${escapeHtml(f.evidence)}</span>${f.verified === false ? ' <span class="text-slate-500">(not found in input)</span>' : ''}</li>`).join('');
    return `
      <div class="space-y-1">
        <div class="text-slate-500">judge: <span class="text-slate-100">${escapeHtml(meta.verdict.verdict)}</span> · score ${escapeHtml(meta.verdict.score)}</div>
        ${jf ? `<ul class="list-disc pl-5">${jf}</ul>` : ''}
        ${det ? `<div class="text-slate-500">deterministic findings</div><ul class="list-disc pl-5">${det}</ul>` : ''}
      </div>`;
  }
  if (a.detector === 'policy' && meta.kind) {
    return `<div class="text-slate-500">rule: <span class="text-slate-100">${escapeHtml(meta.kind)}</span>${meta.pattern ? ` · pattern <span class="mono">${escapeHtml(meta.pattern)}</span>` : ''}</div>`;
  }
  return '';
}

function renderIntegrity(state) {
  const lost = state.integrity_lost;
  $('integrityBanner').classList.toggle('hidden', !lost);
  $('integrityText').textContent = typeof lost === 'string' ? lost + '.' : '';
}

async function poll() {
  try {
    const r = await api('/api/state');
    if (r.status === 401) { $('statusBadge').className = 'badge b-red mono'; $('statusBadge').textContent = 'token required (open the URL printed at startup)'; return; }
    const s = await r.json();
    $('stat-msgs').textContent = s.stats.messages_total ?? 0;
    $('stat-tools').textContent = s.stats.tools_registered ?? 0;
    $('stat-alerts').textContent = s.stats.alerts_total ?? 0;
    $('stat-blocked').textContent = s.stats.messages_blocked ?? 0;
    renderServers(s);
    renderConfirmations(s);
    renderAlerts(s);
    renderIntegrity(s);
    $('statusBadge').className = 'badge b-green mono';
    $('statusBadge').textContent = 'live';
  } catch (e) {
    $('statusBadge').className = 'badge b-red mono';
    $('statusBadge').textContent = 'offline';
  }
}

// No periodic polling: every state change the dashboard shows is announced on /api/events (traffic
// carries the counters along), operator actions poll after their request, and a (re)connected
// stream polls once to catch up on what happened while it was down.
let pollTimer = null;
function schedulePoll() { if (!pollTimer) pollTimer = setTimeout(() => { pollTimer = null; poll(); }, 500); }

function connectEvents() {
  const es = new EventSource('/api/events?token=' + encodeURIComponent(TOKEN));
  es.onopen = () => poll();
  es.onmessage = (e) => {
    try {
      const ev = JSON.parse(e.data);
      if (ev.type === 'traffic') appendTraffic(ev);
      schedulePoll();
    } catch (_) {}
  };
  es.onerror = () => { es.close(); setTimeout(connectEvents, 2000); };
}

document.addEventListener('click', async (e) => {
  const cbtn = e.target.closest('button[data-confirm]');
  if (cbtn) { await api(`/api/confirmations/${encodeURIComponent(cbtn.dataset.id)}/${cbtn.dataset.confirm}`, { method: 'POST' }); poll(); return; }
  const btn = e.target.closest('button[data-action]');
  if (!btn) return;
  const action = btn.dataset.action;
  const key = btn.dataset.key;
  await api(`/api/tools/${encodeURIComponent(key)}/${action}`, { method: 'POST' });
  poll();
});
$('clearAlerts').onclick = async () => { await api('/api/alerts/clear', { method: 'POST' }); poll(); };
$('clearIntegrity').onclick = async () => { await api('/api/integrity/clear', { method: 'POST' }); poll(); };
$('clearFeed').onclick = () => { $('trafficFeed').innerHTML = ''; };

poll();
connectEvents();
