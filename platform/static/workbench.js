// Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

const views = ['compare', 'models', 'resources', 'datasets', 'history'];
const batchLabels = {running:'执行中', completed:'已完成', failed:'失败', interrupted:'已中断'};
let activeBatch = '';
let watchedBatch = '';
let startingBatch = false;
let pollTimer;
let activeTimer;
let renderedBatch;
let personalModels = [];

async function api(path, method='GET', data){
  const options = {method};
  if (data !== undefined) {
    options.headers = {'Content-Type':'application/json'};
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map(item => item.msg).join('；') : body.detail;
    throw new Error(detail || `请求失败（HTTP ${response.status}）`);
  }
  return body;
}

function validateFile(file, maxSize){
  if (!(file instanceof File) || !file.size) throw new Error('请选择一个非空文件。');
  if (file.size > maxSize) throw new Error(`文件超过 ${Math.round(maxSize/1000)} KB。`);
  return file;
}

function feedback(id, text, error=false){
  byId(id).textContent = text;
  byId(id).classList.toggle('error', error);
}

async function refreshModels(saved){
  personalModels = await api('/api/models');
  const chatModels = personalModels.filter(model => model.kind === 'chat');
  const embedModels = personalModels.filter(model => model.kind === 'embedding');
  const select = byId('model');
  const preferred = saved?.kind === 'chat' ? saved.id : select.value;
  const option = model => new Option(`${model.name} · ${model.model}`, model.id);
  select.replaceChildren(...chatModels.map(option));
  if (!chatModels.length) select.add(new Option('从模型管理添加对话模型', ''));
  if (chatModels.some(model => model.id === preferred)) select.value = preferred;
  for (const id of ['embeddingModel', 'previewEmbeddingModel']) {
    const control = byId(id);
    const value = saved?.kind === 'embedding' ? saved.id : control.value;
    control.replaceChildren(new Option('仅词法检索', ''), ...embedModels.map(option));
    if (embedModels.some(model => model.id === value)) control.value = value;
  }
  const status = byId('gatewayState');
  status.textContent = chatModels.length ? `已配置 ${chatModels.length} 个对话模型` : '尚未添加对话模型';
  status.classList.toggle('ready', chatModels.length > 0);
  status.classList.remove('problem');
  byId('modelStatus').textContent = chatModels.length ? '' : '添加对话模型后即可开始对比。';
  byId('modelCount').textContent = `对话 ${chatModels.length} · 向量 ${embedModels.length}`;
  byId('modelCatalog').innerHTML = personalModels.map(model => `<li>
    <div><strong>${esc(model.name)}</strong><span class="model-kind">${model.kind==='embedding'?'向量模型':'对话模型'}</span><p>${esc(model.model)}</p>
      <span>${esc(model.base_url)} · ${model.has_key?'已保存 API 密钥':'无认证'}</span></div>
    <div class="panel-controls">
      <button class="soft-button" type="button" data-model-use="${model.id}">在工作台使用</button>
      <button class="soft-button" type="button" data-model-test="${model.id}">测试连接</button>
      <button class="soft-button danger" type="button" data-model-delete="${model.id}">移除</button>
    </div></li>`).join('') || '<li>还没有模型。保存配置后，可以在这里测试连接。</li>';
  updateSelection();
}

function updateModelFields(){
  const embedding = byId('modelKind').value === 'embedding';
  byId('modelProtocolHint').textContent = embedding ? '使用 OpenAI 兼容 Embeddings 接口。' :
    '使用 OpenAI 兼容 Chat Completions 接口。';
  byId('modelForm').elements.model.placeholder = embedding ? '例如：my-embedding-model' : '例如：my-chat-model';
  byId('modelForm').elements.name.placeholder = embedding ? '例如：知识库检索模型' : '例如：我的对话模型';
}
byId('modelKind').addEventListener('change', updateModelFields);

function onSubmit(formId, feedbackId, action){
  byId(formId).addEventListener('submit', async event => {
    event.preventDefault();
    const form = event.currentTarget;
    const button = form.querySelector('button');
    button.disabled = true;
    feedback(feedbackId, '处理中…');
    try {
      feedback(feedbackId, await action(new FormData(form), form));
    } catch (error) {
      feedback(feedbackId, error.message, true);
    } finally {
      button.disabled = false;
      updateBatchControls();
    }
  });
}

function showView(route=location.hash.slice(1)){
  let [key, query] = route.split('?');
  if (!views.includes(key)) key = 'compare';
  for (const view of views) byId('view-'+view).hidden = view !== key;
  document.querySelectorAll('[data-view]').forEach(link => {
    if (link.dataset.view === key) link.setAttribute('aria-current','page');
    else link.removeAttribute('aria-current');
  });
  window.scrollTo(0, 0);
  if (key === 'history') loadHistory();
  if (key === 'datasets') {
    const id = new URLSearchParams(query).get('batch');
    if (id && id !== watchedBatch) watchBatch(id);
  }
}

const resourceTabs = [...document.querySelectorAll('[data-resource-tab]')];
function showResourceTab(key){
  for (const tab of resourceTabs) {
    const active = tab.dataset.resourceTab === key;
    tab.setAttribute('aria-selected', active);
    tab.tabIndex = active ? 0 : -1;
    byId(tab.getAttribute('aria-controls')).hidden = !active;
  }
}
for (const [index, tab] of resourceTabs.entries()) {
  tab.addEventListener('click', () => showResourceTab(tab.dataset.resourceTab));
  tab.addEventListener('keydown', event => {
    const next = {ArrowLeft:(index + resourceTabs.length - 1) % resourceTabs.length,
                  ArrowRight:(index + 1) % resourceTabs.length, Home:0, End:resourceTabs.length - 1}[event.key];
    if (next == null) return;
    event.preventDefault();
    const target = resourceTabs[next];
    showResourceTab(target.dataset.resourceTab);
    target.focus();
  });
}
showResourceTab('knowledge');

function renderKnowledgeSelection(){
  const select = byId('docKbSel');
  byId('previewTarget').textContent = select.value ? `检索目标 · ${select.selectedOptions[0].text}` : '先创建一个知识库';
  byId('knowledgeCatalog').querySelectorAll('[data-kb]').forEach(button => {
    button.setAttribute('aria-pressed', button.dataset.kb === select.value);
  });
}

function renderResourceCatalogs(){
  byId('remoteCatalog').innerHTML = (CAPS.mcp_servers || []).map(server => `
    <li><strong>${esc(server.name)}</strong><span>${esc(server.url)} · ${server.authenticated?'Bearer':'无认证'}</span>
    <details><summary>${server.tools.length} 个工具</summary><ul class="res-list">${server.tools.map(tool =>
      `<li><strong>${esc(tool.remote_name)}</strong><span>${esc(tool.description)}</span><code title="评测集引用名">${esc(tool.name)}</code></li>`).join('')}</ul></details>
    <button type="button" class="soft-button danger" data-remove-mcp="${esc(server.id)}">移除连接</button></li>
  `).join('') || '<li>尚未连接外部 MCP。</li>';
  byId('skillCatalog').innerHTML = CAPS.skills.map(skill =>
    `<li><strong>${esc(skill.name)}</strong><span>${esc(skill.description)}</span></li>`).join('') || '<li>暂无已安装的 Skill。</li>';
  byId('knowledgeCatalog').innerHTML = CAPS.knowledge_bases.map(kb =>
    `<li><button class="kb-item" data-kb="${esc(kb.id)}" type="button"><strong>${esc(kb.name)}</strong><span>${kb.docs} 篇文档 · ${kb.chars} 字符</span></button></li>`).join('') || '<li>暂无知识库。</li>';
  const counts = {knowledge:CAPS.knowledge_bases.length, mcp:CAPS.mcp_servers?.length ?? 0, skills:CAPS.skills.length};
  document.querySelectorAll('[data-resource-count]').forEach(node => node.textContent = counts[node.dataset.resourceCount]);
  const select = byId('docKbSel');
  const selectedKb = select.value;
  select.replaceChildren(...CAPS.knowledge_bases.map(kb => new Option(kb.name, kb.id)));
  if (CAPS.knowledge_bases.some(kb => kb.id === selectedKb)) select.value = selectedKb;
  renderKnowledgeSelection();
}

async function refreshResources(){
  CAPS = await api('/api/capabilities');
  renderCaps();
  renderResourceCatalogs();
  updateSelection();
}

async function refreshDatasets(selectedId=byId('datasetSelect').value){
  const records = await api('/api/datasets');
  const select = byId('datasetSelect');
  select.replaceChildren(...records.map(item => new Option(`${item.name} · ${item.count} 条`, item.id)));
  if (!records.length) select.add(new Option('先上传一个评测集', ''));
  if (records.some(item => item.id === selectedId)) select.value = selectedId;
  updateBatchControls();
}

async function refreshBatches(){
  const records = await api('/api/dataset-runs');
  const running = records.find(record => record.status === 'running');
  activeBatch = running?.id || '';
  clearTimeout(activeTimer);
  if (running) activeTimer = setTimeout(() => refreshBatches().catch(() => {}), 4500);
  byId('batchList').innerHTML = records.length ? `<div class="upload-box"><h3>最近批次</h3>
    <ul class="res-list">${records.map(item => `<li>
      <a class="text-link" href="#datasets?batch=${encodeURIComponent(item.id)}">${esc(item.dataset_name)}</a>
      <p>${esc(batchLabels[item.status])} · ${item.completed}/${item.total} 条 · ${esc(item.model)} · ${new Date(item.created_at*1000).toLocaleString('zh-CN')}</p>
    </li>`).join('')}</ul></div>` : '<p class="hint">暂无批次。</p>';
  updateBatchControls();
}

function updateBatchControls(){
  const model = byId('model');
  const selection = byId('runSelection').textContent;
  const embedding = byId('embeddingModel').selectedOptions[0]?.text;
  const retrieval = collectCapabilities().knowledge?.length ? `知识库检索 ${embedding || '仅词法检索'}` : '';
  byId('batchConfig').textContent = [model.selectedOptions[0]?.text, selection, retrieval].filter(Boolean).join(' · ');
  byId('batchBtn').disabled = startingBatch || Boolean(activeBatch) ||
    !model.value || !selected.size || !byId('datasetSelect').value;
  byId('batchSchedule').hidden = byId('batchTrack').value === 'exploratory';
}

function metric(metric, unit=''){
  return metric?.average == null ? '—' : `${metric.average}${unit} <small title="有效样本数">(${metric.samples})</small>`;
}

function renderBatch(batch){
  renderedBatch = batch;
  const label = key => FRAMEWORKS.find(item => item.id === key)?.label || key;
  const results = Object.entries(batch.summary).map(([framework, row]) => `<tr>
    <td>${esc(label(framework))}</td><td>${row.passed} / ${row.completed}${row.completed?' · '+Math.round(100*row.passed/row.completed)+'%':''}</td>
    <td>${row.timeouts}</td><td class="metric">${row.metrics.end_to_end_s?.p50==null?'—':
      `${traceDuration(row.metrics.end_to_end_s.p50)} / ${traceDuration(row.metrics.end_to_end_s.p90)} (${row.metrics.end_to_end_s.samples})`}</td>
    <td class="metric">${metric(row.metrics.tokens)}</td>
    <td class="metric">${metric(row.metrics.llm_calls)}</td><td class="metric">${metric(row.metrics.gateway_attempts)}</td><td class="metric">${metric(row.metrics.tool_calls)}</td>
  </tr>`).join('');
  const cases = batch.cases.map(item => `<details class="batch-case">
    <summary>${esc(item.id)}${item.experiment?(item.experiment.warmup?' · 预热':` · 第 ${item.experiment.repeat+1} 轮`):''} · ${item.results.filter(row => row.evaluation.passed).length}/${item.results.length} 通过</summary>
    <ul class="res-list">${item.results.map(row => `<li>${esc(label(row.framework))}
      <strong class="${row.evaluation.passed?'pass':'fail'}">${row.evaluation.passed?'通过':'未通过'}</strong>
      · ${traceExecutionLabel(row.execution)} · ${traceEvidenceLabel(row.evaluation)}
      · ${traceDuration(row.end_to_end_s)} · ${row.tokens??'—'} Token
      <span>${Object.entries(row.evaluation.checks).map(([check, pass]) =>
        `${esc(check)} ${pass==null?'?':pass?'✓':'×'}`).join(' · ')}</span></li>`).join('')}</ul>
    <button type="button" class="soft-button" data-case-run="${esc(item.run_id)}">查看答案与 Trace</button>
  </details>`).join('');
  byId('batchResult').innerHTML = `<article class="card res-panel batch-summary">
    <div class="panel-title"><h2>${esc(batch.dataset_name)}</h2><div class="panel-controls">
    <span class="panel-count">${esc(batchLabels[batch.status])} · ${batch.completed}/${batch.total}</span>
    <button type="button" class="soft-button" data-use-config>复用此配置</button></div></div>
    <p>${esc(batch.model)} · ${batch.frameworks.length} 个框架${batch.embedding_source?' · 向量模型 '+esc(batch.embedding_source.name):''}${batch.error?' · '+esc(batch.error):''}</p>
    <table class="data-table"><thead><tr><th scope="col">框架</th><th scope="col">通过 / 已执行</th>
    <th scope="col">超时</th><th scope="col">端到端 P50 / P90</th><th scope="col">平均 Token</th><th scope="col">平均模型轮次</th><th scope="col">平均网关尝试</th><th scope="col">平均工具执行</th></tr></thead>
    <tbody>${results}</tbody></table>
    <p>耗时与用量使用验证通过的正式样本，括号内显示有效样本数。</p>
    ${batch.schedule?`<div class="upload-box"><h3>配对耗时差</h3>
      <p>同一题、同一轮和同一执行方式两端均通过时纳入，差值为后列框架减前列框架。</p>
      ${(batch.paired_deltas||[]).map(d=>`<p>${esc(d.case)} · ${esc(label(d.first))} / ${esc(label(d.second))}
        · ${d.paired_samples}/${d.eligible_blocks} 对 · 中位差 ${d.median_delta_s==null?'—':d.median_delta_s+' s'}
        ${d.bootstrap_95_s?`· 95% 区间 ${d.bootstrap_95_s.join(' 至 ')} s`:'· 至少 10 对后计算置信区间'}</p>`).join('') || '<p>暂无同条件配对样本。</p>'}
    </div>`:''}
    <div class="upload-box"><h3>逐题记录</h3>${cases || '<p>等待首条用例完成。</p>'}</div>
  </article>`;
}

async function watchBatch(id, quiet=false){
  clearTimeout(pollTimer);
  watchedBatch = id;
  try {
    const batch = await api('/api/dataset-runs/'+encodeURIComponent(id));
    if (watchedBatch !== id) return;
    const openCases = [...byId('batchResult').querySelectorAll('.batch-case')].map(node => node.open);
    renderBatch(batch);
    if (quiet) byId('batchResult').querySelectorAll('.batch-case').forEach((node, index) => node.open = !!openCases[index]);
    if (batch.status === 'running') {
      pollTimer = setTimeout(() => watchBatch(id, true), 2200);
    } else {
      await refreshBatches();
      if (quiet || !activeBatch) feedback('batchFeedback', '');
    }
  } catch (error) {
    feedback('batchFeedback', error.message, true);
    if (quiet && watchedBatch === id) pollTimer = setTimeout(() => watchBatch(id, true), 5000);
  }
}

function loadBatchConfig(batch){
  const saved = personalModels.find(model => model.id === batch.model_source?.config_id);
  const matches = personalModels.filter(model => model.kind === 'chat' && model.model === batch.model);
  const model = saved || (matches.length === 1 ? matches[0] : null);
  if (model) byId('model').value = model.id;
  loadSystemPrompt(batch.config.system_prompt);
  byId('datasetSelect').value = batch.dataset_id;
  byId('batchTrack').value = batch.schedule?.track || 'exploratory';
  byId('batchRepetitions').value = batch.schedule?.repetitions || 10;
  byId('batchSeed').value = batch.schedule?.seed ?? 42;
  byId('batchWarmup').checked = batch.schedule?.warmup ?? true;
  selected.clear();
  FRAMEWORKS.filter(item => batch.frameworks.includes(item.id)).forEach(item => selected.add(item.id));
  const cap = batch.config.capabilities || {};
  const embeddingId = batch.embedding_source?.config_id;
  const embedding = personalModels.find(model => model.kind === 'embedding' && model.id === embeddingId);
  byId('embeddingModel').value = embedding?.id || '';
  byId('capNative').checked = !!cap.native_mount;
  const missing = [];
  for (const [selector, key] of [['.capTool','tools'], ['.capSkill','skills'], ['.capKb','knowledge']]) {
    const wanted = new Set(cap[key] || []);
    for (const input of document.querySelectorAll(selector)) input.checked = wanted.delete(input.value);
    missing.push(...wanted);
  }
  updateSelection();
  const message = [model ? '已载入此批次的模型、框架和资源。' :
    byId('model').value ? '已载入原批次的框架和资源，运行时使用当前选中的模型。' :
    '已载入原批次的框架和资源。添加模型后即可运行。'];
  if (missing.length) message.push(`缺少 ${missing.length} 项原批次资源。`);
  if (embeddingId && !embedding) message.push('原向量模型已不可用，当前选择仅词法检索。');
  feedback('batchFeedback', message.join(' '), missing.length > 0 || Boolean(embeddingId && !embedding));
}

onSubmit('modelForm', 'modelFeedback', async (data, form) => {
  const saved = await api('/api/models', 'POST', Object.fromEntries(data));
  form.reset();
  updateModelFields();
  await refreshModels(saved);
  return saved.kind === 'embedding' ? `已保存 ${saved.name}，已选为知识库向量模型。` :
    `已保存 ${saved.name}，并设为当前选中的对话模型。`;
});
byId('modelCatalog').addEventListener('click', async event => {
  const button = event.target.closest('[data-model-use], [data-model-test], [data-model-delete]');
  if (!button) return;
  const {modelUse, modelTest, modelDelete} = button.dataset;
  if (modelUse) {
    const model = personalModels.find(item => item.id === modelUse);
    if (model?.kind === 'embedding') {
      byId('embeddingModel').value = modelUse;
      byId('capSettings').open = true;
    } else {
      byId('model').value = modelUse;
    }
    updateSelection();
    location.hash = 'compare';
    return;
  }
  if (modelDelete && !window.confirm('移除此模型配置和保存的密钥？')) return;
  button.disabled = true;
  try {
    if (modelTest) {
      feedback('modelActionFeedback', '正在发送一条测试请求…');
      const result = await api(`/api/models/${modelTest}/test`, 'POST');
      feedback('modelActionFeedback', result.dimensions ?
        `连接成功，向量维度为 ${result.dimensions}。` : '连接成功，服务返回了有效的 Chat Completions 响应。');
    } else {
      await api(`/api/models/${modelDelete}`, 'DELETE');
      await refreshModels();
      feedback('modelActionFeedback', '模型配置已移除。');
    }
  } catch (error) {
    feedback('modelActionFeedback', error.message, true);
  } finally {
    button.disabled = false;
  }
});

onSubmit('mcpForm', 'mcpFeedback', async (data, form) => {
  const added = await api('/api/mcp', 'POST', Object.fromEntries(data));
  form.reset();
  await refreshResources();
  return `已连接 ${added.name}，发现 ${added.tools.length} 个工具。`;
});
onSubmit('skillForm', 'skillFeedback', async (data, form) => {
  const file = validateFile(data.get('file'), 800_000);
  if (!file.name.toLowerCase().endsWith('.md')) throw new Error('请选择 Markdown 文件。');
  const skill = await api('/api/skills', 'POST', {markdown:await file.text()});
  form.reset();
  await refreshResources();
  return `已安装 ${skill.name}。`;
});
onSubmit('kbForm', 'kbFeedback', async (data, form) => {
  const created = await api('/api/kb', 'POST', {name:data.get('name')});
  form.reset();
  await refreshResources();
  byId('docKbSel').value = created.id;
  renderKnowledgeSelection();
  return '已创建，可添加文档。';
});
onSubmit('docForm', 'docFeedback', async () => {
  const kbId = byId('docKbSel').value;
  if (!kbId) throw new Error('请选择知识库。');
  const file = byId('docFile').files[0];
  if (file && !/\.(txt|md)$/i.test(file.name)) throw new Error('文档文件支持 TXT 和 Markdown。');
  const text = file ? await validateFile(file, 1_000_000).text() : byId('docText').value.trim();
  if (!text.trim()) throw new Error('请上传或填写文档内容。');
  const title = byId('docTitle').value.trim() || file?.name || '未命名文档';
  const added = await api(`/api/kb/${encodeURIComponent(kbId)}/doc`, 'POST', {title,text});
  for (const id of ['docFile','docText','docTitle']) byId(id).value = '';
  await refreshResources();
  return `已添加，共 ${added.docs} 篇文档。`;
});
onSubmit('searchForm', 'searchFeedback', async () => {
  const kb = byId('docKbSel').value;
  const query = byId('previewQuery').value.trim();
  byId('searchResults').replaceChildren();
  if (!kb || !query) throw new Error('请选择知识库并输入查询。');
  const params = new URLSearchParams({q:query});
  const embedding = byId('previewEmbeddingModel').value;
  if (embedding) params.set('embedding_config_id', embedding);
  const data = await api(`/api/kb/${encodeURIComponent(kb)}/search?${params}`);
  if (byId('docKbSel').value !== kb || byId('previewEmbeddingModel').value !== embedding) return '';
  byId('searchResults').innerHTML = data.hits.map(hit =>
    `<li><strong>${esc(hit.doc)}</strong><span>${hit.mode==='hybrid'?'向量 + 词法':'词法匹配'} · ${hit.score}</span><p>${esc(hit.chunk)}</p></li>`).join('');
  const summary = data.hits.length ? `找到 ${data.hits.length} 条片段。` : '未检索到相关片段。';
  if (data.backend?.last_error) return `${summary} ${data.backend.last_error}，结果包含词法匹配。`;
  return data.backend?.dimensions ? `${summary} 向量模型 ${data.backend.backend} · ${data.backend.dimensions} 维` : summary;
});
onSubmit('datasetForm', 'datasetFeedback', async (data, form) => {
  const file = validateFile(data.get('file'), 1_000_000);
  const batch = await api('/api/datasets', 'POST', {name:data.get('name'), filename:file.name, content:await file.text()});
  form.reset();
  await refreshDatasets(batch.id);
  return `已上传 ${batch.count} 条用例。`;
});
onSubmit('batchForm', 'batchFeedback', async () => {
  if (startingBatch || activeBatch) throw new Error('已有批次正在执行。');
  startingBatch = true;
  try {
    const capabilities = collectCapabilities();
    const comparison_track = byId('batchTrack').value;
    const batch = await api(`/api/datasets/${encodeURIComponent(byId('datasetSelect').value)}/runs`, 'POST', {
      model_config_id:byId('model').value, frameworks:[...selected], system_prompt:byId('sysPrompt').value,
      embedding_config_id:selectedEmbedding(capabilities), capabilities, comparison_track,
      ...(comparison_track==='exploratory'?{}:{
        repetitions:Number(byId('batchRepetitions').value), seed:Number(byId('batchSeed').value),
        warmup:byId('batchWarmup').checked
      })
    });
    activeBatch = batch.id;
    history.replaceState(null, '', `#datasets?batch=${encodeURIComponent(batch.id)}`);
    watchBatch(batch.id);
    refreshBatches().catch(()=>{});
    return '批次已开始，可在此查看进度。';
  } finally {
    startingBatch = false;
  }
});

byId('remoteCatalog').addEventListener('click', async event => {
  const remove = event.target.closest('[data-remove-mcp]');
  if (!remove || !window.confirm('移除连接后，它的工具将从可选资源中消失。确定移除？')) return;
  remove.disabled = true;
  try {
    await api('/api/mcp/'+encodeURIComponent(remove.dataset.removeMcp), 'DELETE');
    await refreshResources();
    feedback('mcpFeedback', '已移除连接。');
  } catch (error) {
    feedback('mcpFeedback', error.message, true);
    remove.disabled = false;
  }
});
byId('batchResult').addEventListener('click', event => {
  const run = event.target.closest('[data-case-run]');
  if (run) showHist(run.dataset.caseRun).catch(error => feedback('batchFeedback', error.message, true));
  if (renderedBatch && event.target.closest('[data-use-config]')) loadBatchConfig(renderedBatch);
});
byId('knowledgeCatalog').addEventListener('click', event => {
  const kb = event.target.closest('[data-kb]');
  if (!kb) return;
  byId('docKbSel').value = kb.dataset.kb;
  byId('docKbSel').dispatchEvent(new Event('change'));
});
byId('docKbSel').addEventListener('change', () => {
  renderKnowledgeSelection();
  byId('searchResults').replaceChildren();
  feedback('searchFeedback', '');
});
byId('capSettings').addEventListener('change', updateSelection);
byId('model').addEventListener('change', updateSelection);
byId('datasetSelect').addEventListener('change', updateBatchControls);
byId('batchTrack').addEventListener('change', updateBatchControls);
window.addEventListener('hashchange', () => showView());
init().then(() => {
  if (renderedBatch) renderBatch(renderedBatch);
}).catch(error => {
  byId('gatewayState').textContent = '工作台初始化失败';
  byId('gatewayState').classList.add('problem');
  byId('statusArea').textContent = error.message;
});
showView();
refreshModels().catch(error => {
  byId('gatewayState').textContent = '模型列表加载失败';
  byId('gatewayState').classList.add('problem');
  feedback('modelActionFeedback', error.message, true);
});
Promise.all([refreshDatasets(), refreshBatches()]).then(() => {
  if (activeBatch && !watchedBatch) watchBatch(activeBatch);
}).catch(error => feedback('batchFeedback', error.message, true));
