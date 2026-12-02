// Copyright (c) 2025-2026 Huawei Technologies Co., Ltd. All rights reserved.

const promptDescriptions = {
  default: '日常问答和综合任务',
  concise: '只看结论，控制篇幅',
  teacher: '用类比和例子讲解',
  strict: '固定字段的 JSON 输出',
};
const defaultSystemPrompt = byId('sysPrompt').value;
let promptTemplates = [];
let promptChoice = 'default';
let customPrompt;

function renderPromptOptions(templates){
  promptTemplates = templates.length ? templates : [{id:'default', label:'通用助手', text:defaultSystemPrompt}];
  const options = [...promptTemplates, {id:'custom', label:'自定义'}];
  byId('promptOptions').innerHTML = options.map(({id, label}) => `
    <label class="prompt-option"><input type="radio" name="promptChoice" value="${esc(id)}">
      <span><strong>${esc(label)}</strong><small>${esc(promptDescriptions[id] || '自行编写角色和要求')}</small></span>
    </label>`).join('');
  selectPrompt(promptChoice);
}

function selectPrompt(id){
  const editor = byId('sysPrompt');
  const previousText = editor.value;
  const template = promptTemplates.find(item => item.id === id);
  promptChoice = template?.id || 'custom';
  if (template) editor.value = template.text;
  else editor.value = customPrompt ?? previousText;
  byId('promptSummary').textContent = template?.label || '自定义';
  byId('promptText').textContent = editor.value;
  byId('promptPreview').hidden = !template;
  byId('promptEditor').hidden = !!template;
  for (const radio of byId('promptOptions').querySelectorAll('input')) {
    radio.checked = radio.value === promptChoice;
  }
}

function loadSystemPrompt(text){
  const template = promptTemplates.find(item => item.text === text);
  if (template) selectPrompt(template.id);
  else {
    customPrompt = text ?? '';
    selectPrompt('custom');
  }
}

byId('promptOptions').addEventListener('change', event => selectPrompt(event.target.value));
byId('editPrompt').addEventListener('click', () => {
  customPrompt = byId('sysPrompt').value;
  selectPrompt('custom');
  byId('sysPrompt').focus();
});
byId('sysPrompt').addEventListener('input', event => { customPrompt = event.target.value; });

const middlewareSettings = [
  {
    id: 'mwTracing', label: 'Trace 跟踪', summary: '查看模型请求和工具步骤', default: true,
    help: '记录模型请求、工具调用、耗时和可用的 Token 用量，运行后可在结果和分析面板查看。',
  },
  {
    id: 'mwBudget', label: '输出 Token 预算', summary: '控制单次模型请求的输出长度',
    help: '每次模型请求分别应用这个上限。数值较小可能让回答或工具参数提前截断。',
    fields: [{id:'mwBudgetNum', label:'每次最大输出 Token', type:'number', min:1, initial:500,
              hint:'默认 500。一次运行若发出多次模型请求，每次都使用这个上限。'}],
  },
  {
    id: 'mwPrefix', label: '提示词前置指令', summary: '在现有系统提示词前加一段规则',
    help: '按本次对比临时添加共用规则。这段文字会放在系统提示词正文之前。',
    fields: [{id:'mwPrefixText', label:'要插入的指令', type:'textarea',
              example:'例如：引用知识库时，请注明文档标题。', hint:'填写一句具体要求，例如核验规则、引用方式或输出限制。'}],
  },
  {
    id: 'mwMemory', label: '长期记忆', summary: '跨次运行复用同一个域内的相关结论',
    help: '模型的文本结论会保存为短摘要，后续相似任务可从同一记忆域召回。需要复现相同的对比输入时，可以关闭记忆。',
    fields: [
      {id:'mwMemoryScope', label:'记忆域', type:'text', initial:'global',
       hint:'相当于给记忆分组。留空使用 global。用同一个名字复用该组，例如 expense-demo。'},
      {id:'mwMemoryTopK', label:'最多召回几条', type:'number', min:1, initial:3,
       hint:'默认最多加入 3 条相关摘要。这个数决定每次召回量。'},
    ],
  },
  {
    id: 'mwContext', label: '上下文窗口', summary: '减少长对话反复发送的旧消息',
    help: '超过窗口时，发送最近的消息及较早对话的简短摘录。系统指令和完整的工具调用组会保留。',
    fields: [{id:'mwContextKeep', label:'保留最近消息数', type:'number', min:2, initial:12,
              hint:'默认 12 条。单位是单条消息。保留完整工具调用组时，实际条数可能超过设置值。'}],
  },
];

function middlewareField({id, label, type, initial='', min, example, hint}){
  const a11y = `id="${id}" aria-describedby="${id}Hint"`;
  const input = type === 'textarea' ? `<textarea ${a11y} placeholder="${example}" required></textarea>` :
    `<input ${a11y} type="${type}" value="${initial}" ${min ? `min="${min}"` : ''}>`;
  return `<div class="field"><label for="${id}">${label}</label>${input}<p class="config-help" id="${id}Hint">${hint}</p></div>`;
}

function renderMiddlewareOptions(){
  byId('middlewareOptions').innerHTML = middlewareSettings.map(option => `
    <details class="middleware-option" name="middleware-option">
      <summary>
        <span class="config-heading"><strong>${option.label}</strong><span>${option.summary}</span></span>
        <span class="config-badge" id="${option.id}State"></span><span class="config-chevron" aria-hidden="true"></span>
      </summary>
      <div class="middleware-details">
        <div class="middleware-activation">
          <p id="${option.id}Help" class="config-help">${option.help}</p>
          <label class="setting-switch"><input id="${option.id}" type="checkbox" role="switch"
            aria-label="启用${option.label}" aria-describedby="${option.id}Help" ${option.default?'checked':''}><span>启用</span></label>
        </div>
        ${option.fields ? `<fieldset class="middleware-fields" id="${option.id}Fields" aria-label="${option.label}参数">
          ${option.fields.map(middlewareField).join('')}</fieldset>` : ''}
        ${option.id === 'mwMemory' ? `<details class="memory-browser" id="memoryBrowser">
          <summary>浏览已保存的记忆</summary>
          <div id="memoryScopePicker" class="field" hidden><label for="memoryBrowseScope">查看哪个记忆域</label><select id="memoryBrowseScope"></select></div>
          <p id="memoryFeedback" class="config-help" role="status"></p><ul id="memoryItems" class="res-list"></ul>
        </details>` : ''}
      </div>
    </details>`).join('');
  for (const {id} of middlewareSettings) byId(id).addEventListener('change', syncMiddlewareOptions);
  byId('mwPrefixText').addEventListener('input', event => event.target.setCustomValidity(''));
  byId('memoryBrowser').addEventListener('toggle', event => {
    if (event.currentTarget.open) loadMemoryScopes();
  });
  byId('memoryBrowseScope').addEventListener('change', loadMemoryItems);
  syncMiddlewareOptions();
}

function syncMiddlewareOptions(){
  let count = 0;
  for (const {id} of middlewareSettings) {
    const enabled = byId(id).checked;
    if (enabled) count++;
    const badge = byId(id+'State');
    badge.textContent = enabled ? '已开启' : '未开启';
    badge.classList.toggle('active', enabled);
    badge.closest('details').classList.toggle('enabled', enabled);
    const fields = byId(id+'Fields');
    if (fields) fields.disabled = fields.hidden = !enabled;
  }
  const total = byId('middlewareCount');
  total.textContent = count ? `${count} 项已开启` : '未开启';
  total.classList.toggle('active', count > 0);
}

function resetMiddlewareOptions(){
  for (const {id, default:enabled} of middlewareSettings) byId(id).checked = !!enabled;
  syncMiddlewareOptions();
}

function validateMiddlewareOptions(){
  const prefix = byId('mwPrefixText');
  prefix.setCustomValidity(prefix.value.trim() ? '' : '请输入要插入的指令。');
  const invalid = [...byId('middlewareOptions').querySelectorAll('fieldset input, fieldset textarea')]
    .find(control => control.willValidate && !control.validity.valid);
  if (!invalid) return true;
  byId('middlewareSettings').open = true;
  invalid.closest('details').open = true;
  invalid.reportValidity();
  return false;
}

function collectMiddlewares(){
  const mw = {tracing: byId('mwTracing').checked};
  if (byId('mwBudget').checked) mw.max_tokens = byId('mwBudgetNum').valueAsNumber || 500;
  if (byId('mwPrefix').checked) mw.prompt_prefix = byId('mwPrefixText').value.trim();
  if (byId('mwMemory').checked) mw.memory = {
    scope: byId('mwMemoryScope').value.trim() || 'global', top_k: byId('mwMemoryTopK').valueAsNumber || 3,
  };
  if (byId('mwContext').checked) mw.context_window = {keep: byId('mwContextKeep').valueAsNumber || 12};
  return mw;
}

let memoryRequest = 0;

async function loadMemoryScopes(){
  const request = ++memoryRequest;
  byId('memoryScopePicker').hidden = true;
  byId('memoryItems').replaceChildren();
  byId('memoryFeedback').textContent = '正在读取记忆域…';
  try {
    const scopes = Object.entries(await api('/api/memory'));
    if (request !== memoryRequest) return;
    if (!scopes.length) {
      byId('memoryFeedback').textContent = '还没有保存的记忆。开启长期记忆并运行对比后，这里会显示已保存的摘要。';
      return;
    }
    const select = byId('memoryBrowseScope');
    select.replaceChildren(...scopes.map(([scope, count]) => new Option(`${scope} · ${count} 条`, scope)));
    const configured = byId('mwMemoryScope').value.trim() || 'global';
    if (scopes.some(([scope]) => scope === configured)) select.value = configured;
    byId('memoryScopePicker').hidden = false;
    await loadMemoryItems();
  } catch (error) {
    if (request === memoryRequest) byId('memoryFeedback').textContent = `无法加载记忆域。${error.message}`;
  }
}

async function loadMemoryItems(){
  const request = ++memoryRequest;
  const scope = byId('memoryBrowseScope').value;
  byId('memoryItems').replaceChildren();
  byId('memoryFeedback').textContent = '正在读取记忆…';
  try {
    const items = await api('/api/memory/'+encodeURIComponent(scope));
    if (request !== memoryRequest) return;
    byId('memoryItems').innerHTML = items.slice().reverse().map(item =>
      `<li><span>${esc(item.ts)}</span><strong>${esc(item.task)}</strong><p>${esc(item.summary)}</p></li>`).join('');
    byId('memoryFeedback').textContent = items.length ? '' : '这个记忆域没有已保存的摘要。';
  } catch (error) {
    if (request === memoryRequest) byId('memoryFeedback').textContent = `无法加载记忆。${error.message}`;
  }
}

renderMiddlewareOptions();
